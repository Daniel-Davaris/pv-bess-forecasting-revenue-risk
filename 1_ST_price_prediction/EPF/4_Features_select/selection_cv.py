from pathlib import Path
import gc
import json
import tempfile

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import rankdata

from EPF.lightgbm_data import construct_dataset, reusable_bins
from EPF.progress import tqdm
from EPF.runtime import CPU_THREADS, bounded_map, parallel_plan, working_array
from EPF.temporal_validation import available_before, purged_expanding_splits
from EPF.run_storage import atomic_text

OBJECTIVES = ("normal", "arcsinh", "spikes", "dips")
METHOD = "fold_local_hybrid_ranking_timestamp_purge_missing_safe_v4"

def horizon_bands(horizons, count=8):

    if horizons < 1 or count < 1:
        raise ValueError('Horizon and band counts must be positive')
    return pd.DataFrame([
        dict(band=i, first_horizon=int(group[0]), last_horizon=int(group[-1]),
             representative_horizon=int(group[(len(group)-1)//2]))
        for i, group in enumerate(np.array_split(np.arange(1, horizons+1), min(count, horizons)), 1)
    ])

def expand_band_counts(best, bands):

    rows = []
    for objective, group in best.groupby('objective'):
        by_horizon = group.set_index('horizon')
        if not by_horizon.index.is_unique:
            raise ValueError(f'Duplicate representative choices for {objective}')
        for band in bands.itertuples():
            representative = by_horizon.loc[band.representative_horizon-1]
            for horizon in range(band.first_horizon, band.last_horizon+1):
                rows.append(dict(objective=objective, horizon=horizon-1,
                    n_features=int(representative.n_features), band=band.band,
                    representative_horizon=band.representative_horizon,
                    representative_cv_score=float(representative.score)))
    return pd.DataFrame(rows)

def label_and_params(objective, raw, settings):
    raw = np.asarray(raw, dtype=np.float32)
    base = dict(learning_rate=.1, num_leaves=31, min_child_samples=20,
                bagging_fraction=.5, bagging_freq=1, force_col_wise=True,
                seed=42, verbosity=-1)
    if objective == "normal":
        return raw, {**base, "objective": "regression_l1", "metric": "l1"}
    if objective == "arcsinh":
        return np.arcsinh(raw / settings.PRICE_TRANSFORM_SCALE), {**base, "objective": "regression", "metric": "rmse"}
    if objective == "spikes":
        return (raw > settings.SPIKE_THRESHOLD).astype(np.float32), {**base, "objective": "binary", "metric": "binary_logloss"}
    if objective == "dips":
        return (raw < settings.DIP_THRESHOLD).astype(np.float32), {**base, "objective": "binary", "metric": "binary_logloss"}
    raise ValueError(objective)

def validation_score(objective, raw, predictions, settings):
    label, _ = label_and_params(objective, raw, settings)
    if objective in ("normal", "arcsinh"):
        return float(np.mean(np.abs(label.astype(np.float64) - predictions)))
    probability = np.clip(predictions, 1e-7, 1 - 1e-7)
    return float(-np.mean(label * np.log(probability) + (1 - label) * np.log1p(-probability)))

def candidate_counts(width, count=10):

    if width < 1 or count < 2:
        raise ValueError("Need features and at least two candidate-count grid points.")
    return np.unique(np.geomspace(min(10, width), width, count).round().astype(int))

def _close(array):
    if getattr(array, "_mmap", None) is not None:
        array._mmap.close()

def training_correlations(training, scratch_dir, batch_rows=1000, progress=True):

    rows, width = training.shape
    if rows < 2:
        raise ValueError("Correlations need at least two training observations.")

    medians = np.array([np.nanmedian(training[:, j]) if np.isfinite(training[:, j]).any() else 0. for j in range(width)])
    def filled(block):
        return np.where(np.isfinite(block), block, medians)

    def pearson(read):
        sums = np.zeros(width)
        products = np.zeros((width, width))
        for first in tqdm(range(0, rows, batch_rows), desc="Training correlations", unit="batch", disable=not progress, leave=False):
            block = np.asarray(read(first, min(first + batch_rows, rows)), dtype=np.float64)
            sums += block.sum(axis=0)
            products += block.T @ block
        products -= np.outer(sums, sums) / rows
        std = np.sqrt(np.maximum(np.diag(products), 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.nan_to_num(products / np.outer(std, std))
        np.fill_diagonal(result, 0)
        return np.abs(result)

    linear = pearson(lambda start, stop: filled(training[start:stop]))
    with tempfile.TemporaryDirectory(prefix="cv_ranks_", dir=scratch_dir) as folder:
        ranks = working_array(Path(folder) / "ranks.dat", dtype=np.float32,
                              mode="w+", shape=(rows, width))
        try:
            blocks = list(range(0, width, 64))
            workers, _ = parallel_plan(len(blocks), min_threads=1,
                                       memory_per_worker_gib=max(.1, rows * 64 * 24 / 2**30))
            def rank_columns(first):
                for column in range(first, min(first + 64, width)):
                    values = training[:, column]
                    ranks[:, column] = rankdata(np.where(np.isfinite(values), values, medians[column]))
            for _ in tqdm(bounded_map(rank_columns, blocks, workers), total=len(blocks),
                          desc="Training column ranks", unit="block", disable=not progress, leave=False):
                pass
            nonlinear = pearson(lambda start, stop: ranks[start:stop])
        finally:
            _close(ranks)
    return linear, nonlinear

def retained_features(gains, linear, nonlinear, threshold=.95):

    order = np.argsort(-np.mean(gains, axis=1), kind="stable")
    keep = []
    for position in order:
        if keep and ((linear[position, keep] > threshold).any()
                     or (nonlinear[position, keep] > threshold).any()):
            continue
        keep.append(int(position))
    return np.asarray(keep, dtype=np.int64)

def rank_training(data, train_stop, target, objective, settings, threads, rounds, scratch_dir,
                  dataset_for_label=None):
    label, params = label_and_params(objective, target[:train_stop], settings)
    params.update(num_threads=threads, histogram_pool_size=256, bin_construct_sample_cnt=100_000)
    dataset = (dataset_for_label(label) if dataset_for_label is not None else
               construct_dataset(data, 0, train_stop, np.arange(data.shape[1]),
                                 label=label, params=params, scratch_dir=scratch_dir))
    booster = lgb.train(params, dataset, num_boost_round=rounds)
    return booster.feature_importance(importance_type="gain")

def evaluate_fold(data, targets, dates, names, fold, fold_number, settings,
                  objectives, grid, output, rounds=200, rank_rounds=200, workers=None, progress=True,
                  search_horizons=None):

    train, valid = fold

    if not np.array_equal(train, np.arange(len(train))):
        raise ValueError("Expected expanding training prefixes.")
    stop, va0, va1 = int(train[-1]) + 1, int(valid[0]), int(valid[-1]) + 1
    horizons = targets.shape[1]
    search_horizons = (horizon_bands(horizons).representative_horizon.to_numpy()-1
                       if search_horizons is None else np.asarray(search_horizons, dtype=int))
    if not len(search_horizons) or len(np.unique(search_horizons)) != len(search_horizons) or np.any(
            (search_horizons < 0) | (search_horizons >= horizons)):
        raise ValueError('Search horizons must be unique, valid zero-based indices')
    ranking_horizons = {o: np.arange(horizons) if o == "spikes" else search_horizons
                        for o in objectives}
    task_count = sum(len(hs) for hs in ranking_horizons.values())
    planned_workers, threads = parallel_plan(task_count,
        memory_per_worker_gib=max(2, data.nbytes * 16 / 4 / 2**30 + 1),
        max_workers=max(1, CPU_THREADS // 4), min_threads=2)

    threads = min(2, threads)
    if workers is not None:
        planned_workers = min(workers, planned_workers)
    print(f"Fold {fold_number}: {stop:,} training / {len(valid):,} validation rows; {planned_workers} fits × {threads} threads", flush=True)
    linear, nonlinear = training_correlations(data[:stop], output, progress=progress)
    tasks = [(objective, int(h)) for objective in objectives for h in ranking_horizons[objective]]

    def ranking(task):
        objective, h = task
        return objective, h, rank_training(data, stop, targets[:, h], objective, settings,
                                          threads, rank_rounds, output, dataset_for_label)
    gains = {objective: np.full((len(names), horizons), np.nan) for objective in objectives}

    bin_params = dict(num_threads=threads, bin_construct_sample_cnt=100_000,
                      min_child_samples=20, verbosity=-1)
    with reusable_bins(data, stop, params=bin_params, scratch_dir=output) as dataset_for_label:
        for objective, h, gain in tqdm(bounded_map(ranking, tasks, planned_workers), total=len(tasks),
                                       desc=f"Fold {fold_number}: training rankings", unit="fit", disable=not progress):
            gains[objective][:, h] = gain
    retained = {objective: retained_features(gains[objective][:, ranking_horizons[objective]], linear, nonlinear) for objective in objectives}
    del linear, nonlinear
    fold_directory = Path(output) / f"fold_{fold_number}"
    fold_directory.mkdir(parents=True, exist_ok=True)
    for objective in objectives:
        audit = pd.DataFrame(gains[objective][:, ranking_horizons[objective]], index=names,
                             columns=[f"h{h+1}" for h in ranking_horizons[objective]])
        audit["retained"] = np.isin(np.arange(len(names)), retained[objective])
        audit.to_parquet(fold_directory / f"ranking_{objective}.parquet")

    ordered_features = {(o, int(h)): retained[o][np.argsort(-gains[o][retained[o], h], kind='stable')]
                        for o in objectives for h in search_horizons}
    search_tasks = [(o, int(h), int(count)) for o in objectives for h in search_horizons
                    for count in np.unique(np.minimum(grid, len(retained[o])))]
    with tqdm(total=len(search_tasks), desc=f"Fold {fold_number}: band feature-count validation", unit="fit", disable=not progress) as bar:
        def evaluate(task):
            objective, horizon, actual_count = task
            ordered = ordered_features[objective, horizon]
            label, params = label_and_params(objective, targets[:stop, horizon], settings)
            params.update(num_threads=threads, histogram_pool_size=256, bin_construct_sample_cnt=100_000)
            columns = ordered[:actual_count]
            dataset = construct_dataset(data, 0, stop, columns, label=label,
                                        params=params, scratch_dir=output)

            booster = lgb.train(params, dataset, num_boost_round=rounds)
            predictions = np.empty(va1 - va0)
            for start in range(va0, va1, 4096):
                end = min(start + 4096, va1)
                predictions[start-va0:end-va0] = booster.predict(data[start:end][:, columns], num_threads=threads)
            score = validation_score(objective, targets[va0:va1, horizon], predictions, settings)
            del dataset, booster, predictions
            bar.update()
            return [dict(objective=objective, horizon=horizon, fold=fold_number,
                                    n_features=int(budget), effective_n_features=actual_count,
                                    score=score) for budget in grid if min(int(budget), len(ordered)) == actual_count]
        records = [row for result in bounded_map(evaluate, search_tasks, min(planned_workers, len(search_tasks))) for row in result]
    pd.DataFrame(records).to_csv(fold_directory / "scores.csv", index=False)
    return records

def run_selection_cv(settings, *, n_splits=3, grid_points=10, rounds=200, rank_rounds=200,
                     objectives=OBJECTIVES, progress=True):

    path = settings.FEATURES_DATASET_FOR_SELECTION_PATH
    parquet = pq.ParquetFile(path)
    index_columns = {c for c in parquet.schema_arrow.pandas_metadata.get("index_columns", []) if isinstance(c, str)}
    names = [c for c in parquet.schema_arrow.names if c not in index_columns]
    index = pd.DatetimeIndex(pd.read_parquet(path, columns=[]).index)
    if not index.is_monotonic_increasing or index.has_duplicates or index.hasnans:
        raise ValueError("Selection features must have sorted, unique timestamps.")
    eligible = np.flatnonzero((index >= settings.FEATURE_SELECTION_START_DATE) & available_before(
        index, settings.FEATURE_SELECTION_END_DATE, settings.HORIZON_LENGTH_IN_HOURS))
    if len(eligible) < n_splits + 1:
        raise ValueError("Not enough label-available observations in the selection period.")
    positions = np.sort(np.random.default_rng(43).choice(
        eligible, size=min(settings.FEATURE_SELECTION_SUBSAMPLE_AMOUNT, len(eligible)), replace=False))
    dates = index[positions]
    targets = pd.read_parquet(settings.AGG_TARGET_DATASET_PATH).reindex(dates)
    horizon_names = [f"target_h{h}" for h in range(1, settings.HORIZON_COUNT + 1)]
    targets = targets[horizon_names].to_numpy(dtype=np.float32)
    if not np.isfinite(targets).all():
        raise ValueError("Selection targets are missing or nonfinite.")
    folds = purged_expanding_splits(dates, n_splits, settings.HORIZON_LENGTH_IN_HOURS)
    grid = candidate_counts(len(names), grid_points)
    bands = horizon_bands(settings.HORIZON_COUNT)
    interval_hours = settings.HORIZON_LENGTH_IN_HOURS / settings.HORIZON_COUNT
    bands['start_lead_hours_exclusive'] = (bands.first_horizon-1)*interval_hours
    bands['end_lead_hours_inclusive'] = bands.last_horizon*interval_hours
    bands['representative_lead_hours'] = bands.representative_horizon*interval_hours
    search_horizons = bands.representative_horizon.to_numpy()-1
    output = settings.SELECTED_FEATURES_DIR / "purged_cv"
    output.mkdir(parents=True, exist_ok=True)
    bands.to_csv(output / 'horizon_bands.csv', index=False)
    print(f'Feature-count search: {len(bands)} bands; representative leads '
          f'{bands.representative_lead_hours.tolist()} hours. Fold rankings: eight representatives for normal/arcsinh/dips, all horizons for spikes. Final rankings remain horizon-specific.', flush=True)
    manifest = dict(method=METHOD, status="running", purge_hours=settings.HORIZON_LENGTH_IN_HOURS,
                    ranking_horizons={o: (list(range(1, settings.HORIZON_COUNT+1)) if o == "spikes"
                                          else (search_horizons+1).tolist()) for o in objectives},
                    ranking_horizon_indexing="one-based",
                    bands=bands.to_dict('records'), scores_scope='representative horizons only',
                    score_horizon_indexing='zero-based', count_policy='representative count shared within each band',
                    boundary_rule="train_origin + maximum_horizon < validation_start",
                    sampled_rows=len(dates), seed=43, candidate_budgets=grid.tolist(),
                    boost_rounds=rounds, rank_rounds=rank_rounds, early_stopping=False,
                    folds=[dict(fold=i, train_rows=len(tr), validation_rows=len(va),
                                train_start=str(dates[tr[0]]), train_end=str(dates[tr[-1]]),
                                latest_training_target_end=str(dates[tr[-1]] + pd.Timedelta(hours=settings.HORIZON_LENGTH_IN_HOURS)),
                                validation_start=str(dates[va[0]]), validation_end=str(dates[va[-1]]))
                           for i, (tr, va) in enumerate(folds, 1)])
    atomic_text(output / "methodology.json", json.dumps(manifest, indent=2) + "\n")
    pd.Series(dates, name="forecast_origin").to_csv(output / "sampled_origins.csv", index=False)
    records = []
    with tempfile.TemporaryDirectory(prefix="purged_cv_", dir=settings.SELECTED_FEATURES_DIR) as scratch:
        data = working_array(Path(scratch) / "features.dat", dtype=np.float32, mode="w+",
                             shape=(len(dates), len(names)), order="F")
        try:
            row0 = 0
            for batch in tqdm(parquet.iter_batches(batch_size=10_000, columns=names),
                              total=(len(index)+9999)//10000, desc="Loading raw CV candidates", unit="batch", disable=not progress):
                lo, hi = np.searchsorted(positions, [row0, row0 + batch.num_rows])
                if hi > lo:
                    values = batch.to_pandas().to_numpy(dtype=np.float32)
                    data[lo:hi] = values[positions[lo:hi] - row0]
                row0 += batch.num_rows
            data.flush()
            for number, fold in enumerate(folds, 1):
                records.extend(evaluate_fold(data, targets, dates, names, fold, number, settings,
                                             objectives, grid, output, rounds, rank_rounds, progress=progress,
                                             search_horizons=search_horizons))
                gc.collect()
        finally:
            _close(data)
    scores = pd.DataFrame(records)
    scores.to_csv(output / "scores.csv", index=False)
    means = scores.groupby(["objective", "horizon", "n_features"], as_index=False).score.mean()
    means.to_csv(output / "mean_scores.csv", index=False)
    representative_best = means.loc[means.groupby(["objective", "horizon"]).score.idxmin()].reset_index(drop=True)
    band_choices = representative_best.rename(columns={'horizon':'representative_horizon', 'score':'representative_cv_score'})
    band_choices['representative_horizon'] += 1
    band_choices.merge(bands, on='representative_horizon', validate='many_to_one').to_csv(
        output / 'band_chosen_counts.csv', index=False)
    best = expand_band_counts(representative_best, bands)
    best.to_csv(output / "chosen_counts.csv", index=False)
    manifest["status"] = "complete"
    atomic_text(output / "methodology.json", json.dumps(manifest, indent=2) + "\n")
    return best

def save_final_masks(settings, best):

    result = {}
    for objective in best.objective.unique():
        ranking = pd.read_parquet(settings.SELECTED_FEATURES_DIR / f"FEATURES_RANKED_ORDERED_UNIQUE_{objective}.parquet")
        mask = pd.DataFrame(False, index=ranking.index, columns=[f"h{h}" for h in range(1, settings.HORIZON_COUNT+1)])
        for row in best.loc[best.objective == objective].itertuples():
            horizon = int(row.horizon)
            chosen = ranking.iloc[:, horizon].sort_values(kind="stable").index[:int(row.n_features)]
            mask.loc[chosen, f"h{horizon+1}"] = True
        result[objective] = mask.reset_index().rename(columns={mask.index.name or "index": "feature"})
        result[objective].to_parquet(settings.SELECTED_FEATURES_DIR / f"FEATURES_OPTIMAL_AMOUNT_{objective}.parquet")
    if not ({"spikes", "dips"} & set(result)):
        return result

    dates = pd.read_parquet(settings.FEATURES_DATASET_FOR_SELECTION_PATH, columns=[]).index
    eligible = dates[(dates >= settings.FEATURE_SELECTION_START_DATE) & available_before(dates, settings.FEATURE_SELECTION_END_DATE, settings.HORIZON_LENGTH_IN_HOURS)]
    target = pd.read_parquet(settings.AGG_TARGET_DATASET_PATH).reindex(eligible)
    fallback = []
    for objective in ("spikes", "dips"):
        if objective not in result or "normal" not in result:
            continue
        frame = result[objective].set_index("feature")
        normal = result["normal"].set_index("feature")
        for h in range(1, settings.HORIZON_COUNT+1):
            y = target[f"target_h{h}"].dropna()
            event = (y > settings.SPIKE_THRESHOLD) if objective == "spikes" else (y < settings.DIP_THRESHOLD)
            if min(int(event.sum()), int((~event).sum())) < 20:
                frame = frame.reindex(frame.index.union(normal.index, sort=False), fill_value=False)
                frame[f"h{h}"] = normal[f"h{h}"].reindex(frame.index, fill_value=False)
                fallback.append(dict(objective=objective, horizon=h, event_rows=int(event.sum()), policy="borrow_same_period_normal_mask", reason="fewer_than_20_minority_rows"))
        result[objective] = frame.reset_index().rename(columns={"index":"feature"})
        result[objective].to_parquet(settings.SELECTED_FEATURES_DIR / f"FEATURES_OPTIMAL_AMOUNT_{objective}.parquet")
    atomic_text(settings.SELECTED_FEATURES_DIR / "event_selection_fallbacks.json", json.dumps(fallback, indent=2)+"\n")
    return result

def validate_report_mask(optimal, ranked_index, raw_gains, fallbacks, normal):

    missing_gains = optimal.index.difference(raw_gains.index)
    missing_horizons = optimal.columns.difference(raw_gains.columns)
    if len(missing_gains) or len(missing_horizons):
        raise ValueError('Selected features or horizons are absent from raw gains')
    outside = optimal.loc[optimal.index.difference(ranked_index)].copy()
    for record in fallbacks:
        horizon = f"h{record['horizon']}"
        if record['policy'] != 'borrow_same_period_normal_mask':
            raise ValueError('Unknown event feature fallback policy')
        expected = normal.reindex(index=optimal.index, columns=optimal.columns, fill_value=False)
        if not optimal[horizon].equals(expected[horizon]):
            raise ValueError('Recorded fallback does not match the same-period normal selection')
        outside[horizon] = False
    if outside.to_numpy().any():
        raise ValueError('Selected features outside unique rankings lack a recorded fallback')
