import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4" if key == "OMP_NUM_THREADS" else "1"
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import time
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import robust_event_head_stacker as event

two = event.two
previous = two.previous
RUNS, ROOT, ANALYSIS = two.RUNS, two.ROOT, two.ANALYSIS
OUT = Path(__file__).resolve().parent / "combined_regime_experiment"
VERSION = "Monthly event-first combined price stacker; frozen base models"
DIP_GRID = [.005, .01, .02, .04, .06, .08, .1, .15, .2, .3, .4, .5, .6, .75, .9, 1.1]
PRICE_GRID = [-40., -20., -10., -5., 0., 5., 10., 20., 40.]
SOURCES = ["original", "aemo", "specialist", "base_aemo", "base_specialist", "median", "median_specialist"]
digest = previous.digest

def dip_design(x):
    names = ["base_l1", "base_l2", "dip_mae", "dip_q10", "spike_mae", "aemo_price",
             "observed_previous", "observed_mean_3h", "observed_mean_24h", "observed_min" ,
             "observed_max_24h", "observed_change_1h", "previous_day", "previous_week"]
    cols = [np.arcsinh(x[n].to_numpy() / 100) for n in names if n in x]
    cols += [x[n].to_numpy() for n in ["dip_logit", "spike_logit", "aemo_missing", "tgt_sin_hour", "tgt_cos_hour", "tgt_is_weekend"]]
    lead = x.lead_hours.to_numpy() / 48
    cols += [lead, lead * np.arcsinh(x.aemo_price.to_numpy() / 100)]
    return np.nan_to_num(np.column_stack(cols), nan=0., posinf=20., neginf=-20.)

def fit_dip(z, y, mask, dates, kind):
    truth = y < 0
    if not truth[mask].any() or truth[mask].all():
        return float((truth[mask].sum() + 1) / (mask.sum() + 2))
    weights = np.exp2(-(dates[mask].max() - dates[mask]).total_seconds().to_numpy() / 86400 / 365)
    if kind == "tree":
        model = lgb.LGBMClassifier(n_estimators=180, learning_rate=.05, num_leaves=15,
            max_depth=4, min_child_samples=100, reg_lambda=12, max_bin=127,
            n_jobs=4, verbosity=-1, force_col_wise=True, random_state=1729)
        model.fit(z[mask], truth[mask], sample_weight=weights)
    else:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=300))
        with threadpool_limits(limits=1, user_api="blas"):
            model.fit(z[mask], truth[mask], logisticregression__sample_weight=weights)
    return model

def probability(model, z):
    if isinstance(model, float):
        return np.full(len(z), model)
    with threadpool_limits(limits=1, user_api="blas"):
        return model.predict_proba(z)[:, 1]

def dip_scores(models, x, original):
    z = dip_design(x)
    scores = {name: probability(model, z) for name, model in models.items()}
    if "long" in scores and "short" in scores:
        scores["ensemble"] = (scores["long"] + scores["short"]) / 2
    aemo = x.aemo_price.to_numpy()
    scores.update(original=-original, aemo=-np.where(np.isfinite(aemo), aemo, original),
                  specialist=-x.dip_mae.to_numpy(), raw=x.dip_probability.to_numpy())
    return scores

def regime_of_prices(y, bounds):
    return np.where(y < 0, -1, (y[:, None] > bounds).sum(axis=1))

def medians(y, bounds, mask):
    regime = regime_of_prices(y, bounds)
    answer = {}
    for r in [-1, 1, 2, 3]:
        subset = mask & (regime == r)
        values = y[subset] if r == -1 else y[subset] / bounds[subset, r - 1]
        answer[r] = float(np.median(values)) if len(values) else (-5. if r == -1 else 1.05)
    return answer

def project(values, bounds, regime):

    values = np.asarray(values, dtype=float).copy()
    for r in [-1, 0, 1, 2, 3]:
        mask = regime == r
        if not mask.any():
            continue
        if r == -1:
            values[mask] = np.minimum(values[mask], -.01)
        elif r == 0:
            values[mask] = np.clip(values[mask], 0., bounds[mask, 0] - .01)
        else:
            upper = bounds[mask, r] if r < 3 else np.full(mask.sum(), np.inf)
            margin = np.minimum(.01, (upper - bounds[mask, r - 1]) / 2)
            lower = bounds[mask, r - 1] + margin

            values[mask] = np.clip(values[mask], lower, upper - margin)
    return values

def magnitude(source, r, x, original, bounds, ratios):
    aemo = x.aemo_price.to_numpy()
    aemo = np.where(np.isfinite(aemo), aemo, original)
    specialist = x["dip_mae" if r == -1 else "spike_mae"].to_numpy()
    median = np.full(len(x), ratios[r]) if r == -1 else bounds[:, r - 1] * ratios[r]
    choices = dict(original=original, aemo=aemo, specialist=specialist,
                   base_aemo=(original + aemo) / 2, base_specialist=(original + specialist) / 2,
                   median=median, median_specialist=(median + specialist) / 2)
    return project(choices[source], bounds, np.full(len(x), r))

def predict(package, frame, prices, spike_flags):
    output, diagnostics = {}, []
    for first, last in [(1, 29), (30, 58)]:
        hs = list(range(first, last + 1))
        x, original, _, bounds, _ = two.arrays(frame, hs, prices)
        flags = np.column_stack([np.concatenate([spike_flags[f"{level}_detected_h{h}"].to_numpy(bool) for h in hs]) for level in two.LEVELS])
        assert (flags[:, 0] >= flags[:, 1]).all() and (flags[:, 1] >= flags[:, 2]).all()
        policy = package["dip_policy"]
        scores = dip_scores(package["dip_models"], x, original)
        dips = scores[policy["family"]] > policy["threshold"]

        regime = flags.sum(axis=1)
        conflict = dips & (regime > 0)
        regime = np.where(dips & (regime == 0), -1, regime)
        prediction = project(original, bounds, regime)
        for r in [-1, 1, 2, 3]:
            selected = regime == r
            proposal = magnitude(package["magnitude_sources"][r], r, x, original, bounds, package["medians"])
            prediction[selected] = proposal[selected]
        assert np.array_equal(prediction[:, None] > bounds, flags)
        assert np.array_equal(prediction < 0, regime == -1)
        for j, h in enumerate(hs):
            sl = slice(j * len(frame), (j + 1) * len(frame))
            output[f"predicted_h{h}"] = prediction[sl]
            diagnostics.append(dict(horizon=h, conflict_n=int(conflict[sl].sum()), dip_n=int((regime[sl] == -1).sum()),
                                    low_n=int(flags[sl, 0].sum()), medium_n=int(flags[sl, 1].sum()), high_n=int(flags[sl, 2].sum())))
    return pd.DataFrame(output, index=frame.index), diagnostics

def run_month(task):
    run, stamp = task; begin = time.monotonic(); cutoff = pd.Timestamp(stamp)
    source = event.OUT / run["run_id"]
    dest = OUT / run["run_id"] / cutoff.strftime("%Y-%m"); dest.mkdir(parents=True, exist_ok=True)
    signature = dict(inputs_sha256=digest(source / "inputs.parquet"), code_sha256=digest(__file__),
                     spike_receipt_sha256=digest(source / cutoff.strftime("%Y-%m") / "receipt.json"), cutoff=str(cutoff))
    if (dest / "receipt.json").exists():
        old = json.loads((dest / "receipt.json").read_text())
        if all(old.get(k) == v for k, v in signature.items()) and old["predictions_sha256"] == digest(dest / "predictions.parquet"):
            return dict(run=run["run"], month=stamp, cached=True)
    spike_receipt = json.loads((source / cutoff.strftime("%Y-%m") / "receipt.json").read_text())
    assert spike_receipt["inputs_sha256"] == signature["inputs_sha256"]
    assert spike_receipt["code_sha256"] == digest(event.__file__)
    assert spike_receipt["helper_code_sha256"] == digest(two.__file__)
    assert spike_receipt["logistic_code_sha256"] == digest(event.logistic.__file__)
    assert spike_receipt["parent_helper_sha256"] == digest(previous.__file__)
    assert pd.Timestamp(spike_receipt["latest_label_end"]) < cutoff
    data = pd.read_parquet(source / "inputs.parquet")
    history = data.loc[(data.index >= cutoff - pd.DateOffset(months=24)) & previous.available_before(data.index, cutoff, 48)]
    future = data.loc[(data.index >= cutoff) & (data.index < cutoff + pd.DateOffset(months=1))]
    b1, b2 = history.index[int(len(history) * .5)], history.index[int(len(history) * .75)]
    fit0 = previous.available_before(history.index, b1, 48)
    tune0 = (history.index >= b1) & previous.available_before(history.index, b2, 48)
    choose0 = (history.index >= b2) & previous.available_before(history.index, cutoff, 48)
    hs = sorted(set(range(1, 59, 3)) | {12, 36, 58})
    prices = pd.read_parquet(previous.OUT / "observed_prices.parquet").price
    x, original, y, bounds, horizons = two.arrays(history, hs, prices)
    dates = pd.DatetimeIndex(np.tile(history.index.values, len(hs)))
    deliveries = dates + pd.to_timedelta(horizons.astype(int) * 30, unit="min")
    fit, tune, choose = [np.tile(m, len(hs)) for m in [fit0, tune0, choose0]]
    tune &= np.isfinite(x.aemo_price.to_numpy()); choose &= np.isfinite(x.aemo_price.to_numpy())
    assert np.isfinite(y).all() and np.isfinite(bounds).all() and (np.diff(bounds, axis=1) > 0).all()
    z = dip_design(x)
    models = {"long": fit_dip(z, y, fit, dates, "logistic"),
              "short": fit_dip(z, y, fit & (dates >= b1 - pd.DateOffset(months=3)), dates, "logistic"),
              "tree": fit_dip(z, y, fit, dates, "tree")}
    scores = dip_scores(models, x, original)
    truth = y < 0
    best = event.f1(truth[choose], original[choose] < 0)
    best = -1. if not np.isfinite(best) else best
    policy = dict(family="original", threshold=0.)
    diagnostics = [dict(stage="dip", family="original_fixed", threshold=0., selection_f1=best)]
    unique_tune = len(np.unique(deliveries[tune & truth]))
    unique_choose = len(np.unique(deliveries[choose & truth]))
    if min(unique_tune, unique_choose) >= 5:
        for family, score in scores.items():
            grid = PRICE_GRID if family in ["original", "aemo", "specialist"] else DIP_GRID
            t = max(grid, key=lambda value: (event.f1(truth[tune], score[tune] > value), value))
            quality = event.f1(truth[choose], score[choose] > t)
            diagnostics.append(dict(stage="dip", family=family, threshold=t, selection_f1=quality))
            if quality > best + .003:
                best = quality; policy = dict(family=family, threshold=t)
    conditional = medians(y, bounds, fit)
    regimes = regime_of_prices(y, bounds)
    sources = {}
    for r in [-1, 1, 2, 3]:
        tm, sm = tune & (regimes == r), choose & (regimes == r)

        predictions = {name: magnitude(name, r, x, original, bounds, conditional) for name in SOURCES}
        preferred = min(SOURCES, key=lambda n: np.abs(predictions[n][tm] - y[tm]).mean()) if tm.any() else "median"
        candidates = list(dict.fromkeys(["median", preferred]))
        selected = min(candidates, key=lambda n: np.abs(predictions[n][sm] - y[sm]).mean()) if sm.any() else "median"
        sources[r] = selected
        for name in candidates:
            diagnostics.append(dict(stage=f"magnitude_{r}", family=name, selected=name == selected,
                                    tune_mae=float(np.abs(predictions[name][tm] - y[tm]).mean()) if tm.any() else None,
                                    selection_mae=float(np.abs(predictions[name][sm] - y[sm]).mean()) if sm.any() else None))
    family = policy["family"]
    final = {}
    for name in (["long", "short"] if family == "ensemble" else [family]):
        if name in ["long", "short", "tree"]:
            mask = dates >= cutoff - pd.DateOffset(months=6) if name == "short" else np.ones(len(y), bool)
            final[name] = fit_dip(z, y, mask, dates, "tree" if name == "tree" else "logistic")
    package = dict(dip_models=final, dip_policy=policy, magnitude_sources=sources,
                   medians=medians(y, bounds, np.ones(len(y), bool)), conflict_rule="spike_precedence")
    spike_path = source / cutoff.strftime("%Y-%m") / "alerts.parquet"
    assert digest(spike_path) == spike_receipt["predictions_sha256"]
    flags = pd.read_parquet(spike_path); assert flags.index.equals(future.index)
    prediction, counts = predict(package, future, prices, flags)
    remaining = pd.read_parquet(previous.OUT / run["run_id"] / cutoff.strftime("%Y-%m") / "predictions.parquet")
    prediction = pd.concat([prediction, remaining[[f"predicted_h{h}" for h in range(59, 97)]]], axis=1)
    assert prediction.index.equals(future.index) and np.isfinite(prediction.to_numpy()).all()
    prediction.to_parquet(dest / "predictions.parquet")
    joblib.dump(package, dest / "stacker.joblib", compress=3)
    pd.DataFrame(diagnostics).to_csv(dest / "validation.csv", index=False)
    pd.DataFrame(counts).to_csv(dest / "regime_counts.csv", index=False)
    receipt = dict(**signature, latest_label_end=str(history.index.max() + pd.Timedelta(hours=48)),
        fit_latest_label_end=str(history.index[fit0].max() + pd.Timedelta(hours=48)), tune_start=str(b1),
        tune_latest_label_end=str(history.index[tune0].max() + pd.Timedelta(hours=48)), selection_start=str(b2),
        dip_policy=policy, magnitude_sources=sources, unique_tune_dips=unique_tune,
        unique_selection_dips=unique_choose, train_horizons=hs, forecast_rows=len(future),
        spike_predictions_sha256=digest(spike_path), retained_prices_sha256=digest(previous.OUT / run["run_id"] / cutoff.strftime("%Y-%m") / "predictions.parquet"),
        predictions_sha256=digest(dest / "predictions.parquet"), model_sha256=digest(dest / "stacker.joblib"),
        elapsed_seconds=time.monotonic() - begin)
    assert pd.Timestamp(receipt["latest_label_end"]) < cutoff
    assert pd.Timestamp(receipt["fit_latest_label_end"]) < b1 and pd.Timestamp(receipt["tune_latest_label_end"]) < b2
    (dest / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return dict(run=run["run"], month=stamp, seconds=round(receipt["elapsed_seconds"]), dip_policy=policy)

def consolidate():
    for run in RUNS:
        folder = OUT / run["run_id"]; frames = []
        receipts = {}
        for cutoff in pd.date_range(run["start"], run["end"], freq="MS", inclusive="left"):
            month = folder / cutoff.strftime("%Y-%m")
            receipt = json.loads((month / "receipt.json").read_text())
            assert receipt["code_sha256"] == digest(__file__)
            assert receipt["predictions_sha256"] == digest(month / "predictions.parquet")
            frames.append(pd.read_parquet(month / "predictions.parquet"))
            receipts[month.name] = digest(month / "receipt.json")
        combined = pd.concat(frames)
        assert combined.index.equals(pd.date_range(run["start"], run["end"], freq="30min", inclusive="left"))
        combined.to_parquet(folder / "predictions.parquet")
        receipt = dict(**run, model_version=VERSION, code_sha256=digest(__file__), months=len(frames),
            monthly_receipts=receipts, predictions_sha256=digest(folder / "predictions.parquet"),
            source_inputs_sha256=digest(event.OUT / run["run_id"] / "inputs.parquet"),
            baseline_receipt_sha256=digest(previous.OUT / run["run_id"] / "receipt.json"),
            threshold_definition_sha256=digest(ANALYSIS / "spike_percentile_definition.json"),
            scope="h1..h58 event-first price; h59..h96 retain previous weighted price stacker",
            objective="Spike and dip F1 first; conditional MAE for magnitude; no overall MAE guard")
        (folder / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("All 54 monthly combined-price outputs complete.", flush=True)

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--one", action="store_true"); args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    tasks = [(r, str(t)) for r in RUNS for t in pd.date_range(r["start"], r["end"], freq="MS", inclusive="left")]
    if args.one:
        print(run_month(tasks[0])); return
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(run_month, t) for t in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"{i}/54 {json.dumps(future.result())}", flush=True)
    consolidate()

if __name__ == "__main__":
    main()
