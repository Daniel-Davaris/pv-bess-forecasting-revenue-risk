from pathlib import Path
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "4" if name == "OMP_NUM_THREADS" else "1"
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import time
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import spike_aware_stacker as previous

ROOT, PIPE, ANALYSIS, RUNS = previous.ROOT, previous.PIPE, previous.ANALYSIS, previous.RUNS
OUT = Path(__file__).resolve().parent / "two_stage_stacker_experiment"
digest = previous.digest
LEVELS = ["low", "medium", "high"]
PARAMS = dict(n_estimators=220, learning_rate=.05, num_leaves=15, max_depth=4,
              min_child_samples=100, reg_lambda=12, reg_alpha=.1, max_bin=127,
              colsample_bytree=.9, subsample=.85, subsample_freq=1,
              force_col_wise=True, random_state=1729, n_jobs=4, verbosity=-1)
POLICY_BANDS = [(1, 58), (59, 96)]
RECENT = ["observed_previous", "observed_mean_3h", "observed_max_3h",
          "observed_mean_24h", "observed_max_24h", "observed_std_24h", "observed_change_1h"]

def prepare():
    OUT.mkdir(exist_ok=True)
    prices = pd.read_parquet(previous.OUT / "observed_prices.parquet").price
    half = prices.loc[prices.index.minute % 30 == 0]
    recent = pd.DataFrame(index=half.index)
    lag = half.shift(1)  
    recent[RECENT[0]] = lag
    recent[RECENT[1]] = lag.rolling(6, min_periods=6).mean()
    recent[RECENT[2]] = lag.rolling(6, min_periods=6).max()
    recent[RECENT[3]] = lag.rolling(48, min_periods=48).mean()
    recent[RECENT[4]] = lag.rolling(48, min_periods=48).max()
    recent[RECENT[5]] = lag.rolling(48, min_periods=48).std()
    recent[RECENT[6]] = lag - lag.shift(2)
    for run in RUNS:
        source = previous.OUT / run["run_id"]
        folder = OUT / run["run_id"]
        folder.mkdir(exist_ok=True)
        frame = pd.read_parquet(source / "inputs.parquet")
        baseline_path = OUT.parent / "rolling_experiment" / run["run_id"] / "rolling_predictions.parquet"
        original = pd.read_parquet(baseline_path)[[f"predicted_h{h}" for h in range(1, 97)]]
        original.columns = [f"original_h{h}" for h in range(1, 97)]
        frame = pd.concat([frame, original.reindex(frame.index), recent.reindex(frame.index)], axis=1)
        assert np.isfinite(frame[RECENT].to_numpy()).all()
        frame.to_parquet(folder / "inputs.parquet")
        receipt = json.loads((source / "inputs_receipt.json").read_text())
        receipt.update(inputs_sha256=digest(folder / "inputs.parquet"), stacker_code_sha256=digest(__file__),
                       stacker_code_file=Path(__file__).name, helper_code_sha256=digest(previous.__file__),
                       source_inputs_sha256=digest(source / "inputs.parquet"),
                       baseline_monthly_sha256=digest(baseline_path),
                       historical_baseline="Saved genuine monthly forecasts; frozen OOF base_l1 before original test start",
                       selection_rule="Macro spike F1 minus 0.5 times relative MAE increase; MAE guard 15%, normal MAE 15%, dip F1 0.02")
        (folder / "inputs_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"Prepared {run['run']}", flush=True)

def arrays(frame, hs, prices):
    x, base, y, thresholds, horizons = previous.features(frame, hs, prices)
    for name in RECENT:
        x[name] = np.tile(frame[name].to_numpy(), len(hs)).astype("float32")
    x["observed_over_low"] = x.observed_previous / x.threshold_low.clip(lower=1)
    x["observed_over_high"] = x.observed_previous / x.threshold_high.clip(lower=1)
    original = np.concatenate([frame[f"original_h{h}"].fillna(frame[f"base_l1_h{h}"]).to_numpy() for h in hs])
    return x, original, y, thresholds, horizons

def fit_gate(x, y, thresholds, mask, dates):
    models = []
    for j in range(3):
        truth = y > thresholds[:, j]
        count = int(truth[mask].sum())
        if count == 0 or count == mask.sum():
            models.append(float((count + 1) / (mask.sum() + 2)))
            continue
        model = lgb.LGBMClassifier(**PARAMS, objective="binary", scale_pos_weight=min(15., np.sqrt((mask.sum() - count) / count)))
        age = (dates[mask].max() - dates[mask]).total_seconds().to_numpy() / 86400
        model.fit(x.loc[mask], truth[mask], sample_weight=np.exp2(-age / 180))
        models.append(model)
    return models

def gate_probabilities(models, x):
    p = np.column_stack([np.full(len(x), m) if isinstance(m, float) else m.predict_proba(x, num_threads=4)[:, 1] for m in models])

    return np.maximum.accumulate(p[:, ::-1], axis=1)[:, ::-1]

def fit_severity(x, y, thresholds, mask):
    models = []
    for j in range(3):
        selected = mask & (y > thresholds[:, j])
        if j < 2:
            selected &= y <= thresholds[:, j + 1]
        ratios = np.log(np.maximum(y[selected] / thresholds[selected, j], 1.000001))
        if selected.sum() < 100:
            models.append(float(np.median(ratios)) if len(ratios) else np.log(1.1))
        else:
            model = lgb.LGBMRegressor(**PARAMS, objective="regression_l1")
            model.fit(x.loc[selected], ratios)
            models.append(model)
    return models

def severity_prices(models, x, thresholds):
    outputs = []
    for j, model in enumerate(models):
        z = np.full(len(x), model) if isinstance(model, float) else model.predict(x, num_threads=4)
        result = thresholds[:, j] * np.exp(np.clip(z, 1e-5, 8))
        if j < 2:
            result = np.minimum(result, thresholds[:, j + 1])
        outputs.append(result)
    return np.column_stack(outputs)

def corrected_price(original, severity, score, cutoffs, alpha=1.):
    flags = score >= np.asarray(cutoffs)
    regime = np.where(flags, np.arange(1, 4), 0).max(axis=1)
    proposal = severity[np.arange(len(original)), np.maximum(regime - 1, 0)]
    correction = np.where(regime > 0, np.maximum(proposal - original, 0), 0)
    return original + alpha * correction

def eligible(metrics, reference):
    return (metrics["mae"] <= reference["mae"] * 1.15 + 1e-6 and
            (not np.isfinite(reference["normal_mae"]) or metrics["normal_mae"] <= reference["normal_mae"] * 1.15 + 1e-6) and
            (not np.isfinite(reference["dip_f1"]) or not np.isfinite(metrics["dip_f1"]) or
             metrics["dip_f1"] >= reference["dip_f1"] - .02))

def utility(metrics, reference):
    f1 = metrics["spike_f1"] if np.isfinite(metrics["spike_f1"]) else 0
    return f1 - .5 * max(metrics["mae"] / max(reference["mae"], 1e-6) - 1, 0)

def tune_policy(y, original, thresholds, severity, score, kind):
    reference = previous.measure(y, original, thresholds)
    grid = ([.005, .01, .02, .04, .08, .12, .2, .3, .5, .8, 1.1] if kind != "aemo"
            else [.5, .75, 1., 1.25, 1.5, 2., 3., 5., 10., 1e12])
    winner = (utility(reference, reference), -reference["mae"], [grid[-1]] * 3, 1.)
    for alpha in [.5, 1.]:
        cutoffs = [grid[-1]] * 3
        for _ in range(2):
            for j in [2, 1, 0]:
                if not (y > thresholds[:, j]).any():
                    continue
                choices = []
                for value in grid:
                    candidate = cutoffs.copy(); candidate[j] = value
                    pred = corrected_price(original, severity, score, candidate, alpha)
                    metrics = previous.measure(y, pred, thresholds)
                    if eligible(metrics, reference):
                        choices.append((utility(metrics, reference), -metrics["mae"], value))
                _, _, cutoffs[j] = max(choices)
        pred = corrected_price(original, severity, score, cutoffs, alpha)
        metrics = previous.measure(y, pred, thresholds)
        candidate = (utility(metrics, reference), -metrics["mae"], cutoffs, alpha)
        if candidate[:2] > winner[:2]:
            winner = candidate
    return dict(cutoffs=winner[2], alpha=winner[3])

def run_month(task):
    run, stamp = task
    start_time = time.monotonic(); cutoff = pd.Timestamp(stamp)
    folder = OUT / run["run_id"]; destination = folder / cutoff.strftime("%Y-%m")
    destination.mkdir(exist_ok=True)
    source_receipt = json.loads((folder / "inputs_receipt.json").read_text())
    signature = dict(inputs_sha256=source_receipt["inputs_sha256"], stacker_code_sha256=digest(__file__),
                     helper_code_sha256=digest(previous.__file__), cutoff=str(cutoff))
    if (destination / "receipt.json").exists():
        saved = json.loads((destination / "receipt.json").read_text())
        if all(saved.get(k) == v for k, v in signature.items()):
            return dict(run=run["run"], month=stamp, cached=True)
    data = pd.read_parquet(folder / "inputs.parquet")
    history = data.loc[(data.index >= cutoff - pd.DateOffset(months=12)) & previous.available_before(data.index, cutoff, 48)]
    future = data.loc[(data.index >= cutoff) & (data.index < cutoff + pd.DateOffset(months=1))]
    assert history.index.max() + pd.Timedelta(hours=48) < cutoff
    b1, b2 = history.index[int(len(history) * .5)], history.index[int(len(history) * .75)]
    fit0 = previous.available_before(history.index, b1, 48)
    tune0 = (history.index >= b1) & previous.available_before(history.index, b2, 48)
    choose0 = (history.index >= b2) & previous.available_before(history.index, cutoff, 48)
    assert min(fit0.sum(), tune0.sum(), choose0.sum()) >= 100
    hs = sorted(set(range(1, 97, 3)) | {12, 36, 58, 96})
    prices = pd.read_parquet(previous.OUT / "observed_prices.parquet").price
    x, original, y, thresholds, horizons = arrays(history, hs, prices)
    dates = pd.DatetimeIndex(np.tile(history.index.values, len(hs)))
    fit, tune, choose = [np.tile(m, len(hs)) for m in [fit0, tune0, choose0]]
    short_fit = fit & (dates >= b1 - pd.DateOffset(months=3))
    gates = {"long": fit_gate(x, y, thresholds, fit, dates)}
    gates["short"] = fit_gate(x, y, thresholds, short_fit, dates) if not np.array_equal(short_fit, fit) else gates["long"]
    probabilities = {name: gate_probabilities(model, x) for name, model in gates.items()}
    probabilities["ensemble"] = (probabilities["long"] + probabilities["short"]) / 2
    probabilities["aemo"] = np.nan_to_num(x.aemo_price.to_numpy()[:, None] / thresholds, nan=-1.)
    severity_models = fit_severity(x, y, thresholds, fit)
    severity = severity_prices(severity_models, x, thresholds)
    policies, diagnostics = {}, []
    for lo, hi in POLICY_BANDS:
        tm = tune & (horizons >= lo) & (horizons <= hi)
        sm = choose & (horizons >= lo) & (horizons <= hi)
        reference = previous.measure(y[sm], original[sm], thresholds[sm])
        winner = (utility(reference, reference), -reference["mae"], "unchanged", dict(cutoffs=[1e12] * 3, alpha=0.))
        diagnostics.append(dict(band=f"{lo}-{hi}", family="unchanged", eligible=True, **reference))
        for name, score in probabilities.items():
            policy = tune_policy(y[tm], original[tm], thresholds[tm], severity[tm], score[tm], name)
            predicted = corrected_price(original[sm], severity[sm], score[sm], **policy)
            metrics = previous.measure(y[sm], predicted, thresholds[sm])
            allowed = eligible(metrics, reference)
            diagnostics.append(dict(band=f"{lo}-{hi}", family=name, eligible=allowed, policy=json.dumps(policy), **metrics))
            rank = (utility(metrics, reference), -metrics["mae"])
            if allowed and rank > winner[:2]:
                winner = (*rank, name, policy)
        policies[f"{lo}-{hi}"] = dict(family=winner[2], **winner[3])
    pd.DataFrame(diagnostics).to_csv(destination / "validation.csv", index=False)

    selected_families = {p["family"] for p in policies.values()}
    final_gates = {}
    if selected_families & {"long", "ensemble"}:
        final_gates["long"] = fit_gate(x, y, thresholds, np.ones(len(y), bool), dates)
    if selected_families & {"short", "ensemble"}:
        final_gates["short"] = fit_gate(x, y, thresholds, dates >= cutoff - pd.DateOffset(months=6), dates)
    final_severity = fit_severity(x, y, thresholds, np.ones(len(y), bool)) if selected_families != {"unchanged"} else None
    package = dict(gates=final_gates, severity=final_severity, policies=policies, columns=x.columns.tolist())
    output = predict_month(package, future, prices)
    assert np.isfinite(output.to_numpy()).all()
    output.to_parquet(destination / "predictions.parquet")
    joblib.dump(package, destination / "stacker.joblib", compress=3)
    receipt = dict(**signature, history_origins=len(history), fit_origins=int(fit0.sum()), tune_origins=int(tune0.sum()),
                   selection_origins=int(choose0.sum()), latest_label_end=str(history.index.max() + pd.Timedelta(hours=48)),
                   fit_latest_label_end=str(history.index[fit0].max() + pd.Timedelta(hours=48)), tune_start=str(b1),
                   tune_latest_label_end=str(history.index[tune0].max() + pd.Timedelta(hours=48)), selection_start=str(b2),
                   selected=policies, train_horizons=hs, predictions_sha256=digest(destination / "predictions.parquet"),
                   model_sha256=digest(destination / "stacker.joblib"), elapsed_seconds=time.monotonic() - start_time)
    assert pd.Timestamp(receipt["fit_latest_label_end"]) < b1 and pd.Timestamp(receipt["tune_latest_label_end"]) < b2
    (destination / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return dict(run=run["run"], month=stamp, seconds=round(receipt["elapsed_seconds"], 1), selected=policies)

def predict_month(package, future, prices):
    assert future[[f"original_h{h}" for h in range(1, 97)]].notna().all().all()
    output = {}
    for lo, hi in POLICY_BANDS:
        policy = package["policies"][f"{lo}-{hi}"]
        x, original, _, thresholds, _ = arrays(future, range(lo, hi + 1), prices)
        family = policy["family"]
        if family == "unchanged":
            prediction = original
        else:
            if family == "aemo":
                score = np.nan_to_num(x.aemo_price.to_numpy()[:, None] / thresholds, nan=-1.)
            elif family == "ensemble":
                score = sum(gate_probabilities(package["gates"][name], x) for name in ["long", "short"]) / 2
            else:
                score = gate_probabilities(package["gates"][family], x)
            severity = severity_prices(package["severity"], x, thresholds)
            prediction = corrected_price(original, severity, score, policy["cutoffs"], policy["alpha"])
        for j, h in enumerate(range(lo, hi + 1)):
            output[f"predicted_h{h}"] = prediction[j * len(future):(j + 1) * len(future)]
    return pd.DataFrame(output, index=future.index).astype("float32")

def consolidate():
    for run in RUNS:
        folder = OUT / run["run_id"]; frames = []
        for cutoff in pd.date_range(run["start"], run["end"], freq="MS", inclusive="left"):
            month = folder / cutoff.strftime("%Y-%m")
            receipt = json.loads((month / "receipt.json").read_text())
            assert receipt["stacker_code_sha256"] == digest(__file__)
            assert receipt["helper_code_sha256"] == digest(previous.__file__)
            assert receipt["predictions_sha256"] == digest(month / "predictions.parquet")
            assert pd.Timestamp(receipt["latest_label_end"]) < cutoff
            frames.append(pd.read_parquet(month / "predictions.parquet"))
        frame = pd.concat(frames)
        assert frame.index.equals(pd.date_range(run["start"], run["end"], freq="30min", inclusive="left"))
        frame.to_parquet(folder / "predictions.parquet")
        signature = json.loads((folder / "inputs_receipt.json").read_text())
        signature.update(predictions_sha256=digest(folder / "predictions.parquet"), months=len(frames),
                         model_version="Monthly two-stage occurrence/severity stacker; frozen base models")
        (folder / "receipt.json").write_text(json.dumps(signature, indent=2) + "\n")
    print("All 54 two-stage monthly predictions validated.", flush=True)

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--skip-prepare", action="store_true"); args = parser.parse_args()
    if not args.skip_prepare:
        prepare()
    tasks = [(run, str(t)) for run in RUNS for t in pd.date_range(run["start"], run["end"], freq="MS", inclusive="left")]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(run_month, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"{i}/{len(tasks)} {json.dumps(future.result())}", flush=True)
    consolidate()

if __name__ == "__main__":
    main()
