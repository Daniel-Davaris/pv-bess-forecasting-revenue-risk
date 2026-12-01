from pathlib import Path
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "4" if key == "OMP_NUM_THREADS" else "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import time

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1)
pa.set_io_thread_count(1)

ROOT = Path(__file__).resolve().parents[2]
PIPE = ROOT / "1_ST_price_prediction"
ANALYSIS = ROOT / "3_Analysis/4_Forecast_error_analysis"
OUT = Path(__file__).resolve().parent / "spike_stacker_experiment"
import sys
sys.path[:0] = [str(PIPE), str(ANALYSIS)]
from EPF.causal_models import COMPONENTS, meta_frame, observed_prices, seasonals, digest
from EPF.temporal_validation import available_before
from trailing_spike_analysis import trailing_thresholds

RUNS = [
    dict(run="Run 1", run_id="NSW_20190101-20260701_8fc45d706a79", start="2022-01-01", end="2024-01-01"),
    dict(run="Run 2", run_id="NSW_20190101-20260701_dad9030248e2", start="2024-01-01", end="2026-01-01"),
    dict(run="Run 3", run_id="NSW_20190101-20260701_bbf05f310d25", start="2026-01-01", end="2026-07-01"),
]
SPECS = {
    "mae": dict(objective="regression_l1", weight=False, transform=False),
    "spike_weighted_mae": dict(objective="regression_l1", weight=True, transform=False),
    "upper_quantile": dict(objective="quantile", alpha=.85, weight=False, transform=False),
    "spike_weighted_asinh": dict(objective="regression_l2", weight=True, transform=True),
}
PARAMS = dict(n_estimators=360, learning_rate=.05, num_leaves=23, max_depth=5,
              min_child_samples=150, colsample_bytree=.9, subsample=.8, subsample_freq=1,
              reg_lambda=8, reg_alpha=.1, max_bin=127, force_col_wise=True,
              random_state=1729, n_jobs=4, verbosity=-1)
BANDS = [(1, 12), (13, 36), (37, 58), (59, 96)]

def prepare():
    OUT.mkdir(exist_ok=True)
    quantile_definition = json.loads((ANALYSIS / "spike_percentile_definition.json").read_text())
    source = PIPE / "EPF/1_Dataset/Processed_data/1_dispatch_price.parquet"
    raw = pd.read_parquet(source, columns=["nsw_price"]).nsw_price.sort_index()
    raw = raw.reindex(pd.date_range(raw.index.min(), raw.index.max(), freq="5min"))
    prices = raw.rolling(6, min_periods=6).mean()
    half_hour = prices.loc[prices.index.minute % 30 == 0]
    aemo_path = PIPE / "EPF/1_Dataset/Processed_data/6_1_predispatch_price.parquet"
    alignment = json.loads(aemo_path.with_suffix(".alignment.json").read_text())
    assert alignment["version"] == 2
    aemo_columns = [f"predispatch_rrp_nsw_h{h}" for h in range(1, 97)]
    available = set(pq.read_schema(aemo_path).names)
    aemo = pd.read_parquet(aemo_path, columns=[c for c in aemo_columns if c in available]).reindex(columns=aemo_columns)
    prices.to_frame("price").to_parquet(OUT / "observed_prices.parquet")
    shared = dict(price_source_sha256=digest(source), aemo_source_sha256=digest(aemo_path),
                  threshold_definition_sha256=digest(ANALYSIS / "spike_percentile_definition.json"),
                  quantiles=quantile_definition["quantiles"], stacker_code_sha256=digest(__file__))
    for run in RUNS:
        directory = PIPE / "runs" / run["run_id"]
        folder = OUT / run["run_id"]
        folder.mkdir(exist_ok=True)
        validation_path = directory / "model/4_combine_models/1_validation_component_predictions.parquet"
        files = [p for p in sorted((directory / "results/components").glob("*.parquet"))
                 if run["start"][:7] <= p.stem < run["end"][:7]]
        components = pd.concat([pd.read_parquet(validation_path), *[pd.read_parquet(p) for p in files]]).sort_index()
        assert components.index.is_unique
        targets_path = directory / "targets/Targets.parquet"
        targets = pd.read_parquet(targets_path, columns=[f"target_h{h}" for h in range(1, 97)]).reindex(components.index)
        assert np.isfinite(targets.to_numpy()).all()
        thresholds = trailing_thresholds(half_hour, components.index, shared["quantiles"])
        combined = pd.concat([components, targets, thresholds, aemo.reindex(components.index)], axis=1)
        combined.to_parquet(folder / "inputs.parquet")
        prior = Path(__file__).resolve().parent / "rolling_experiment" / run["run_id"] / "rolling_predictions.parquet"
        receipt = {**shared, **run, "inputs_sha256": digest(folder / "inputs.parquet"),
                   "targets_sha256": digest(targets_path), "baseline_monthly_sha256": digest(prior),
                   "component_manifest_sha256": digest(directory / "model/4_combine_models/component_manifest.joblib"),
                   "validation_components_sha256": digest(validation_path),
                   "component_file_hashes": {p.name: digest(p) for p in files}}
        (folder / "inputs_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"Prepared {run['run']}: {len(combined):,} origins; frozen component inputs", flush=True)

def features(frame, hs, prices):
    arrays, bases, outcomes, bounds, horizons = [], [], [], [], []
    index = frame.index
    for h in hs:
        c = {name: frame[f"{name}_h{h}"].to_numpy() for name in COMPONENTS}
        x = meta_frame(c, index, h, 30, True, seasonals(prices, index, h))
        x["aemo_price"] = frame[f"predispatch_rrp_nsw_h{h}"]
        x["aemo_missing"] = x.aemo_price.isna().astype("float32")
        for level in ("low", "medium", "high"):
            x[f"threshold_{level}"] = frame[level]
            x[f"aemo_over_{level}"] = x.aemo_price / frame[level].clip(lower=1)
            x[f"base_over_{level}"] = c["base_l1"] / frame[level].clip(lower=1)
        arrays.append(x.reset_index(drop=True).astype("float32"))
        bases.append(c["base_l1"])
        outcomes.append(frame[f"target_h{h}"].to_numpy())
        bounds.append(frame[["low", "medium", "high"]].to_numpy())
        horizons.append(np.full(len(frame), h, dtype="int16"))
    return (pd.concat(arrays, ignore_index=True), np.concatenate(bases), np.concatenate(outcomes),
            np.concatenate(bounds), np.concatenate(horizons))

def price_prediction(model, x, base, spec):
    residual = model.predict(x, num_threads=4)
    if spec["transform"]:
        return 100 * np.sinh(np.clip(np.arcsinh(base / 100) + residual, -12, 12))
    return base + residual

def measure(y, prediction, thresholds):
    truth = y[:, None] > thresholds
    predicted = prediction[:, None] > thresholds
    actual = truth.sum(axis=0)
    den = actual + predicted.sum(axis=0)
    f1 = np.divide(2 * (truth & predicted).sum(axis=0), den, out=np.zeros(3), where=den != 0)

    event_f1 = float(np.mean(f1[actual > 0])) if (actual > 0).any() else np.nan
    normal = y <= thresholds[:, 0]
    dip_den = (y < 0).sum() + (prediction < 0).sum()
    return dict(mae=float(np.abs(y - prediction).mean()),
                normal_mae=float(np.abs(y[normal] - prediction[normal]).mean()) if normal.any() else np.nan,
                spike_f1=event_f1, low_f1=float(f1[0]), medium_f1=float(f1[1]), high_f1=float(f1[2]),
                dip_f1=float(2 * ((y < 0) & (prediction < 0)).sum() / dip_den) if dip_den else np.nan,
                low_events=int(actual[0]), medium_events=int(actual[1]), high_events=int(actual[2]))

def admissible(metrics, reference):
    return (metrics["mae"] <= reference["mae"] * 1.35 + 1e-6 and
            (not np.isfinite(reference["normal_mae"]) or metrics["normal_mae"] <= reference["normal_mae"] * 1.20 + 1e-6) and
            (not np.isfinite(reference["dip_f1"]) or not np.isfinite(metrics["dip_f1"]) or
             metrics["dip_f1"] >= reference["dip_f1"] - .05))

def rank(metrics):
    return (-1 if not np.isfinite(metrics["spike_f1"]) else metrics["spike_f1"], -metrics["mae"])

def fit_model(spec, x, y, base, thresholds, fit, tune=None, iterations=None):
    hp = dict(PARAMS, objective=spec["objective"])
    if "alpha" in spec:
        hp["alpha"] = spec["alpha"]
    if iterations is not None:
        hp["n_estimators"] = iterations
    target = np.arcsinh(y / 100) - np.arcsinh(base / 100) if spec["transform"] else y - base
    weights = np.select([y > thresholds[:, 2], y > thresholds[:, 1], y > thresholds[:, 0]],
                        [36., 12., 3.], default=1.) if spec["weight"] else np.ones(len(y))
    model = lgb.LGBMRegressor(**hp)
    kwargs = {}
    if tune is not None:
        kwargs.update(eval_set=[(x.loc[tune], target[tune])], eval_sample_weight=[weights[tune]],
                      callbacks=[lgb.early_stopping(35, verbose=False)])
    model.fit(x.loc[fit], target[fit], sample_weight=weights[fit], **kwargs)
    return model

def run_month(task):
    run, cutoff_string = task
    begin = time.monotonic()
    cutoff = pd.Timestamp(cutoff_string)
    folder = OUT / run["run_id"]
    destination = folder / cutoff.strftime("%Y-%m")
    destination.mkdir(exist_ok=True)
    input_receipt = json.loads((folder / "inputs_receipt.json").read_text())
    signature = dict(inputs_sha256=input_receipt["inputs_sha256"], stacker_code_sha256=digest(__file__), cutoff=str(cutoff))
    if (destination / "receipt.json").exists():
        saved = json.loads((destination / "receipt.json").read_text())
        if all(saved.get(k) == v for k, v in signature.items()) and (destination / "predictions.parquet").exists():
            return dict(run=run["run"], month=cutoff_string, cached=True)
    data = pd.read_parquet(folder / "inputs.parquet")
    history = data.loc[(data.index >= cutoff - pd.DateOffset(months=6)) & available_before(data.index, cutoff, 48)]
    future = data.loc[(data.index >= cutoff) & (data.index < cutoff + pd.DateOffset(months=1))]
    assert len(future) and history.index.max() + pd.Timedelta(hours=48) < cutoff
    b1, b2 = history.index[int(len(history) * .6)], history.index[int(len(history) * .8)]
    fit0 = available_before(history.index, b1, 48)
    tune0 = (history.index >= b1) & available_before(history.index, b2, 48)
    choose0 = (history.index >= b2) & available_before(history.index, cutoff, 48)
    assert min(fit0.sum(), tune0.sum(), choose0.sum()) >= 100

    hs = sorted(set(range(1, 97, 2)) | {12, 36, 58, 96})
    prices = pd.read_parquet(OUT / "observed_prices.parquet").price
    x, base, y, thresholds, horizons = features(history, hs, prices)
    fit, tune, choose = [np.tile(m, len(hs)) for m in (fit0, tune0, choose0)]
    models, predictions, iterations = {}, {}, {}
    for name, spec in SPECS.items():
        model = fit_model(spec, x, y, base, thresholds, fit, tune)
        models[name] = model
        predictions[name] = price_prediction(model, x, base, spec)
        iterations[name] = max(1, int(model.best_iteration_))
    selected, diagnostics = {}, []
    for lo, hi in BANDS:
        tm = tune & (horizons >= lo) & (horizons <= hi)
        sm = choose & (horizons >= lo) & (horizons <= hi)
        tune_reference = measure(y[tm], predictions["mae"][tm], thresholds[tm])
        selection_reference = measure(y[sm], predictions["mae"][sm], thresholds[sm])
        candidates = []
        for name in SPECS:
            choices = []
            for alpha in ([1.] if name == "mae" else [.25, .5, .75, 1.]):
                pred = predictions["mae"][tm] + alpha * (predictions[name][tm] - predictions["mae"][tm])
                metrics = measure(y[tm], pred, thresholds[tm])
                if admissible(metrics, tune_reference):
                    choices.append((rank(metrics), alpha))
            if not choices:
                continue
            _, alpha = max(choices)
            pred = predictions["mae"][sm] + alpha * (predictions[name][sm] - predictions["mae"][sm])
            metrics = measure(y[sm], pred, thresholds[sm])
            eligible = admissible(metrics, selection_reference)
            diagnostics.append(dict(band=f"{lo}-{hi}", candidate=name, alpha=alpha, eligible=eligible,
                                    iterations=iterations[name], **metrics))
            if eligible:
                candidates.append((rank(metrics), name, alpha))
        _, name, alpha = max(candidates)
        selected[f"{lo}-{hi}"] = dict(candidate=name, alpha=alpha)
    pd.DataFrame(diagnostics).to_csv(destination / "validation.csv", index=False)

    final = {}
    for name in {"mae", *[s["candidate"] for s in selected.values()]}:
        final[name] = fit_model(SPECS[name], x, y, base, thresholds, np.ones(len(y), bool), iterations=iterations[name])
    output = {}
    for lo, hi in BANDS:
        fx, fb, _, _, _ = features(future, range(lo, hi + 1), prices)
        selection = selected[f"{lo}-{hi}"]
        baseline = price_prediction(final["mae"], fx, fb, SPECS["mae"])
        name, alpha = selection["candidate"], selection["alpha"]
        values = baseline + alpha * (price_prediction(final[name], fx, fb, SPECS[name]) - baseline)
        for j, h in enumerate(range(lo, hi + 1)):
            output[f"predicted_h{h}"] = values[j * len(future):(j + 1) * len(future)]
    predictions_frame = pd.DataFrame(output, index=future.index).astype("float32")
    assert np.isfinite(predictions_frame.to_numpy()).all()
    predictions_frame.to_parquet(destination / "predictions.parquet")
    joblib.dump(dict(models=final, selected=selected, columns=x.columns.tolist(), specifications=SPECS),
                destination / "stacker.joblib", compress=3)
    receipt = dict(**signature, fit_origins=int(fit0.sum()), tune_origins=int(tune0.sum()),
                   selection_origins=int(choose0.sum()), history_origins=len(history),
                   latest_label_end=str(history.index.max() + pd.Timedelta(hours=48)),
                   fit_latest_label_end=str(history.index[fit0].max() + pd.Timedelta(hours=48)),
                   tune_start=str(b1), tune_latest_label_end=str(history.index[tune0].max() + pd.Timedelta(hours=48)),
                   selection_start=str(b2), selected=selected, train_horizons=hs,
                   predictions_sha256=digest(destination / "predictions.parquet"),
                   model_sha256=digest(destination / "stacker.joblib"), elapsed_seconds=time.monotonic() - begin)
    assert pd.Timestamp(receipt["fit_latest_label_end"]) < b1
    assert pd.Timestamp(receipt["tune_latest_label_end"]) < b2
    (destination / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return dict(run=run["run"], month=cutoff_string, seconds=round(receipt["elapsed_seconds"], 1), selected=selected)

def consolidate():
    for run in RUNS:
        folder = OUT / run["run_id"]
        outputs, receipts = [], []
        for cutoff in pd.date_range(run["start"], run["end"], freq="MS", inclusive="left"):
            month = folder / cutoff.strftime("%Y-%m")
            receipt = json.loads((month / "receipt.json").read_text())
            assert receipt["stacker_code_sha256"] == digest(__file__)
            assert receipt["predictions_sha256"] == digest(month / "predictions.parquet")
            assert pd.Timestamp(receipt["latest_label_end"]) < cutoff
            outputs.append(pd.read_parquet(month / "predictions.parquet"))
            receipts.append(receipt)
        combined = pd.concat(outputs)
        expected = pd.date_range(run["start"], run["end"], freq="30min", inclusive="left")
        assert combined.index.equals(expected)
        combined.to_parquet(folder / "predictions.parquet")
        signature = json.loads((folder / "inputs_receipt.json").read_text())
        signature.update(predictions_sha256=digest(folder / "predictions.parquet"), months=len(receipts),
                         stacker_code_sha256=digest(__file__), model_version="Monthly spike-aware residual stacker; frozen base models")
        (folder / "receipt.json").write_text(json.dumps(signature, indent=2) + "\n")
    print("All 54 monthly fits complete; validated three full-run prediction files.", flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--skip-prepare", action="store_true")
    args = parser.parse_args()
    if not args.skip_prepare:
        prepare()
    if args.prepare_only:
        return
    tasks = [(run, str(cutoff)) for run in RUNS
             for cutoff in pd.date_range(run["start"], run["end"], freq="MS", inclusive="left")]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(run_month, task) for task in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"{i}/{len(tasks)} {json.dumps(future.result())}", flush=True)
    consolidate()

if __name__ == "__main__":
    main()
