import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "4" if name == "OMP_NUM_THREADS" else "1"
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import time
import joblib
import numpy as np
import pandas as pd
import two_stage_spike_stacker as two
import logistic_event_models as logistic
two.fit_gate = logistic.fit_gate

OUT = two.OUT.parent / "logistic_event_head_experiment"
RUNS = two.RUNS
digest = two.digest

def f1(y, pred):
    den = y.sum() + pred.sum()
    return float(2 * (y & pred).sum() / den) if den else np.nan

def threshold(y, score, family):
    grid = ([.001, .002, .005, .01, .02, .04, .06, .08, .1, .15, .2, .3, .4, .5, .7, .9, 1.1]
            if family != "aemo" else [.5, .75, 1., 1.25, 1.5, 1.75, 2., 2.5, 3., 4.])
    return max(grid, key=lambda t: (f1(y, score >= t), t))

def run_month(task):
    run, stamp = task; begin = time.monotonic(); cutoff = pd.Timestamp(stamp)
    source = OUT / run["run_id"]; folder = OUT / run["run_id"]
    dest = folder / cutoff.strftime("%Y-%m"); dest.mkdir(parents=True, exist_ok=True)
    signature = dict(inputs_sha256=digest(source / "inputs.parquet"), code_sha256=digest(__file__),
                     helper_code_sha256=digest(two.__file__), logistic_code_sha256=digest(logistic.__file__), parent_helper_sha256=digest(two.previous.__file__), cutoff=str(cutoff))
    if (dest / "receipt.json").exists():
        saved = json.loads((dest / "receipt.json").read_text())
        if all(saved.get(k) == v for k, v in signature.items()):
            return dict(run=run["run"], month=stamp, cached=True)
    data = pd.read_parquet(source / "inputs.parquet")
    history = data.loc[(data.index >= cutoff - pd.DateOffset(months=24)) & two.previous.available_before(data.index, cutoff, 48)]
    future = data.loc[(data.index >= cutoff) & (data.index < cutoff + pd.DateOffset(months=1))]
    b1, b2 = history.index[int(len(history) * .5)], history.index[int(len(history) * .75)]
    fit0 = two.previous.available_before(history.index, b1, 48)
    tune0 = (history.index >= b1) & two.previous.available_before(history.index, b2, 48)
    choose0 = (history.index >= b2) & two.previous.available_before(history.index, cutoff, 48)
    hs = sorted(set(range(1, 59, 2)) | {58})
    prices = pd.read_parquet(two.previous.OUT / "observed_prices.parquet").price
    x, _, y, bounds, horizons = two.arrays(history, hs, prices)
    dates = pd.DatetimeIndex(np.tile(history.index.values, len(hs)))
    deliveries = dates + pd.to_timedelta(horizons.astype(int) * 30, unit="min")
    fit, tune, choose = [np.tile(m, len(hs)) for m in [fit0, tune0, choose0]]
    tune &= np.isfinite(x.aemo_price.to_numpy()); choose &= np.isfinite(x.aemo_price.to_numpy())
    gates = {"long": two.fit_gate(x, y, bounds, fit, dates)}
    short = fit & (dates >= b1 - pd.DateOffset(months=3))
    gates["short"] = two.fit_gate(x, y, bounds, short, dates) if not np.array_equal(short, fit) else gates["long"]
    probabilities = {name: two.gate_probabilities(models, x) for name, models in gates.items()}
    probabilities["ensemble"] = (probabilities["long"] + probabilities["short"]) / 2
    probabilities["aemo"] = np.nan_to_num(x.aemo_price.to_numpy()[:, None] / bounds, nan=-1.)
    selected, diagnostics = {}, []
    for j, level in enumerate(two.LEVELS):
        truth = y > bounds[:, j]
        unique_tune = len(np.unique(deliveries[truth & tune]))
        unique_choose = len(np.unique(deliveries[truth & choose]))
        baseline_f1 = f1(truth[choose], probabilities["aemo"][choose, j] >= 1)
        winner = dict(family="aemo", threshold=1., fallback=True,
                      tune_positive_deliveries=unique_tune, selection_positive_deliveries=unique_choose)
        best = baseline_f1
        diagnostics.append(dict(level=level, family="aemo_fixed", threshold=1., selection_f1=baseline_f1,
                                tune_positive_deliveries=unique_tune, selection_positive_deliveries=unique_choose))
        if min(unique_tune, unique_choose) >= 5:
            for family, values in probabilities.items():
                t = threshold(truth[tune], values[tune, j], family)
                score = f1(truth[choose], values[choose, j] >= t)
                diagnostics.append(dict(level=level, family=family, threshold=t, selection_f1=score,
                                        tune_positive_deliveries=unique_tune, selection_positive_deliveries=unique_choose))
                if score > best + .005:
                    best = score
                    winner = dict(family=family, threshold=t, fallback=False,
                                  tune_positive_deliveries=unique_tune, selection_positive_deliveries=unique_choose)
        selected[level] = winner
    pd.DataFrame(diagnostics).to_csv(dest / "validation.csv", index=False)
    needed = {v["family"] for v in selected.values()}
    final = {}
    if needed & {"long", "ensemble"}:
        final["long"] = two.fit_gate(x, y, bounds, np.ones(len(y), bool), dates)
    if needed & {"short", "ensemble"}:
        final["short"] = two.fit_gate(x, y, bounds, dates >= cutoff - pd.DateOffset(months=6), dates)
    package = dict(models=final, selected=selected, feature_columns=x.columns.tolist())
    prediction = predict(package, future, prices)
    prediction.to_parquet(dest / "alerts.parquet")
    joblib.dump(package, dest / "event_stacker.joblib", compress=3)
    receipt = dict(**signature, selected=selected,
                   latest_label_end=str(history.index.max() + pd.Timedelta(hours=48)),
                   fit_latest_label_end=str(history.index[fit0].max() + pd.Timedelta(hours=48)),
                   tune_start=str(b1), tune_latest_label_end=str(history.index[tune0].max() + pd.Timedelta(hours=48)),
                   selection_start=str(b2), forecast_rows=len(future),
                   predictions_sha256=digest(dest / "alerts.parquet"), model_sha256=digest(dest / "event_stacker.joblib"),
                   elapsed_seconds=time.monotonic() - begin)
    assert pd.Timestamp(receipt["latest_label_end"]) < cutoff
    assert pd.Timestamp(receipt["fit_latest_label_end"]) < b1 and pd.Timestamp(receipt["tune_latest_label_end"]) < b2
    (dest / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return dict(run=run["run"], month=stamp, seconds=round(receipt["elapsed_seconds"], 1), selected=selected)

def predict(package, frame, prices):

    output = {}
    for first, last in [(1, 29), (30, 58)]:
        x, original, _, bounds, _ = two.arrays(frame, range(first, last + 1), prices)
        scores = {name: two.gate_probabilities(models, x) for name, models in package["models"].items()}
        if any(v["family"] == "ensemble" for v in package["selected"].values()):
            scores["ensemble"] = (scores["long"] + scores["short"]) / 2
        aemo = x.aemo_price.to_numpy()
        scores["aemo"] = np.where(np.isfinite(aemo), aemo, original)[:, None] / bounds
        flags = np.column_stack([scores[p["family"]][:, j] >= p["threshold"]
                                 for j, p in enumerate(package["selected"].values())])
        flags = np.maximum.accumulate(flags[:, ::-1], axis=1)[:, ::-1]
        for j, h in enumerate(range(first, last + 1)):
            for k, level in enumerate(two.LEVELS):
                output[f"{level}_detected_h{h}"] = flags[j * len(frame):(j + 1) * len(frame), k]
    return pd.DataFrame(output, index=frame.index)

def prepare():

    earlier = []
    for run in RUNS:
        folder = OUT / run["run_id"]
        folder.mkdir(parents=True, exist_ok=True)
        own = pd.read_parquet(two.OUT / run["run_id"] / "inputs.parquet")
        histories = [f.loc[f.index < pd.Timestamp(run["start"])] for f in earlier]
        merged = pd.concat([*histories, own])
        merged = merged.loc[~merged.index.duplicated(keep="last")].sort_index()
        merged.to_parquet(folder / "inputs.parquet")
        (folder / "inputs_receipt.json").write_text(json.dumps(dict(
            run=run, source_sha256={r["run_id"]: digest(two.OUT / r["run_id"] / "inputs.parquet")
                                   for r in RUNS[:RUNS.index(run)+1]},
            inputs_sha256=digest(folder / "inputs.parquet"), history="Up to 24 months, past-run genuine forecasts plus current-run OOF history"), indent=2)+"\n")
        earlier.append(own.loc[(own.index >= pd.Timestamp(run["start"])) & (own.index < pd.Timestamp(run["end"]))])
        print(f"Prepared pooled historical inputs: {run['run']}", flush=True)

def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--workers", type=int, default=24); args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    prepare()
    tasks = [(run, str(t)) for run in RUNS for t in pd.date_range(run["start"], run["end"], freq="MS", inclusive="left")]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(run_month, t) for t in tasks]
        for i, future in enumerate(as_completed(futures), 1):
            print(f"{i}/54 {json.dumps(future.result())}", flush=True)
    for run in RUNS:
        folder = OUT / run["run_id"]
        frames = [pd.read_parquet(folder / t.strftime("%Y-%m") / "alerts.parquet")
                  for t in pd.date_range(run["start"], run["end"], freq="MS", inclusive="left")]
        combined = pd.concat(frames)
        assert combined.index.equals(pd.date_range(run["start"], run["end"], freq="30min", inclusive="left"))
        combined.to_parquet(folder / "alerts.parquet")
    print("All 54 monthly logistic event-head fits complete; price forecasts unchanged.", flush=True)

if __name__ == "__main__":
    main()
