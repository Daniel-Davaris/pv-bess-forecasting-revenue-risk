import json
from pathlib import Path
import numpy as np
import pandas as pd

def apply_combined_forecasts(root, run, baseline, baseline_source, digest, active):
    from stacker_forecasts import apply_active_stacker
    root = Path(root)
    review = root / "3_Analysis/5_Spike_dip_stacker_review"
    analysis = root / "3_Analysis/4_Forecast_error_analysis"
    hashes = {}

    def sha(path):
        path = Path(path)
        if path not in hashes:
            hashes[path] = digest(path)
        return hashes[path]

    weighted, weighted_provenance = apply_active_stacker(root, run, baseline, baseline_source, sha,
        active={"experiment_directory": "3_Analysis/5_Spike_dip_stacker_review/spike_stacker_experiment"})
    folder = root / active["experiment_directory"] / run["run_id"]
    source = review / "logistic_event_head_experiment" / run["run_id"]
    receipt = json.loads((folder / "receipt.json").read_text())
    checks = dict(code_sha256=review / "combined_regime_stacker.py",
                  predictions_sha256=folder / "predictions.parquet",
                  source_inputs_sha256=source / "inputs.parquet",
                  baseline_receipt_sha256=review / "spike_stacker_experiment" / run["run_id"] / "receipt.json",
                  threshold_definition_sha256=analysis / "spike_percentile_definition.json")
    for key, path in checks.items():
        if receipt[key] != sha(path):
            raise ValueError(f"Stale combined forecast dependency: {path}")
    input_receipt = json.loads((source / "inputs_receipt.json").read_text())
    if input_receipt["inputs_sha256"] != receipt["source_inputs_sha256"]:
        raise ValueError("Combined forecast pooled history changed")
    for run_id, value in input_receipt["source_sha256"].items():
        if value != sha(review / "two_stage_stacker_experiment" / run_id / "inputs.parquet"):
            raise ValueError(f"Changed historical pooled input: {run_id}")
    code_checks = {"code_sha256": "robust_event_head_stacker.py", "helper_code_sha256": "two_stage_spike_stacker.py",
                   "logistic_code_sha256": "logistic_event_models.py", "parent_helper_sha256": "spike_aware_stacker.py"}
    columns = [f"predicted_h{h}" for h in range(1, 97)]
    prices = pd.read_parquet(folder / "predictions.parquet")
    if not prices.index.equals(baseline.index) or list(prices.columns) != columns or not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Combined price output is incomplete, misaligned or nonfinite")
    unchanged = [f"predicted_h{h}" for h in range(59, 97)]
    np.testing.assert_array_equal(prices[unchanged].to_numpy(), weighted[unchanged].to_numpy())
    bounds = pd.read_parquet(source / "inputs.parquet", columns=["low", "medium", "high"]).loc[prices.index]
    official = pd.read_csv(analysis / "spike_percentile_thresholds_by_origin.csv", parse_dates=["forecast_origin"]).set_index("forecast_origin")
    np.testing.assert_allclose(bounds.to_numpy(), official.loc[prices.index, ["low", "medium", "high"]].to_numpy(), rtol=1e-12)
    for cutoff in pd.date_range(run["start"], run["end"], freq="MS", inclusive="left"):
        month = folder / cutoff.strftime("%Y-%m")
        spike_month = source / month.name
        signature = json.loads((month / "receipt.json").read_text())
        spike = json.loads((spike_month / "receipt.json").read_text())
        if receipt["monthly_receipts"][month.name] != sha(month / "receipt.json"):
            raise ValueError(f"Changed combined monthly receipt: {month}")
        for record in [signature, spike]:
            if (record["inputs_sha256"] != receipt["source_inputs_sha256"] or pd.Timestamp(record["cutoff"]) != cutoff or
                pd.Timestamp(record["latest_label_end"]) >= cutoff or
                pd.Timestamp(record["fit_latest_label_end"]) >= pd.Timestamp(record["tune_start"]) or
                pd.Timestamp(record["tune_latest_label_end"]) >= pd.Timestamp(record["selection_start"])):
                raise ValueError(f"Invalid chronological training receipt: {month}")
        if signature["code_sha256"] != receipt["code_sha256"]:
            raise ValueError(f"Stale combined model code: {month}")
        for key, file in code_checks.items():
            if spike[key] != sha(review / file):
                raise ValueError(f"Stale spike gate code: {file}")
        file_checks = [(signature["predictions_sha256"], month / "predictions.parquet"),
                       (signature["model_sha256"], month / "stacker.joblib"),
                       (signature["spike_receipt_sha256"], spike_month / "receipt.json"),
                       (signature["spike_predictions_sha256"], spike_month / "alerts.parquet"),
                       (spike["predictions_sha256"], spike_month / "alerts.parquet"),
                       (spike["model_sha256"], spike_month / "event_stacker.joblib"),
                       (signature["retained_prices_sha256"], review / "spike_stacker_experiment" / run["run_id"] / month.name / "predictions.parquet")]
        for value, path in file_checks:
            if value != sha(path):
                raise ValueError(f"Changed combined model artifact: {path}")
        selected = (prices.index >= cutoff) & (prices.index < cutoff + pd.DateOffset(months=1))
        saved = pd.read_parquet(month / "predictions.parquet")
        pd.testing.assert_frame_equal(saved, prices.loc[selected], check_exact=True)
        flags = pd.read_parquet(spike_month / "alerts.parquet")
        if not flags.index.equals(saved.index):
            raise ValueError(f"Misaligned spike gates: {month}")
        for level in ["low", "medium", "high"]:
            implied = saved[columns[:58]].to_numpy() > bounds.loc[saved.index, level].to_numpy()[:, None]
            np.testing.assert_array_equal(implied, flags[[f"{level}_detected_h{h}" for h in range(1, 59)]].to_numpy(bool))

    result = baseline.copy()
    result[columns] = prices[columns]
    return result, dict(model_version=receipt["model_version"], source=str((folder / "predictions.parquet").relative_to(root)),
        sha256=receipt["predictions_sha256"], code_sha256=receipt["code_sha256"], months=receipt["months"],
        scope=receipt["scope"], base_components="unchanged", event_calibrations="original auxiliary fields retained",
        combined_price_events="All main spike/dip scores threshold the same final price used for MAE/RMSE",
        retained_h59_h96=weighted_provenance)
