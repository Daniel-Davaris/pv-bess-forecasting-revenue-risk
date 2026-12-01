import json
from pathlib import Path

import numpy as np
import pandas as pd

def apply_active_stacker(root, run, baseline, baseline_source, digest, active=None):
    analysis = Path(root) / "3_Analysis/4_Forecast_error_analysis"
    pointer = analysis / "active_stacker.json"
    if active is None:
        if not pointer.exists():
            return baseline, None
        active = json.loads(pointer.read_text())
    if active.get("kind") == "combined_regime":
        from combined_forecasts import apply_combined_forecasts
        return apply_combined_forecasts(root, run, baseline, baseline_source, digest, active)
    folder = Path(root) / active["experiment_directory"] / run["run_id"]
    receipt = json.loads((folder / "receipt.json").read_text())
    pipeline = Path(root) / "1_ST_price_prediction"
    directory = pipeline / "runs" / run["run_id"]
    checks = {
        "baseline_monthly_sha256": baseline_source,
        "inputs_sha256": folder / "inputs.parquet",
        "stacker_code_sha256": folder.parent.parent / "spike_aware_stacker.py",
        "predictions_sha256": folder / "predictions.parquet",
        "targets_sha256": directory / "targets/Targets.parquet",
        "component_manifest_sha256": directory / "model/4_combine_models/component_manifest.joblib",
        "validation_components_sha256": directory / "model/4_combine_models/1_validation_component_predictions.parquet",
        "aemo_source_sha256": pipeline / "EPF/1_Dataset/Processed_data/6_1_predispatch_price.parquet",
        "price_source_sha256": pipeline / "EPF/1_Dataset/Processed_data/1_dispatch_price.parquet",
        "threshold_definition_sha256": analysis / "spike_percentile_definition.json",
    }
    for key, path in checks.items():
        if receipt[key] != digest(path):
            raise ValueError(f"Stale spike-aware stacker dependency: {path}")
    for filename, expected in receipt["component_file_hashes"].items():
        if digest(directory / "results/components" / filename) != expected:
            raise ValueError(f"Changed frozen component forecasts: {filename}")
    prices = pd.read_parquet(folder / "predictions.parquet")
    columns = [f"predicted_h{h}" for h in range(1, 97)]
    assert prices.index.equals(baseline.index) and list(prices.columns) == columns
    assert np.isfinite(prices.to_numpy()).all()
    for cutoff in pd.date_range(run["start"], run["end"], freq="MS", inclusive="left"):
        month = folder / cutoff.strftime("%Y-%m")
        signature = json.loads((month / "receipt.json").read_text())
        if (signature["stacker_code_sha256"] != receipt["stacker_code_sha256"] or
                signature["inputs_sha256"] != receipt["inputs_sha256"] or
                pd.Timestamp(signature["cutoff"]) != cutoff or
                pd.Timestamp(signature["latest_label_end"]) >= cutoff or
                pd.Timestamp(signature["fit_latest_label_end"]) >= pd.Timestamp(signature["tune_start"]) or
                pd.Timestamp(signature["tune_latest_label_end"]) >= pd.Timestamp(signature["selection_start"])):
            raise ValueError(f"Invalid monthly stacker training receipt: {month}")
        if signature["predictions_sha256"] != digest(month / "predictions.parquet"):
            raise ValueError(f"Changed monthly stacker predictions: {month}")
        if signature["model_sha256"] != digest(month / "stacker.joblib"):
            raise ValueError(f"Changed monthly stacker model: {month}")
        expected = prices.loc[(prices.index >= cutoff) & (prices.index < cutoff + pd.DateOffset(months=1))]
        pd.testing.assert_frame_equal(pd.read_parquet(month / "predictions.parquet"), expected, check_exact=True)
    result = baseline.copy()
    result[columns] = prices[columns]
    return result, dict(model_version=receipt["model_version"], source=str((folder / "predictions.parquet").relative_to(root)),
                        sha256=receipt["predictions_sha256"], code_sha256=receipt["stacker_code_sha256"],
                        months=receipt["months"], base_components="unchanged", event_calibrations="unchanged")
