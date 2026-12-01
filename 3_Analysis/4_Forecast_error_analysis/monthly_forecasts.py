from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

ML_VERSION = "Monthly residual and calibration updates; fixed base components"
_active_stacker = Path(__file__).with_name("active_stacker.json")
if _active_stacker.exists():
    ML_VERSION = json.loads(_active_stacker.read_text())["model_version"]

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def load_monthly_forecasts(root, run):
    root = Path(root)
    pipeline = root / "1_ST_price_prediction"
    review = root / "3_Analysis/5_Spike_dip_stacker_review"
    directory = pipeline / "runs" / run["run_id"]
    folder = review / "rolling_experiment" / run["run_id"]
    source = folder / "rolling_predictions.parquet"
    predictions = pd.read_parquet(source)
    expected = pd.date_range(run["start"], run["end"], freq="30min", inclusive="left")
    if not predictions.index.equals(expected):
        raise ValueError(f"Monthly forecasts must cover every requested origin: {source}")
    required = [f"{name}_h{h}" for name in (
        "predicted", "spike_detected", "dip_detected", "spike_probability", "dip_probability"
    ) for h in range(1, 97)]
    if not set(required).issubset(predictions.columns) or not np.isfinite(predictions[required]).all().all():
        raise ValueError(f"Missing or nonfinite monthly ML outputs: {source}")
    dependencies = {
        "base_manifest_sha256": directory / "model/4_combine_models/component_manifest.joblib",
        "ensemble_code_sha256": pipeline / "EPF/causal_models.py",
        "experiment_code_sha256": review / "rolling_ensemble_experiment.py",
        "observed_prices_sha256": pipeline / "EPF/1_Dataset/Processed_data/1_dispatch_price.parquet",
        "targets_sha256": directory / "targets/Targets.parquet",
    }
    hashes = {name: digest(path) for name, path in dependencies.items()}

    active_path = root / "3_Analysis/4_Forecast_error_analysis/active_stacker.json"
    active = json.loads(active_path.read_text()) if active_path.exists() else {}
    frozen = active.get("frozen_saved_forecasts", {}).get(run["run_id"])
    current_training_code = hashes["ensemble_code_sha256"]
    if frozen:
        if digest(source) != frozen["monthly_predictions_sha256"]:
            raise ValueError(f"Restored saved forecast changed: {source}")
        hashes["ensemble_code_sha256"] = frozen["ensemble_code_sha256"]
    for cutoff in pd.date_range(run["start"], run["end"], freq="MS", inclusive="left"):
        month = folder / f"{cutoff:%Y-%m}"
        receipt = json.loads((month / "receipt.json").read_text())
        if pd.Timestamp(receipt["cutoff"]) != cutoff or pd.Timestamp(receipt["latest_label_end"]) >= cutoff:
            raise ValueError(f"Invalid monthly training cutoff: {month}")
        if any(receipt[name] != value for name, value in hashes.items()):
            raise ValueError(f"Stale monthly forecasts; rerun rolling_ensemble_experiment.py: {month}")
        saved = pd.read_parquet(month / "predictions.parquet")
        expected_month = predictions.loc[(predictions.index >= cutoff) &
                                         (predictions.index < cutoff + pd.DateOffset(months=1))]

        pd.testing.assert_frame_equal(saved, expected_month, check_dtype=False, check_exact=True)
        components = pd.read_parquet(directory / "results/components" / f"{cutoff:%Y-%m}.parquet").loc[saved.index]
        fingerprint = hashlib.sha256(pd.util.hash_pandas_object(components, index=True).to_numpy().tobytes()).hexdigest()
        if fingerprint != receipt["forecast_components_sha256"]:
            raise ValueError(f"Component forecasts changed since monthly fitting: {month}")
    sp = predictions[[f"spike_detected_h{h}" for h in range(1, 97)]].to_numpy()
    dp = predictions[[f"dip_detected_h{h}" for h in range(1, 97)]].to_numpy()
    assert np.isin(sp, [0, 1]).all() and np.isin(dp, [0, 1]).all() and not np.logical_and(sp, dp).any()
    probability = predictions[[f"spike_probability_h{h}" for h in range(1, 97)]].to_numpy()
    dip_probability = predictions[[f"dip_probability_h{h}" for h in range(1, 97)]].to_numpy()
    assert (probability >= 0).all() and (dip_probability >= 0).all()
    assert (probability + dip_probability <= 1 + 1e-6).all()
    provenance = {"run": run["run"], "run_id": run["run_id"], "ml_model_version": ML_VERSION,
                  "source": str(source.relative_to(root)), "sha256": digest(source),
                  "forecast_origins": len(predictions), "dependencies": hashes}
    if frozen:
        provenance["frozen_saved_forecast"] = True
        provenance["current_training_code_sha256"] = current_training_code
    from stacker_forecasts import apply_active_stacker
    predictions, stacker_provenance = apply_active_stacker(root, run, predictions, source, digest)
    if stacker_provenance is not None:
        provenance["residual_stacker"] = stacker_provenance
    return predictions, provenance

def replace_ml_prices(selected, monthly):

    if monthly is None:
        return selected
    origins = pd.DatetimeIndex(selected.forecast_origin)
    if not monthly.index.is_unique or not origins.isin(monthly.index).all():
        raise ValueError("Monthly ML forecasts are missing or duplicated at selected origins")
    columns = [c for c in selected.columns if c.startswith("predicted_h")]
    result = selected.copy()
    result[columns] = monthly.loc[origins, columns].to_numpy(dtype=np.float32)
    return result
