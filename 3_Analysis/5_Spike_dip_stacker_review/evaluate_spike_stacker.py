from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PIPE = ROOT / "1_ST_price_prediction"
OUT = Path(__file__).resolve().parent / "spike_stacker_experiment"
ANALYSIS = ROOT / "3_Analysis/4_Forecast_error_analysis"

def f1(truth, predicted):
    den = truth.sum() + predicted.sum()
    return float(2 * (truth & predicted).sum() / den) if den else np.nan

def main(output_dir=None, model_label="Spike-aware stacker"):
    output_dir = OUT if output_dir is None else Path(output_dir)
    quarter_rows, run_rows = [], []
    thresholds = pd.read_csv(ANALYSIS / "spike_percentile_thresholds_by_origin.csv",
                             parse_dates=["forecast_origin"]).set_index("forecast_origin")
    for folder in sorted(output_dir.glob("NSW_*")):
        receipt = json.loads((folder / "receipt.json").read_text())
        new = pd.read_parquet(folder / "predictions.parquet")
        old = pd.read_parquet(OUT.parent / "rolling_experiment" / folder.name / "rolling_predictions.parquet").loc[new.index]
        prefixes = ["actual", "naive", "operating_protocol", "aemo_predispatch"]
        columns = [f"{p}_h{h}" for p in prefixes for h in range(1, 59)]
        table = pd.read_csv(PIPE / "runs" / folder.name / "results/actual_vs_predicted_test_set.csv",
                            usecols=["forecast_origin", *columns], parse_dates=["forecast_origin"],
                            dtype={c: "float32" for c in columns}).set_index("forecast_origin").loc[new.index]
        actual = table[[f"actual_h{h}" for h in range(1, 59)]].to_numpy()
        valid = np.isfinite(actual)
        for name in prefixes[1:]:
            valid &= np.isfinite(table[[f"{name}_h{h}" for h in range(1, 59)]].to_numpy())
        for label, frame in [("Previous monthly stacker", old), (model_label, new)]:
            prediction = frame[[f"predicted_h{h}" for h in range(1, 59)]].to_numpy()
            assert np.isfinite(prediction).all()
            for quarter in [None, *new.index.to_period("Q").unique()]:
                selected = np.ones(len(new), bool) if quarter is None else new.index.to_period("Q") == quarter
                mask = valid[selected]
                y, pred = actual[selected], prediction[selected]
                row = dict(run=receipt["run"], method=label, quarter="All" if quarter is None else str(quarter),
                           n=int(mask.sum()), mae=float(np.abs(y - pred)[mask].mean()),
                           rmse=float(np.sqrt(np.mean((y[mask].astype(float) - pred[mask]) ** 2))),
                           dip_f1=f1((y < 0) & mask, (pred < 0) & mask),
                           fixed_150_f1=f1((y > 150) & mask, (pred > 150) & mask))
                for level in ["low", "medium", "high"]:
                    boundary = thresholds.loc[new.index[selected], level].to_numpy()[:, None]
                    truth, flags = (y > boundary) & mask, (pred > boundary) & mask
                    row[level + "_f1"] = f1(truth, flags)
                    row[level + "_actual_n"] = int(truth.sum())
                    row[level + "_predicted_n"] = int(flags.sum())
                    row[level + "_tp"] = int((truth & flags).sum())
                (run_rows if quarter is None else quarter_rows).append(row)
    summary = pd.DataFrame(run_rows).sort_values(["run", "method"])
    averages = []
    metrics = ["mae", "rmse", "dip_f1", "fixed_150_f1", "low_f1", "medium_f1", "high_f1"]
    for method, group in summary.groupby("method"):
        averages.append(dict(run="Average", method=method, quarter="Equal-run mean",
                             **{m: np.mean(group[m].to_numpy()) for m in metrics}))
    summary = pd.concat([summary, pd.DataFrame(averages)], ignore_index=True)
    summary.to_csv(output_dir / "before_after_summary.csv", index=False)
    pd.DataFrame(quarter_rows).to_csv(output_dir / "before_after_by_quarter.csv", index=False)
    print(summary[["run", "method", *metrics]].round(4).to_string(index=False))

if __name__ == "__main__":
    main()
