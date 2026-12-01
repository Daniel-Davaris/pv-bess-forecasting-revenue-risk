import numpy as np
import pandas as pd

from monthly_forecasts import replace_ml_prices

RAW_LABEL = "Standalone spike classifier"
CALIBRATED_LABEL = "Monthly calibrated detector"
POLICIES = {
    RAW_LABEL: "Raw spike probability >= 0.5; fixed base classifier",
    CALIBRATED_LABEL: "Saved monthly calibrated event decisions; historical thresholds and conflict resolution",
}

def scores(actual_n, predicted_n, true_positive_n):
    def ratio(a, b):
        return a / b if b else np.nan
    return dict(precision=ratio(true_positive_n, predicted_n),
                recall=ratio(true_positive_n, actual_n),
                f1=ratio(2 * true_positive_n, actual_n + predicted_n),
                f2=ratio(5 * true_positive_n, 4 * actual_n + predicted_n))

def benchmark_spike_models(pipeline, runs, monthly_predictions, quarterly_report,
                           methods, output_dir):

    count_names = ["actual_n", "predicted_n", "true_positive_n"]
    records = []
    for run in runs:
        directory = pipeline / "runs" / run["run_id"]
        monthly = monthly_predictions[run["run"]]
        columns = [f"{name}_h{h}" for name in ["actual", *methods] for h in range(1, 59)]
        table = pd.read_csv(directory / "results/actual_vs_predicted_test_set.csv",
                            usecols=["forecast_origin", *columns],
                            parse_dates=["forecast_origin"], dtype={c: "float32" for c in columns})
        table = table.set_index("forecast_origin").loc[monthly.index].reset_index()
        table = replace_ml_prices(table, monthly)
        actual = table[[f"actual_h{h}" for h in range(1, 59)]].to_numpy()
        common = np.isfinite(actual)
        for name in methods:
            common &= np.isfinite(table[[f"{name}_h{h}" for h in range(1, 59)]].to_numpy())
        probability_columns = [f"spike_probability_h{h}" for h in range(1, 59)]
        components = pd.concat([
            pd.read_parquet(directory / "results/components" / f"{month:%Y-%m}.parquet",
                            columns=probability_columns)
            for month in pd.date_range(run["start"], run["end"], freq="MS", inclusive="left")
        ])
        assert components.index.is_unique and components.index.equals(monthly.index)
        probability = components.to_numpy()
        assert np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all()
        flags = monthly[[f"spike_detected_h{h}" for h in range(1, 59)]].to_numpy()
        assert np.isin(flags, [0, 1]).all()
        detectors = {RAW_LABEL: probability >= .5, CALIBRATED_LABEL: flags.astype(bool)}
        origin_quarters = monthly.index.to_period("Q")
        for quarter in origin_quarters.unique():
            mask = origin_quarters == quarter
            valid = common[mask]
            truth = (actual[mask] > 150) & valid
            reference = quarterly_report.loc[quarterly_report.quarter.eq(str(quarter))].iloc[0]
            assert int(valid.sum()) == reference["n"]
            assert int(truth.sum()) == reference["spike_actual_n"]
            for method, detected in detectors.items():
                detected = detected[mask] & valid
                counts = dict(actual_n=int(truth.sum()), predicted_n=int(detected.sum()),
                              true_positive_n=int((truth & detected).sum()))
                records.append(dict(quarter=str(quarter), quarter_start=reference.quarter_start,
                                    run=run["run"], method=method, n=int(valid.sum()),
                                    decision_policy=POLICIES[method], **counts, **scores(**counts)))
    for _, row in quarterly_report.iterrows():
        counts = {name: int(row["spike_" + name]) for name in count_names}
        metrics = scores(**counts)
        np.testing.assert_allclose(metrics["f1"], row.spike_f1, equal_nan=True)
        records.append(dict(quarter=row.quarter, quarter_start=row.quarter_start,
                            run=row.run, method=row.method, n=int(row.n),
                            decision_policy="Price forecast >150 AUD/MWh", **counts, **metrics))
    quarters = pd.DataFrame(records).sort_values(["quarter_start", "method"]).reset_index(drop=True)
    quarters["max_lead_hours"] = 29
    quarters["evaluation_sample"] = "Identical finite actual and all four price forecasts; 0.5–29 h"
    assert len(quarters) == 108 and not quarters.duplicated(["quarter", "method"]).any()
    assert quarters.groupby("quarter").n.nunique().eq(1).all()
    summaries = []
    for (run, method), group in quarters.groupby(["run", "method"]):
        counts = {name: int(group[name].sum()) for name in count_names}
        summaries.append(dict(run=run, method=method, n=int(group.n.sum()),
                              decision_policy=group.decision_policy.iloc[0], **counts, **scores(**counts)))
    summary = pd.DataFrame(summaries)

    reference = pd.read_csv(output_dir / "monthly_event_detection_summary.csv")
    for run in runs:
        a = summary.loc[summary.run.eq(run["run"]) & summary.method.eq(CALIBRATED_LABEL)].iloc[0]
        b = reference.loc[reference.run.eq(run["run"]) & reference.event.eq("spike") &
                          reference.method.eq("Monthly ML event detector")].iloc[0]
        np.testing.assert_allclose(a[[*count_names, "n", "precision", "recall", "f1", "f2"]].to_numpy(float),
                                   b[[*count_names, "n", "precision", "recall", "f1", "f2"]].to_numpy(float),
                                   equal_nan=True)
    averages = [dict(run="Average", method=method, decision_policy=group.decision_policy.iloc[0],
                     **{metric: np.mean(group[metric].to_numpy()) for metric in ["precision", "recall", "f1", "f2"]})
                for method, group in summary.groupby("method")]
    summary = pd.concat([summary, pd.DataFrame(averages)], ignore_index=True)
    summary["aggregation"] = np.where(summary.run.eq("Average"), "Equal-weight mean of three run scores",
                                       "Pooled forecast pairs within run")
    summary["max_lead_hours"] = 29
    summary["evaluation_sample"] = quarters.evaluation_sample.iloc[0]
    quarters.to_csv(output_dir / "spike_model_benchmark_by_quarter.csv", index=False)
    summary.to_csv(output_dir / "spike_model_benchmark_summary.csv", index=False)
    return quarters, summary
