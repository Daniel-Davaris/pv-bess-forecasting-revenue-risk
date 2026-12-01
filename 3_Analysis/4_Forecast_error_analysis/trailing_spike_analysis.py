import json

import numpy as np
import pandas as pd

from monthly_forecasts import digest, replace_ml_prices
from spike_model_benchmark import scores

LEVELS = [("low", 150), ("medium", 300), ("high", 500)]
WINDOW = "365D"
MIN_OBSERVATIONS = int(.95 * 365 * 48)

def trailing_thresholds(prices, origins, quantiles):

    assert prices.index.is_unique and prices.index.is_monotonic_increasing
    prices = prices.reindex(pd.date_range(prices.index.min(), prices.index.max(), freq="30min"))
    history = prices.rolling(WINDOW, closed="left", min_periods=MIN_OBSERVATIONS)
    thresholds = pd.DataFrame({level: history.quantile(q).reindex(origins)
                               for level, q in quantiles.items()})
    thresholds.index.name = "forecast_origin"
    if not np.isfinite(thresholds.to_numpy()).all():
        raise ValueError("Insufficient trailing price history; refusing to change the matched sample")
    thresholds["history_observations"] = history.count().reindex(origins).astype(int)
    return thresholds

def analyse_trailing_spikes(pipeline, runs, monthly_predictions, quarterly_report, methods, output_dir):
    source = pipeline / "EPF/1_Dataset/Processed_data/1_dispatch_price.parquet"
    raw = pd.read_parquet(source, columns=["nsw_price"]).nsw_price.sort_index()
    assert raw.index.is_unique

    raw = raw.reindex(pd.date_range(raw.index.min(), raw.index.max(), freq="5min"))
    prices = raw.rolling(6, min_periods=6).mean()
    prices = prices.loc[prices.index.minute % 30 == 0]
    config = json.loads((pipeline / "runs" / runs[0]["run_id"] / "run.json").read_text())["configuration"]
    reference = prices.loc[(prices.index >= pd.Timestamp(config["TRAIN_START"])) &
                           (prices.index < pd.Timestamp(config["TRAIN_END"]))].dropna()
    assert reference.index.max() < pd.Timestamp(runs[0]["start"])

    ordered = np.sort(reference.to_numpy())
    quantiles = {level: float(np.interp(anchor, ordered, np.linspace(0, 1, len(ordered))))
                 for level, anchor in LEVELS}
    assert 0 < quantiles["low"] < quantiles["medium"] < quantiles["high"] < 1
    origins = pd.DatetimeIndex(np.concatenate([monthly_predictions[r["run"]].index.values for r in runs]))
    thresholds = trailing_thresholds(prices, origins, quantiles)
    assert (thresholds.low <= thresholds.medium).all() and (thresholds.medium <= thresholds.high).all()

    for origin in pd.date_range(runs[0]["start"], runs[-1]["end"], freq="QS", inclusive="left"):
        history = prices.loc[(prices.index >= origin - pd.Timedelta(WINDOW)) & (prices.index < origin)]
        for level, q in quantiles.items():
            np.testing.assert_allclose(thresholds.loc[origin, level], history.quantile(q), rtol=1e-10)
    records = []
    for run in runs:
        monthly = monthly_predictions[run["run"]]
        columns = [f"{name}_h{h}" for name in ["actual", *methods] for h in range(1, 59)]
        table = pd.read_csv(pipeline / "runs" / run["run_id"] / "results/actual_vs_predicted_test_set.csv",
                            usecols=["forecast_origin", *columns], parse_dates=["forecast_origin"],
                            dtype={c: "float32" for c in columns})
        table = table.set_index("forecast_origin").loc[monthly.index].reset_index()
        table = replace_ml_prices(table, monthly)
        actual = table[[f"actual_h{h}" for h in range(1, 59)]].to_numpy()
        forecasts = {name: table[[f"{name}_h{h}" for h in range(1, 59)]].to_numpy() for name in methods}
        common = np.isfinite(actual)
        for values in forecasts.values():
            common &= np.isfinite(values)
        origin_quarters = monthly.index.to_period("Q")
        for quarter in origin_quarters.unique():
            selected = origin_quarters == quarter
            valid = common[selected]
            expected = quarterly_report.loc[quarterly_report.quarter.eq(str(quarter))].iloc[0]
            assert int(valid.sum()) == expected["n"]
            quarter_thresholds = thresholds.loc[monthly.index[selected]]
            previous_count = valid.sum()
            for level, anchor in LEVELS:
                boundary = quarter_thresholds[level].to_numpy()[:, None]
                truth = (actual[selected] > boundary) & valid
                actual_n = int(truth.sum())
                assert actual_n <= previous_count
                previous_count = actual_n
                for name, label in methods.items():
                    predicted = (forecasts[name][selected] > boundary) & valid
                    counts = dict(actual_n=actual_n, predicted_n=int(predicted.sum()),
                                  true_positive_n=int((truth & predicted).sum()))
                    records.append(dict(quarter=str(quarter), quarter_start=quarter.start_time,
                                        run=run["run"], method=label, level=level,
                                        reference_price=anchor, percentile=100 * quantiles[level],
                                        window_days=365, max_lead_hours=29, n=int(valid.sum()),
                                        event_prevalence=actual_n / valid.sum(),
                                        threshold_min=float(boundary.min()),
                                        threshold_median=float(np.median(boundary)),
                                        threshold_max=float(boundary.max()), **counts, **scores(**counts)))
    report = pd.DataFrame(records).sort_values(["quarter_start", "level", "method"]).reset_index(drop=True)
    assert len(report) == 18 * 3 * 4
    assert report.groupby("quarter").n.nunique().eq(1).all()
    assert not report.duplicated(["quarter", "level", "method"]).any()
    report["evaluation_sample"] = "Common finite actual and all four price forecasts; 0.5–29 h"
    report["event_definition"] = "Price > origin-specific trailing percentile; nested exceedances"
    metadata = dict(window_days=365, window_closed="left", minimum_history_observations=MIN_OBSERVATIONS,
                    reference_start=config["TRAIN_START"], reference_end_exclusive=config["TRAIN_END"],
                    reference_observations=len(reference), reference_run=runs[0]["run_id"],
                    reference_mapping="Linear inverse sample quantile; frozen before all test periods",
                    quantiles=quantiles, reference_prices=dict(LEVELS),
                    fitted_reference_prices={level: float(reference.quantile(q)) for level, q in quantiles.items()},
                    observation_definition="Complete six 5-minute observations, sampled at half-hour ends",
                    threshold_applied="Same origin-specific threshold to actual and all predictions at all 58 leads",
                    source=str(source), source_sha256=digest(source),
                    models_retrained=False, averaging="Pool confusion counts within forecast-issue quarter")
    report.to_csv(output_dir / "forecast_spike_percentiles_by_quarter.csv", index=False)
    thresholds.to_csv(output_dir / "spike_percentile_thresholds_by_origin.csv")
    (output_dir / "spike_percentile_definition.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return report, metadata
