from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from monthly_forecasts import load_monthly_forecasts, digest, ML_VERSION

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = Path(__file__).resolve().parent
OUT = ANALYSIS / "48_hour_horizon"
RUNS = [
    dict(run="Run 1", run_id="NSW_20190101-20260701_8fc45d706a79", start="2022-01-01", end="2024-01-01", period="2022–2023"),
    dict(run="Run 2", run_id="NSW_20190101-20260701_dad9030248e2", start="2024-01-01", end="2026-01-01", period="2024–2025"),
    dict(run="Run 3", run_id="NSW_20190101-20260701_bbf05f310d25", start="2026-01-01", end="2026-07-01", period="Jan–Jun 2026"),
]
METHODS = {"predicted": "ML", "naive": "Previous-day naive", "operating_protocol": "Operating protocol", "aemo_predispatch": "AEMO predispatch"}
COLOURS = {"ML": "#1f77b4", "Previous-day naive": "#ff7f0e", "Operating protocol": "#2ca02c", "AEMO predispatch": "#ff0000"}
EVENTS = ["low", "medium", "high", "dip"]

def divide(n, d):
    n, d = np.asarray(n), np.asarray(d)
    return np.divide(n, d, out=np.full(np.broadcast_shapes(n.shape, d.shape), np.nan), where=d != 0)

def common_origins(actual, predictions, thresholds):
    valid = np.isfinite(actual).all(axis=1) & np.isfinite(thresholds).all(axis=1)
    for array in predictions.values():
        valid &= np.isfinite(array).all(axis=1)
    return valid

def matched_observations(actual, predictions, thresholds, horizon_count):
    valid = np.isfinite(actual[:, :horizon_count]) & np.isfinite(thresholds).all(axis=1)[:, None]
    for array in predictions.values():
        valid &= np.isfinite(array[:, :horizon_count])
    return valid

def score(actual, predicted, naive, bounds):

    assert actual.shape == predicted.shape == naive.shape and len(actual) > 0
    assert all(np.isfinite(a).all() for a in [actual, predicted, bounds])
    error = predicted - actual
    n = np.full(actual.shape[1], len(actual), dtype=int)
    abs_sum = np.abs(error).sum(axis=0)
    square_sum = (error ** 2).sum(axis=0)
    relative_valid = np.isfinite(naive)
    result = dict(n=n, mae=abs_sum / n, rmse=np.sqrt(square_sum / n), mbe=error.mean(axis=0),
                  rmae=divide(np.where(relative_valid, np.abs(error), 0).sum(axis=0),
                              np.where(relative_valid, np.abs(naive - actual), 0).sum(axis=0)),
                  r2=1 - divide(square_sum, ((actual - actual.mean(axis=0)) ** 2).sum(axis=0)))
    for j, event in enumerate(EVENTS):
        truth = actual < 0 if event == "dip" else actual > bounds[:, j, None]
        flags = predicted < 0 if event == "dip" else predicted > bounds[:, j, None]
        a, p, tp = truth.sum(axis=0), flags.sum(axis=0), (truth & flags).sum(axis=0)
        for key, value in dict(actual_n=a, predicted_n=p, true_positive_n=tp,
                               precision=divide(tp, p), recall=divide(tp, a), f1=divide(2*tp, a+p)).items():
            result[f"{event}_{key}"] = value
    return pd.DataFrame(result)

def checks():
    y = np.array([[0., 200.], [-5., 20.], [300., -10.]])
    p = np.array([[-1., 100.], [3., 220.], [250., -4.]])
    naive = y + 10
    bounds = np.tile([150., 300., 500.], (3, 1))
    measured = score(y, p, naive, bounds)
    for h in range(2):
        np.testing.assert_allclose(measured.iloc[h].mae, np.mean(np.abs(p[:, h] - y[:, h])))
        np.testing.assert_allclose(measured.iloc[h].rmse, np.sqrt(np.mean((p[:, h] - y[:, h]) ** 2)))
        for j, event in enumerate(EVENTS):
            truth = y[:, h] < 0 if event == "dip" else y[:, h] > bounds[:, j]
            flag = p[:, h] < 0 if event == "dip" else p[:, h] > bounds[:, j]
            den = int(truth.sum() + flag.sum())
            expected = 2 * int((truth & flag).sum()) / den if den else np.nan
            np.testing.assert_allclose(measured.iloc[h][f"{event}_f1"], expected, equal_nan=True)
    aemo = p[:, :1].copy(); aemo[1, 0] = np.nan
    mask = common_origins(y, {"ml": p, "aemo": aemo}, bounds)
    np.testing.assert_array_equal(mask, [True, False, True])

    yy = y.copy(); yy[2, 1] = np.nan
    np.testing.assert_array_equal(common_origins(yy, {"ml": p, "aemo": aemo}, bounds), [True, False, False])

    np.testing.assert_array_equal(common_origins(y, {"ml": p, "naive": naive}, bounds), [True, True, True])
    aa = p.copy(); aa[1, 1] = np.nan
    paired = matched_observations(y, {"ml": p, "aemo": aa}, bounds, 2)
    np.testing.assert_array_equal(paired[:, 0], [True, True, True])
    np.testing.assert_array_equal(paired[:, 1], [True, False, True])

def plot(report, coverage, definition, *, matched=False):
    destination = OUT / "aemo_matched_29h" if matched else OUT
    destination.mkdir(exist_ok=True)
    suffix = "aemo_matched_29h" if matched else "48h"
    methods = list(METHODS.values())
    for path in (Path.home() / ".local/share/fonts/times-new-roman").glob("*.TTF"):
        font_manager.fontManager.addfont(str(path))
    font_manager.findfont("Times New Roman", fallback_to_default=False)
    specs = [("mae", "Forecast MAE by lead time", "MAE (AUD/MWh)", ""),
             ("rmse", "Forecast RMSE by lead time", "RMSE (AUD/MWh)", ""),
             ("dip_f1", "Dip detection by lead time", "Dip F1 score", "Price <0 AUD/MWh; higher F1 is better.")]
    for level, anchor in [("low", 150), ("medium", 300), ("high", 500)]:
        q = 100 * definition["quantiles"][level]
        specs.append((f"{level}_f1", f"{level.title()} spike detection by lead time", "Spike F1 score",
                      f"Trailing 365-day P{q:.2f}; training reference ≈${anchor}/MWh."))
    with plt.rc_context({"font.family": "Times New Roman", "font.size": 13, "axes.labelsize": 16}):
        for metric, title, ylabel, note in specs:
            fig, axes = plt.subplots(1, 3, figsize=(10, 8), sharey=True)
            for ax, run in zip(axes, RUNS):
                for method in methods:
                    rows = report.loc[report.run.eq(run["run"]) & report.method.eq(method)].sort_values("horizon")
                    label = method if method != "AEMO predispatch" else "AEMO predispatch (≤29 h)"
                    line, = ax.plot(rows.lead_hours, rows[metric], lw=1.6, color=COLOURS[method], label=label)
                    np.testing.assert_array_equal(line.get_ydata(), rows[metric].to_numpy())
                items = coverage.loc[coverage.run.eq(run["run"])]
                item = items.iloc[0]
                detail = (f'{items.coverage_pct.min():.1f}–{items.coverage_pct.max():.1f}% coverage per lead' if matched
                          else f'ML/baselines: {int(item.included_origins):,} origins')
                ax.set_title(f'{run["run"]}: {run["period"]}\n{detail}', fontsize=13, pad=10)
                ax.set_xlim(0, 29 if matched else 48)
                ax.set_xticks([0, 6, 12, 18, 24, 29] if matched else [0, 12, 24, 36, 48])
                ax.grid(alpha=.22, linewidth=.6); ax.spines[["top", "right"]].set_visible(False)
            if metric.endswith("f1"):
                axes[0].set_ylim(0, 1); axes[0].set_yticks(np.arange(0, 1.01, .2))
            else:
                axes[0].set_ylim(bottom=0)
            fig.suptitle(title, y=.975, fontsize=20)
            fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.53, .915), ncol=2, frameon=False, fontsize=16)
            fig.supxlabel("Forecast lead (hours)", y=.12, fontsize=16)
            fig.supylabel(ylabel, x=.025, fontsize=16)
            fig.subplots_adjust(left=.11, right=.975, bottom=.20, top=.72, wspace=.14)
            footer = ("Matched observations per lead; coverage varies by lead." if matched
                      else "AEMO: available observations; others: all issue times.")
            if note:
                footer += "\n" + note
            fig.text(.5, .035, footer, ha="center", fontsize=16)
            fig.savefig(destination / f"forecast_{metric}_{suffix}_nsw.png", dpi=300)
            plt.close(fig)
    return [str((destination / f"forecast_{spec[0]}_{suffix}_nsw.png").relative_to(OUT)) for spec in specs]

def main():
    checks(); OUT.mkdir(exist_ok=True)
    definition_path = ANALYSIS / "spike_percentile_definition.json"
    threshold_path = ANALYSIS / "spike_percentile_thresholds_by_origin.csv"
    definition = json.loads(definition_path.read_text())
    thresholds = pd.read_csv(threshold_path, parse_dates=["forecast_origin"]).set_index("forecast_origin")
    assert thresholds.index.is_unique
    reports, cohorts, hours, origin_rows, provenance = [], [], [], [], []
    paired_reports, paired_coverage, paired_hours, available_aemo = [], [], [], []
    for run in RUNS:
        print(f'Loading and validating {run["run"]}', flush=True)
        monthly, source_provenance = load_monthly_forecasts(ROOT, run)
        source = ROOT / "1_ST_price_prediction/runs" / run["run_id"] / "results/actual_vs_predicted_test_set.csv"
        limits = {"actual": 96, "naive": 96, "operating_protocol": 96, "aemo_predispatch": 58}
        cols = [f"{name}_h{h}" for name, count in limits.items() for h in range(1, count + 1)]
        table = pd.read_csv(source, usecols=["forecast_origin", *cols], parse_dates=["forecast_origin"], dtype={c: "float32" for c in cols}).set_index("forecast_origin").loc[monthly.index]
        actual = table[[f"actual_h{h}" for h in range(1, 97)]].to_numpy(dtype=float)
        predictions = {name: table[[f"{name}_h{h}" for h in range(1, count+1)]].to_numpy(dtype=float) for name, count in limits.items() if name != "actual"}
        predictions["predicted"] = monthly[[f"predicted_h{h}" for h in range(1, 97)]].to_numpy(dtype=float)
        boundary = thresholds.loc[monthly.index, ["low", "medium", "high"]].to_numpy()
        full_predictions = {k: v for k, v in predictions.items() if k != "aemo_predispatch"}
        mask = common_origins(actual, full_predictions, boundary)
        assert mask.any(), "No complete origins available for fixed-cohort comparison"
        cohorts.append(dict(run=run["run"], run_id=run["run_id"], total_origins=len(mask), included_origins=int(mask.sum()),
                            coverage_pct=float(100*mask.mean()), inference_start=run["start"], inference_end_exclusive=run["end"]))
        decisions = pd.DataFrame(dict(forecast_origin=monthly.index, run=run["run"], included=mask,
            complete_actual_48h=np.isfinite(actual).all(axis=1), complete_aemo_29h=np.isfinite(predictions["aemo_predispatch"]).all(axis=1)))
        origin_rows.append(decisions)
        for hour in range(24):
            hourly = monthly.index.hour == hour
            hours.append(dict(run=run["run"], issue_hour=hour, total_origins=int(hourly.sum()), included_origins=int((mask & hourly).sum()), coverage_pct=100*float(mask[hourly].mean())))
        for name, method in METHODS.items():
            if name == "aemo_predispatch":
                continue
            h = predictions[name].shape[1]
            result = score(actual[mask, :h], predictions[name][mask], predictions["naive"][mask, :h], boundary[mask])
            result["horizon"] = np.arange(1, h+1); result["lead_hours"] = result.horizon / 2
            result["run"] = run["run"]; result["method"] = method
            result["origin_coverage_pct"] = 100*mask.mean()
            result["model_version"] = ML_VERSION if name == "predicted" else "Saved benchmark"
            reports.append(result)

        paired_masks = matched_observations(actual, predictions, boundary, 58)
        for h in range(1, 59):
            j = h - 1
            available = (np.isfinite(actual[:, j]) & np.isfinite(predictions["aemo_predispatch"][:, j])
                         & np.isfinite(boundary).all(axis=1))
            aemo_result = score(actual[available, j:j+1], predictions["aemo_predispatch"][available, j:j+1],
                                predictions["naive"][available, j:j+1], boundary[available])
            aemo_result["horizon"] = h; aemo_result["lead_hours"] = h/2
            aemo_result["run"] = run["run"]; aemo_result["method"] = "AEMO predispatch"
            aemo_result["origin_coverage_pct"] = 100*available.mean()
            aemo_result["model_version"] = "Saved benchmark"
            available_aemo.append(aemo_result)
            paired = paired_masks[:, j]
            assert paired.any()
            paired_coverage.append(dict(run=run["run"], horizon=h, lead_hours=h/2,
                total_origins=len(paired), included_origins=int(paired.sum()), coverage_pct=100*float(paired.mean())))
            for hour in range(24):
                hourly = monthly.index.hour == hour
                paired_hours.append(dict(run=run["run"], horizon=h, issue_hour=hour,
                    total_origins=int(hourly.sum()), included_origins=int((paired & hourly).sum()),
                    coverage_pct=100*float(paired[hourly].mean())))
            for name, method in METHODS.items():
                result = score(actual[paired, j:j+1], predictions[name][paired, j:j+1],
                               predictions["naive"][paired, j:j+1], boundary[paired])
                result["horizon"] = h; result["lead_hours"] = h/2
                result["run"] = run["run"]; result["method"] = method
                result["origin_coverage_pct"] = 100*paired.mean()
                result["model_version"] = ML_VERSION if name == "predicted" else "Saved benchmark"
                paired_reports.append(result)
        provenance.append(dict(**source_provenance, archive=str(source.relative_to(ROOT)), archive_sha256=digest(source)))
    report = pd.concat(reports, ignore_index=True)
    assert len(report) == 3*3*96
    assert report.groupby("run").n.nunique().eq(1).all()
    assert not report.method.eq("AEMO predispatch").any()
    assert report.groupby(["run", "method"]).lead_hours.max().eq(48).all()
    np.testing.assert_allclose(report.loc[report.method.eq("Previous-day naive"), "rmae"], 1.)
    report = pd.concat([report, *available_aemo], ignore_index=True)
    assert len(report) == 3*(3*96+58)
    coverage = pd.DataFrame(cohorts)
    report.to_csv(OUT / "forecast_errors_48h_by_run_horizon.csv", index=False)
    coverage.to_csv(OUT / "forecast_origin_coverage.csv", index=False)
    pd.DataFrame(hours).to_csv(OUT / "coverage_by_issue_hour.csv", index=False)
    pd.concat(origin_rows).to_csv(OUT / "forecast_origin_cohort.csv", index=False)
    metrics = ["mae", "rmse", "mbe", "rmae", "r2", *[f"{event}_{m}" for event in EVENTS for m in ["f1", "precision", "recall"]]]
    means = [dict(method=method, horizon=h, lead_hours=h/2, **{m: np.mean(group[m].to_numpy()) for m in metrics})
             for (method, h), group in report.groupby(["method", "horizon"])]
    pd.DataFrame(means).to_csv(OUT / "forecast_errors_48h_average_by_horizon.csv", index=False)
    images = plot(report, coverage, definition)
    paired = pd.concat(paired_reports, ignore_index=True)
    paired_cov = pd.DataFrame(paired_coverage)
    assert len(paired) == 3*4*58
    assert paired.groupby(["run", "horizon"]).n.nunique().eq(1).all()
    assert paired.groupby(["run", "method"]).lead_hours.max().eq(29).all()
    paired_dir = OUT / "aemo_matched_29h"; paired_dir.mkdir(exist_ok=True)
    paired.to_csv(paired_dir / "forecast_errors_by_run_horizon.csv", index=False)
    paired_cov.to_csv(paired_dir / "coverage_by_horizon.csv", index=False)
    pd.DataFrame(paired_hours).to_csv(paired_dir / "coverage_by_issue_hour_horizon.csv", index=False)
    paired_means = [dict(method=method, horizon=h, lead_hours=h/2, **{m: np.mean(group[m].to_numpy()) for m in metrics})
                   for (method, h), group in paired.groupby(["method", "horizon"])]
    pd.DataFrame(paired_means).to_csv(paired_dir / "forecast_errors_average_by_horizon.csv", index=False)
    matched_images = plot(paired, paired_cov, definition, matched=True)
    metadata = dict(model_version=ML_VERSION, runs=provenance, threshold_definition_sha256=digest(definition_path),
        thresholds_sha256=digest(threshold_path), source_code_sha256=digest(__file__),
        sample="ML/naive/protocol: same eligible origins at all 96 leads, independent of AEMO; overlaid AEMO uses its available actual/forecast observations at each lead through 29h",
        aemo_sample="Separate 29h comparison: all four methods matched on finite actual/forecast pairs at each lead independently",
        limitation="Overlaid AEMO and full-48h methods use different samples; use the separate matched comparison for same-observation benchmarking. AEMO availability can select time of day.",
        thresholds="Existing causal trailing 365-day percentile thresholds at issue time; dip below zero",
        averages="Equal weight per run; undefined metrics propagate", png_size_inches=[10, 8], dpi=300,
        verification="Synthetic metrics, missing-data cohort, sample-count and horizon coverage assertions passed")
    (OUT / "provenance.json").write_text(json.dumps(metadata, indent=2)+"\n")
    html = '''<!doctype html><html><head><meta charset="utf-8"><title>48-hour forecast metrics</title>
    <style>body{font:17px Georgia,serif;max-width:1100px;margin:35px auto;padding:0 20px;line-height:1.5}img{width:100%}td,th{padding:8px;text-align:right}table{border-collapse:collapse}</style></head><body>
    <h1>Forecast metrics over 48 hours</h1><p>The restored spike-aware ML forecasts are unchanged. Each PNG is 10 × 8 inches, with one panel per run.
    ML, previous-day naive and operating protocol extend to 48 hours. AEMO is overlaid using its available observations through 29 hours,
    without filling or extrapolating missing forecasts. MAE/RMSE axes show the full range.</p>
    <p>The ML/naive/protocol curves use all eligible issue times, without consulting AEMO availability. They require complete actual/ML/naive/protocol
    profiles so the same issue times are used at every lead. Coverage by issue hour is exported for verification.
    These replace the earlier charts incorrectly restricted to afternoon/evening issue times by the complete-AEMO-profile filter.
    Existing quarterly reports and the active model are unchanged. The AEMO overlay uses a different sample; panel origin counts describe ML and the baselines.</p>
    <p><a href="aemo_matched_29h/report.html">Separate matched AEMO comparison (0.5–29 hours)</a> uses all four methods
    on identical available observations at each individual lead. Its samples can vary by lead; that comparison should not be interpreted
    as a pure horizon-degradation curve or equated with the full-population 48-hour scores.</p>'''
    html = html.replace('The restored spike-aware ML forecasts are unchanged.',
                        'ML forecast model: ' + ML_VERSION + '.')
    html += coverage.to_html(index=False, border=0)
    html += '<p>Spike events retain the existing trailing-percentile definitions; dips are prices below zero. All event scores threshold the same price forecasts used for error metrics.</p>'
    html += '<p><a href="forecast_errors_48h_by_run_horizon.csv">Run/horizon metrics</a> · <a href="forecast_errors_48h_average_by_horizon.csv">Equal-run averages</a> · <a href="coverage_by_issue_hour.csv">Coverage by issue hour</a> · <a href="provenance.json">Provenance</a></p>'
    for name in images:
        html += f'<p><a href="{name}">Download PNG</a></p><img src="{name}" alt="{name}">'
    (OUT / "report.html").write_text(html+"</body></html>")
    matched_html = '''<!doctype html><html><head><meta charset="utf-8"><title>Matched AEMO horizon comparison</title>
    <style>body{font:17px Georgia,serif;max-width:1100px;margin:35px auto;padding:0 20px;line-height:1.5}img{width:100%}</style></head><body>
    <h1>Matched AEMO comparison through 29 hours</h1><p>At each lead, all four methods are scored on the same finite actual/forecast pairs.
    A missing later AEMO prediction does not exclude an earlier available prediction. Samples and delivery-time composition can vary
    between leads. Use the <a href="../report.html">full 48-hour charts</a> to assess degradation without the AEMO availability filter.</p>
    <p><a href="forecast_errors_by_run_horizon.csv">Metrics by run and lead</a> · <a href="coverage_by_horizon.csv">Coverage by lead</a> ·
    <a href="coverage_by_issue_hour_horizon.csv">Coverage by issue hour and lead</a></p>'''
    for name in matched_images:
        filename = Path(name).name
        matched_html += f'<p><a href="{filename}">Download PNG</a></p><img src="{filename}" alt="{filename}">'
    (paired_dir / "report.html").write_text(matched_html+"</body></html>")
    print(coverage.to_string(index=False)); print(f"Saved {len(images)+len(matched_images)} PNGs in {OUT}", flush=True)
    return report, coverage, images + matched_images

if __name__ == "__main__":
    main()
