from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .step_01_config import SamplingConfig
from .step_02_data import CardDeck

class IntervalSamples:

    def __init__(self, samples: pd.DataFrame, periods: np.ndarray) -> None:
        self.arrays = tuple(samples[column].to_numpy(copy=False)
                            for column in samples if column.startswith("Sample "))
        if not self.arrays:
            raise ValueError("No Sample columns are present")
        self.rows = pd.Series(np.arange(len(samples))).groupby(periods, sort=True).indices
        self.columns = tuple(self.rows)
        self.counts = pd.Series({key: len(rows) * len(self.arrays)
                                for key, rows in self.rows.items()}, dtype="int64")
        self.shape = (int(self.counts.max()), len(self.columns))
        self.size = int(self.counts.sum())

    def __getitem__(self, period: object) -> pd.Series:
        rows = self.rows[period]
        return pd.Series(np.concatenate([array[rows] for array in self.arrays]), copy=False)

    def scatter_values(self, period: object, count: int, rng: np.random.Generator) -> np.ndarray:
        rows = self.rows[period]
        size = len(rows) * len(self.arrays)
        positions = rng.choice(size, size=min(count, size), replace=False)
        curves, offsets = np.divmod(positions, len(rows))
        values = np.empty(len(positions), dtype=np.result_type(*[a.dtype for a in self.arrays]))
        for curve in np.unique(curves):
            mask = curves == curve
            values[mask] = self.arrays[curve][rows[offsets[mask]]]
        return values

@dataclass(frozen=True, slots=True)
class DistributionAnalysis:
    source_benchmark: pd.DataFrame
    benchmark_period: str
    raw_curves_aggregated: pd.DataFrame
    samples_by_period: pd.DataFrame | IntervalSamples
    flattened_samples: pd.DataFrame | None
    columns: tuple[object, ...]
    p5: np.ndarray
    p50: np.ndarray
    p95: np.ndarray
    density: np.ndarray
    bin_centers: np.ndarray
    bin_edges: np.ndarray
    cdf: np.ndarray
    minimum: np.ndarray | None = None
    maximum: np.ndarray | None = None
    counts: np.ndarray | None = None
    source_quantiles: dict[str, pd.DataFrame] | None = None
    percentile_levels: np.ndarray | None = None
    percentile_values: np.ndarray | None = None
    value_linthresh: float | None = None

class DistributionAnalyzer:
    def __init__(self, config: SamplingConfig, deck: CardDeck) -> None:
        self.config = config
        self.deck = deck
        self.aggregation_rules = {
            "hourly": "h",
            "daily": "D",
            "monthly": "MS",
            "yearly": "YS",
        }

    @staticmethod
    def week_of_year(index: pd.DatetimeIndex) -> np.ndarray:
        return np.minimum(((index.dayofyear.to_numpy() - 1) // 7) + 1, 52)

    def interval_periods(self, index: pd.DatetimeIndex) -> np.ndarray:
        period = self.config.chart_period
        if period == "day":
            return np.asarray(index.hour + index.minute / 60 + index.second / 3600)
        if period == "week":
            return self.week_of_year(index)
        if period == "month":
            return index.month.to_numpy()
        if period == "year":
            return index.year.to_numpy()
        return index.to_numpy()

    def source_interval_quantiles(self, raw_curves: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], str]:

        config = self.config
        requested = [*config.first_visual_curve_columns]
        if config.focused_column is not None:
            requested.append(config.focused_column)
        curves = [c for c in dict.fromkeys(requested) if c in raw_curves]
        if not curves:
            raise ValueError("No requested benchmark columns are present in the input data")
        dates = pd.DatetimeIndex(raw_curves["Date"])
        periods = self.interval_periods(dates)
        benchmark_period = config.visual_period
        by_year = config.single_curve_mode and config.chart_period != "year"
        if by_year and config.chart_period == "full_year":
            periods = pd.to_datetime({
                "year": np.full(len(dates), 2000), "month": dates.month,
                "day": dates.day, "hour": dates.hour, "minute": dates.minute,
                "second": dates.second,
            }).to_numpy()
            benchmark_period = "Seasonal date"
        group = (raw_curves.groupby([periods, dates.year])[curves[0]] if by_year
                 else raw_curves.groupby(periods)[curves])
        summaries = {}
        for label, quantile in (("minimum", 0), ("p1", .01), ("p5", .05), ("p50", .5),
                                ("p95", .95), ("p99", .99), ("maximum", 1)):
            result = group.quantile(quantile)
            if by_year:
                result = result.unstack(level=1)
                result.columns = [str(year) for year in result.columns]
            result.index.name = benchmark_period
            summaries[label] = result
        return summaries, benchmark_period

    def resample(
        self,
        frame: pd.DataFrame,
        weekly_origin: pd.Timestamp,
    ) -> pd.DataFrame:
        level = self.config.aggregation_level
        if level == "interval":
            return frame
        if level == "weekly":
            if self.config.chart_period == "week":
                week_numbers = self.week_of_year(frame.index)
                years = frame.index.year.to_numpy()
                weekly = frame.groupby([years, week_numbers]).mean()
                weekly.index = pd.DatetimeIndex(
                    [
                        pd.Timestamp(int(year), 1, 1)
                        + pd.Timedelta(days=7 * (int(week_number) - 1))
                        for year, week_number in weekly.index
                    ]
                )
                return weekly
            if self.config.chart_period == "full_year":
                week_numbers = np.asarray(
                    (frame.index - weekly_origin) // pd.Timedelta(days=7),
                    dtype=int,
                )
                week_numbers = np.minimum(week_numbers, 51)
                weekly = frame.groupby(week_numbers).mean()
                weekly.index = pd.DatetimeIndex(
                    [
                        weekly_origin + pd.Timedelta(days=7 * int(week_number))
                        for week_number in weekly.index
                    ]
                )
                return weekly
            return frame.resample(pd.Timedelta(days=7), origin=weekly_origin).mean()
        return frame.resample(self.aggregation_rules[level]).mean()

    def prepare_source_benchmark(self, raw_curves: pd.DataFrame) -> tuple[pd.DataFrame, str]:
        config = self.config
        if config.aggregation_level == "interval":
            summaries, period = self.source_interval_quantiles(raw_curves)
            return summaries["p50"], period
        requested = [*config.first_visual_curve_columns]
        if config.focused_column is not None:
            requested.append(config.focused_column)
        benchmark_columns = [
            column for column in dict.fromkeys(requested) if column in raw_curves.columns
        ]
        if not benchmark_columns:
            raise ValueError("No requested benchmark columns are present in the input data")

        source = raw_curves

        if config.chart_period == "day":
            if config.aggregation_level == "hourly":
                time_of_day = source["Date"].dt.hour
            else:
                time_of_day = (
                    source["Date"].dt.hour
                    + source["Date"].dt.minute / 60
                    + source["Date"].dt.second / 3600
                )
            if config.single_curve_mode:
                curve = benchmark_columns[0]
                benchmark = (
                    source.groupby([time_of_day, source["Year"]])[curve]
                    .mean()
                    .unstack("Year")
                )
                benchmark.columns = [str(year) for year in benchmark.columns]
            else:
                benchmark = source.groupby(time_of_day)[benchmark_columns].mean()
            benchmark.index.name = "Hour of day"
            return benchmark, "Hour of day"

        if config.single_curve_mode:
            curve = benchmark_columns[0]
            if config.aggregation_level == "yearly":
                benchmark = source.groupby("Year")[[curve]].mean()
                benchmark.index.name = "Year"
                return benchmark, "Year"

            yearly_series: dict[str, pd.Series] = {}
            benchmark_period = ""
            for year in sorted(source["Year"].unique()):
                source_year = source.loc[
                    source["Year"] == year
                ].set_index("Date")[[curve]]
                source_year = self.resample(
                    source_year,
                    weekly_origin=pd.Timestamp(year, 1, 1),
                )
                if config.aggregation_level == "monthly":
                    aligned_index = source_year.index.month
                    benchmark_period = "Month"
                elif config.aggregation_level == "weekly":
                    aligned_index = (source_year.index.dayofyear - 1) // 7 + 1
                    benchmark_period = "Week of year"
                else:
                    aligned_index = pd.to_datetime(
                        {
                            "year": np.full(len(source_year), 2000),
                            "month": source_year.index.month,
                            "day": source_year.index.day,
                            "hour": source_year.index.hour,
                            "minute": source_year.index.minute,
                            "second": source_year.index.second,
                        }
                    )
                    benchmark_period = "Seasonal date"
                yearly_series[str(year)] = pd.Series(
                    source_year[curve].to_numpy(),
                    index=aligned_index,
                )
            benchmark = pd.DataFrame(yearly_series)
            benchmark.index.name = benchmark_period
            return benchmark, benchmark_period

        source_frame = source.set_index("Date")[benchmark_columns]
        source_frame = self.resample(
            source_frame,
            weekly_origin=source_frame.index.min().normalize(),
        )
        if config.aggregation_level == "yearly":
            source_frame.index = source_frame.index.year
            source_frame.index.name = "Year"
            return source_frame, "Year"
        source_frame.index.name = "Date"
        return source_frame, "Date"

    def prepare_raw_curves(self, raw_curves: pd.DataFrame) -> pd.DataFrame:
        config = self.config
        value_columns = [column for column in raw_curves if column not in {"Date", "Year"}]
        if config.aggregation_level == "interval" and config.chart_period != "full_year":
            aggregated = raw_curves.groupby(
                self.interval_periods(pd.DatetimeIndex(raw_curves["Date"]))
            )[value_columns].median()
            aggregated.index.name = config.visual_period
            return aggregated
        if config.chart_period == "day":
            if config.aggregation_level == "hourly":
                time_of_day = raw_curves["Date"].dt.hour
            else:
                time_of_day = (
                    raw_curves["Date"].dt.hour
                    + raw_curves["Date"].dt.minute / 60
                    + raw_curves["Date"].dt.second / 3600
                )
            aggregated = raw_curves.groupby(time_of_day)[value_columns].mean()
        elif config.chart_period == "week":
            aggregated = raw_curves.groupby(
                self.week_of_year(pd.DatetimeIndex(raw_curves["Date"]))
            )[value_columns].mean()
        elif config.chart_period == "month":
            aggregated = raw_curves.groupby(raw_curves["Date"].dt.month)[value_columns].mean()
        elif config.chart_period == "year":
            aggregated = raw_curves.groupby("Year")[value_columns].mean()
        else:
            target_year = config.output_years[0]
            target = raw_curves.loc[raw_curves["Year"] == target_year].set_index("Date")[
                value_columns
            ]
            if target.empty:
                profile_keys = [
                    raw_curves["Date"].dt.month,
                    raw_curves["Date"].dt.day,
                    raw_curves["Date"].dt.hour,
                    raw_curves["Date"].dt.minute,
                    raw_curves["Date"].dt.second,
                ]
                seasonal_profile = raw_curves.groupby(profile_keys)[value_columns].agg(
                    "median" if config.aggregation_level == "interval" else "mean"
                )
                target_keys = pd.MultiIndex.from_arrays(
                    [
                        config.output_index.month,
                        config.output_index.day,
                        config.output_index.hour,
                        config.output_index.minute,
                        config.output_index.second,
                    ]
                )
                target = seasonal_profile.reindex(target_keys)
                target.index = config.output_index
            else:
                target = target.groupby(level=0).mean().reindex(config.output_index)
            aggregated = self.resample(target, weekly_origin=self.config.output_index[0])
        aggregated.index.name = config.visual_period
        return aggregated

    def aggregate_samples(
        self,
        samples: pd.DataFrame,
    ) -> tuple[pd.DataFrame | IntervalSamples, pd.DataFrame | None, tuple[object, ...]]:
        if self.config.aggregation_level == "interval":
            pools = IntervalSamples(samples, self.interval_periods(pd.DatetimeIndex(samples["Date"])))
            return pools, None, pools.columns
        working = samples.copy()
        working["Date"] = pd.to_datetime(working["Date"])
        sample_columns = [column for column in working if column.startswith("Sample ")]
        reduced = self.resample(
            working.set_index("Date")[sample_columns],
            weekly_origin=self.config.output_index[0],
        )

        if self.config.chart_period == "full_year":
            aggregated = reduced.T
        elif self.config.chart_period == "day":
            periods = reduced.index.hour + reduced.index.minute / 60 + reduced.index.second / 3600
            aggregated = reduced.groupby(periods).mean().T
        elif self.config.chart_period == "week":
            periods = self.week_of_year(reduced.index)
        elif self.config.chart_period == "month":
            periods = reduced.index.month
        else:
            periods = reduced.index.year

        if self.config.chart_period not in {"full_year", "day"}:
            grouped_values = {
                period: reduced.loc[periods == period].to_numpy().ravel()
                for period in sorted(np.unique(periods))
            }
            aggregated = pd.DataFrame(
                {period: pd.Series(values) for period, values in grouped_values.items()}
            )

        columns = tuple(aggregated.columns)
        flattened = np.concatenate(
            [aggregated[column].dropna().to_numpy() for column in columns]
        )
        return aggregated, pd.DataFrame(flattened), columns

    def analyze_intervals(self, raw_curves: pd.DataFrame, samples: pd.DataFrame,
                          n_bins: int) -> DistributionAnalysis:
        pools, _, columns = self.aggregate_samples(samples)
        lower = min(float(np.nanmin(array)) for array in pools.arrays)
        upper = max(float(np.nanmax(array)) for array in pools.arrays)
        if not np.isfinite(lower) or not np.isfinite(upper):
            raise ValueError("Interval distributions require finite sample values")
        if lower == upper:
            padding = max(abs(lower) * .01, .5)
            lower, upper = lower - padding, upper + padding
        levels = np.array([0, .01, .05, .1, .25, .5, .75, .9, .95, .99, 1])
        quantiles = np.full((len(levels), len(columns)), np.nan)
        counts = np.zeros(len(columns), dtype=np.int64)
        for index, column in enumerate(columns):
            values = pools[column].dropna().to_numpy()
            if not len(values):
                continue
            counts[index] = len(values)
            quantiles[:, index] = np.quantile(values, levels)

        central = float(np.nanpercentile(np.abs(quantiles[[2, 8]]), 90))
        central = max(central, (upper - lower) * 1e-6, np.finfo(float).eps)
        linthresh = central if max(abs(lower), abs(upper)) > 8 * central else None
        if linthresh is None:
            edges = np.linspace(lower, upper, n_bins + 1)
        else:
            edges = central * np.sinh(np.linspace(
                np.arcsinh(lower / central), np.arcsinh(upper / central), n_bins + 1))
            edges[0], edges[-1] = lower, upper
        centers = (edges[:-1] + edges[1:]) / 2
        density = np.full((n_bins, len(columns)), np.nan)
        cdf = np.full_like(density, np.nan)
        for index, column in enumerate(columns):
            values = pools[column].dropna().to_numpy()
            if not len(values):
                continue
            histogram, _ = np.histogram(values, bins=edges)
            density[:, index] = histogram / (len(values) * np.diff(edges))

            cdf[:, index] = np.cumsum(histogram) / len(values)
        summaries, period = self.source_interval_quantiles(raw_curves)
        return DistributionAnalysis(
            source_benchmark=summaries["p50"], benchmark_period=period,
            raw_curves_aggregated=self.prepare_raw_curves(raw_curves),
            samples_by_period=pools, flattened_samples=None, columns=columns,
            p5=quantiles[2], p50=quantiles[5], p95=quantiles[8],
            density=np.where(density > 0, density, np.nan),
            bin_centers=centers, bin_edges=edges, cdf=cdf,
            minimum=quantiles[0], maximum=quantiles[-1], counts=counts,
            source_quantiles=summaries,
            percentile_levels=levels, percentile_values=quantiles,
            value_linthresh=linthresh,
        )

    @staticmethod
    def histogram(
        samples_by_period: pd.DataFrame,
        flattened_samples: pd.DataFrame,
        columns: tuple[object, ...],
        n_bins: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        flat = np.asarray(flattened_samples).ravel()
        bin_edges = np.linspace(np.floor(flat.min()), np.ceil(flat.max()), n_bins + 1)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        density = np.stack(
            [
                np.histogram(samples_by_period[column], bins=bin_edges, density=True)[0]
                for column in columns
            ],
            axis=1,
        )
        return np.where(density > 0, density, np.nan), bin_centers, bin_edges

    @staticmethod
    def cumulative_distribution(
        samples_by_period: pd.DataFrame,
        columns: tuple[object, ...],
        bin_centers: np.ndarray,
        bin_edges: np.ndarray,
    ) -> np.ndarray:
        cdf = np.full((len(bin_centers), len(columns)), np.nan)
        for index, column in enumerate(columns):
            counts, _ = np.histogram(samples_by_period[column], bins=bin_edges)
            if counts.sum() == 0:
                continue
            cumulative = np.cumsum(counts) / counts.sum()
            values = samples_by_period[column]
            inside = (bin_centers >= values.min()) & (bin_centers <= values.max())
            cumulative[~inside] = np.nan
            cdf[:, index] = cumulative
        return cdf

    def analyze(
        self,
        raw_curves: pd.DataFrame,
        samples: pd.DataFrame,
        *,
        n_bins: int,
    ) -> DistributionAnalysis:
        if isinstance(n_bins, bool) or not isinstance(n_bins, (int, np.integer)) or n_bins < 1:
            raise ValueError("n_bins must be a positive integer")
        if self.config.aggregation_level == "interval":
            return self.analyze_intervals(raw_curves, samples, n_bins)
        source_benchmark, benchmark_period = self.prepare_source_benchmark(raw_curves)
        raw_aggregated = self.prepare_raw_curves(raw_curves)
        samples_by_period, flattened, columns = self.aggregate_samples(samples)
        p5 = np.asarray([np.nanpercentile(samples_by_period[column], 5) for column in columns])
        p50 = np.asarray([np.nanpercentile(samples_by_period[column], 50) for column in columns])
        p95 = np.asarray([np.nanpercentile(samples_by_period[column], 95) for column in columns])
        density, bin_centers, bin_edges = self.histogram(
            samples_by_period,
            flattened,
            columns,
            n_bins,
        )
        cdf = self.cumulative_distribution(
            samples_by_period,
            columns,
            bin_centers,
            bin_edges,
        )
        return DistributionAnalysis(
            source_benchmark=source_benchmark,
            benchmark_period=benchmark_period,
            raw_curves_aggregated=raw_aggregated,
            samples_by_period=samples_by_period,
            flattened_samples=flattened,
            columns=columns,
            p5=p5,
            p50=p50,
            p95=p95,
            density=density,
            bin_centers=bin_centers,
            bin_edges=bin_edges,
            cdf=cdf,
        )
