from __future__ import annotations

from collections.abc import Iterable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import ScalarFormatter
from matplotlib.path import Path as PlotPath
from matplotlib.figure import Figure

from .step_01_config import PlotStyle, SamplingConfig
from .step_04_analysis import DistributionAnalysis, IntervalSamples

class DistributionPlotter:
    _automatic_line_styles = ("-", "--", "-.", ":")

    def __init__(
        self,
        config: SamplingConfig,
        analysis: DistributionAnalysis,
        style: PlotStyle,
    ) -> None:
        self.config = config
        self.analysis = analysis
        self.style = style
        if analysis.percentile_values is not None:
            self.p1 = analysis.percentile_values[np.flatnonzero(analysis.percentile_levels == .01)[0]]
            self.p99 = analysis.percentile_values[np.flatnonzero(analysis.percentile_levels == .99)[0]]
        else:
            bounds = np.array([np.nanpercentile(analysis.samples_by_period[c], [1, 99])
                               for c in analysis.columns])
            self.p1, self.p99 = bounds.T

        self.max_scatter_points = getattr(style, "max_scatter_points", 100_000)
        if (isinstance(self.max_scatter_points, bool)
                or not isinstance(self.max_scatter_points, (int, np.integer))
                or self.max_scatter_points < 1):
            raise ValueError("max_scatter_points must be a positive integer")
        self.highlight_lines = (
            [] if config.focused_column is None else [config.focused_column]
        )
        requested_overlays = [*config.curve_columns]
        if config.focused_column is not None:
            requested_overlays.append(config.focused_column)
        self.overlay_columns = [
            column
            for column in dict.fromkeys(requested_overlays)
            if column in analysis.raw_curves_aggregated.columns
        ]
        self.line_colors, self.line_styles = self._resolve_line_styles()
        self._configure_fonts()

    def _resolve_line_styles(self) -> tuple[dict[str, object], dict[str, object]]:

        labels = list(
            dict.fromkeys(
                [
                    *(str(label) for label in self.analysis.source_benchmark.columns),
                    "P50",
                    "P5",
                    "P95",
                    *self.overlay_columns,
                ]
            )
        )
        colors: dict[str, object] = dict(self.style.line_colors or {})
        line_styles: dict[str, object] = dict(self.style.line_styles or {})
        for new, old in (("P5", "P1"), ("P95", "P99")):
            if old in colors:
                colors.setdefault(new, colors[old])
            if old in line_styles:
                line_styles.setdefault(new, line_styles[old])
        automatic_colors = plt.get_cmap("tab20").colors

        for index, label in enumerate(labels):
            colors.setdefault(label, automatic_colors[index % len(automatic_colors)])
            line_styles.setdefault(
                label,
                self._automatic_line_styles[
                    (index // len(automatic_colors))
                    % len(self._automatic_line_styles)
                ],
            )
        return colors, line_styles

    def _configure_fonts(self) -> None:
        base = self.style.base_font_size
        plt.rcParams.update(
            {
                "font.family": self.style.font_family,
                "font.size": base,
                "axes.titlesize": base + 1,
                "axes.labelsize": base,
                "xtick.labelsize": base,
                "ytick.labelsize": base,
                "legend.fontsize": base,
                "figure.titlesize": base + 1,
                "pdf.fonttype": 42,
                "ps.fonttype": 42,
                "savefig.dpi": 300,
            }
        )

    def chart_x_values(self, values: Iterable[object]) -> np.ndarray:
        values = list(values)
        if self.config.chart_period == "full_year":
            return mdates.date2num(pd.to_datetime(values))
        return np.asarray(values, dtype=float)

    def mesh_x_edges(self, x_values: np.ndarray) -> np.ndarray:

        x_values = np.asarray(x_values, dtype=float)
        if len(x_values) > 1:
            midpoints = 0.5 * (x_values[:-1] + x_values[1:])
            return np.concatenate(
                (
                    [x_values[0] - (midpoints[0] - x_values[0])],
                    midpoints,
                    [x_values[-1] + (x_values[-1] - midpoints[-1])],
                )
            )

        if self.config.chart_period == "day":
            width = self.config.granularity_minutes / 60
        elif self.config.chart_period == "full_year":
            width = {
                "interval": self.config.granularity_minutes / 1440,
                "hourly": 1 / 24,
                "daily": 1,
                "weekly": 7,
                "monthly": 30,
            }[self.config.aggregation_level]
        else:
            width = 1
        return np.asarray([x_values[0] - width / 2, x_values[0] + width / 2])

    def set_x_axis_labels(self, axis: plt.Axes, x_values: np.ndarray, period: str) -> None:
        x_values = np.asarray(x_values, dtype=float)
        if not len(x_values):
            return
        if period == "Hour of day":
            ticks = np.arange(0, 25, 6)
            labels = [f"{hour:02d}:00" for hour in ticks]
        elif period == "Month":
            ticks = np.arange(1, 13)
            labels = [
                "Jan",
                "Feb",
                "Mar",
                "Apr",
                "May",
                "Jun",
                "Jul",
                "Aug",
                "Sep",
                "Oct",
                "Nov",
                "Dec",
            ]
        elif period == "Year":
            available_ticks = np.unique(x_values)
            step = max(1, int(np.ceil(len(available_ticks) / 6)))
            ticks = available_ticks[::step]
            if ticks[-1] != available_ticks[-1]:
                ticks = np.append(ticks, available_ticks[-1])
            labels = [f"{int(year) % 100:02d}" for year in ticks]
        elif period == "Week of year":
            available_ticks = np.unique(x_values)
            step = max(1, int(np.ceil(len(available_ticks) / 6)))
            ticks = available_ticks[::step]
            if ticks[-1] != available_ticks[-1]:
                ticks = np.append(ticks, available_ticks[-1])
            labels = [f"W{int(week):02d}" for week in ticks]
        elif period in {"Date", "Seasonal date"}:
            timestamps = pd.DatetimeIndex(
                [pd.Timestamp(mdates.num2date(value)).tz_localize(None) for value in x_values]
            )
            if self.config.chart_period == "full_year":
                year_start = pd.Timestamp(timestamps.min().year, 1, 1)
                tick_dates = pd.date_range(year_start, periods=12, freq="MS")
            elif self.config.aggregation_level in {"interval", "hourly", "daily"}:
                tick_dates = pd.date_range(
                    timestamps.min().normalize(),
                    timestamps.max().normalize(),
                    freq="D",
                )
            else:
                tick_dates = pd.DatetimeIndex(timestamps.normalize().unique()).sort_values()
            ticks = mdates.date2num(tick_dates)
            labels = [
                date.strftime("%b")
                if self.config.chart_period == "full_year"
                else date.strftime("%d %b")
                for date in tick_dates
            ]
        else:
            available_ticks = np.unique(x_values)
            step = max(1, int(np.ceil(len(available_ticks) / 6)))
            ticks = available_ticks[::step]
            if ticks[-1] != available_ticks[-1]:
                ticks = np.append(ticks, available_ticks[-1])
            labels = [
                str(int(value)) if float(value).is_integer() else f"{value:g}"
                for value in ticks
            ]
        if len(labels) > 12:
            indices = np.unique(np.linspace(0, len(labels) - 1, 6, dtype=int))
            ticks = np.asarray(ticks)[indices]
            labels = [labels[index] for index in indices]
        axis.set_xticks(ticks)
        rotation = 90 if len(labels) > 8 else 0
        axis.set_xticklabels(labels, rotation=rotation, ha="center")

    def _plot_line(
        self,
        axis: plt.Axes,
        x_values: np.ndarray,
        y_values: object,
        label: str,
        base_width: float,
    ) -> None:
        highlighted = label in self.highlight_lines
        axis.plot(
            x_values,
            y_values,
            label=label,
            color=self.line_colors[label],
            linestyle=self.line_styles[label],
            marker="o" if len(x_values) == 1 else None,
            linewidth=1.5 if highlighted else base_width,
            zorder=10 if highlighted else 5,
        )

    def draw_overlays(self, axis: plt.Axes, *, show_percentiles: bool) -> None:
        analysis = self.analysis
        if show_percentiles:
            distribution_x = self.chart_x_values(analysis.columns)
            self._plot_line(axis, distribution_x, analysis.p50, "P50", 1.2)
            self._plot_line(axis, distribution_x, analysis.p5, "P5", 0.8)
            self._plot_line(axis, distribution_x, analysis.p95, "P95", 0.8)

        raw = analysis.raw_curves_aggregated
        plot_columns = self.chart_x_values(analysis.columns)
        plot_edges = self.mesh_x_edges(plot_columns)
        for curve in self.overlay_columns:
            curve_x_values = self.chart_x_values(raw.index)
            if max(curve_x_values) < min(plot_edges) or min(curve_x_values) > max(plot_edges):
                continue
            self._plot_line(
                axis,
                curve_x_values,
                raw[curve],
                curve,
                0.8,
            )

        axis.set_xlabel(self.config.visual_period)
        aggregation_label = (
            f"{self.config.granularity_minutes}-minute"
            if self.config.aggregation_level == "interval"
            else f"{self.config.aggregation_level.capitalize()} average"
        )
        axis.set_ylabel(f"{aggregation_label} {self.config.visual_value_label}")
        self._set_display_range(axis, self.p1, self.p99, analysis.p5, analysis.p95)
        x_min, x_max = min(plot_edges), max(plot_edges)
        if x_min == x_max:
            axis.set_xlim(x_min - 0.5, x_max + 0.5)
        else:
            axis.set_xlim(x_min, x_max)
        if self.config.chart_period == "day":
            axis.set_xlim(0, 24)
        self.set_x_axis_labels(axis, plot_columns, self.config.visual_period)

        handles, labels = axis.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        legend_order = tuple({"P1": "P5", "P99": "P95"}.get(label, label)
                             for label in self.style.legend_order)
        ordered = [label for label in legend_order if label in by_label]
        ordered.extend(label for label in labels if label not in legend_order)
        self._add_legend(
            axis,
            [by_label[label] for label in ordered],
            ordered,
        )
        self._add_reference_lines(axis)

    def _add_reference_lines(self, axis: plt.Axes) -> None:

        limits = axis.get_ylim()
        for value in getattr(self.style, "reference_values", ()):
            axis.axhline(value, color="red", linestyle="--", linewidth=.7,
                         alpha=1, zorder=1000, label=f"_reference_{value}")
            if limits[0] <= value <= limits[1]:
                axis.annotate(
                    str(value), xy=(1, value), xycoords=axis.get_yaxis_transform(),
                    xytext=(-3, 2), textcoords="offset points", ha="right", va="bottom",
                    fontsize=max(6, self.style.base_font_size - 1), color="red",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": .5},
                    zorder=1001, annotation_clip=True)
        axis.set_ylim(limits)

    @staticmethod
    def _set_display_range(axis, lower, upper, central_low, central_high) -> None:
        low, high = float(np.nanmin(lower)), float(np.nanmax(upper))
        central = max(float(np.nanpercentile(np.abs(np.concatenate([
            np.asarray(central_low).ravel(), np.asarray(central_high).ravel()])), 90)),
            max(abs(low), abs(high)) * 1e-6, np.finfo(float).eps)
        DistributionPlotter._set_value_scale(
            axis, central if max(abs(low), abs(high)) > 8 * central else None)

        if high == low:
            padding = max(abs(low) * .01, .01)
            axis.set_ylim(low - padding, high + padding)
        else:
            transform = axis.yaxis.get_transform()
            bounds = transform.transform(np.array([low, high]))
            padding = (bounds[1] - bounds[0]) * .03
            axis.set_ylim(*transform.inverted().transform(bounds + [-padding, padding]))

    def _clip_mesh_to_percentiles(self, mesh) -> None:
        edges = self.mesh_x_edges(self.chart_x_values(self.analysis.columns))
        vertices, codes = [], []
        for i, (low, high) in enumerate(zip(self.p1, self.p99)):
            vertices.extend([(edges[i], low), (edges[i + 1], low),
                             (edges[i + 1], high), (edges[i], high), (edges[i], low)])
            codes.extend([PlotPath.MOVETO, PlotPath.LINETO, PlotPath.LINETO,
                          PlotPath.LINETO, PlotPath.CLOSEPOLY])
        mesh.set_clip_path(PlotPath(vertices, codes), mesh.axes.transData)

    @staticmethod
    def _set_value_scale(axis: plt.Axes, linthresh: float | None) -> None:
        if linthresh is not None:
            axis.set_yscale("symlog", linthresh=linthresh, linscale=1.5)
            axis.yaxis.set_major_formatter(ScalarFormatter())
            axis.set_ylabel(axis.get_ylabel() + " (symmetric log scale)")
        axis.grid(axis="y", alpha=.15, linewidth=.5)

    def _add_legend(self, axis: plt.Axes, handles=None, labels=None, *, benchmark=False) -> None:
        if handles is None:
            handles, labels = axis.get_legend_handles_labels()
        if not handles:
            return
        display_labels = self.style.legend_labels or {}
        rendered = []
        for label in labels:
            text = display_labels.get(label, label)
            if self.config.aggregation_level == "interval":
                if benchmark:
                    text += " P50"
                elif label in self.overlay_columns:
                    text += " (source P50)"
            rendered.append(text)

        figure = axis.figure
        renderer = figure.canvas.get_renderer()
        available_width = figure.bbox.width - 16

        def place_legend(texts, columns):

            order = [i for column in range(columns)
                     for i in range(column, len(handles), columns)]
            return figure.legend(
                [handles[i] for i in order], [texts[i] for i in order],
                loc="outside lower center", ncol=columns,
                frameon=False, fontsize=self.style.base_font_size,
                borderaxespad=0, borderpad=.2, columnspacing=.6,
                handlelength=1.4, handletextpad=.4, labelspacing=.2,
            )

        columns = len(handles)
        legend = place_legend(rendered, columns)
        if legend.get_window_extent(renderer).width > available_width:

            rendered = [text.replace(" (source P50)", "\n(source P50)") for text in rendered]
            legend.remove()
            legend = place_legend(rendered, columns)
        while columns > 1 and legend.get_window_extent(renderer).width > available_width:
            columns -= 1
            legend.remove()
            legend = place_legend(rendered, columns)

    def _new_figure(self) -> tuple[Figure, plt.Axes]:
        figure, axis = plt.subplots(
            figsize=self.style.figure_size, layout="constrained"
        )
        figure.patch.set_facecolor("white")
        axis.set_facecolor("white")
        period = "Daily" if self.config.chart_period == "day" else "Annual"
        axis.set_title(f"{period} {self.config.visual_value_label} - P1-P99")
        return figure, axis

    def plot_source_benchmark(self) -> Figure:
        figure, axis = self._new_figure()
        benchmark = self.analysis.source_benchmark
        period = self.analysis.benchmark_period
        if period in {"Date", "Seasonal date"}:
            x_values = mdates.date2num(pd.to_datetime(benchmark.index))
        else:
            x_values = np.asarray(benchmark.index, dtype=float)
        for label in benchmark.columns:
            summaries = self.analysis.source_quantiles
            if summaries is not None:
                color = self.line_colors[str(label)]
                axis.fill_between(x_values, summaries["p1"][label], summaries["p99"][label],
                                  color=color, alpha=.12)
                axis.plot(x_values, summaries["p5"][label], color=color, linewidth=.4, alpha=.5)
                axis.plot(x_values, summaries["p95"][label], color=color, linewidth=.4, alpha=.5)
            self._plot_line(axis, x_values, benchmark[label], str(label), 0.8)

        axis.set_xlabel(period)
        aggregation_label = (
            f"{self.config.granularity_minutes}-minute"
            if self.config.aggregation_level == "interval"
            else f"{self.config.aggregation_level.capitalize()} average"
        )
        axis.set_ylabel(f"{aggregation_label} {self.config.visual_value_label}")

        if self.analysis.source_quantiles is not None:

            summaries = self.analysis.source_quantiles
            self._set_display_range(axis, *(summaries[key].to_numpy()
                                           for key in ("p1", "p99", "p5", "p95")))
        if period == "Hour of day":
            axis.set_xlim(0, 24)
        elif period == "Month":
            axis.set_xlim(1, 12)
        elif period in {"Date", "Seasonal date"}:
            axis.set_xlim(min(x_values), max(x_values))
        elif len(x_values) == 1:
            axis.set_xlim(x_values[0] - 0.5, x_values[0] + 0.5)
        self.set_x_axis_labels(axis, x_values, period)
        self._add_legend(axis, benchmark=True)
        self._add_reference_lines(axis)
        return figure

    def plot_probability_density(self) -> Figure:
        figure, axis = self._new_figure()
        color_map = LinearSegmentedColormap.from_list(
            "density", self.style.density_colors
        )
        color_map.set_bad("white")
        visible = ((self.analysis.bin_edges[1:, None] >= self.p1)
                   & (self.analysis.bin_edges[:-1, None] <= self.p99))
        displayed_density = np.where(visible, self.analysis.density, np.nan)
        positive = displayed_density[np.isfinite(displayed_density) & (displayed_density > 0)]
        norm = (LogNorm(vmin=positive.min(), vmax=positive.max())
                if self.analysis.counts is not None and len(positive)
                and positive.max() > positive.min() else None)
        mesh = axis.pcolormesh(
            self.mesh_x_edges(self.chart_x_values(self.analysis.columns)),
            self.analysis.bin_edges,
            displayed_density,
            cmap=color_map,
            shading="auto",
            norm=norm,
            alpha=0.85,
        )
        self._clip_mesh_to_percentiles(mesh)
        color_bar = figure.colorbar(mesh, ax=axis, label=(
            "Probability density (log color scale)" if norm is not None else "Probability density"))
        color_bar.ax.tick_params(labelsize=self.style.base_font_size)
        self.draw_overlays(axis, show_percentiles=True)

        return figure

    def plot_cdf(self) -> Figure:
        figure, axis = self._new_figure()
        color_map = LinearSegmentedColormap.from_list("fan", self.style.fan_colors)
        color_map.set_bad("white")
        if self.analysis.percentile_values is not None:

            x = self.chart_x_values(self.analysis.columns)
            inside = (self.analysis.percentile_levels >= .01) & (self.analysis.percentile_levels <= .99)
            levels = self.analysis.percentile_levels[inside]
            values = self.analysis.percentile_values[inside]
            norm = Normalize(.01, .99)
            for i in range(len(levels) - 1):
                band_x = x
                low, high = values[i], values[i + 1]
                if len(x) == 1:
                    band_x = self.mesh_x_edges(x)
                    low, high = np.repeat(low, 2), np.repeat(high, 2)
                band = axis.fill_between(
                    band_x, low, high, color=color_map(norm((levels[i] + levels[i + 1]) / 2)),
                    alpha=.8,
                    linewidth=0, rasterized=True)
                band.set_norm(norm)
            color_bar = figure.colorbar(ScalarMappable(norm=norm, cmap=color_map), ax=axis,
                                       ticks=[.01, .05, .25, .5, .75, .95, .99])
            color_bar.ax.set_yticklabels(["P1", "P5", "P25", "P50", "P75", "P95", "P99"])
            color_bar.set_label("Percentile band")
            self.draw_overlays(axis, show_percentiles=True)

            return figure
        mesh = axis.pcolormesh(
            self.mesh_x_edges(self.chart_x_values(self.analysis.columns)),
            self.analysis.bin_edges,
            self.analysis.cdf,
            cmap=color_map,
            shading="auto",
            alpha=0.7,
            vmin=0, vmax=1,
        )
        self._clip_mesh_to_percentiles(mesh)
        color_bar = figure.colorbar(
            mesh,
            ax=axis,
            ticks=[0.1, 0.25, 0.5, 0.75, 0.9],
        )
        color_bar.ax.set_yticklabels(["P10", "P25", "P50", "P75", "P90"])
        color_bar.set_label("Percentile")
        color_bar.ax.tick_params(labelsize=self.style.base_font_size)
        self.draw_overlays(axis, show_percentiles=True)

        return figure

    def plot_scatter(self) -> Figure:
        figure, axis = self._new_figure()
        rng = np.random.default_rng(0)
        plot_columns = self.chart_x_values(self.analysis.columns)
        if self.config.chart_period == "day":
            jitter = (
                self.style.scatter_jitter_fraction
                * self.config.granularity_minutes
                / 60
            )
        elif len(plot_columns) > 1:
            jitter = self.style.scatter_jitter_fraction * np.min(
                np.diff(plot_columns)
            )
        else:
            jitter = self.style.scatter_jitter_fraction
        samples = self.analysis.samples_by_period
        if isinstance(samples, IntervalSamples):
            budget = min(self.max_scatter_points, samples.size)
            quotas = np.full(len(plot_columns), budget // len(plot_columns))
            quotas[rng.choice(len(plot_columns), size=budget % len(plot_columns), replace=False)] += 1
            selected = [samples.scatter_values(column, int(quota), rng)
                        for column, quota in zip(self.analysis.columns, quotas)]
            selected = [values[(values >= low) & (values <= high)]
                        for values, low, high in zip(selected, self.p1, self.p99)]
            periods = np.concatenate([np.full(len(values), x, dtype=float)
                                      for x, values in zip(plot_columns, selected)])
            values = np.concatenate(selected)
        else:
            selected = [np.asarray(samples[column]) for column in self.analysis.columns]
            selected = [values[(values >= low) & (values <= high)]
                        for values, low, high in zip(selected, self.p1, self.p99)]
            periods = np.concatenate(
                [np.full(len(values), x_value, dtype=float)
                 for values, x_value in zip(selected, plot_columns)]
            )
            values = np.concatenate(selected)
        periods += (rng.random(len(periods)) - 0.5) * jitter
        axis.scatter(
            periods,
            values,
            s=self.style.scatter_size,
            alpha=self.style.scatter_alpha,
            color=self.style.scatter_color,
            edgecolors="none",
            rasterized=True,
            zorder=1,
        )
        self.draw_overlays(axis, show_percentiles=True)

        if isinstance(samples, IntervalSamples):

            if len(values) < samples.size:
                axis.text(.01, .99,
                          f"{len(values):,} displayed dots within P1–P99; percentiles use all observations",
                          transform=axis.transAxes, va="top", fontsize=self.style.base_font_size - 1)
        return figure

    def plot_all(self, *, show: bool) -> tuple[Figure, Figure, Figure, Figure]:
        figures = (
            self.plot_source_benchmark(),
            self.plot_probability_density(),
            self.plot_cdf(),
            self.plot_scatter(),
        )
        if show:
            plt.show()
        return figures
