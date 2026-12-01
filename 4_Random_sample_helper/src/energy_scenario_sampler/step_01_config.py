from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .storage import storage_path

@dataclass(frozen=True, slots=True)
class SamplingConfig:

    timeseries_path: Path | str
    timeseries_date_format: str
    curve_columns: tuple[str, ...]
    first_visual_curve_columns: tuple[str, ...]
    focused_column: str | None

    granularity_minutes: int
    output_start: str | pd.Timestamp
    output_end: str | pd.Timestamp
    n_samples: int
    random_seed: int
    visual_title: str
    visual_value_label: str

    card_level: str
    hours_per_block: int
    hour_order: str
    hour_position: str
    hour_source_day: str
    day_order: str
    day_draw: str
    month_position: str
    month_source_year: str
    trend_alignment: str
    weekday_identity: str
    count_integrity: str
    curve_switch_level: str
    curve_weights: str | Sequence[float]
    aggregation_level: str
    chart_period: str
    secondary_aggregation_level: str
    secondary_chart_period: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "timeseries_path", storage_path(self.timeseries_path))
        object.__setattr__(self, "curve_columns", tuple(self.curve_columns))
        object.__setattr__(
            self,
            "first_visual_curve_columns",
            tuple(self.first_visual_curve_columns),
        )
        if not isinstance(self.curve_weights, str):
            object.__setattr__(self, "curve_weights", tuple(self.curve_weights))
        self._validate()

    def _validate(self) -> None:
        choices = {
            "card_level": (
                {"interval", "hour", "day", "week", "month", "year"},
                self.card_level,
            ),
            "hour_order": ({"chronological"}, self.hour_order),
            "hour_position": ({"pinned", "free"}, self.hour_position),
            "hour_source_day": ({"shared", "independent"}, self.hour_source_day),
            "day_order": ({"shuffled", "consecutive"}, self.day_order),
            "day_draw": ({"with_replacement", "without_replacement"}, self.day_draw),
            "month_position": ({"pinned", "free"}, self.month_position),
            "month_source_year": ({"independent", "shared", "pooled"}, self.month_source_year),
            "trend_alignment": ({"flat", "aligned"}, self.trend_alignment),
            "weekday_identity": ({"off", "pinned"}, self.weekday_identity),
            "count_integrity": ({"source", "target"}, self.count_integrity),
            "curve_switch_level": ({"day", "month", "year", "path"}, self.curve_switch_level),
            "aggregation_level": (
                {"interval", "hourly", "daily", "weekly", "monthly", "yearly"},
                self.aggregation_level,
            ),
            "chart_period": (
                {"day", "week", "month", "year", "full_year"},
                self.chart_period,
            ),
            "secondary_aggregation_level": (
                {"interval", "hourly", "daily", "weekly", "monthly", "yearly"},
                self.secondary_aggregation_level,
            ),
            "secondary_chart_period": (
                {"day", "week", "month", "year", "full_year"},
                self.secondary_chart_period,
            ),
        }
        for name, (allowed, value) in choices.items():
            if value not in allowed:
                raise ValueError(f"{name} must be one of {sorted(allowed)}; got {value!r}")

        if self.month_source_year == "pooled":

            required = {
                "card_level": "day",
                "day_order": "shuffled",
                "month_position": "pinned",
                "trend_alignment": "flat",
                "count_integrity": "target",
            }
            for name, expected in required.items():
                if getattr(self, name) != expected:
                    raise ValueError(
                        f"month_source_year='pooled' requires {name}={expected!r}"
                    )

        if not self.curve_columns:
            raise ValueError("curve_columns must contain at least one column")
        if len(set(self.curve_columns)) != len(self.curve_columns):
            raise ValueError("curve_columns must not contain duplicates")
        if self.granularity_minutes <= 0 or 1440 % self.granularity_minutes:
            raise ValueError("granularity_minutes must be a positive divisor of 1440")
        if self.hours_per_block <= 0 or 24 % self.hours_per_block:
            raise ValueError("hours_per_block must be a positive divisor of 24")
        if self.card_level == "hour" and 60 % self.granularity_minutes:
            raise ValueError(
                "card_level='hour' requires granularity_minutes to divide 60"
            )
        if self.n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if self.output_index.empty:
            raise ValueError("output_end must be on or after output_start")

        if self.curve_weights != "equal":
            weights = np.asarray(self.curve_weights, dtype=float)
            if len(weights) != len(self.curve_columns):
                raise ValueError("curve_weights must contain one value per curve column")
            if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
                raise ValueError("curve_weights must be finite, non-negative, and have a positive sum")

        self._validate_analysis_view(
            "primary",
            self.aggregation_level,
            self.chart_period,
        )
        self._validate_analysis_view(
            "secondary",
            self.secondary_aggregation_level,
            self.secondary_chart_period,
        )

    def _validate_analysis_view(
        self,
        view_name: str,
        aggregation_level: str,
        chart_period: str,
    ) -> None:
        aggregation_rank = {
            "interval": 0,
            "hourly": 1,
            "daily": 2,
            "weekly": 3,
            "monthly": 4,
            "yearly": 5,
        }
        chart_period_rank = {
            "day": 1,
            "week": 3,
            "month": 4,
            "year": 5,
            "full_year": 4,
        }
        if chart_period == "day" and aggregation_level not in {"interval", "hourly"}:
            raise ValueError(
                f"{view_name} chart_period='day' requires interval or hourly aggregation"
            )
        if chart_period == "full_year":
            years = self.output_years
            if len(years) != 1:
                raise ValueError(
                    f"{view_name} chart_period='full_year' requires exactly one complete output year"
                )
            target_year = years[0]
            expected_start = pd.Timestamp(target_year, 1, 1)
            expected_end = pd.Timestamp(target_year + 1, 1, 1) - pd.Timedelta(
                minutes=self.granularity_minutes
            )
            if (
                self.output_index[0] != expected_start
                or self.output_index[-1] != expected_end
            ):
                raise ValueError(
                    f"{view_name} chart_period='full_year' requires exactly one complete output year"
                )
            if aggregation_level == "yearly":
                raise ValueError(
                    f"{view_name} chart_period='full_year' does not support yearly aggregation"
                )
        if aggregation_rank[aggregation_level] > chart_period_rank[chart_period]:
            raise ValueError(
                f"{view_name} aggregation_level={aggregation_level!r} is coarser than "
                f"chart_period={chart_period!r}"
            )

    @property
    def intervals_per_day(self) -> int:
        return 1440 // self.granularity_minutes

    @property
    def output_index(self) -> pd.DatetimeIndex:
        return pd.date_range(
            self.output_start,
            self.output_end,
            freq=f"{self.granularity_minutes}min",
        )

    @property
    def output_periods(self) -> int:
        return len(self.output_index)

    @property
    def output_years(self) -> tuple[int, ...]:
        return tuple(sorted(self.output_index.year.unique()))

    @property
    def single_curve_mode(self) -> bool:
        return len(self.curve_columns) == 1

    @property
    def visual_period(self) -> str:
        return {
            "day": "Hour of day",
            "week": "Week of year",
            "month": "Month",
            "year": "Year",
            "full_year": "Date",
        }[self.chart_period]

@dataclass(slots=True)
class PlotStyle:

    base_font_size: int
    legend_order: tuple[str, ...]
    density_colors: tuple[str, ...]
    fan_colors: tuple[str, ...]
    scatter_color: str
    scatter_size: float
    scatter_alpha: float
    scatter_jitter_fraction: float
    line_colors: dict[str, str] | None = None
    line_styles: dict[str, object] | None = None
    figure_size: tuple[float, float] = (7.0, 5.0)
    font_family: str = "Times New Roman"
    legend_labels: dict[str, str] | None = None
    max_scatter_points: int = 100_000

    reference_values: tuple[float, ...] = ()
