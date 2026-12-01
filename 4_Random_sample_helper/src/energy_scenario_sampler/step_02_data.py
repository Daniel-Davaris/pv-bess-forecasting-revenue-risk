from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .step_01_config import SamplingConfig
from .storage import storage_path

@dataclass(frozen=True, slots=True)
class DayCard:
    weekday: int
    values: np.ndarray

@dataclass(frozen=True, slots=True)
class CardDeck:

    days: dict[tuple[str, int, int], tuple[DayCard, ...]]
    available_years: tuple[int, ...]
    intervals_per_day: int

    def days_for(self, curve: str, year: int, month: int) -> tuple[DayCard, ...]:
        return self.days[(curve, year, month)]

    @property
    def available_source_years(self) -> tuple[int, ...]:
        return tuple(sorted({year for _, year, _ in self.days}))

    def eligible_years(
        self,
        curves: tuple[str, ...],
        months: tuple[int, ...],
    ) -> tuple[int, ...]:
        years = self.available_source_years
        return tuple(
            year
            for year in years
            if all((curve, year, month) in self.days for curve in curves for month in months)
        )

    def complete_years(self, curves: tuple[str, ...]) -> tuple[int, ...]:
        years = self.available_source_years
        return tuple(
            year
            for year in years
            if all(
                len(self.days.get((curve, year, month), ()))
                == pd.Timestamp(year, month, 1).days_in_month
                and all(
                    len(card.values) == self.intervals_per_day
                    for card in self.days.get((curve, year, month), ())
                )
                for curve in curves
                for month in range(1, 13)
            )
        )

class TimeSeriesLoader:
    def __init__(self, config: SamplingConfig, base_directory: Path | str) -> None:
        self.config = config
        self.base_directory = storage_path(base_directory)

    @property
    def input_path(self) -> Path:
        path = self.config.timeseries_path
        return path if path.is_absolute() else self.base_directory / path

    def load(self) -> pd.DataFrame:
        source = self.input_path
        raw_curves = pd.read_csv(source)
        if "Date" not in raw_curves.columns:
            raise ValueError(f"{self.input_path} must contain a 'Date' column")

        missing = [column for column in self.config.curve_columns if column not in raw_curves.columns]
        if missing:
            raise ValueError(f"Missing sampling columns in {self.input_path}: {missing}")

        raw_curves["Date"] = pd.to_datetime(
            raw_curves["Date"],
            format=self.config.timeseries_date_format,
            errors="raise",
        )
        if raw_curves["Date"].duplicated().any():
            duplicate = raw_curves.loc[raw_curves["Date"].duplicated(), "Date"].iloc[0]
            raise ValueError(f"{self.input_path} contains duplicate timestamp {duplicate}")
        raw_curves = raw_curves.sort_values("Date").reset_index(drop=True)

        requested = [*self.config.curve_columns, *self.config.first_visual_curve_columns]
        if self.config.focused_column is not None:
            requested.append(self.config.focused_column)
        for curve in dict.fromkeys(requested):
            if curve in raw_curves.columns:
                raw_curves[curve] = pd.to_numeric(raw_curves[curve], errors="coerce").round(2)
        filter_columns = [
            column
            for column in dict.fromkeys(requested)
            if column in raw_curves.columns
        ]
        raw_curves = raw_curves.dropna(subset=filter_columns).reset_index(drop=True)
        if raw_curves.empty:
            raise ValueError(
                "No source rows remain after filtering blanks from the configured columns"
            )
        raw_curves["Year"] = raw_curves["Date"].dt.year
        return raw_curves

class CardDeckBuilder:
    def __init__(self, config: SamplingConfig) -> None:
        self.config = config

    def build(self, raw_curves: pd.DataFrame) -> CardDeck:
        pool: dict[tuple[str, int, int], tuple[DayCard, ...]] = {}
        grouped_months = raw_curves.groupby(
            [raw_curves["Date"].dt.year, raw_curves["Date"].dt.month]
        )
        for (year, month), month_group in grouped_months:
            for curve in self.config.curve_columns:
                cards: list[DayCard] = []
                for _, day_group in month_group.groupby(month_group["Date"].dt.day):
                    day_group = day_group.sort_values("Date")
                    values = day_group[curve].to_numpy()
                    day_start = day_group["Date"].iloc[0].normalize()
                    expected_dates = pd.date_range(
                        day_start,
                        periods=self.config.intervals_per_day,
                        freq=f"{self.config.granularity_minutes}min",
                    )
                    complete_day = day_group["Date"].reset_index(drop=True).equals(
                        pd.Series(expected_dates, name="Date")
                    )
                    if self.config.card_level == "interval" or complete_day:
                        cards.append(
                            DayCard(
                                weekday=int(day_group["Date"].dt.dayofweek.iloc[0]),
                                values=values,
                            )
                        )
                if cards:
                    pool[(curve, int(year), int(month))] = tuple(cards)

        if not pool:
            raise ValueError("No usable source observations remain for sampling")
        deck = CardDeck(
            days=pool,
            available_years=(),
            intervals_per_day=self.config.intervals_per_day,
        )
        available_years = deck.complete_years(self.config.curve_columns)
        return CardDeck(
            days=pool,
            available_years=available_years,
            intervals_per_day=self.config.intervals_per_day,
        )
