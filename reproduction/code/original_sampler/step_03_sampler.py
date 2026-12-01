from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from numbers import Integral

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from .step_01_config import SamplingConfig
from .step_02_data import CardDeck, DayCard

class MonteCarloSampler:

    def __init__(self, config: SamplingConfig, deck: CardDeck) -> None:
        self.config = config
        self.deck = deck

        self.output_index = config.output_index
        self.output_years = tuple(sorted(self.output_index.year.unique()))
        self.year_slices: dict[int, tuple[int, int]] = {}
        self.month_slices: dict[int, dict[int, tuple[int, int]]] = {}
        interval = pd.Timedelta(minutes=config.granularity_minutes)
        for year in self.output_years:
            year_start = pd.Timestamp(year, 1, 1)
            first = self.output_index.searchsorted(year_start)
            last = self.output_index.searchsorted(pd.Timestamp(year + 1, 1, 1))
            start = int((self.output_index[first] - year_start) / interval)
            self.year_slices[year] = (start, start + last - first)
            months = {}
            for month in range(self.output_index[first].month, self.output_index[last - 1].month + 1):
                month_start = pd.Timestamp(year, month, 1)
                month_end = month_start + pd.offsets.MonthBegin(1)
                begin = self.output_index.searchsorted(month_start)
                end = self.output_index.searchsorted(month_end)
                start = int((self.output_index[begin] - month_start) / interval)
                months[month] = (start, start + end - begin)
            self.month_slices[year] = months
        self.complete_years = (
            {curve: deck.complete_years((curve,)) for curve in config.curve_columns}
            if config.card_level == "year" else {}
        )
        self.pooled_day_cards: dict[tuple[str, int, int | None], tuple[DayCard, ...]] = {}
        if config.month_source_year == "pooled":

            pools: dict[tuple[str, int, int | None], list[DayCard]] = {}
            for (curve, _, month), cards in sorted(deck.days.items()):
                if curve not in config.curve_columns:
                    continue
                for card in cards:
                    if len(card.values) != config.intervals_per_day:
                        continue
                    weekday = card.weekday if config.weekday_identity == "pinned" else None
                    pools.setdefault((curve, month, weekday), []).append(card)
            self.pooled_day_cards = {key: tuple(cards) for key, cards in pools.items()}
        if config.single_curve_mode or config.curve_weights == "equal":
            self.weights: np.ndarray | None = None
        else:
            weights = np.asarray(config.curve_weights, dtype=float)
            self.weights = weights / weights.sum()

    def pick_curve(self, rng: np.random.Generator) -> str:
        if self.config.single_curve_mode:
            return self.config.curve_columns[0]
        return str(rng.choice(self.config.curve_columns, p=self.weights))

    def pick_source_year(
        self,
        target_year: int,
        curves: tuple[str, ...],
        months: tuple[int, ...],
        minimum_days: dict[int, int],
        rng: np.random.Generator,
    ) -> int:
        eligible_years = self.deck.eligible_years(curves, months)
        if self.config.card_level == "month":
            eligible_years = tuple(
                year
                for year in eligible_years
                if all(
                    len(self.deck.days_for(curve, year, month))
                    == pd.Timestamp(year, month, 1).days_in_month
                    and len(self.deck.days_for(curve, year, month))
                    >= minimum_days[month]
                    for curve in curves
                    for month in months
                )
            )
        if not eligible_years:
            all_months_available = all(
                any(
                    (curve, year, month) in self.deck.days
                    and (
                        self.config.card_level != "month"
                        or (
                            len(self.deck.days_for(curve, year, month))
                            == pd.Timestamp(year, month, 1).days_in_month
                            and len(self.deck.days_for(curve, year, month))
                            >= minimum_days[month]
                        )
                    )
                    for year in self.deck.available_source_years
                )
                for curve in curves
                for month in months
            )
            if (
                self.config.month_source_year == "shared"
                and len(months) > 1
                and all_months_available
            ):
                raise ValueError(
                    "Every requested source month is available, but no single calendar "
                    "year contains all of them. Set month_source_year='independent' to "
                    "allow different months to use different source years."
                )
            raise ValueError(
                "No source year in the available data contains complete, "
                f"non-missing data for curves {curves} and months {months}"
            )
        if self.config.trend_alignment == "aligned" and target_year in eligible_years:
            return target_year
        return int(rng.choice(eligible_years))

    def pick_complete_source_year(
        self,
        target_year: int,
        curve: str,
        rng: np.random.Generator,
    ) -> int:
        target_days = pd.Timestamp(target_year, 12, 31).dayofyear
        eligible_years = tuple(
            year
            for year in (
                self.complete_years[curve]
                if curve in self.complete_years
                else self.deck.complete_years((curve,))
            )
            if pd.Timestamp(year, 12, 31).dayofyear == target_days
        )
        if not eligible_years:
            raise ValueError(
                "No complete source year in the available data has the "
                f"same calendar length as output year {target_year} for curve {curve!r}"
            )
        if self.config.trend_alignment == "aligned" and target_year in eligible_years:
            return target_year
        return int(rng.choice(eligible_years))

    def month_length(self, target_year: int, source_year: int, month: int) -> int:
        year = target_year if self.config.count_integrity == "target" else source_year
        return pd.Timestamp(year, month, 1).days_in_month

    @staticmethod
    def target_weekdays(target_year: int, month: int, n_days: int) -> list[int]:
        days = pd.Timestamp(target_year, month, 1).days_in_month
        weekdays = [pd.Timestamp(target_year, month, day).dayofweek for day in range(1, days + 1)]
        return (weekdays * (n_days // len(weekdays) + 1))[:n_days]

    def build_month(
        self,
        curve: str,
        source_year: int,
        source_month: int,
        target_year: int,
        target_month: int,
        n_days: int,
        switch_per_day: bool,
        rng: np.random.Generator,
    ) -> np.ndarray:
        cards = self.deck.days_for(curve, source_year, source_month)

        if self.config.card_level == "month":
            return np.concatenate([card.values for card in cards])

        if self.config.card_level == "interval":
            flat = np.concatenate([card.values for card in cards])
            return rng.choice(
                flat,
                size=n_days * self.config.intervals_per_day,
                replace=True,
            )

        if self.config.card_level == "hour":
            intervals_per_hour = 60 // self.config.granularity_minutes
            target_weekdays = self.target_weekdays(
                target_year,
                target_month,
                n_days,
            )
            picked_blocks: list[np.ndarray] = []
            for target_weekday in target_weekdays:
                day_curve = self.pick_curve(rng) if switch_per_day else curve
                day_cards = self.deck.days_for(day_curve, source_year, source_month)
                if self.config.weekday_identity == "pinned":
                    matching_cards = [
                        card for card in day_cards if card.weekday == target_weekday
                    ]
                else:
                    matching_cards = list(day_cards)
                if not matching_cards:
                    raise ValueError(
                        "No source day matches the requested hourly-card weekday"
                    )
                shared_card = (
                    matching_cards[int(rng.integers(len(matching_cards)))]
                    if self.config.hour_source_day == "shared"
                    else None
                )
                for target_hour in range(0, 24, self.config.hours_per_block):
                    source_card = (
                        shared_card
                        if shared_card is not None
                        else matching_cards[int(rng.integers(len(matching_cards)))]
                    )
                    source_hour = (
                        target_hour
                        if self.config.hour_position == "pinned"
                        else int(rng.integers(0, 25 - self.config.hours_per_block))
                    )
                    start = source_hour * intervals_per_hour
                    stop = (
                        source_hour + self.config.hours_per_block
                    ) * intervals_per_hour
                    picked_blocks.append(source_card.values[start:stop])
            return np.concatenate(picked_blocks)

        if self.config.card_level == "week":
            day_arrays = [card.values for card in cards]
            windows = [day_arrays[index : index + 7] for index in range(max(1, len(day_arrays) - 6))]
            picked: list[np.ndarray] = []
            while len(picked) < n_days:
                picked.extend(windows[int(rng.integers(len(windows)))])
            return np.concatenate(picked[:n_days])

        if self.config.weekday_identity == "pinned":
            picked = []
            for weekday in self.target_weekdays(target_year, target_month, n_days):
                day_curve = self.pick_curve(rng) if switch_per_day else curve
                day_cards = self.deck.days_for(day_curve, source_year, source_month)
                matches = [card.values for card in day_cards if card.weekday == weekday]
                if not matches:
                    matches = [card.values for card in day_cards]
                picked.append(matches[int(rng.integers(len(matches)))])
            return np.concatenate(picked)

        if self.config.day_order == "consecutive":
            day_arrays = [card.values for card in cards]
            start = int(rng.integers(len(day_arrays)))
            picked = [day_arrays[(start + index) % len(day_arrays)] for index in range(n_days)]
            return np.concatenate(picked)

        if switch_per_day:
            picked = []
            for _ in range(n_days):
                day_cards = self.deck.days_for(
                    self.pick_curve(rng), source_year, source_month
                )
                picked.append(day_cards[int(rng.integers(len(day_cards)))].values)
            return np.concatenate(picked)

        day_arrays = [card.values for card in cards]
        replace = self.config.day_draw == "with_replacement" or n_days > len(day_arrays)
        indices = rng.choice(len(day_arrays), size=n_days, replace=replace)
        return np.concatenate([day_arrays[index] for index in indices])

    def build_pooled_month(
        self,
        curve: str,
        target_year: int,
        month: int,
        switch_per_day: bool,
        rng: np.random.Generator,
    ) -> np.ndarray:

        n_days = pd.Timestamp(target_year, month, 1).days_in_month
        weekdays = self.target_weekdays(target_year, month, n_days)
        groups: dict[tuple[str, int, int | None], list[int]] = {}
        for position, weekday in enumerate(weekdays):
            day_curve = self.pick_curve(rng) if switch_per_day else curve
            identity = weekday if self.config.weekday_identity == "pinned" else None
            groups.setdefault((day_curve, month, identity), []).append(position)

        picked: list[np.ndarray | None] = [None] * n_days
        for key, positions in groups.items():
            cards = self.pooled_day_cards.get(key, ())
            if not cards:
                day_curve, _, weekday = key
                matching = "" if weekday is None else f" and weekday {weekday} (Monday=0)"
                raise ValueError(
                    f"No complete source days for curve {day_curve!r}, month {month}"
                    f"{matching} across any source year"
                )
            replace = (
                self.config.day_draw == "with_replacement" or len(positions) > len(cards)
            )
            indices = rng.choice(len(cards), size=len(positions), replace=replace)
            for position, index in zip(positions, indices):
                picked[position] = cards[index].values
        return np.concatenate(picked)

    def build_year(self, curve: str, source_year: int) -> np.ndarray:
        parts: list[np.ndarray] = []
        for month in range(1, 13):
            key = (curve, source_year, month)
            if key in self.deck.days:
                parts.extend(card.values for card in self.deck.days[key])
        return np.concatenate(parts)

    def generate_one(self, rng: np.random.Generator) -> np.ndarray:
        config = self.config
        switch_per_day = not config.single_curve_mode and config.curve_switch_level == "day"
        path_curve = (
            self.pick_curve(rng)
            if not config.single_curve_mode and config.curve_switch_level == "path"
            else None
        )

        values: list[np.ndarray] = []
        for target_year in self.output_years:

            if config.single_curve_mode:
                year_curve = config.curve_columns[0]
            elif config.curve_switch_level == "path":
                year_curve = path_curve
            elif config.curve_switch_level == "year":
                year_curve = self.pick_curve(rng)
            else:
                year_curve = None

            if config.card_level == "year":
                curve = year_curve if year_curve is not None else self.pick_curve(rng)
                year_values = self.build_year(
                    curve,
                    self.pick_complete_source_year(
                        target_year,
                        curve,
                        rng,
                    ),
                )
                start, stop = self.year_slices[target_year]
                if stop > len(year_values):
                    raise ValueError(
                        f"Source year cannot supply the requested target timestamps for {target_year}"
                    )
                values.append(year_values[start:stop])
                continue

            target_months = tuple(self.month_slices[target_year])
            if config.month_source_year == "pooled":
                for month in target_months:
                    month_curve = year_curve if year_curve is not None else self.pick_curve(rng)
                    month_values = self.build_pooled_month(
                        month_curve, target_year, month, switch_per_day, rng,
                    )
                    start, stop = self.month_slices[target_year][month]
                    values.append(month_values[start:stop])
                continue

            source_month_by_target = {
                month: (
                    month
                    if config.month_position == "pinned"
                    else int(rng.integers(1, 13))
                )
                for month in target_months
            }
            required_days_by_target: dict[int, int] = {}
            for month in target_months:
                _, stop = self.month_slices[target_year][month]
                required_days_by_target[month] = int(
                    np.ceil(stop / config.intervals_per_day)
                )
            required_curves = (
                (year_curve,)
                if year_curve is not None
                else config.curve_columns
            )
            required_months = tuple(dict.fromkeys(source_month_by_target.values()))
            minimum_days: dict[int, int] = {}
            for target_month, source_month in source_month_by_target.items():
                minimum_days[source_month] = max(
                    minimum_days.get(source_month, 0),
                    required_days_by_target[target_month],
                )
            shared_source_year = (
                self.pick_source_year(
                    target_year,
                    required_curves,
                    required_months,
                    minimum_days,
                    rng,
                )
                if config.month_source_year == "shared"
                else None
            )
            for month in target_months:
                month_curve = year_curve if year_curve is not None else self.pick_curve(rng)
                source_month = source_month_by_target[month]
                source_year = (
                    shared_source_year
                    if shared_source_year is not None
                    else self.pick_source_year(
                        target_year,
                        (month_curve,),
                        (source_month,),
                        {source_month: required_days_by_target[month]},
                        rng,
                    )
                )
                n_days = self.month_length(target_year, source_year, month)
                month_values = self.build_month(
                    month_curve,
                    source_year,
                    source_month,
                    target_year,
                    month,
                    n_days,
                    switch_per_day,
                    rng,
                )
                start, stop = self.month_slices[target_year][month]
                if stop > len(month_values):
                    raise ValueError(
                        "Source month cannot supply the requested target timestamps for "
                        f"{target_year}-{month:02d}"
                    )
                values.append(month_values[start:stop])

        generated = np.concatenate(values)
        if len(generated) != len(self.output_index):
            raise RuntimeError(
                f"Generated {len(generated)} values for {len(self.output_index)} output timestamps"
            )
        missing_positions = np.flatnonzero(pd.isna(generated))
        if missing_positions.size:
            first_missing = self.output_index[int(missing_positions[0])]
            raise ValueError(
                "Generated scenario contains missing source data at target timestamp "
                f"{first_missing}"
            )
        return generated

    @staticmethod
    def validate_workers(n_workers: int) -> None:
        if isinstance(n_workers, bool) or not isinstance(n_workers, Integral) or n_workers < 1:
            raise ValueError("n_workers must be a positive integer")

    def generate(self, *, progress: bool, n_workers: int = 1) -> pd.DataFrame:

        self.validate_workers(n_workers)
        matrix = np.empty(
            (len(self.output_index), self.config.n_samples),
            dtype=np.float32,
            order="F",  
        )
        if n_workers == 1:
            rng = np.random.default_rng(self.config.random_seed)
            for index in tqdm(range(self.config.n_samples), desc="Samples", disable=not progress):
                matrix[:, index] = self.generate_one(rng)
        else:
            def generate_column(index: int) -> None:
                seed = np.random.SeedSequence(self.config.random_seed, spawn_key=(index,))
                matrix[:, index] = self.generate_one(np.random.default_rng(seed))

            executor = ThreadPoolExecutor(
                max_workers=min(int(n_workers), self.config.n_samples),
                thread_name_prefix="scenario-sampler",
            )
            try:

                completed = executor.map(generate_column, range(self.config.n_samples))
                for _ in tqdm(completed, total=self.config.n_samples, desc="Samples", disable=not progress):
                    pass
            finally:
                executor.shutdown(wait=True, cancel_futures=True)

        samples = pd.DataFrame(
            matrix,
            columns=[f"Sample {index + 1}" for index in range(self.config.n_samples)],
        )
        samples["Date"] = self.output_index
        return samples
