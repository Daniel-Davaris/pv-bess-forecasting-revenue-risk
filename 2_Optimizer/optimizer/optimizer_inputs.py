from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import pandas as pd

from optimizer.forecast_files import resolve_forecast_file

from optimizer.configuration import (
    CsvTableStore,
    combined_subset_size,
    DynamicDataLoader,
    load_active_runtime,
    route_bess,
    route_generation,
    route_price,
    source_stem,
    processed_directory,
)

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "1_Dataset" / "2_Processed_data"

def _dated(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "Date" not in frame:
        raise KeyError(f"{path.name} must contain a Date column.")
    frame["Date"] = pd.to_datetime(frame["Date"])
    return frame

def _align(frame: pd.DataFrame, dates: pd.Series, path: Path) -> pd.DataFrame:
    aligned = pd.DataFrame({"Date": pd.to_datetime(dates)}).merge(
        frame, on="Date", how="left", validate="one_to_one"
    )
    if aligned.drop(columns="Date").isna().any().any():
        raise ValueError(f"{path.name} does not align with Dataset/dataset.csv.")
    return aligned

def _vintages(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"forecast_origin", "Date"}
    if not required.issubset(frame.columns):
        raise KeyError(f"{path.name} must contain forecast_origin and Date columns.")
    frame["forecast_origin"] = pd.to_datetime(frame["forecast_origin"])
    frame["Date"] = pd.to_datetime(frame["Date"])
    if frame.duplicated(["forecast_origin", "Date"]).any():
        raise ValueError(f"{path.name} has duplicate forecast-origin/delivery pairs.")
    return frame.sort_values(["forecast_origin", "Date"]).set_index(["forecast_origin", "Date"])

def _binary_instruction(predicted: pd.Series, duration_hours: float, granularity_minutes: int) -> pd.Series:
    intervals = max(1, int(round(duration_hours * 60 / granularity_minutes)))
    per_day = int(24 * 60 / granularity_minutes)
    work = pd.DataFrame({"price": pd.to_numeric(predicted, errors="raise")})
    work["day"] = np.arange(len(work)) // per_day
    work["rank"] = work.groupby("day")["price"].rank(method="first")
    counts = work.groupby("day")["price"].transform("size")
    instruction = pd.Series(0, index=work.index, dtype=int)
    instruction.loc[work["rank"] <= intervals] = 1
    instruction.loc[work["rank"] > counts - intervals] = 2
    return instruction

def select_combined_series(price_columns, generation_columns, subset_size=None, *, random_seed=None):

    total = len(price_columns) * len(generation_columns)
    count = combined_subset_size(subset_size, total)
    indices = range(total) if count == total else sorted(random.Random(random_seed).sample(range(total), count))
    return [(price_columns[index // len(generation_columns)], generation_columns[index % len(generation_columns)]) for index in indices]

def refresh_optimizer_subset(inputs: dict, *, random_seed=None) -> dict:

    configuration = CsvTableStore().active_configuration()
    runtime = load_active_runtime()
    key = "optimization_combined_series_subset"
    snapshot = inputs.get("configuration_snapshot")
    if snapshot is not None:
        changed = [name for name, value in configuration.items() if name != key and value != snapshot.get(name)]
    else:

        changed = [name for name, value in runtime.items() if name != key and value != inputs["settings"].get(name)]
    if changed:
        raise ValueError("Configuration changed beyond the combined-series subset. Rerun 'Prepare optimization inputs' before optimizing. Changed: " + ", ".join(changed))
    prices = [name for name in inputs["price_predicted"] if name != "Date"]
    generation = [name for name in inputs["generation"] if name != "Date"]
    count = combined_subset_size(configuration.get(key), len(prices) * len(generation))
    pairs = [tuple(pair) for pair in inputs.get("selected_price_generation_pairs", [])]
    valid_prices, valid_generation = set(prices), set(generation)
    if (len(pairs) != count or len(set(pairs)) != count
            or any(price not in valid_prices or gen not in valid_generation for price, gen in pairs)):
        pairs = select_combined_series(prices, generation, count, random_seed=random_seed)
    inputs["selected_price_generation_pairs"] = pairs
    inputs["price_generation_pool_size"] = len(prices) * len(generation)
    inputs["items"] = [(price, gen, bess) for price, gen in pairs for bess in range(len(inputs["bess_sizes"]))]
    inputs["settings"][key] = runtime[key]
    inputs["configuration_snapshot"] = dict(configuration)
    inputs["subset_setting_saved"] = configuration.get(key) not in (None, "")
    return inputs

def prepare_optimizer_inputs(processed_dir: Path | str | None = None, *, random_seed=None, configuration_name=None) -> dict:
    processed = Path(processed_dir) if processed_dir is not None else processed_directory(CsvTableStore().runtime(configuration_name)["configuration"])
    settings = load_active_runtime(configuration_name)
    dataset = _dated(processed / "Dataset" / "dataset.csv")
    runtime = CsvTableStore().runtime(configuration_name)
    configuration, asset = runtime["configuration"], runtime["asset"]
    price_code = route_price(configuration)
    actual_price_code = "A1M" if price_code == "A2M" else "A1" if price_code == "A2" else price_code
    generation_code, bess_code = route_generation(configuration), route_bess(configuration)
    actual_path = processed / f"{source_stem(actual_price_code, asset)}.csv"
    predicted_path = processed / f"{source_stem(price_code, asset)}.csv"
    if price_code == "A2":
        predicted_path = resolve_forecast_file(
            processed, asset["state"], dataset["Date"].min(), dataset["Date"].max(),
            configuration.get("forecast_method") or "value_signal",
            filename=configuration.get("forecast_file") or "",
        )
    generation_path = processed / f"{source_stem(generation_code, asset)}.csv"
    bess_path = processed / f"{source_stem(bess_code, asset)}.csv"
    price_actual = _align(_dated(actual_path), dataset["Date"], actual_path)

    price_vintages = _vintages(predicted_path) if price_code == "A2" else None
    if price_vintages is not None:

        summary = (price_vintages.reset_index().sort_values(["Date", "forecast_origin"])
                   .drop_duplicates("Date", keep="last").drop(columns="forecast_origin"))
        price_predicted = _align(summary, dataset["Date"], predicted_path)
    else:
        price_predicted = price_actual if predicted_path == actual_path else _align(_dated(predicted_path), dataset["Date"], predicted_path)
    generation = _align(_dated(generation_path), dataset["Date"], generation_path)
    bess_sizes = DynamicDataLoader(configuration_name).load_bess_sizes("F1") if bess_code == "F1" else pd.read_csv(bess_path)
    price_columns = [column for column in price_predicted if column != "Date"]
    generation_columns = [column for column in generation if column != "Date"]
    if set(price_columns) != set(column for column in price_actual if column != "Date"):
        raise ValueError("Actual and predicted price scenario columns must match.")
    if not price_columns or not generation_columns or bess_sizes.empty:
        raise ValueError("At least one price, generation, and BESS scenario is required.")
    selected_pairs = select_combined_series(
        price_columns, generation_columns, settings.get("optimization_combined_series_subset"), random_seed=random_seed
    )
    return {
        "dataset": dataset,
        "price_actual": price_actual,
        "price_predicted": price_predicted,
        "price_vintages": price_vintages,
        "generation": generation,
        "bess_sizes": bess_sizes,
        "items": [(price, generation, bess) for price, generation in selected_pairs for bess in range(len(bess_sizes))],
        "price_generation_pool_size": len(price_columns) * len(generation_columns),
        "selected_price_generation_pairs": selected_pairs,
        "configuration_snapshot": dict(configuration),
        "subset_setting_saved": configuration.get("optimization_combined_series_subset") not in (None, ""),
        "settings": settings,
    }

def select_optimization_case(inputs: dict, item=None, start: int = 0, stop: int | None = None):

    price_column, generation_column, bess_index = item or inputs["items"][0]
    stop = len(inputs["dataset"]) if stop is None else stop
    dataset = inputs["dataset"].iloc[start:stop].copy().reset_index(drop=True)
    dataset["Actual_price"] = inputs["price_actual"][price_column].iloc[start:stop].to_numpy()
    dataset["Predicted_price"] = inputs["price_predicted"][price_column].iloc[start:stop].to_numpy()
    dataset["Generation"] = inputs["generation"][generation_column].iloc[start:stop].to_numpy()
    bess = inputs["bess_sizes"].iloc[int(bess_index)]
    settings = inputs["settings"]

    for direction in ("export", "import"):
        key = f"project_poi_{direction}_limit_mwh_per_interval"
        power_key = f"project_poi_{direction}_limit_MW"
        dataset[key] = (
            float(bess[power_key]) * int(settings["operation_granularity_in_minutes"]) / 60
            if power_key in bess else float(settings[key])
        )
    if settings["prediction_signal_transform"] == 2 and len(dataset):

        per_day = int(24 * 60 / settings["operation_granularity_in_minutes"])
        day_start = start // per_day * per_day
        day_stop = ((stop + per_day - 1) // per_day) * per_day
        daily_prices = inputs["price_predicted"][price_column].iloc[day_start:day_stop].reset_index(drop=True)
        dataset["BESS_instruction"] = _binary_instruction(
            daily_prices,
            float(bess["BESS_Duration_h"]),
            int(settings["operation_granularity_in_minutes"]),
        ).iloc[start - day_start:stop - day_start].to_numpy()
    else:
        dataset["BESS_instruction"] = 0
    dataset["Generation_exportable"] = np.clip(
        dataset["Generation"] - dataset["project_poi_export_limit_mwh_per_interval"],
        a_min=0,
        a_max=None,
    )
    label = f"price={price_column}|generation={generation_column}|bess={bess_index}"
    return (
        dataset,
        float(bess["BESS_MWh"]),
        float(bess["BESS_MWh_per_interval"]),
        label,
        bess,
        price_column,
    )

def select_price_vintage(inputs: dict, price_column: str, dates: pd.Series) -> np.ndarray:

    vintages = inputs.get("price_vintages")
    if vintages is None:
        return inputs["price_predicted"].set_index("Date").loc[pd.to_datetime(dates), price_column].to_numpy()
    decision_time = pd.Timestamp(dates.iloc[0])

    cached = inputs.get('_vintage_origins')
    if cached is None or cached[0] is not vintages:
        cached = (vintages, vintages.index.get_level_values('forecast_origin').unique().sort_values())
        inputs['_vintage_origins'] = cached
    origins = cached[1]
    position = origins.searchsorted(decision_time, side="right") - 1
    if position < 0:
        raise ValueError(f"No price forecast available by decision time {decision_time}.")
    origin = origins[position]
    vintage = vintages.xs(origin, level="forecast_origin")[price_column]
    requested_dates = pd.DatetimeIndex(pd.to_datetime(dates))
    aligned = vintage.reindex(requested_dates)
    if aligned.isna().any():
        missing = requested_dates[aligned.isna()][:5].tolist()
        raise ValueError(f"Forecast vintage {origin} does not cover optimizer dates {missing}.")
    return aligned.to_numpy()
