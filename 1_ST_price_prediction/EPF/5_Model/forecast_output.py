from __future__ import annotations

from pathlib import Path
import os
import re
import shutil
import tempfile

import pandas as pd

def read_forecast_archive(
    path: Path | str,
    *,
    column_prefix: str | None = None,
    horizon_count: int = 96,
) -> pd.DataFrame:

    path = Path(path)
    expected = (
        [f"{column_prefix}_h{h}" for h in range(1, horizon_count + 1)]
        if column_prefix is not None else None
    )
    if path.suffix.lower() == ".parquet":
        forecasts = pd.read_parquet(path, columns=expected)
    else:
        if expected is None:
            forecasts = pd.read_csv(path)
        else:
            selected = set(expected) | {"forecast_origin", "date", "Date"}
            forecasts = pd.read_csv(path, usecols=lambda column: column in selected)

    for name in ("forecast_origin", "date", "Date"):
        if name in forecasts.columns:
            forecasts = forecasts.set_index(name)
            break
    forecasts.index = pd.to_datetime(forecasts.index)
    forecasts.index.name = "forecast_origin"
    return forecasts.sort_index()

def optimizer_price_series(
    forecasts: pd.DataFrame,
    *,
    column_prefix: str,
    region: str,
    horizon_count: int = 96,
    horizon_minutes: int = 30,
    forecast_cadence: str | pd.Timedelta = "48h",
    overlap: str = "latest_origin",
    anchor: str | pd.Timestamp | None = None,
) -> pd.DataFrame:

    if forecasts.empty:
        raise ValueError("The forecast archive is empty.")

    work = forecasts.copy()
    work.index = pd.to_datetime(work.index)
    work = work.sort_index()
    expected = [f"{column_prefix}_h{h}" for h in range(1, horizon_count + 1)]
    missing = [column for column in expected if column not in work]
    if missing:
        raise KeyError(f"Forecast archive is missing {len(missing)} columns: {missing[:5]}")

    cadence = pd.Timedelta(forecast_cadence)
    if cadence <= pd.Timedelta(0):
        raise ValueError("forecast_cadence must be positive.")
    anchor_time = pd.Timestamp(anchor) if anchor is not None else work.index[0]
    elapsed = work.index - anchor_time
    selected = work.loc[(elapsed % cadence) == pd.Timedelta(0), expected]
    if selected.empty:
        raise ValueError("No saved forecast origins match the requested cadence and anchor.")

    step = pd.Timedelta(minutes=horizon_minutes)
    pieces = []
    for horizon, column in enumerate(expected, start=1):
        pieces.append(pd.DataFrame({
            "Date": selected.index + (horizon - 1) * step,
            "forecast_origin": selected.index,
            "Predicted_price": selected[column].to_numpy(),
        }))
    candidates = pd.concat(pieces, ignore_index=True).dropna(subset=["Predicted_price"])

    if overlap == "mean":
        collapsed = candidates.groupby("Date", as_index=False)["Predicted_price"].mean()
    elif overlap in {"latest_origin", "earliest_origin"}:
        candidates = candidates.sort_values(["Date", "forecast_origin"])
        keep = "last" if overlap == "latest_origin" else "first"
        collapsed = candidates.drop_duplicates("Date", keep=keep)[["Date", "Predicted_price"]]
    else:
        raise ValueError("overlap must be 'latest_origin', 'earliest_origin', or 'mean'.")

    output = collapsed.rename(columns={"Predicted_price": f"{region.lower()}_price"})
    return output.sort_values("Date").reset_index(drop=True)

def optimizer_price_vintages(
    forecasts: pd.DataFrame,
    *,
    column_prefix: str,
    region: str,
    horizon_count: int = 96,
    horizon_minutes: int = 30,
    forecast_cadence: str | pd.Timedelta = "24h",
    anchor: str | pd.Timestamp | None = None,
) -> pd.DataFrame:

    if forecasts.empty:
        raise ValueError("The forecast archive is empty.")

    work = forecasts.copy()
    work.index = pd.to_datetime(work.index)
    work = work.sort_index()
    expected = [f"{column_prefix}_h{h}" for h in range(1, horizon_count + 1)]
    missing = [column for column in expected if column not in work]
    if missing:
        raise KeyError(f"Forecast archive is missing {len(missing)} columns: {missing[:5]}")

    cadence = pd.Timedelta(forecast_cadence)
    if cadence <= pd.Timedelta(0):
        raise ValueError("forecast_cadence must be positive.")
    anchor_time = pd.Timestamp(anchor) if anchor is not None else work.index[0]
    selected = work.loc[((work.index - anchor_time) % cadence) == pd.Timedelta(0), expected]
    if selected.empty:
        raise ValueError("No saved forecast origins match the requested cadence and anchor.")

    step = pd.Timedelta(minutes=horizon_minutes)
    pieces = []
    for horizon, column in enumerate(expected, start=1):
        pieces.append(pd.DataFrame({
            "forecast_origin": selected.index,
            "Date": selected.index + (horizon - 1) * step,
            f"{region.lower()}_price": selected[column].to_numpy(),
        }))
    return (
        pd.concat(pieces, ignore_index=True)
        .dropna(subset=[f"{region.lower()}_price"])
        .sort_values(["forecast_origin", "Date"])
        .reset_index(drop=True)
    )

def write_optimizer_price_csv(
    forecasts: pd.DataFrame,
    output_path: Path | str,
    **selection,
) -> pd.DataFrame:

    output = optimizer_price_vintages(forecasts, **selection)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_csv(output, output_path)
    return output

def optimizer_price_filename(origins, *, region: str, method: str) -> str:

    dates = pd.DatetimeIndex(pd.to_datetime(origins))
    if dates.empty or dates.hasnans:
        raise ValueError("Forecast origins must be nonempty and valid.")
    region = region.upper()
    if not re.fullmatch(r"[A-Z0-9]+", region) or not re.fullmatch(r"[a-z0-9_]+", method):
        raise ValueError("Invalid region or method for the optimizer filename.")
    return f"A2_future_price_ST_predicted_{region}-{dates.min():%Y%m%d}_{dates.max():%Y%m%d}-{method}.csv"

def _atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

def export_optimizer_prices(forecasts, results_directory, raw_directory, *, method, **selection):

    output = optimizer_price_vintages(forecasts, **selection)
    filename = optimizer_price_filename(output["forecast_origin"], region=selection["region"], method=method)
    result = Path(results_directory) / filename
    _atomic_csv(output, result)
    raw = Path(raw_directory) / filename
    raw.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=raw.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        shutil.copyfile(result, temporary)
        os.replace(temporary, raw)
    finally:
        temporary.unlink(missing_ok=True)
    return result, raw
