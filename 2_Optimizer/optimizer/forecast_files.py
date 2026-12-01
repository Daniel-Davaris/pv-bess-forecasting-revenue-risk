from pathlib import Path
import re

import pandas as pd

FORECAST_METHODS = ("value_signal", "ml", "naive", "operating_protocol")
PREFIX = "A2_future_price_ST_predicted_"
PATTERN = re.compile(r"^A2_future_price_ST_predicted_([A-Z0-9]+)-(\d{8})_(\d{8})-([a-z0-9_]+)\.csv$")

def forecast_candidates(directory, region):
    return sorted(path for path in Path(directory).glob(f"{PREFIX}{region.upper()}-*.csv")
                  if path.is_file() and PATTERN.fullmatch(path.name))

def resolve_forecast_file(directory, region, start, end, method="value_signal", filename=""):

    first, last = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    if filename:

        match = PATTERN.fullmatch(filename)
        if not match:
            raise ValueError(f"Invalid A2 prediction filename: {filename!r}")
        selected_region, begin, finish, _ = match.groups()
        path = Path(directory) / filename
        if not path.is_file():
            raise FileNotFoundError(f"Selected A2 prediction file is missing: {path}")
        if selected_region != region.upper():
            raise ValueError(f"Selected A2 file is for {selected_region}, but the asset is in {region.upper()}.")
        begin, finish = pd.to_datetime(begin, format="%Y%m%d"), pd.to_datetime(finish, format="%Y%m%d")
        if begin > first or finish < last:
            raise ValueError(
                f"Selected A2 file {filename} does not cover {first:%Y-%m-%d} to {last:%Y-%m-%d} "
                "for the required simulation period. Daily commitment includes its preceding-deadline "
                "warm-up. Select a wider forecast file or adjust the dates."
            )
        return path
    matches = []
    for path in forecast_candidates(directory, region):
        _, begin, finish, label = PATTERN.fullmatch(path.name).groups()
        begin, finish = pd.to_datetime(begin, format="%Y%m%d"), pd.to_datetime(finish, format="%Y%m%d")
        if label == method and begin <= first and finish >= last:
            matches.append((finish - begin, path))
    if not matches:
        raise FileNotFoundError(
            f"No A2 forecast for {region.upper()}, {first:%Y-%m-%d} to {last:%Y-%m-%d}, "
            f"method {method!r} in {directory}. Run the prediction optimizer-export notebook."
        )
    matches.sort()
    if len(matches) > 1 and matches[0][0] == matches[1][0]:
        raise ValueError(f"Ambiguous A2 forecast ranges in {directory}: {[p.name for _, p in matches]}")
    return matches[0][1]
