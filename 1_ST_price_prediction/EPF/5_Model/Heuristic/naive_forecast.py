import numpy as np
import pandas as pd

def previous_day_forecasts(spot_price, forecast_origins, *, horizon_count=96,
                           horizon_minutes=30, observation_minutes=5):

    if (horizon_count < 1 or horizon_minutes <= 0 or observation_minutes <= 0
            or 1440 % horizon_minutes or horizon_minutes % observation_minutes):
        raise ValueError("Intervals must divide a day and the target interval exactly")
    index = spot_price.index
    if not isinstance(index, pd.DatetimeIndex) or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Spot prices need a sorted, unique DatetimeIndex")
    if len(index) > 1 and np.any(np.diff(index.as_unit("ns").asi8) % pd.Timedelta(minutes=observation_minutes).value):
        raise ValueError("Spot timestamps must lie on the observation cadence")
    origins = pd.DatetimeIndex(forecast_origins, name="forecast_origin")
    if not origins.is_unique or not origins.is_monotonic_increasing:
        raise ValueError("Forecast origins must be sorted and unique")
    observations_per_target = horizon_minutes // observation_minutes
    observed = spot_price.rolling(
        pd.Timedelta(minutes=horizon_minutes), min_periods=observations_per_target,
        closed="right",
    ).mean()
    slots_per_day = 1440 // horizon_minutes
    matrix = np.empty((len(origins), horizon_count), dtype=np.float32)
    for column in range(min(slots_per_day, horizon_count)):
        historical_end = origins - pd.Timedelta(days=1) + pd.Timedelta(minutes=(column + 1) * horizon_minutes)
        matrix[:, column] = observed.reindex(historical_end).to_numpy(dtype=np.float32)
    for column in range(slots_per_day, horizon_count):
        matrix[:, column] = matrix[:, column % slots_per_day]
    return pd.DataFrame(matrix, index=origins,
                        columns=[f"predicted_h{h}" for h in range(1, horizon_count + 1)])
