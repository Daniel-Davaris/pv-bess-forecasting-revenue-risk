import numpy as np
import pandas as pd

def forward_price_targets(price, origins, horizons=96, interval_minutes=30,
                          observation_minutes=5):

    if price.index.has_duplicates or not price.index.is_monotonic_increasing:
        raise ValueError('Price timestamps must be sorted and unique')
    if interval_minutes % observation_minutes:
        raise ValueError('Target intervals must contain whole observations')
    grid = pd.date_range(price.index.min(), price.index.max(),
                         freq=f'{observation_minutes}min')
    size = interval_minutes // observation_minutes
    averages = price.reindex(grid).rolling(size, min_periods=size).mean()
    origins = pd.DatetimeIndex(origins)
    return pd.DataFrame({
        f'target_h{h}': averages.reindex(origins + pd.Timedelta(minutes=h*interval_minutes)).to_numpy()
        for h in range(1, horizons+1)
    }, index=origins, dtype=np.float32)

def available_before(index, boundary, horizon_hours):

    return pd.DatetimeIndex(index) + pd.Timedelta(hours=horizon_hours) < pd.Timestamp(boundary)

def purged_expanding_splits(index, n_splits=3, horizon_hours=48):

    from sklearn.model_selection import TimeSeriesSplit

    dates = pd.DatetimeIndex(index)
    if dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing:
        raise ValueError("Cross-validation timestamps must be valid, unique and sorted.")
    if horizon_hours <= 0:
        raise ValueError("The purge horizon must be positive.")
    folds = []
    for train, valid in TimeSeriesSplit(n_splits=n_splits).split(dates):
        train = train[available_before(dates[train], dates[valid[0]], horizon_hours)]
        if len(train) < 2:
            raise ValueError("Insufficient training history after the timestamp-based purge.")
        folds.append((np.asarray(train), np.asarray(valid)))
    return folds
