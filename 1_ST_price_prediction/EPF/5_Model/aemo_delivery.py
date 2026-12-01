import re
import numpy as np
import pandas as pd

def align_aemo_targets(native, origins, region, horizon_count, horizon_minutes,
                       observation_minutes=5, native_minutes=30):

    origins = pd.DatetimeIndex(origins)
    if not native.index.equals(origins):
        raise ValueError('Native rows must match the forecast origins exactly.')
    if horizon_minutes <= 0 or horizon_minutes % observation_minutes or native_minutes % observation_minutes:
        raise ValueError('Target and native intervals must align to observation minutes.')
    if not (origins.floor(f'{observation_minutes}min') == origins).all():
        raise ValueError('Forecast origins must align to the observation grid.')
    mapping = {}
    for name in native:
        match = re.fullmatch(rf'predispatch_rrp_{re.escape(region)}_h(\d+)', name)
        if match:
            mapping[int(match[1])] = name
    output = np.full((len(origins), horizon_count), np.nan, dtype='float32')
    if not mapping:
        return output
    values = np.full((len(origins), max(mapping)), np.nan, dtype='float32')
    for h, name in mapping.items():
        values[:, h - 1] = native[name].to_numpy()
    offset = ((origins - origins.floor(f'{native_minutes}min')).total_seconds() / 60).to_numpy().astype(int)
    rows = np.arange(len(origins))[:, None]
    lead_starts = np.arange(horizon_count) * horizon_minutes
    components = []
    for step in range(observation_minutes, horizon_minutes + 1, observation_minutes):
        native_index = (offset[:, None] + lead_starts + step + native_minutes - 1) // native_minutes - 1
        supported = native_index < values.shape[1]
        components.append(np.where(supported, values[rows, np.minimum(native_index, values.shape[1] - 1)], np.nan))
    return np.mean(components, axis=0, dtype='float32')
