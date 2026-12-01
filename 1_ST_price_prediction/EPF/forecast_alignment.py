import numpy as np
import pandas as pd

def align_forecasts(rows, origins, *, run_col, interval_col, entity_col,
                    value_cols, forecast_type, horizons=78):

    origins = pd.DatetimeIndex(origins, name='Date')
    if origins.has_duplicates or not origins.is_monotonic_increasing:
        raise ValueError('Forecast origins must be unique and sorted')
    data = rows.copy()
    data[run_col] = pd.to_datetime(data[run_col], format='mixed')
    data[interval_col] = pd.to_datetime(data[interval_col], format='mixed')
    data = data.dropna(subset=[run_col, interval_col, entity_col])
    for name in value_cols:
        data[name] = pd.to_numeric(data[name], errors='coerce').astype('float32')
    keys = [entity_col, interval_col, run_col]
    if '_scenario_priority' in data:

        if '_nominal_run' in data:
            newest = data.groupby(keys)['_nominal_run'].transform('max')
            data = data[data['_nominal_run'].eq(newest)]
        preferred = data.groupby(keys)['_scenario_priority'].transform('max')
        data = data[data['_scenario_priority'].eq(preferred)].copy()
        data['LOR_RUN'] = data['_scenario_priority'].eq(1).astype('float32')
        value_cols = list(dict.fromkeys([*value_cols, 'LOR_RUN']))

    data = data.drop_duplicates(keys + value_cols)
    if data.duplicated(keys).any():
        raise ValueError('Conflicting forecasts at one entity/delivery/publication key')
    hs = np.arange(1, horizons + 1)
    query = pd.DataFrame({
        '_origin': np.repeat(origins.to_numpy(), horizons),
        '_h': np.tile(hs, len(origins)),
        interval_col: (np.repeat(origins.floor('30min').to_numpy(), horizons)
                       + np.tile(hs, len(origins)) * np.timedelta64(30, 'm')),
    })
    frames = []
    for entity, group in data.groupby(entity_col, sort=True):
        matched = pd.merge_asof(query, group.drop(columns=entity_col).sort_values(run_col),
                                left_on='_origin', right_on=run_col,
                                by=interval_col, direction='backward')
        suffix = str(entity)[:-1].lower() if entity_col == 'REGIONID' else str(entity).lower().replace('-', '_')
        for value in value_cols:
            pivot = matched.pivot(index='_origin', columns='_h', values=value).reindex(origins)
            pivot.columns = [f'{forecast_type.lower()}_{value.lower()}_{suffix}_h{h}' for h in hs]
            frames.append(pivot)
    result = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=origins)
    result.index.name = 'Date'
    return result
