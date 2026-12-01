from datetime import datetime
from pathlib import Path
import re
from tempfile import mkdtemp
from zoneinfo import ZoneInfo

import pandas as pd

def price_model(configuration):
    if configuration.get('price_foresight') == 'Perfect foresight':
        return 'Perfect foresight'
    filename = Path(str(configuration.get('forecast_file') or '')).name
    if filename.startswith('A2_future_price_ST_predicted_') and filename.endswith('.csv'):
        return filename.removesuffix('.csv').rsplit('-', 1)[-1]
    return str(configuration.get('forecast_method') or configuration.get('price_source') or 'model')

def create_run_directory(parent, inputs=None):

    inputs = inputs or {}
    configuration = inputs.get('configuration_snapshot', {})
    settings = inputs.get('settings', {})
    parts = [datetime.now(ZoneInfo('Australia/Sydney')).strftime('%Y%m%dT%H%M%S%z'),
             configuration.get('asset') or 'optimizer']
    if 'dataset' in inputs:
        from optimizer.dispatch_policy import report_offset
        dates = inputs['dataset']['Date'].iloc[report_offset(inputs):]
        if len(dates):
            parts.append(f'{pd.Timestamp(dates.iloc[0]):%Y%m%d}-{pd.Timestamp(dates.iloc[-1]):%Y%m%d}')
    parts += [settings.get('dispatch_policy') or configuration.get('dispatch_policy') or 'custom',
              price_model(configuration)]
    safe = [re.sub(r'[^A-Za-z0-9+-]+', '_', str(part)).strip('_')[:48] for part in parts]
    return Path(mkdtemp(prefix='run-' + '_'.join(safe) + '-', dir=parent))

def revenue_table(results, configuration=None):

    configuration = configuration or {}
    periods = sorted({(int(match[1]), int(match[2])) for column in results
                      if (match := re.fullmatch(r'energy_revenue_(\d{4})_Q([1-4])', column))})
    if not periods:
        raise ValueError('No quarterly energy revenue found in the scenario results.')
    years = sorted({year for year, _ in periods})
    columns = ['Model', 'Component']
    for year in years:
        columns.extend([f'{year} Q{q}' for y, q in periods if y == year])
        columns.append(f'{year} Annual')
    components = {'Energy': 'energy_revenue', 'LGC': 'lgc_revenue',
                  'DUOS': 'duos_charges', 'Net': 'net_merchant_revenue'}
    rows = []
    for _, scenario in results.iterrows():
        label = ' | '.join(str(value) for value in (
            configuration.get('asset'), price_model(configuration),
            configuration.get('dispatch_policy'), scenario['price_col_indexer'],
            f"{scenario['bess_duration_h']:g}h BESS") if value)
        for component, metric in components.items():
            row = {'Model': label, 'Component': component}
            for year in years:
                values = []
                for y, quarter in periods:
                    if y == year:
                        value = scenario.get(f'{metric}_{year}_Q{quarter}', float('nan'))
                        row[f'{year} Q{quarter}'] = value
                        values.append(value)
                row[f'{year} Annual'] = pd.Series(values).sum(min_count=1)
            rows.append(row)
    return pd.DataFrame(rows, columns=columns)
