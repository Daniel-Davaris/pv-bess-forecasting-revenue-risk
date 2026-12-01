from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_definitions import raw_formula, trace_function
from EPF import variables
from EPF.runtime import peek_parquet
from EPF.run_storage import ensure_run, file_lock, atomic_text
from EPF.feature_cache import notebook_code
import holidays
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OBJECTIVES = ('normal', 'arcsinh', 'spikes', 'dips')
KEYS = ['Feature source', 'Feature function', 'Feature formula']
SOURCES = {
    '1_dispatch_price': ('Dispatch price', '1_dispatch_price'),
    '2_dispatch_region_sum': ('Dispatch region sum', '2_dispatch_region_sum'),
    '3_generation_fuel': ('Generation fuel', '3_generation_fuel'),
    '4_STTM_DWGM': ('STTM / DWGM gas', '4_STTM_DWGM'),
    '5_weather': ('Weather', '5_weather'),
    '6_1_predispatch_price': ('Predispatch price', '6_1_predispatch_price'),
    '6_2_predispatch_region_sum': ('Predispatch region sum', '6_2_predispatch_regionsum'),
    '6_3_predispatch_interconnector': ('Predispatch interconnector', '6_3_predispatch_interconnectorsoln'),
    '7_pdpasa_region_solution': ('PDPASA region solution', '7_1_pdpasa_regionsolution'),
    '10_cross_source': ('Cross source', None),
}
LEGACY_METHOD = (
    'For each objective and horizon, divide each column gain by total candidate gain; '
    'sum shares across columns produced by the same function, then average equally '
    'across all horizons and all four objectives. Rank descending (1 = most important; '
    'ties share the minimum rank). Uses all ranked candidates before deduplication '
    'and the optimal-feature cap. Functions with no ranked columns are blank. '
    'Zero-gain horizons contribute zero. Larger function families can accumulate more gain.'
)
METHOD = (
    'For each objective and horizon, divide each column gain by total candidate gain; '
    'sum shares across variants of each code-defined feature formula within its source/function, '
    'then average equally across all horizons and all four objectives. '
    'Rank descending (1 = most important; ties share the minimum rank). '
    'Uses all ranked candidates before deduplication and the optimal-feature cap. '
    'Formulas with no ranked columns are blank. Zero-gain horizons contribute zero. '
    'Larger formula families can accumulate more gain.'
)

def data_columns(path):
    schema = pq.read_schema(path)
    indices = (schema.pandas_metadata or {}).get('index_columns', [])
    return [c for c in schema.names if c not in indices]

def build_catalog():

    feature_dir = variables.CWD / '2_Features_build'
    samples = {stem: peek_parquet(variables.CWD / f'1_Dataset/Processed_data/{raw}.parquet', 64)
               for stem, (_, raw) in SOURCES.items() if raw}
    cross = samples['1_dispatch_price']
    for stem in ('2_dispatch_region_sum', '3_generation_fuel', '4_STTM_DWGM', '5_weather', '6_1_predispatch_price'):
        cross = cross.join(samples[stem], how='left')
    samples['10_cross_source'] = cross
    mapping, catalog = {}, {}

    for stem in sorted(SOURCES):
        label, _ = SOURCES[stem]
        source_number = re.match(r"(\d+(?:_\d+)?)_", stem).group(1).replace("_", ".")
        source_label = f"{source_number} · {label}"
        path = feature_dir / f'{stem}.ipynb'
        source = notebook_code(path)
        tree = ast.parse(source)
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) or
                 (isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets))]
        namespace = dict(np=np, pd=pd, re=re, holidays=holidays, variables=variables,
                         REGION=variables.REGION, ALL_REGIONS=variables.ALL_REGIONS,
                         OTHER_REGIONS=variables.OTHER_REGIONS, CITY=variables.CITY,
                         ALL_CITIES=variables.ALL_CITIES, OTHER_CITIES=variables.OTHER_CITIES,
                         df_core_columns=samples[stem].columns)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
        local = {}
        for node in nodes:
            if not isinstance(node, ast.FunctionDef) or not node.name.startswith('_add_'):
                continue
            output, formulas, definitions = trace_function(node, namespace, samples[stem], str(path))
            if not isinstance(output, pd.DataFrame):
                raise TypeError(f'{stem}:{node.name} did not return a DataFrame')
            for col in output.columns:
                local[col] = (node.name, formulas[col])
            for formula, definition in definitions.items():
                key = (source_label, node.name, formula)
                catalog[key] = dict(zip(KEYS, key)) | {
                    'Feature definition': definition,
                    'Notebook': str(path.relative_to(ROOT)),
                    'Description': ast.get_docstring(node) or node.name.removeprefix('_add_').replace('_', ' '),
                    'Code': ast.unparse(node),
                    'Code SHA256': hashlib.sha256(ast.unparse(node).encode()).hexdigest(),
                }
        raw_function = {'1_dispatch_price': '_dispatch_price', '2_dispatch_region_sum': '_dispatch_region_sum',
                        '3_generation_fuel': '_generation_fuel', '4_STTM_DWGM': '_STTM_DWGM',
                        '5_weather': '_weather'}.get(stem, '_nemseer_pull')
        raw_name = f'{raw_function} (retained source columns)'
        for col in data_columns(variables.FEATURE_DATA_DIR / f'{stem}.parquet'):
            if col in local:
                function, formula = local[col]
            elif col in samples[stem].columns:
                function = raw_name
                formula = raw_formula(col)
                key = (source_label, function, formula)
                catalog[key] = dict(zip(KEYS, key)) | {
                    'Feature definition': f'Retained source measurement: {formula}; no feature transform.',
                    'Notebook': f'EPF/1_Dataset/datasources.py::{raw_function}',
                    'Description': 'Source columns retained from the datasource input; no _add_ feature transform.',
                    'Code SHA256': hashlib.sha256((variables.CWD / '1_Dataset/datasources.py').read_bytes()).hexdigest(),
                }
            else:
                raise ValueError(f'Unmapped feature {stem}:{col}; current code and cached export differ')
            mapping.setdefault(col, dict(zip(KEYS, (source_label, function, formula))) | {'Column': col})
    return mapping, list(catalog.values())

def aggregate_gains(gains_by_objective, mapping):
    scores = []
    reference = None
    for objective, gains in gains_by_objective.items():
        if gains.index.has_duplicates or gains.columns.has_duplicates or gains.empty:
            raise ValueError(f'{objective}: duplicate names or empty gains')
        if reference is None:
            reference = (set(gains.index), set(gains.columns))
        if reference != (set(gains.index), set(gains.columns)):
            raise ValueError('Ranking objectives have different feature/horizon sets')
        if not np.isfinite(gains.to_numpy()).all() or (gains.to_numpy() < 0).any():
            raise ValueError(f'{objective}: gains must be finite and nonnegative')
        absent = set(gains.index) - set(mapping)
        if absent:
            raise ValueError(f'Unmapped ranked columns: {sorted(absent)[:10]}')
        shares = gains.div(gains.sum(axis=0).replace(0, np.nan), axis=1).fillna(0)
        shares.index = pd.MultiIndex.from_tuples(
            [tuple(mapping[col][key] for key in KEYS) for col in gains.index], names=KEYS)
        scores.append(shares.groupby(level=KEYS).sum().mean(axis=1).rename(objective))
    detail = pd.concat(scores, axis=1)
    detail['Importance'] = detail.mean(axis=1)
    detail['Rank'] = detail.Importance.rank(ascending=False, method='min').astype(int)
    return detail.reset_index()

def label_for(start, end, region):
    yearly = all((d.month, d.day, d.hour, d.minute, d.second) == (1, 1, 0, 0, 0) for d in (start, end))
    if yearly:
        return f'{start:%Y}-{end:%Y} ({region.upper()})'
    midnight = all(d == d.normalize() for d in (start, end))
    start_label = start.strftime('%Y-%m-%d') if midnight else start.isoformat()
    end_label = end.strftime('%Y-%m-%d') if midnight else end.isoformat()
    return f'{start_label} to {end_label} ({region.upper()})'

def load_selection(gains_by_objective, mapping, directory):

    selected_formulas = set()
    details = {}
    for objective, gains in gains_by_objective.items():
        path = directory / f'FEATURES_OPTIMAL_AMOUNT_{objective}.parquet'
        ranking_path = directory / f'features_ranked_values_{objective}.csv'
        if not path.exists() or (ranking_path.exists() and path.stat().st_mtime_ns < ranking_path.stat().st_mtime_ns):
            details[objective] = {'status': 'Pending', 'reason': 'Missing or older than current ranking'}
            continue
        payload = path.read_bytes()
        frame = pd.read_parquet(BytesIO(payload))
        horizons = [name.removeprefix('target_') for name in gains.columns]
        if 'feature' not in frame or frame.feature.duplicated().any():
            raise ValueError(f'{objective}: selection must contain unique feature names')
        if set(frame.columns) != {'feature', *horizons}:
            raise ValueError(f'{objective}: selection horizons differ from ranking')
        if set(frame.feature) - set(gains.index):
            raise ValueError(f'{objective}: selected-feature candidates differ from ranking')
        mask = frame[horizons]
        if mask.isna().any().any() or not all(pd.api.types.is_bool_dtype(dtype) for dtype in mask.dtypes):
            raise ValueError(f'{objective}: selection masks must be non-null booleans')
        chosen = frame.loc[mask.any(axis=1), 'feature']
        for column in chosen:
            selected_formulas.add(tuple(mapping[column][key] for key in KEYS))
        details[objective] = {'status': 'Complete', 'selected_columns': len(chosen),
                              'sha256': hashlib.sha256(payload).hexdigest()}
    complete = all(item['status'] == 'Complete' for item in details.values())
    return selected_formulas, complete, details

def upsert(history, run):

    history['latest_label'] = run['label']
    runs = history.setdefault('runs', [])
    for index, previous in enumerate(runs):
        if previous['label'] == run['label']:
            runs[index] = run
            return
    runs.append(run)

def wide_tables(history):
    ranks, shares = None, None
    for run in history['runs']:
        current = pd.DataFrame(run['rows']).set_index(KEYS)
        rank = current[['Rank']].rename(columns={'Rank': run['label']})
        rank[f'{run["label"]} | Selected'] = current.get('Selected', 'Not recorded')
        rank[run['label']] = rank[run['label']].astype('Int64')
        share = current[['Importance']].rename(columns={'Importance': run['label']})
        ranks = rank if ranks is None else ranks.join(rank, how='outer')
        shares = share if shares is None else shares.join(share, how='outer')
    def source_order(key):
        source, function, formula = key
        number = re.match(r'^(\d+(?:\.\d+)*)', source)

        stage = tuple(map(int, number.group(1).split('.'))) if number else (float('inf'),)
        return stage, source, function, formula

    ordered = sorted(ranks.index, key=source_order)
    ranks = ranks.reindex(ordered).reset_index()
    return ranks, shares.reindex(ordered).reset_index()

def migrate_history(history):

    if history.get('method') == LEGACY_METHOD:
        history.setdefault('function_level_runs', []).extend(history.get('runs', []))
        history['function_level_method'] = LEGACY_METHOD
        history['runs'] = []
        history['method'] = METHOD
        history['version'] = 2
    if history.get('method') != METHOD:
        raise ValueError('Importance method changed; migrate run history before comparing ranks')
    return history

def write_outputs(history, output_dir):
    ranks, _ = wide_tables(history)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / 'feature_importance_by_run.csv'
    with tempfile.TemporaryDirectory(dir=output_dir) as directory:
        temporary = Path(directory) / csv_path.name
        ranks.to_csv(temporary, index=False)
        os.replace(temporary, csv_path)
    return (csv_path,)

def source_gain_shares(feature_gains, owners, source_order):

    gains = np.asarray(feature_gains, dtype=float)
    if not np.isfinite(gains).all() or (gains < 0).any():
        raise ValueError('Source attribution requires finite, nonnegative feature gains')
    if len(gains) != len(owners):
        raise ValueError('Each feature gain must have a source owner')
    total = float(gains.sum())
    if total == 0:
        return pd.Series(np.nan, index=source_order, dtype=float)
    return (pd.DataFrame({'source': owners, 'gain': gains}).groupby('source')['gain']
            .sum().reindex(source_order, fill_value=0.0).div(total))

def write_optimal_feature_counts(settings):

    output = settings.SELECTION_REPORT_DIR / 'optimal_feature_counts.csv'
    horizons = [f'h{h}' for h in range(1, settings.HORIZON_COUNT + 1)]
    labels = [f'{h} ({i * settings.HORIZON_GRANULARITY_IN_MINUTES / 60:g}h)'
              for i, h in enumerate(horizons, 1)]
    rows = []
    for objective in OBJECTIVES:
        path = settings.SELECTED_FEATURES_DIR / f'FEATURES_OPTIMAL_AMOUNT_{objective}.parquet'
        ranking = settings.SELECTED_FEATURES_DIR / f'features_ranked_values_{objective}.csv'
        if not path.exists() or (ranking.exists() and path.stat().st_mtime_ns < ranking.stat().st_mtime_ns):

            output.unlink(missing_ok=True)
            return None
        frame = pd.read_parquet(path)
        if set(frame.columns) != {'feature', *horizons} or frame.feature.duplicated().any():
            raise ValueError(f'{objective}: optimal-count report needs unique features and all configured horizons')
        mask = frame[horizons]
        if mask.isna().any().any() or not all(pd.api.types.is_bool_dtype(dtype) for dtype in mask.dtypes):
            raise ValueError(f'{objective}: optimal-count report needs non-null boolean masks')
        rows.append([objective, *mask.sum(axis=0).astype('int64').tolist()])
    counts = pd.DataFrame(rows, columns=['Target type', *labels])
    atomic_text(output, counts.to_csv(index=False))
    return output

def export_report():
    ensure_run(variables)
    directory = variables.CWD / '4_Features_select'
    start, end, region = variables.FEATURE_SELECTION_START_DATE, variables.FEATURE_SELECTION_END_DATE, variables.TARGET_REGION
    index = pd.read_parquet(variables.FEATURES_DATASET_FOR_SELECTION_PATH, columns=[]).index
    if not len(index) or index.min() < start or index.max() >= end:
        raise ValueError('Selection dataset does not match the configured date window; rerun 0_prep and ranking')
    gains, hashes = {}, {}
    for objective in OBJECTIVES:
        path = variables.SELECTED_FEATURES_DIR / f'features_ranked_values_{objective}.csv'
        payload = path.read_bytes()
        hashes[objective] = hashlib.sha256(payload).hexdigest()
        gains[objective] = pd.read_csv(BytesIO(payload), index_col=0)
        if set(gains[objective].columns) != {f'target_h{h}' for h in range(1, variables.HORIZON_COUNT+1)}:
            raise ValueError(f'{objective}: cached horizons differ from the current configuration')
    if set(gains['normal'].index) != set(data_columns(variables.FEATURES_DATASET_FOR_SELECTION_PATH)):
        raise ValueError('Cached ranking columns differ from the selection dataset')
    mapping, catalog = build_catalog()
    summary = aggregate_gains(gains, mapping)
    rows = pd.DataFrame(catalog)[KEYS].drop_duplicates().merge(summary, on=KEYS, how='left')
    selected, selection_complete, selection_details = load_selection(gains, mapping, variables.SELECTED_FEATURES_DIR)
    rows['Selected'] = [
        'Yes' if tuple(row) in selected else ('No' if selection_complete else 'Pending')
        for row in rows[KEYS].itertuples(index=False, name=None)
    ]
    records = json.loads(rows.to_json(orient='records', double_precision=15))
    run = {'label': label_for(start, end, region), 'rows': records, 'catalog': catalog,
           'mapping': [mapping[col] for col in gains['normal'].index],
           'metadata': {'Start (inclusive)': str(start.date()), 'End (exclusive)': str(end.date()), 'Region': region.upper(),
                        'Observed first row': str(index.min()), 'Observed last row': str(index.max()),
                        'Selection rows': len(index), 'Configured sample rows': variables.FEATURE_SELECTION_SUBSAMPLE_AMOUNT,
                        'Horizons': variables.HORIZON_COUNT, 'Objectives': ', '.join(OBJECTIVES),
                        'Exported UTC': datetime.now(timezone.utc).isoformat(),
                        'Ranking SHA256': json.dumps(hashes, sort_keys=True),
                        'Optimal selection': json.dumps(selection_details, sort_keys=True),
                        'Selected meaning': 'Yes: at least one variant of this formula selected in any horizon/objective by 3_find_optimal. No: none selected across all completed objectives. Pending: missing or stale optimal outputs. Older run snapshots without masks: Not recorded.',
                        'Provenance': 'Existing gain files; date and region from ranking configuration, checked against selection index/schema.'}}
    run['metadata']['Run ID'] = variables.RUN_ID
    history_path = variables.FEATURE_IMPORTANCE_HISTORY_PATH
    with file_lock(history_path.with_suffix('.lock')):
        legacy = directory / 'Selected_features' / 'feature_importance_runs.json'
        source = history_path if history_path.exists() else legacy
        history = json.loads(source.read_text()) if source.exists() else {'version': 2, 'method': METHOD, 'runs': []}
        history = migrate_history(history)
        upsert(history, run)
        atomic_text(history_path, json.dumps(history, indent=2, allow_nan=False) + '\n')
        paths = write_outputs(history, directory)
    snapshot = {'version': 2, 'method': METHOD, 'runs': [run]}
    atomic_text(variables.SELECTED_FEATURES_DIR / 'feature_importance_runs.json',
                json.dumps(snapshot, indent=2, allow_nan=False) + '\n')
    write_outputs(snapshot, variables.SELECTION_REPORT_DIR)
    counts_path = write_optimal_feature_counts(variables)
    if counts_path is not None:
        paths = (*paths, counts_path)
    print(f'Exported {len(rows)} formula/source rows for {run["label"]}; {len(history["runs"])} run column(s).')
    for path in paths:
        print(path)
    return paths

if __name__ == '__main__':
    export_report()
