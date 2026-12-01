from pathlib import Path
import ast
import hashlib
import importlib.metadata
import json
import os
import shutil
import sys
import tempfile

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from EPF.progress import tqdm
from EPF.run_storage import atomic_text

VERSION = 1
OBJECTIVES = ('normal', 'arcsinh', 'spikes', 'dips')

def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def parquet_digest(path, windows, columns=None):

    schema = pq.read_schema(path)
    index_names = (schema.pandas_metadata or {}).get('index_columns', [])
    if len(index_names) != 1 or not isinstance(index_names[0], str):
        raise ValueError(f'Expected a saved timestamp index in {path}')
    index = index_names[0]
    columns = list(columns) if columns is not None else [n for n in schema.names if n != index]
    predicate = None
    for start, end in windows:
        term = (ds.field(index) >= pd.Timestamp(start)) & (ds.field(index) < pd.Timestamp(end))
        predicate = term if predicate is None else predicate | term
    scanner = ds.dataset(path, format='parquet').scanner(columns=columns+[index], filter=predicate,
        batch_size=10_000, batch_readahead=1, fragment_readahead=1)
    digest = hashlib.sha256(json.dumps([(n, str(schema.field(n).type)) for n in columns+[index]]).encode())
    rows = 0
    for batch in scanner.to_batches():
        frame = batch.to_pandas()

        digest.update(pd.util.hash_pandas_object(frame, index=True, categorize=False).to_numpy().tobytes())
        rows += len(frame)
    return {'sha256': digest.hexdigest(), 'rows': rows}

def code_digest(root, components):
    paths = set(root / p for p in components)
    paths.update((root/'EPF').glob('*.py'))
    paths.discard(root/'EPF/variables.py')  
    paths.update((root/'EPF/4_Features_select').glob('*.py'))
    paths.update((root/'EPF/5_Model').glob('*.py'))
    paths.add(root/'EPF/2_Features_build/target_features.py')
    digest = hashlib.sha256()
    for path in sorted(paths):
        source = path.read_text()
        if path.suffix == '.ipynb':
            source = '\n'.join(''.join(c['source']) for c in json.loads(source)['cells'] if c['cell_type']=='code')
        canonical = ast.dump(ast.parse(source), include_attributes=False)
        digest.update(str(path.relative_to(root)).encode()+canonical.encode())

    variable_functions = [n for n in ast.parse((root/'EPF/variables.py').read_text()).body
                          if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    digest.update(ast.dump(ast.Module(body=variable_functions, type_ignores=[])).encode())
    return digest.hexdigest()

def dependency_key(stage, v, components):
    if stage not in ('selection', 'models'):
        raise ValueError(stage)
    root = v.CWD.parent
    common = ['TARGET_REGION', 'HORIZON_LENGTH_IN_HOURS', 'HORIZON_GRANULARITY_IN_MINUTES',
              'FEATURE_GRANULARITY_IN_MINUTES', 'PRICE_TRANSFORM_SCALE', 'SPIKE_THRESHOLD', 'DIP_THRESHOLD']
    if stage == 'selection':
        fields = common + ['FEATURE_SELECTION_START_DATE','FEATURE_SELECTION_END_DATE',
                           'FEATURE_SELECTION_SUBSAMPLE_AMOUNT','FEATURES_UNIQUE_RANKED_LIMIT']

        windows = [(v.FEATURE_SELECTION_START_DATE, v.FEATURE_SELECTION_END_DATE)]
        columns = None
        extras = {}
    else:
        fields = common + ['TRAIN_START','TRAIN_END','VALID_START','TEST_START']
        windows = [(v.TRAIN_START,v.TRAIN_END),(v.VALID_START,v.TEST_START)]
        masks = [v.SELECTED_FEATURES_DIR/f'FEATURES_OPTIMAL_AMOUNT_{o}.parquet' for o in OBJECTIVES]
        columns = set()
        for path in masks:
            frame = pd.read_parquet(path)
            columns.update(frame.loc[frame.filter(regex=r'^h\d+$').any(axis=1),'feature'])
        columns = sorted(columns)
        extras = {'masks': {p.name:file_digest(p) for p in masks},
                  'hyperparameters':file_digest(v.HYPERPARAMETERS_PATH)}
    config = {k: str(getattr(v,k)) for k in fields}
    inputs = {}
    for name, path, cols in [('features',v.FEATURES_DATASET_PATH,columns),('targets',v.AGG_TARGET_DATASET_PATH,None)]:
        print(f'Checking {stage} reuse: {name} within the required dates', flush=True)
        inputs[name] = parquet_digest(path, windows, cols)
    packages = {p: importlib.metadata.version(p) for p in ('numpy','pandas','pyarrow','lightgbm','scikit-learn','scipy','holidays','joblib')}
    details = dict(version=VERSION, stage=stage, config=config, inputs=inputs, extras=extras,
                   code=code_digest(root,components), components=list(components), packages=packages,
                   python=list(sys.version_info[:3]))
    key = hashlib.sha256(json.dumps(details,sort_keys=True).encode()).hexdigest()
    return key, details

def output_paths(stage, v):
    if stage == 'selection':
        return sorted(p for p in v.SELECTED_FEATURES_DIR.rglob('*') if p.is_file()
                      and 'reports' not in p.relative_to(v.SELECTED_FEATURES_DIR).parts
                      and p.name != 'feature_importance_runs.json'
                      and not any(x in p.name for x in ('.tmp', '.lock')))
    return sorted(p for folder in (v.DERIVED_TARGETS_DIR,v.TRAINED_MODELS_PATH,v.HOLISTIC_MODEL_DIR)
                  for p in folder.rglob('*') if p.is_file() and '.tmp' not in p.name)

def cache_directory(v):
    return v.RUNS_DIR / '_artifact_cache'

def publish(stage, v, key, details):
    paths = output_paths(stage,v)
    if not paths:
        raise ValueError(f'Cannot cache an empty {stage} stage')
    files = {}
    for path in tqdm(paths, desc=f'Indexing completed {stage}', unit='file', leave=False):
        files[str(path.relative_to(v.RUN_DIR))] = {'size':path.stat().st_size,'sha256':file_digest(path)}
    manifest = dict(version=VERSION, stage=stage, key=key, dependencies=details,
                    source_run=v.RUN_ID, files=files)
    destination=cache_directory(v)/stage/f'{key}.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    atomic_text(destination,json.dumps(manifest,indent=2)+'\n')

def restore(stage, v, key):
    path = cache_directory(v)/stage/f'{key}.json'
    if not path.exists():
        return None
    try:
        manifest=json.loads(path.read_text())
        if manifest['version']!=VERSION or manifest['key']!=key or manifest['stage']!=stage:
            return None
        source_id=manifest['source_run']
        if Path(source_id).name != source_id:
            return None
        source=v.RUNS_DIR/source_id
        files=manifest['files']
        if not files:
            return None
        for name, record in tqdm(files.items(),desc=f'Verifying saved {stage}',unit='file',leave=False):
            relative=Path(name)
            allowed = (relative.parts[:1]==('selection',) if stage=='selection'
                       else relative.parts[:2] in [('model','1_derived_targets'),('model','3_trained_models'),('model','4_combine_models')])
            if relative.is_absolute() or '..' in relative.parts or not allowed:
                return None
            item=source/relative
            if not item.is_file() or item.stat().st_size!=record['size'] or file_digest(item)!=record['sha256']:
                print(f'Cached {stage} changed or is incomplete; recomputing.',flush=True)
                return None
        if source.resolve()!=v.RUN_DIR.resolve():
            v.RUN_DIR.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=f'.restore_{stage}_',dir=v.RUN_DIR) as folder:
                staging=Path(folder)

                for name in tqdm(files,desc=f'Restoring {stage}',unit='file',leave=False):
                    destination=staging/name
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(source/name,destination)
                    if file_digest(destination)!=files[name]['sha256']:
                        raise OSError(f'Input changed during cache copy: {name}')
                for name in files:
                    destination=v.RUN_DIR/name
                    destination.parent.mkdir(parents=True,exist_ok=True)
                    os.replace(staging/name,destination)
        print(f'REUSE {stage}: verified matching inputs and method from {source_id}',flush=True)
        return source_id
    except (OSError,ValueError,KeyError,TypeError):

        return None
