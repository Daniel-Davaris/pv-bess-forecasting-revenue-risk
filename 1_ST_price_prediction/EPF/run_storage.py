from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile

CONFIG_FIELDS = (
    'TARGET_REGION', 'PIPELINE_START_DATE', 'PIPELINE_END_DATE',
    'FEATURE_SELECTION_START_DATE', 'FEATURE_SELECTION_END_DATE',
    'TRAIN_START', 'TRAIN_END', 'VALID_START', 'TEST_START',
    'HORIZON_LENGTH_IN_HOURS', 'HORIZON_GRANULARITY_IN_MINUTES',
    'FEATURE_GRANULARITY_IN_MINUTES', 'FEATURE_SELECTION_SUBSAMPLE_AMOUNT',
    'FEATURES_UNIQUE_RANKED_LIMIT', 'PRICE_TRANSFORM_SCALE',
    'SPIKE_THRESHOLD', 'DIP_THRESHOLD', 'SOURCE_LOOKBACK_DAYS',
)

def configuration(values):
    return {key: value.isoformat() if hasattr(value, 'isoformat') else value
            for key in CONFIG_FIELDS for value in [values[key]]}

def run_id(config):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
    start = config['PIPELINE_START_DATE'][:10].replace('-', '')
    end = config['PIPELINE_END_DATE'][:10].replace('-', '')
    return f"{config['TARGET_REGION'].upper()}_{start}-{end}_{digest}"

def apply_saved_configuration(values):

    path = os.environ.get('EPF_RUN_CONFIG_PATH')
    if not path:
        return
    saved = json.loads(Path(path).read_text())
    config = saved.get('configuration', {})
    if set(config) != set(CONFIG_FIELDS):
        raise ValueError(f'Saved run configuration fields differ from this pipeline: {path}')
    identity = run_id(config)
    if saved.get('run_id') != identity or os.environ.get('EPF_EXPECTED_RUN_ID') != identity:
        raise ValueError(f'Saved configuration does not match the requested run: {path}')
    for key in CONFIG_FIELDS:
        value = config[key]

        values[key] = type(values[key])(value) if hasattr(values[key], 'isoformat') else value

@contextmanager
def file_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)

def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as handle:
            handle.write(text)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)

def ensure_run(v):

    expected = os.environ.get('EPF_EXPECTED_RUN_ID')
    if expected and expected != v.RUN_ID:
        raise RuntimeError('variables.py changed during this pipeline run. Start a new run to use the new settings.')
    now = datetime.now(timezone.utc).isoformat()
    manifest = v.RUN_DIR / 'run.json'
    with file_lock(v.RUN_DIR / '.run.lock'):
        if manifest.exists():
            saved = json.loads(manifest.read_text())
            if saved['configuration'] != v.RUN_CONFIG:
                raise ValueError(f'Run configuration differs from saved manifest: {manifest}')
        else:
            saved = {'run_id': v.RUN_ID, 'configuration': v.RUN_CONFIG,
                     'created_utc': now, 'run_directory': str(v.RUN_DIR)}
            atomic_text(manifest, json.dumps(saved, indent=2) + '\n')
            atomic_text(v.RUN_DIR / 'variables.py.snapshot', (v.CWD / 'variables.py').read_text())
        for path in (v.FEATURE_DATA_DIR, v.AGG_TARGET_DATASET_PATH.parent,
                     v.SELECTED_FEATURES_DIR, v.DERIVED_TARGETS_DIR, v.TRAINED_MODELS_PATH,
                     v.RESIDUAL_STACKERS_DIR, v.MODEL_RESULTS_DIR, v.ANALYSIS_DIR,
                     v.SELECTION_REPORT_DIR):
            path.mkdir(parents=True, exist_ok=True)

        if not v.HYPERPARAMETERS_PATH.exists():
            atomic_text(v.HYPERPARAMETERS_PATH, v.HYPERPARAMETERS_TEMPLATE_PATH.read_text())
    with file_lock(v.RUNS_DIR / '.index.lock'):
        path = v.RUNS_DIR / 'index.csv'
        if path.exists():
            with path.open() as handle:
                rows = list(csv.DictReader(handle))

            for row in rows:
                if not row.get('TRAIN_END'):
                    row['TRAIN_END'] = row['VALID_START']
        else:
            rows = []
        current = {'run_id': v.RUN_ID, **v.RUN_CONFIG, 'run_directory': str(v.RUN_DIR),
                   'created_utc': saved['created_utc'], 'last_opened_utc': now}
        rows = [row for row in rows if row['run_id'] != v.RUN_ID] + [current]
        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=list(current))
        writer.writeheader()
        writer.writerows(rows)
        atomic_text(path, output.getvalue())
    return v.RUN_DIR

def record_step(v, step, status, **details):
    path = v.RUN_DIR / 'steps' / (step.replace('/', '__') + '.json')
    atomic_text(path, json.dumps({'run_id': v.RUN_ID, 'step': step, 'status': status,
                                 'updated_utc': datetime.now(timezone.utc).isoformat(),
                                 **details}, indent=2) + '\n')
