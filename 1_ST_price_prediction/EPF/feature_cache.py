from __future__ import annotations

import ast
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import textwrap

from EPF.run_storage import atomic_text, file_lock, record_step

SOURCES = {
    '1_dispatch_price': ['1_dispatch_price'],
    '2_dispatch_region_sum': ['2_dispatch_region_sum'],
    '3_generation_fuel': ['3_generation_fuel'],
    '4_STTM_DWGM': ['4_STTM_DWGM'],
    '5_weather': ['5_weather'],
    '6_1_predispatch_price': ['6_1_predispatch_price'],
    '6_2_predispatch_region_sum': ['6_2_predispatch_regionsum'],
    '6_3_predispatch_interconnector': ['6_3_predispatch_interconnectorsoln'],
    '7_pdpasa_region_solution': ['7_1_pdpasa_regionsolution'],
    '10_cross_source': ['1_dispatch_price', '2_dispatch_region_sum', '3_generation_fuel',
                        '4_STTM_DWGM', '5_weather', '6_1_predispatch_price'],
}
FEATURE_SETTINGS = ('TARGET_REGION', 'FEATURE_GRANULARITY_IN_MINUTES',
                    'HORIZON_LENGTH_IN_HOURS', 'HORIZON_GRANULARITY_IN_MINUTES',
                    'SPIKE_THRESHOLD', 'DIP_THRESHOLD', 'PRICE_TRANSFORM_SCALE',
                    'SOURCE_LOOKBACK_DAYS')
GUARD = 'if _build_features:\n'

def feature_name(step):
    path = Path(step)
    if path.parent.as_posix() != 'EPF/2_Features_build' or path.suffix != '.ipynb':
        return None
    return path.stem if path.stem in SOURCES or path.stem == '99_all' else None

def notebook_code(path):

    cells = json.loads(Path(path).read_text())['cells']
    sources = []
    for cell in cells[1:]:  
        if cell['cell_type'] != 'code' or cell.get('metadata', {}).get('feature_cache_control'):
            continue
        source = ''.join(cell['source'])
        if source.startswith(GUARD):
            if source.endswith('    pass\n'):
                source = source[:-len('    pass\n')]
            source = textwrap.dedent(source[len(GUARD):])
        if source.strip().startswith('finish_run_step('):
            continue
        sources.append(source)
    return '\n'.join(sources)

def _recipe(v, name):
    directory = v.CWD / '2_Features_build'
    names = [name] if name != '99_all' else [*SOURCES, name]
    parts = [ast.dump(ast.parse(notebook_code(directory / f'{n}.ipynb')),
                      include_attributes=False) for n in names]

    parts.append(ast.dump(ast.parse((v.CWD / 'runtime.py').read_text())))
    if name == '99_all' and (v.CWD / 'feature_coverage.py').exists():
        parts.append(ast.dump(ast.parse((v.CWD / 'feature_coverage.py').read_text())))
    tree = ast.parse((v.CWD / 'variables.py').read_text())
    derived = []
    for node in tree.body:

        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in {
                'ALL_REGIONS', 'OTHER_REGIONS', 'REGION_CITY', 'CITY', 'REGION',
                'ALL_CITIES', 'OTHER_CITIES', 'HORIZON_COUNT', 'PER_HOUR', 'PER_DAY',
                'PER_WEEK', 'PER_YEAR', 'HALF_HOUR', 'FEATURE_STEPS_PER_HORIZON',
                'SOURCE_START_DATE', 'SOURCE_END_DATE'} for t in node.targets):
            derived.append(ast.dump(node))
    parts.extend(derived)
    return hashlib.sha256('\n'.join(parts).encode()).hexdigest()

def _stamp(path):
    try:
        stat = path.stat()
        return {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    except FileNotFoundError:
        return None

def _input_paths(v, name):
    directory = v.FEATURE_DATA_DIR if name == '99_all' else v.PROCESSED_DATA_DIR
    names = SOURCES if name == '99_all' else SOURCES[name]
    return {n: directory / f'{n}.parquet' for n in names}

def _inputs(v, name):
    return {n: _stamp(p) for n, p in _input_paths(v, name).items()}

def _output(v, name):
    return v.FEATURE_DATA_DIR / ('0_all_features.parquet' if name == '99_all' else f'{name}.parquet')

def _manifest_path(v, name):
    return v.FEATURE_DATA_DIR / '.cache' / f'{name}.json'

def _request(v, name):
    return {'version': 1, 'name': name, 'recipe': _recipe(v, name),
            'settings': {k: v.RUN_CONFIG[k] for k in FEATURE_SETTINGS},
            'source_start': v.SOURCE_START_DATE.isoformat(),
            'source_end': v.SOURCE_END_DATE.isoformat(),
            'pipeline_start': v.PIPELINE_START_DATE.isoformat(),
            'pipeline_end': v.PIPELINE_END_DATE.isoformat(),
            'inputs': _inputs(v, name)}

def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}

def _valid_parquet(path):
    import pyarrow.parquet as pq
    try:
        return pq.ParquetFile(path).metadata.num_rows > 0
    except (OSError, ValueError):
        return False

def _matches(saved, request, output, allow_wider_combined=False):
    if not all(saved.get(k) == request[k] for k in ('version', 'name', 'recipe', 'settings', 'inputs')):
        return False
    if not (saved.get('source_start', '~') <= request['source_start']
            and saved.get('source_end', '') >= request['source_end']):
        return False
    if request['name'] == '99_all' and any(saved.get(k) != request[k] for k in ('pipeline_start', 'pipeline_end')):
        if not (allow_wider_combined
                and saved.get('pipeline_start', '~') <= request['pipeline_start']
                and saved.get('pipeline_end', '') >= request['pipeline_end']):
            return False
    return (saved.get('artifact') is not None and saved['artifact'] == _stamp(output)
            and _valid_parquet(output))

def reuse_features(step, v, *, allow_wider_combined=False, manifest_paths=None):

    name = feature_name(step)
    if name is None:
        return False
    request = _request(v, name)
    output = _output(v, name)
    own_manifest = _manifest_path(v, name)
    with file_lock(own_manifest.with_suffix('.lock')):
        candidates = (manifest_paths if manifest_paths is not None else
                      [own_manifest, *sorted(v.RUNS_DIR.glob(f'*/features/.cache/{name}.json'))])
        for path in dict.fromkeys(candidates):
            saved = _read(path)
            candidate = path.parent.parent / output.name
            if not _matches(saved, request, candidate, allow_wider_combined):
                continue
            if candidate != output:
                output.parent.mkdir(parents=True, exist_ok=True)
                fd, temporary = tempfile.mkstemp(prefix='.' + output.name, dir=output.parent)
                os.close(fd)
                temporary = Path(temporary)
                try:
                    temporary.unlink()
                    try:
                        os.link(candidate, temporary)  
                    except OSError:
                        shutil.copy2(candidate, temporary)

                    if _stamp(temporary) != saved['artifact']:
                        continue
                    os.replace(temporary, output)
                    atomic_text(own_manifest, json.dumps({**saved, 'reused_from': str(candidate)}, indent=2) + '\n')
                finally:
                    temporary.unlink(missing_ok=True)
            record_step(v, step, 'cached', reused_from=str(candidate), elapsed_seconds=0)
            print(f'REUSE {name}: {v.TARGET_REGION.upper()} {request["pipeline_start"][:10]} to '
                  f'{request["pipeline_end"][:10]} (saved features)', flush=True)
            return True
    return False

def require_prepared_features(v):

    candidates = [_manifest_path(v, '99_all'),
                  *sorted(v.RUNS_DIR.glob('*/features/.cache/99_all.json'))]
    requests = {name: _request(v, name) for name in [*SOURCES, '99_all']}
    for manifest in dict.fromkeys(candidates):
        directory = manifest.parent.parent
        combined_request = {**requests['99_all'],
                            'inputs': {name: _stamp(directory / f'{name}.parquet') for name in SOURCES}}
        if not _matches(_read(manifest), combined_request, directory / '0_all_features.parquet', True):
            continue
        if not all(_matches(_read(manifest.parent / f'{name}.json'), requests[name],
                            directory / f'{name}.parquet') for name in SOURCES):
            continue
        for name in [*SOURCES, '99_all']:

            if not reuse_features(f'EPF/2_Features_build/{name}.ipynb', v,
                                  allow_wider_combined=True,
                                  manifest_paths=[manifest.parent / f'{name}.json']):
                raise RuntimeError('Prepared features changed during reuse; retry the run.')
        return
    raise FileNotFoundError(
        f'No compatible prepared feature bundle for {v.TARGET_REGION.upper()} '
        f'{v.PIPELINE_START_DATE.date()} to {v.PIPELINE_END_DATE.date()}. '
        'Data and feature stages are disabled in normal runs. '
        'Explicitly prepare this region/window with the features stage first.')

class FeatureBuild:

    def __init__(self, step, variables):
        self.step, self.v = step, variables
        self.name = feature_name(step)
        if self.name is None:
            raise ValueError(f'Not an active feature notebook: {step}')
        self.directory = variables.FEATURE_DATA_DIR
        self.combined = variables.FEATURES_DATASET_PATH
        self.staging = None

    def prepare(self):
        if reuse_features(self.step, self.v):
            return False
        self.request = _request(self.v, self.name)
        self.destination = _output(self.v, self.name)
        self.manifest = _manifest_path(self.v, self.name)
        saved = _read(self.manifest)
        changed_inputs = sorted(key for key, value in self.request['inputs'].items()
                                if saved.get('inputs', {}).get(key) != value)
        if saved and changed_inputs:
            reason = 'changed input files: ' + ', '.join(changed_inputs)
        elif saved and saved.get('recipe') != self.request['recipe']:
            reason = 'feature code changed'
        elif saved and saved.get('artifact') != _stamp(self.destination):
            reason = 'saved output is missing or changed'
        else:
            reason = 'no completed cache matching the requested settings and dates'

        parent = self.v.RUN_DIR / '.feature_builds'
        parent.mkdir(parents=True, exist_ok=True)
        self.staging = Path(tempfile.mkdtemp(prefix=self.name + '-', dir=parent))
        if self.name == '99_all':
            for source in _input_paths(self.v, self.name).values():
                if not source.exists():
                    raise FileNotFoundError(f'Build the source features first: {source}')
                (self.staging / source.name).symlink_to(source.resolve())
        self.v.FEATURE_DATA_DIR = self.staging
        self.v.FEATURES_DATASET_PATH = self.staging / self.combined.name
        record_step(self.v, self.step, 'running')
        print(f'BUILD {self.name}: {reason}', flush=True)
        return True

    def finish(self):
        if self.staging is None:
            return
        self.v.FEATURE_DATA_DIR = self.directory
        self.v.FEATURES_DATASET_PATH = self.combined
        temporary = self.staging / self.destination.name
        if _request(self.v, self.name) != self.request:
            raise RuntimeError('Feature inputs or code changed during the build; saved features were preserved. Run All again.')
        if not _valid_parquet(temporary):
            raise RuntimeError(f'Feature build did not produce a valid nonempty parquet: {temporary}')
        with file_lock(self.manifest.with_suffix('.lock')):
            self.destination.parent.mkdir(parents=True, exist_ok=True)
            from EPF.source_cache import identical_files
            if identical_files(self.destination, temporary):

                temporary.unlink()
                print(f'UNCHANGED {self.name}: retaining saved feature file', flush=True)
            else:
                os.replace(temporary, self.destination)
            atomic_text(self.manifest, json.dumps({**self.request,
                        'artifact': _stamp(self.destination)}, indent=2) + '\n')
            record_step(self.v, self.step, 'complete')
        shutil.rmtree(self.staging)
        self.staging = None

def adopt_completed(v):

    adopted = []
    for name in [*SOURCES, '99_all']:
        step = f'EPF/2_Features_build/{name}.ipynb'
        manifest, output = _manifest_path(v, name), _output(v, name)
        if manifest.exists() or not output.exists():
            continue
        status = _read(v.RUN_DIR / 'steps' / (step.replace('/', '__') + '.json'))
        if status.get('status') != 'complete':
            continue
        built = output.stat().st_mtime
        completed = datetime.fromisoformat(status['updated_utc']).timestamp()
        dependencies = [v.CWD / 'runtime.py', v.CWD / '2_Features_build' / f'{name}.ipynb',
                        *_input_paths(v, name).values()]
        if built > completed or any(p.exists() and p.stat().st_mtime > built for p in dependencies):
            continue
        if not _valid_parquet(output):
            continue
        atomic_text(manifest, json.dumps({**_request(v, name), 'artifact': _stamp(output),
                                         'adopted_completed_run': v.RUN_ID}, indent=2) + '\n')
        adopted.append(name)
    return adopted
