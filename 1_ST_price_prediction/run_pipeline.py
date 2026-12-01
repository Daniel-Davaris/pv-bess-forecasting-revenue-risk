from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

from EPF.runtime import ROOT, CPU_THREADS, memory_budget, configure_runtime, nemseer_python
from EPF.progress import tqdm, ProgressRelay, resource_display

FEATURES = ["1_dispatch_price", "2_dispatch_region_sum", "3_generation_fuel", "4_STTM_DWGM",
            "5_weather", "6_1_predispatch_price", "6_2_predispatch_region_sum",
            "6_3_predispatch_interconnector", "7_pdpasa_region_solution"]
STAGES = {
    "data": ["EPF/1_Dataset/run_datasources.ipynb"],
    "features": [f"EPF/2_Features_build/{name}.ipynb" for name in FEATURES]
                + ["EPF/2_Features_build/10_cross_source.ipynb", "EPF/2_Features_build/99_all.ipynb"],
    "targets": ["EPF/3_Build_targets/1_aggregate_targets.ipynb"],
    "selection": [f"EPF/4_Features_select/{name}.ipynb" for name in (
        "0_prep", "1_feature_ranking", "2_remove_duplicate_features", "3_find_optimal_num_features_per_horizon", "4_feature_selection_report")],
    "models": [f"EPF/5_Model/ML/{name}.ipynb" for name in (
        "1_derive_new_targets", "2_train_models", "3_generate_validation_predictions",
        "4_build_meta_features", "5_train_residual_stackers", "6_save_final_model")]
        + ["EPF/5_Model/ML/7_train_value_signal.py"],
    "predictions": ["EPF/5_Model/Heuristic/1_generate_naive_predictions.ipynb",
                    "EPF/5_Model/Heuristic/2_create_operating_protocol.ipynb",
                    "EPF/5_Model/4_1_generate_test_predictions.ipynb",
                    "EPF/5_Model/4_2_evaluate_test_predictions.ipynb",
                    "EPF/5_Model/evaluate_event_predictions.py",
                    "EPF/5_Model/4_3_export_optimizer_prices.ipynb"],
}
DEFAULT_STAGES = ('targets', 'selection', 'models', 'predictions')
SELECTION_STEPS = ('ranking', 'correlation', 'optimal')
PIPELINE_LOCK_PATH = ROOT / '.pipeline.lock'

@contextmanager
def pipeline_lock():

    with PIPELINE_LOCK_PATH.open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            owner = handle.read().strip() or 'another process'
            raise RuntimeError(
                f'A pipeline is already running ({owner}). No additional stages were started. '
                'Wait for that run to finish or stop it before using Run All again.'
            ) from None
        try:
            handle.seek(0)
            handle.truncate()
            handle.write(f'PID {os.getpid()}, started {datetime.now(timezone.utc).isoformat()}')
            handle.flush()
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)

def selection_components(steps=None):
    chosen = set(SELECTION_STEPS if steps is None else steps)
    if chosen.difference(SELECTION_STEPS):
        raise ValueError(f'Choose selection steps from {SELECTION_STEPS}')
    if not chosen:
        return []
    paths = [STAGES['selection'][0]]  
    paths.extend(STAGES['selection'][i + 1] for i, name in enumerate(SELECTION_STEPS) if name in chosen)
    if 'optimal' in chosen:
        paths.append(STAGES['selection'][-1])  
    return paths

def check():
    print(json.dumps(configure_runtime(), indent=2))
    failures = []
    for name in ("numpy", "pandas", "pyarrow", "psutil", "scipy", "sklearn", "lightgbm",
                 "nemosis", "holidays", "matplotlib", "plotly", "openpyxl", "joblib",
                 "tqdm", "IPython", "ipykernel", "nbformat", "threadpoolctl"):
        try:
            module = importlib.import_module(name)
            print(f"OK {name}: {getattr(module, '__version__', 'installed')}")
        except Exception as error:
            failures.append(f"{name}: {error}")
    try:
        subprocess.run([nemseer_python(), "-c", "import nemseer, pandas; print('OK nemseer subprocess')"], check=True)
    except Exception as error:
        failures.append(str(error))
    import nbformat
    for path in sorted((ROOT / "EPF").rglob("*.ipynb")):
        try:
            nb = nbformat.read(path, as_version=4)
            nbformat.validate(nb)
            for cell in nb.cells:
                if cell.cell_type == "code":
                    compile(cell.source, str(path), "exec")
        except Exception as error:
            failures.append(f"{path.relative_to(ROOT)}: {error}")

    from EPF import variables
    import pyarrow.parquet as pq
    for path in (variables.FEATURES_DATASET_PATH, variables.AGG_TARGET_DATASET_PATH):
        if path.exists():
            metadata = pq.ParquetFile(path)
            print(f"DATA {path.name}: {metadata.metadata.num_rows:,} rows, {len(metadata.schema_arrow):,} columns")
            if path == variables.AGG_TARGET_DATASET_PATH:
                targets = [n for n in metadata.schema_arrow.names if n.startswith("target_h")]
                if len(targets) != variables.HORIZON_COUNT:
                    failures.append(f"Cached targets have {len(targets)} horizons; config requests {variables.HORIZON_COUNT}. Rebuild targets and downstream artifacts.")
        else:
            print(f"BUILD REQUIRED: {path.relative_to(ROOT)}")
    if not variables.PIPELINE_START_DATE <= variables.TRAIN_START < variables.TRAIN_END <= variables.VALID_START < variables.TEST_START < variables.PIPELINE_END_DATE:
        failures.append("Pipeline dates must cover training, validation and test periods")
    for name in ("6_2_predispatch_regionsum", "7_1_pdpasa_regionsolution"):
        if not (ROOT / f"EPF/1_Dataset/Processed_data/{name}.parquet").exists():
            print(f"RAW INPUT MISSING: {name}.parquet; run recover_processed_sources.py to recover retained cached columns, or --stage data for fresh downloads.")
    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    return bool(failures)

def execute_notebook(path):
    os.environ.setdefault("MPLBACKEND", "Agg")
    configure_runtime()
    from IPython.core.interactiveshell import InteractiveShell
    shell = InteractiveShell.instance()
    shell.cache_size = 0
    shell.user_ns["__name__"] = "__main__"
    notebook = json.loads(path.read_text())
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code" and "".join(cell["source"]).strip():
            print(f"Cell {index + 1}/{len(notebook['cells'])}", flush=True)
            started, cpu_started = time.perf_counter(), time.process_time()
            result = shell.run_cell("".join(cell["source"]), store_history=False)
            elapsed = time.perf_counter() - started
            cpu_seconds = time.process_time() - cpu_started
            print(f"Cell {index + 1}: {elapsed:.2f}s wall; {cpu_seconds:.2f}s CPU; "
                  f"{cpu_seconds / max(elapsed, 1e-9):.1f} average CPU cores", flush=True)
            if result.error_before_exec or result.error_in_exec:
                raise RuntimeError(f"Failed in {path.name}, cell {index + 1}")

def run_one(relative, log_dir, threads):
    path = (ROOT / relative).resolve()
    path.relative_to(ROOT)
    from EPF import variables
    from EPF.run_storage import record_step
    from EPF.feature_cache import reuse_features
    if reuse_features(relative, variables):
        with tqdm(total=1, desc=f'{path.stem} (cached)', unit='step', leave=False) as bar:
            bar.update()
        return
    env = dict(os.environ, EPF_EXPECTED_RUN_ID=variables.RUN_ID, EPF_ROOT=str(ROOT), EPF_CPU_THREADS=str(threads), PYTHONUNBUFFERED="1", PYTHONFAULTHANDLER="1")
    env['EPF_RUN_CONFIG_PATH'] = str(variables.RUN_DIR / 'run.json')
    command = [sys.executable, str(path)] if path.suffix == ".py" else [sys.executable, __file__, "--execute", str(path)]
    log = log_dir / ("__".join(path.relative_to(ROOT).parts) + ".log")
    events = log.with_suffix('.progress.jsonl')
    env['EPF_PROGRESS_FILE'] = str(events)
    env['EPF_MEMORY_BUDGET_BYTES'] = str(max(1, int(memory_budget() * threads / CPU_THREADS)))

    env['EPF_ARROW_THREADS'] = str(threads)
    print(f"START {relative} ({threads} threads) -> {log}", flush=True)
    started = time.perf_counter()
    record_step(variables, relative, 'running', log=str(log), cpu_threads=threads)
    try:

        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as output, ProgressRelay(events, path.stem):
            subprocess.run(command, cwd=path.parent, env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
    except Exception as error:
        record_step(variables, relative, 'failed', log=str(log), error=str(error), elapsed_seconds=time.perf_counter() - started)
        if log.exists():
            with log.open('rb') as output:
                output.seek(max(0, log.stat().st_size - 8000))
                print(output.read().decode(errors='replace'), flush=True)
        raise RuntimeError(f"{relative} failed. Details are shown above; full log: {log}") from error
    record_step(variables, relative, 'complete', log=str(log), elapsed_seconds=time.perf_counter() - started, cpu_threads=threads)
    print(f"DONE {relative} ({time.perf_counter() - started:.1f}s)", flush=True)

def require_saved_prerequisites(selected, variables, selection_steps=None):

    missing = []
    chosen = set(SELECTION_STEPS if selection_steps is None else selection_steps) if 'selection' in selected else set()
    objectives = ('normal', 'arcsinh', 'spikes', 'dips')
    if 'selection' in selected:
        requirements = []
        if ('correlation' in chosen or 'optimal' in chosen) and 'ranking' not in chosen:
            requirements.append(('RUN_FEATURE_RANKING', [
                variables.SELECTED_FEATURES_DIR / name
                for o in objectives for name in (f'FEATURES_RANKED_ORDERED_{o}.parquet', f'features_ranked_values_{o}.csv')]))
        if 'optimal' in chosen and 'correlation' not in chosen:
            requirements.append(('RUN_CORRELATION_FILTERING', [
                variables.SELECTED_FEATURES_DIR / f'FEATURES_RANKED_ORDERED_UNIQUE_{o}.parquet' for o in objectives]))
        for switch, paths in requirements:
            absent = [p.name for p in paths if not p.is_file()]
            if absent:
                missing.append(f'{switch} = True (missing {", ".join(absent)})')
    if 'targets' not in selected and any(s in selected for s in ('selection', 'models', 'predictions')):
        if not variables.AGG_TARGET_DATASET_PATH.is_file():
            missing.append(f'RUN_TARGETS = True (missing {variables.AGG_TARGET_DATASET_PATH})')
    if 'models' in selected and 'optimal' not in chosen:
        masks = [variables.SELECTED_FEATURES_DIR / f'FEATURES_OPTIMAL_AMOUNT_{objective}.parquet'
                 for objective in ('normal', 'arcsinh', 'spikes', 'dips')]
        absent = [path.name for path in masks if not path.is_file()]
        if absent:
            missing.append(f'RUN_FEATURE_SELECTION = True and RUN_OPTIMAL_FEATURE_COUNT = True (missing selected-feature masks: {", ".join(absent)})')
    if missing:
        raise FileNotFoundError(
            f'The selected stages need outputs that are missing from run {variables.RUN_ID}.\n'
            'Enable these switches at the top of Run_pipeline.ipynb and Run All:\n'
            + '\n'.join(missing)
            + '\nChanging dates, region or sample size creates a different run folder. '
            'Data collection and feature building can remain disabled when prepared features are available.')

@pipeline_lock()
def run_stages(stages=None, workers=None, expected_run_id=None, selection_steps=None, reuse_completed=True):

    selected = list(DEFAULT_STAGES) if stages is None else ([stages] if isinstance(stages, str) else list(stages))
    if not selected or any(stage not in STAGES for stage in selected):
        raise ValueError(f"Choose stages from {list(STAGES)}")
    components = {stage: (selection_components(selection_steps) if stage == 'selection' else STAGES[stage])
                  for stage in selected}
    selected = [stage for stage in selected if components[stage]]
    if workers not in (None, 1):
        raise ValueError("Pipeline components run sequentially; workers must be 1 or omitted.")
    from EPF import variables
    from EPF.run_storage import ensure_run
    importlib.invalidate_caches()
    importlib.reload(variables)
    if expected_run_id is not None and variables.RUN_ID != expected_run_id:
        raise RuntimeError("Settings changed since the notebook preview. Run All again to load them.")
    require_saved_prerequisites(selected, variables, selection_steps)
    configure_runtime()
    ensure_run(variables)
    if 'features' not in selected and any(stage in selected for stage in ('selection', 'models', 'predictions')):
        from EPF.feature_cache import require_prepared_features
        require_prepared_features(variables)
    print(f"Active run: {variables.RUN_ID}\nResults: {variables.RUN_DIR}", flush=True)
    print(f"Sequential components: {CPU_THREADS} CPU threads and the full available RAM budget for each active component", flush=True)
    log_dir = variables.RUN_DIR / "logs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    log_dir.mkdir(parents=True)
    with tqdm(total=sum(len(components[s]) for s in selected), desc='Pipeline', unit='component') as overall, resource_display(overall):
        for stage in selected:
            paths = components[stage]

            cacheable = stage == 'models' or (stage == 'selection' and paths == STAGES['selection'])
            cache_key = details = reused_from = None
            if cacheable:
                from EPF.artifact_cache import dependency_key, restore, publish
                cache_key, details = dependency_key(stage, variables, STAGES[stage])
                if reuse_completed:
                    reused_from = restore(stage, variables, cache_key)
            with tqdm(total=len(paths), desc=stage, unit='component', leave=False) as stage_bar:
                for path in paths:
                    if reused_from and path != STAGES['selection'][-1]:
                        from EPF.run_storage import record_step
                        record_step(variables, path, 'complete', reused_from=reused_from,
                                    cache_key=cache_key, elapsed_seconds=0, cpu_threads=0)
                    else:

                        run_one(path, log_dir, CPU_THREADS)
                    stage_bar.update()
                    overall.update()
            if cache_key and not reused_from:

                completed_key, _ = dependency_key(stage, variables, STAGES[stage])
                if completed_key == cache_key:
                    publish(stage, variables, cache_key, details)
                else:
                    print(f'{stage}: inputs changed during execution; outputs were not added to the reuse cache.', flush=True)
    return variables.RUN_DIR

def main():
    parser = argparse.ArgumentParser()
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--check", action="store_true")
    choice.add_argument("--show-run", action="store_true", help="Show the active run configuration and output directory")
    choice.add_argument("--list", action="store_true")
    choice.add_argument("--stage", choices=[*STAGES, "all"])
    choice.add_argument("--notebook", help="Run a single notebook path relative to this repository")
    choice.add_argument("--execute", help=argparse.SUPPRESS)
    parser.add_argument("--workers", type=int, choices=[1], default=None, help="Compatibility option: components always run sequentially")
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    if args.check:
        return check()
    if args.list:
        print(json.dumps(STAGES, indent=2))
        return 0
    from EPF import variables
    if args.show_run:
        print(json.dumps({'run_id': variables.RUN_ID, 'directory': str(variables.RUN_DIR),
                          'configuration': variables.RUN_CONFIG}, indent=2))
        return 0
    from EPF.run_storage import ensure_run
    ensure_run(variables)
    print(f"Active run: {variables.RUN_ID}\nResults: {variables.RUN_DIR}", flush=True)
    if args.execute:
        execute_notebook(Path(args.execute))
        return 0
    if args.notebook:
        with pipeline_lock():
            log_dir = variables.RUN_DIR / "logs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
            run_one(args.notebook, log_dir, CPU_THREADS)
        return 0
    run_stages(None if args.stage == "all" else [args.stage], workers=args.workers)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
