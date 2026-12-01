from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from html import escape
import json
import os
from pathlib import Path
from queue import Empty
import shutil
from threading import Event, Lock, Thread
import time
import traceback

import pandas as pd
import psutil

from optimizer.resources import available_cpus, memory_status, resource_plan
from optimizer.run_results import create_run_directory, revenue_table

REVENUE_COLUMNS = {
    "interval_assumed_revenue": "assumed_revenue",
    "interval_actual_revenue": "actual_revenue",
    "interval_energy_revenue": "energy_revenue",
    "interval_lgc_revenue": "lgc_revenue",
    "interval_duos_charges": "duos_charges",
}

class QuarterlyRevenueTotals:

    def __init__(self):
        self.totals = None

    def add(self, retained):

        quarters = pd.to_datetime(retained["interval_date"]).dt.to_period("Q-DEC")
        totals = retained[list(REVENUE_COLUMNS)].round(4).groupby(quarters).sum()
        self.totals = totals if self.totals is None else self.totals.add(totals, fill_value=0)

    def to_frame(self, scenario_label, bess_duration_h):
        row = {"price_col_indexer": scenario_label, "bess_duration_h": bess_duration_h}
        if self.totals is not None:
            for quarter, totals in self.totals.sort_index().round(0).iterrows():
                period = f"{quarter.year}_Q{quarter.quarter}"
                for source, name in REVENUE_COLUMNS.items():
                    row[f"{name}_{period}"] = totals[source]
                gross = totals["interval_energy_revenue"] + totals["interval_lgc_revenue"]
                row[f"gross_merchant_revenue_{period}"] = gross
                row[f"net_merchant_revenue_{period}"] = gross - totals["interval_duos_charges"]
        return pd.DataFrame([row])

def worker_count(scenario_count, parallel, max_workers=None):
    if scenario_count < 1:
        raise ValueError("At least one scenario is required.")
    if max_workers is not None and (isinstance(max_workers, bool) or not isinstance(max_workers, int) or max_workers < 1):
        raise ValueError("MAX_WORKERS must be a positive integer or None.")
    cpu_budget = max(1, int(available_cpus() * 0.9))
    limit = cpu_budget if max_workers is None else max_workers
    return min(scenario_count, cpu_budget, limit) if parallel else 1

def _atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    temporary.replace(path)

def _atomic_csv(path, frame):
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)

class WindowProgress:

    def __init__(self, total):
        self.total = total
        self.started = time.monotonic()
        self.display_handle = None
        self.bar = None
        from IPython import get_ipython
        shell = get_ipython()
        if shell is not None and getattr(shell, "kernel", None) is not None:
            from IPython.display import HTML, display

            self.display_handle = display(HTML(self._html(0, "Starting")), display_id=True)
        if self.display_handle is None:
            from tqdm.std import tqdm
            self.bar = tqdm(total=total, desc="Simulation updates", unit="update", mininterval=0.5)

    def _html(self, completed, status):
        elapsed = time.monotonic() - self.started
        eta = f"{elapsed * (self.total - completed) / completed / 60:,.1f} min" if completed else "estimating"
        return (
            f'<div><progress value="{completed}" max="{max(1, self.total)}" '
            f'style="width:100%;height:18px" aria-label="Optimisation progress"></progress><br>'
            f'<b>{escape(status)}</b><br>'
            f'{completed:,} / {self.total:,} interval updates · {100 * completed / max(1, self.total):.1f}%'
            f' · elapsed {elapsed / 60:,.1f} min · ETA {eta}</div>'
        )

    def update(self, completed, status):
        if self.display_handle is not None:
            from IPython.display import HTML
            self.display_handle.update(HTML(self._html(completed, status)))
        else:
            self.bar.set_description(status, refresh=False)
            self.bar.update(completed - self.bar.n)
            self.bar.refresh()

    def close(self):
        if self.bar is not None:
            self.bar.close()

def run_optimizations(function, items, windows_per_scenario, output_path, workers,
                      *, inputs=None, plan=None):

    if workers < 1 or windows_per_scenario < 1 or not len(items):
        raise ValueError("Workers, scenarios and windows per scenario must be positive.")
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_dir = create_run_directory(output_path.parent, inputs)
    latest_path = output_path.parent / 'latest_run.json'
    output_path = run_dir / output_path.name
    print(f"Run results and diagnostics: {run_dir}", flush=True)
    total = windows_per_scenario * len(items)
    state = {"status": "running", "completed_windows": 0, "total_windows": total,
             "completed_scenarios": 0, "total_scenarios": len(items), "workers": workers,
             "active_windows": {}, "progress_unit": "simulation update"}
    lock, stop_event = Lock(), Event()
    results = {}
    window_counts = {}
    iterator = iter(enumerate(items))
    progress = WindowProgress(total)
    executor = None
    messages = None
    run_allowed = None
    shared_dir = run_dir / 'shared-inputs'
    detail_dir = run_dir / 'interval-revenues'
    context = None
    pending = {}

    def report(index, advance=1, detail=None):
        with lock:
            if index == -1:
                state.setdefault('worker_pids', []).append(detail)
                return
            if index in results:
                return  
            window_counts[index] = window_counts.get(index, 0) + advance
            state["completed_windows"] += advance
            if detail is not None:
                state["active_windows"][index] = detail

    def submit_next():
        entry = next(iterator, None)
        if entry is not None:
            index, item = entry
            def callback(advance=1, detail=None):
                report(index, advance, detail)
            if inputs is not None:
                from optimizer.process_worker import solve_scenario
                future = executor.submit(solve_scenario, index, item)
            else:
                future = executor.submit(function, item, progress_callback=callback, stop_event=stop_event)
            pending[future] = (index, item)

    def drain_messages():
        if messages is not None:
            while True:
                try:
                    index, advance, detail = messages.get_nowait()
                except Empty:
                    break
                report(index, advance, detail)

    def check_memory():
        memory = memory_status()
        state['memory_used_percent'] = round(memory['used_percent'], 1)
        state['memory_available_gib'] = round(memory['available'] / 1024 ** 3, 2)
        state['host_cpu_percent'] = psutil.cpu_percent(interval=None)
        if run_allowed is not None and state['status'] in ('running', 'waiting for RAM'):

            threshold = plan['memory_reserve_bytes'] + workers * plan['estimated_worker_bytes']
            hysteresis = min(1024 ** 3, plan['memory_total_bytes'] * 0.01)
            if memory['available'] < threshold:
                run_allowed.clear()
                state['status'] = 'waiting for RAM'
            elif memory['available'] >= threshold + hysteresis:
                run_allowed.set()
                state['status'] = 'running'

    def refresh():
        drain_messages()
        check_memory()
        with lock:
            snapshot = {**state, "active_windows": dict(state["active_windows"]),
                        "elapsed_seconds": round(time.monotonic() - progress.started, 1)}
        _atomic_json(run_dir / "progress.json", snapshot)
        progress.update(snapshot["completed_windows"],
                        f"Optimization {snapshot['status']}: {snapshot['completed_windows']:,}/{total:,} interval updates"
                        f" | {snapshot['completed_scenarios']}/{len(items)} scenarios finished"
                        f" | CPU {snapshot['host_cpu_percent']:.0f}% | RAM {snapshot['memory_used_percent']:.0f}%")

    try:
        refresh()  
        if inputs is not None:
            import multiprocessing as mp
            from optimizer.shared_inputs import write_shared_inputs
            from optimizer.process_worker import initialize_worker

            inputs['settings'] = dict(inputs['settings'], solver_diagnostics_directory=str(run_dir / 'solver_failures'))
            _atomic_json(run_dir / 'configuration.json', {
                'configuration': inputs.get('configuration_snapshot', {}),
                'runtime': inputs['settings'],
            })
            state['combined_series_subset'] = {
                'saved_value': inputs['settings'].get('optimization_combined_series_subset'),
                'selected_pairs': len(inputs.get('selected_price_generation_pairs', [])),
                'available_pairs': inputs.get('price_generation_pool_size'),
                'bess_designs': len(inputs['bess_sizes']),
                'scheduled_optimizations': len(items),
            }

            _atomic_csv(run_dir / 'scenario_selection.csv', pd.DataFrame(
                [item if item is not None else inputs['items'][0] for item in items],
                columns=['price_series', 'generation_series', 'bess_design_index'],
            ))
            plan = plan or resource_plan(len(items), inputs['settings']['number_of_intervals_per_window'], max_workers=workers)

            fresh_plan = resource_plan(len(items), inputs['settings']['number_of_intervals_per_window'],
                                       max_workers=min(workers, plan['workers']), fraction=plan['resource_fraction'],
                                       cpu_fraction=plan.get('cpu_fraction'))
            plan = fresh_plan

            workers = plan['workers']
            state.update(workers=workers, resource_plan=plan, backend='spawn processes')
            state['status'] = 'preparing shared inputs'
            refresh()
            input_path = write_shared_inputs(inputs, shared_dir)
            detail_dir.mkdir()
            context = mp.get_context('spawn')
            messages, stop_event, run_allowed = context.Queue(), context.Event(), context.Event()
            run_allowed.set()
            cpu_ids = sorted(os.sched_getaffinity(0))[:plan['cpu_budget']] if hasattr(os, 'sched_getaffinity') else None
            executor = ProcessPoolExecutor(max_workers=workers, mp_context=context,
                initializer=initialize_worker, initargs=(input_path, messages, stop_event, run_allowed, cpu_ids, detail_dir))
            state['status'] = 'running'
            print(f"Starting {workers} Python worker processes; CPU affinity budget {plan['cpu_budget']} logical CPUs; "
                  f"RAM reserve {plan['memory_reserve_bytes'] / 1024 ** 3:.1f} GiB.", flush=True)
            refresh()
        else:
            executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="optimizer")

        native_names = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
        saved_environment = {name: os.environ.get(name) for name in native_names}
        try:
            if inputs is not None:
                os.environ.update({name: '1' for name in native_names})
            for _ in range(min(workers, len(items))):
                submit_next()
        finally:
            if inputs is not None:
                for name, value in saved_environment.items():
                    if value is None:
                        os.environ.pop(name, None)
                    else:
                        os.environ[name] = value
        while pending:
            done, _ = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
            drain_messages()

            completed = []
            for future in done:
                index, item = pending[future]
                try:
                    result = future.result()
                except Exception as error:
                    raise RuntimeError(f"Scenario {index + 1} {item!r} failed; diagnostics: {run_dir}") from error
                completed.append((future, index, result))
            for future, index, result in completed:
                _atomic_csv(run_dir / f"scenario-{index:06d}.csv", result)
                stats_path = run_dir / 'solver_stats' / f'scenario-{index:06d}.json'
                if stats_path.exists():
                    stats = json.loads(stats_path.read_text())
                    for key in ('lp_solves', 'committed_updates', 'model_builds', 'hot_starts'):
                        state[key] = state.get(key, 0) + stats.get(key, 0)
                del pending[future]
                with lock:

                    state['completed_windows'] += windows_per_scenario - window_counts.get(index, 0)
                    results[index] = result
                    state["completed_scenarios"] += 1
                    state["active_windows"].pop(index, None)
            for _ in completed:
                submit_next()
            refresh()
        result = pd.concat([results[index] for index in sorted(results)], ignore_index=True)
        if inputs is not None:
            from optimizer.detailed_results import export_detailed_csv
            from optimizer.dispatch_policy import report_offset
            report_dates = inputs['dataset']['Date'].iloc[report_offset(inputs):].reset_index(drop=True)
            detailed_path = output_path.with_name('optimization_results_detailed.csv')
            last_refresh = 0.0
            def export_progress(completed, interval_total):
                nonlocal last_refresh
                state['detailed_intervals_written'] = completed
                state['detailed_intervals_total'] = interval_total
                state['status'] = f'exporting detailed CSV {completed:,}/{interval_total:,} rows'
                if time.monotonic() - last_refresh >= 0.5 or completed == interval_total:
                    refresh()
                    last_refresh = time.monotonic()
            export_progress(0, len(report_dates))
            export_detailed_csv(detailed_path, report_dates,
                [detail_dir / f'scenario-{index:06d}.bin' for index in sorted(results)],
                result['price_col_indexer'].tolist(), progress=export_progress)
            state['detailed_output_path'] = str(detailed_path)
        if 'lp_solves' in state:
            print(f"Completed {state['lp_solves']:,} LP solves and {state.get('committed_updates', 0):,} "
                  f"committed-schedule updates; solver details: {run_dir / 'solver_stats'}", flush=True)
        if any(column.startswith('energy_revenue_') for column in result):
            summary = revenue_table(result, (inputs or {}).get('configuration_snapshot', {}))
        else:
            summary = result  
        _atomic_csv(output_path, summary)
        state['summary_output_path'] = str(output_path)
        _atomic_json(run_dir / 'results_metadata.json', {
            'summary_path': str(output_path),
            'detailed_output_path': state.get('detailed_output_path'),
            'annual_totals': 'Sum of available reported quarters; partial years are not annualised.',
            'currency': 'AUD', 'summary_rounding': 'Whole dollars per quarter',
            'net_formula': 'Energy + LGC - DUOS',
            'reported_start': str(report_dates.iloc[0]) if inputs is not None else None,
            'reported_end': str(report_dates.iloc[-1]) if inputs is not None else None,
            'model_scenarios': result.get('price_col_indexer', pd.Series(dtype=str)).tolist(),
        })
        shutil.rmtree(detail_dir, ignore_errors=True)
        state["status"] = "complete"
        refresh()
        _atomic_json(latest_path, {'run_directory': str(run_dir),
                                 'summary_path': str(output_path),
                                 'detailed_output_path': state.get('detailed_output_path')})
        result.attrs.update(run_directory=str(run_dir), summary_path=str(output_path),
                            detailed_output_path=state.get('detailed_output_path'))
        print(f"Saved revenue table: {output_path}", flush=True)
        if state.get('detailed_output_path'):
            print(f"Saved interval energy revenue: {state['detailed_output_path']}", flush=True)
        return result
    except BaseException:
        stop_event.set()
        state["status"] = "stopped"
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        for future in pending:
            future.cancel()
        print(f"Run stopped. Diagnostics and completed scenarios are in {run_dir}.", flush=True)
        raise
    finally:
        try:
            refresh()
        finally:

            if executor is not None:

                drain_finished = Event()
                def drain_until_finished():
                    while not drain_finished.wait(0.05):
                        drain_messages()
                drainer = Thread(target=drain_until_finished, daemon=True)
                drainer.start()
                try:
                    executor.shutdown(wait=True, cancel_futures=True)
                finally:
                    drain_finished.set()
                    drainer.join()
                drain_messages()
            if messages is not None:
                messages.close()
                messages.join_thread()
            shutil.rmtree(shared_dir, ignore_errors=True)
            progress.close()
