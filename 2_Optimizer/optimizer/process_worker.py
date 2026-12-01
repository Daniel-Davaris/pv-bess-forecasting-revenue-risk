from concurrent.futures import CancelledError
import os

def initialize_worker(input_path, messages, stop_event, run_allowed, cpu_ids, detail_dir):
    global _inputs, _messages, _stop_event, _run_allowed, _native_limits, _detail_dir

    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    if cpu_ids is not None and hasattr(os, 'sched_setaffinity'):
        os.sched_setaffinity(0, cpu_ids)
    from optimizer.shared_inputs import read_shared_inputs
    from optimizer.model import configure
    from threadpoolctl import threadpool_limits
    _native_limits = threadpool_limits(limits=1)
    _inputs = read_shared_inputs(input_path)
    _detail_dir = detail_dir
    configure(_inputs['settings'])
    _messages, _stop_event, _run_allowed = messages, stop_event, run_allowed
    _messages.put((-1, 0, os.getpid()))

def solve_scenario(index, item):
    from optimizer.model import create_optimisation

    def report(advance=1, detail=None):
        if advance == 0:

            while not _run_allowed.wait(timeout=0.25):
                if _stop_event.is_set():
                    raise CancelledError('Optimization stopped while waiting for memory.')
            if _stop_event.is_set():
                raise CancelledError('Optimization stopped before the next window.')
        _messages.put((index, advance, detail))

    from pathlib import Path
    from optimizer.detailed_results import IntervalRevenueWriter
    from optimizer.dispatch_policy import report_offset
    from contextlib import ExitStack
    with ExitStack() as stack:
        detail = stack.enter_context(IntervalRevenueWriter(Path(_detail_dir) / f'scenario-{index:06d}.bin',
                               len(_inputs['dataset']) - report_offset(_inputs)))
        callbacks = {}
        if _inputs['settings'].get('dispatch_policy', 'Legacy blocks') != 'Legacy blocks':
            directory = Path(_detail_dir).parent / 'dispatch'
            directory.mkdir(exist_ok=True)
            for key, suffix in [('commitment_callback', 'commitments'), ('dispatch_callback', 'executed')]:
                stream = stack.enter_context((directory / f'scenario-{index:06d}-{suffix}.csv').open('w'))
                def append(frame, stream=stream):
                    frame.to_csv(stream, index=False, header=stream.tell() == 0, date_format='%Y-%m-%d %H:%M:%S')
                    stream.flush()
                callbacks[key] = append
        def save_solver_stats(stats):
            from optimizer.execution import _atomic_json
            directory = Path(_detail_dir).parent / 'solver_stats'
            directory.mkdir(exist_ok=True)
            _atomic_json(directory / f'scenario-{index:06d}.json', stats)
        return create_optimisation(_inputs, item, progress_callback=report,
                                   stop_event=_stop_event, interval_callback=detail.add,
                                   diagnostics_callback=save_solver_stats, **callbacks)
