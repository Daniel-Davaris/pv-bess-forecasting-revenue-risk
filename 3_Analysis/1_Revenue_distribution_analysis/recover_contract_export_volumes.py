from pathlib import Path
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / '2_Optimizer'))
CACHE = HERE / 'alpha_contract_price_dispatch_cache'

def write_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temp.replace(path)

def replay_dispatch(inputs, predicted, capture, progress, stats, max_windows=None):

    from types import SimpleNamespace
    import pandas as pd
    from optimizer.optimizer_inputs import select_optimization_case
    from optimizer.dispatch_policy import Commitments, stride, report_offset
    from optimizer.rolling_lp import PersistentDispatchLP
    s = SimpleNamespace(**inputs['settings'])
    assert s.dispatch_policy == 'Flexible' and stride(vars(s)) == 1
    assert report_offset(inputs) == 0 and s.prediction_signal_transform == 1
    full, bess_mwh, power, *_ = select_optimization_case(inputs, inputs['items'][0])
    dates = pd.DatetimeIndex(full.Date)
    lp = PersistentDispatchLP(s)
    commitments = Commitments(vars(s))
    history, peaks = [], {}
    soc = s.start_soc
    horizon = s.number_of_intervals_per_window
    assert horizon == 96
    for start in range(len(full) if max_windows is None else min(max_windows, len(full))):
        frame = full.iloc[start:start+horizon].copy().reset_index(drop=True)
        frame['Predicted_price'] = predicted[start, :len(frame)]
        origin = dates[start]
        cutoff = origin - pd.Timedelta(hours=getattr(s, 'cycle_window_hours', 48))
        history = [(d, cycles) for d, cycles in history if d >= cutoff]
        result = lp.solve(frame, soc, bess_mwh, power, 1, peaks, history, commitments)
        assert not commitments.capture(result)
        row = frame.iloc[0]
        pv = result.pv2grid[0]
        discharge = result.dischargeE[0] * row.hte2grid
        imported = result.grid2battery[0]
        price = row.Actual_price * s.price_escalation_factor
        revenue = (pv*s.tlf_pv_injection + discharge*s.tlf_bess_injection)*price - imported*(price*s.tlf_bess_withdrawal+row.Import_charge)
        history.append((origin, result.dischargeE[0]/(bess_mwh*row.bess_deg)))
        soc = result.stored_charge[0]/bess_mwh
        ym = (origin.year, origin.month)
        label = row.ToU_label
        if label in ('Peak', 'Shoulder', 'Off-peak', 'Sun Soaker'):
            flow = pv+discharge if label == 'Sun Soaker' else imported
            peaks[(ym, label)] = max(peaks.get((ym, label), 0.), float(flow))
        capture(start, pd.DataFrame({'interval_date': [origin],
            'interval_energy_revenue': [revenue], 'interval_pv2grid': [pv],
            'interval_discharge_to_grid': [discharge], 'interval_grid2battery': [imported]}))
        commitments.discard_executed(origin + pd.Timedelta(minutes=s.operation_granularity_in_minutes))
        peaks = {key: peak for key, peak in peaks.items() if key[0] >= ym}
        progress()
    stats.update(lp.stats)

def recover(folder, engine='original'):
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    from optimizer.shared_inputs import read_shared_inputs
    from optimizer.model import configure, create_optimisation
    folder = Path(folder)
    output = CACHE / folder.name
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'verified.json').exists():
        return folder.name, 'cached'
    (output / 'failure.json').unlink(missing_ok=True)
    started = time.monotonic()
    try:
        with threadpool_limits(limits=1):
            inputs = read_shared_inputs(folder / 'inputs/inputs.json')
            settings = inputs['settings']
            dates = pd.DatetimeIndex(inputs['dataset']['Date'])
            original = np.fromfile(folder / 'energy_revenue.bin', dtype='<f8')
            n = len(dates)
            assert len(original) == n
            predicted = np.load(folder / 'forecast_matrix.npy', mmap_mode='r')
            assert predicted.shape == (n, 96)
            if engine == 'original':
                origins = np.repeat(dates.to_numpy(), 96)
                deliveries = origins + np.tile(np.arange(96) * np.timedelta64(30, 'm'), n)
                inputs['price_vintages'] = pd.DataFrame({'Forecast': predicted.ravel()},
                    index=pd.MultiIndex.from_arrays([origins, deliveries], names=['forecast_origin', 'Date']))
            price = inputs['price_actual'][inputs['items'][0][0]].to_numpy() * settings['price_escalation_factor']
            import_charge = inputs['dataset']['Import_charge'].to_numpy()
            flows = np.full((n, 4), np.nan)
            seen = np.zeros(n, dtype=bool)
            completed = 0
            last = 0.
            def progress(advance=1, detail=None):
                nonlocal completed, last
                completed += advance
                if time.monotonic() - last > 15:
                    write_json(output / 'progress.json', dict(completed=completed, total=n,
                        elapsed_seconds=time.monotonic()-started, pid=os.getpid()))
                    last = time.monotonic()
            def capture(start, frame):
                end = start + len(frame)
                assert not seen[start:end].any()
                assert pd.DatetimeIndex(frame['interval_date']).equals(dates[start:end])
                revenue = frame['interval_energy_revenue'].to_numpy()

                np.testing.assert_allclose(revenue, original[start:end], rtol=0, atol=5.001e-5,
                    err_msg=f'{folder.name}: original dispatch revenue differs at {start}')
                exported = (frame['interval_pv2grid'].to_numpy() * settings['tlf_pv_injection']
                    + frame['interval_discharge_to_grid'].to_numpy() * settings['tlf_bess_injection'])
                imported = frame['interval_grid2battery'].to_numpy()
                recomputed = exported * price[start:end] - imported * (
                    price[start:end] * settings['tlf_bess_withdrawal'] + import_charge[start:end])
                np.testing.assert_allclose(recomputed, revenue, rtol=1e-12, atol=1e-8)
                flows[start:end] = np.column_stack((exported, imported, revenue, price[start:end]))
                seen[start:end] = True
            configure(settings)
            stats = {}
            if engine == 'original':
                create_optimisation(inputs, inputs['items'][0], progress_callback=progress,
                    interval_callback=capture, diagnostics_callback=stats.update)
            else:
                replay_dispatch(inputs, predicted, capture, progress, stats)
            assert seen.all() and np.isfinite(flows).all()
            assert flows[:, :2].min() >= -1e-6

            flows[:, 0] = np.maximum(flows[:, 0], 0)
            temporary = output / 'flows.tmp.npz'
            np.savez_compressed(temporary, dates=dates.to_numpy(),
                settlement_export_mwh=flows[:, 0], grid_import_mwh=flows[:, 1],
                energy_revenue=flows[:, 2], settlement_price=flows[:, 3])
            temporary.replace(output / 'flows.npz')
            write_json(output / 'verified.json', dict(source=str(folder), intervals=n,
                maximum_revenue_difference=float(np.max(np.abs(original-flows[:, 2]))),
                annual_revenue_difference=float(flows[:, 2].sum()-original.sum()),
                original_revenue_sha256=hashlib.sha256((folder/'energy_revenue.bin').read_bytes()).hexdigest(),
                model_sha256=hashlib.sha256((ROOT/'2_Optimizer/optimizer/model.py').read_bytes()).hexdigest(),
                elapsed_seconds=time.monotonic()-started, solver_stats=stats, engine=engine))
            write_json(output / 'progress.json', dict(completed=n, total=n, status='complete'))
            return folder.name, 'verified'
    except Exception:
        write_json(output / 'failure.json', dict(traceback=traceback.format_exc()))
        raise

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=len(os.sched_getaffinity(0)))
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--engine', choices=['original', 'dispatch'], default='original')
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    provenance = json.loads((HERE/'alpha_100_runs_chart_provenance.json').read_text())
    folders = sorted(Path(provenance['run_directory']).glob('scenario-*'))[:args.limit]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(recover, str(folder), args.engine) for folder in folders]
        for i, future in enumerate(as_completed(futures), 1):
            print(i, '/', len(folders), *future.result(), flush=True)
