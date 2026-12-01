from pathlib import Path
import ast
import calendar
import copy
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / '2_Optimizer'), str(HERE)]
SEED = 20261021
CONFIG_NAME = 'Alpha 100 seasonal forecast simulations'
FORECASTS = ROOT / '3_Analysis/6_Revenue_forecast_comparison/forecast_inputs'

def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temporary.replace(path)

class SnapshotStore:
    def __init__(self, configuration, asset):
        self.configuration, self.asset = configuration, asset
    def runtime(self, name=None):
        return {'configuration': copy.deepcopy(self.configuration), 'asset': copy.deepcopy(self.asset)}

def solve_case(folder):
    try:
        return _solve_case(folder)
    except Exception as error:
        import traceback
        write_json(Path(folder) / 'failure.json', dict(traceback=traceback.format_exc()))
        progress_path = Path(folder) / 'progress.json'
        state = json.loads(progress_path.read_text()) if progress_path.exists() else dict(completed_windows=0)
        state.update(status='failed', error=str(error))
        write_json(progress_path, state)

        import pickle
        trace = error.__traceback__
        while trace is not None:
            local = trace.tb_frame.f_locals
            if trace.tb_frame.f_code.co_name == 'solve' and 'initial_soc' in local and 'frame' in local:
                snapshot = {key: local[key] for key in (
                    'frame', 'initial_soc', 'bess_mwh', 'power', 'retained', 'peaks', 'history')}
                snapshot['settings'] = dict(vars(local['s']))
                with (Path(folder) / 'failure_window.pkl').open('wb') as stream:
                    pickle.dump(snapshot, stream)
                local['self'].h.writeModel(str(Path(folder) / 'failure_window.lp'))
                break
            trace = trace.tb_next
        raise

def _solve_case(folder):
    import numpy as np
    import pandas as pd
    from optimizer.shared_inputs import read_shared_inputs
    from optimizer.model import configure, create_optimisation
    from optimizer.detailed_results import IntervalRevenueWriter, export_detailed_csv
    from optimizer.run_results import revenue_table
    from threadpoolctl import threadpool_limits
    folder = Path(folder)
    with threadpool_limits(limits=1):
        inputs = read_shared_inputs(folder / 'inputs/inputs.json')
        snapshot = json.loads((folder / 'configuration.json').read_text())
        dates = pd.DatetimeIndex(inputs['dataset']['Date'])
        predicted = np.load(folder / 'forecast_matrix.npy', mmap_mode='r')

        assert predicted.shape == (len(dates), 96)
        origins = np.repeat(dates.to_numpy(), 96)
        deliveries = origins + np.tile(np.arange(96) * np.timedelta64(30, 'm'), len(dates))
        inputs['price_vintages'] = pd.DataFrame({'Forecast': predicted.ravel()},
            index=pd.MultiIndex.from_arrays([origins, deliveries], names=['forecast_origin', 'Date']))
        configure(inputs['settings'])
        completed = 0
        failures = []
        last = 0.
        def progress(advance=1, detail=None):
            nonlocal completed, last
            completed += advance
            if time.monotonic() - last > 10 or completed == len(dates):
                write_json(folder / 'progress.json', dict(status='running', completed_windows=completed,
                    total_windows=len(dates), pid=os.getpid(), current_window=detail))
                last = time.monotonic()
        stats = {}
        with IntervalRevenueWriter(folder / 'energy_revenue.bin', len(dates)) as writer:
            result = create_optimisation(inputs, inputs['items'][0], progress_callback=progress,
                interval_callback=writer.add, diagnostics_callback=stats.update)
        label = result['price_col_indexer'].iloc[0]
        detail = folder / 'optimization_results_detailed.csv'
        export_detailed_csv(detail, pd.Series(dates), [folder / 'energy_revenue.bin'], [label])
        summary = revenue_table(result, snapshot['configuration'])
        summary.to_csv(folder / 'optimization_results.csv', index=False)

        values = np.fromfile(folder / 'energy_revenue.bin', dtype='<f8')
        sums = pd.Series(values, index=dates).groupby(dates.to_period('Q')).sum().round()
        for quarter, value in sums.items():
            assert abs(value - result[f'energy_revenue_{quarter.year}_Q{quarter.quarter}'].iloc[0]) <= 1
        write_json(folder / 'solver_stats.json', stats)
        write_json(folder / 'progress.json', dict(status='complete', completed_windows=len(dates),
            total_windows=len(dates), pid=os.getpid()))
        write_json(folder / 'completed.json', dict(detailed_output_path=str(detail), intervals=len(dates),
            forecast_years=snapshot['sampling']['quarter_source_years'], quarter_energy_totals_verified=True))
        return str(detail)

def prepare():
    import numpy as np
    import pandas as pd
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from optimizer.configuration import CsvTableStore, DynamicDataLoader, load_active_runtime
    from optimizer.resources import resource_plan
    from optimizer.shared_inputs import write_shared_inputs
    store = CsvTableStore()
    config = store.runtime('Alpha config')['configuration'].copy()
    config.update(configuration_name=CONFIG_NAME, active=False, execution_mode='parallel',
        display_window_scheduler_visual=False, optimization_start_date='01/01/2027 00:00',
        optimization_end_date='31/12/2027 23:30', optimization_granularity_in_minutes=30,
        dispatch_policy='Flexible', planning_horizon_hours=48., replan_interval_minutes=30,
        price_foresight='Realistic foresight', price_run_synthetic_distribution=False,
        price_series_start=0, price_series_stop=1, generation_run_synthetic_distribution=True,
        generation_profile='Observed values', generation_series_start=0, generation_series_stop=100,
        bess_run_synthetic_distribution=False, bess_series_start=0, bess_series_stop=1,
        optimization_combined_series_subset=100)
    config = store.save_configuration(config)
    asset = store.runtime(CONFIG_NAME)['asset']
    settings = load_active_runtime(CONFIG_NAME)
    settings.update(solver_time_limit_seconds=300, use_persistent_lp=True,
        execute_locked_schedule_directly=True, curtailment_penalty=0., trade_signal_penalty=0.)
    plan = resource_plan(100, 96, cpu_fraction=1.0)
    assert plan['workers'] == plan['available_cpus'] == 32, plan
    stamp = datetime.now(ZoneInfo('Australia/Sydney')).strftime('%Y%m%dT%H%M%S%z')
    run_dir = ROOT / '2_Optimizer/optimizer/2_Optimizer/Optimization_data/configurations' / 'Alpha_seasonal_forecast_MC' / f'run-{stamp}-100'
    run_dir.mkdir(parents=True)
    rng = np.random.default_rng(SEED)
    quarter_pools = {q: {} for q in range(1, 5)}
    hashes = {}
    for year in range(2022, 2027):
        path = FORECASTS / f'{year}.parquet'
        with path.open('rb') as stream:
            hashes[str(path)] = hashlib.file_digest(stream, 'sha256').hexdigest()
        f = pd.read_parquet(path, columns=['actual_h1', *[f'predicted_h{h}' for h in range(1, 97)]])
        for q in range(1, 5):
            quarter = f.loc[f.index.quarter == q]
            expected = pd.date_range(pd.Timestamp(year=year, month=3*q-2, day=1),
                pd.Timestamp(year=year+(q == 4), month=1 if q == 4 else 3*q+1, day=1),
                freq='30min', inclusive='left')
            if quarter.empty or not quarter.index.equals(expected):
                continue
            assert np.isfinite(quarter.to_numpy()).all()

            origin_rows = quarter
            actual = quarter.actual_h1.to_numpy()
            predicted = origin_rows.drop(columns='actual_h1').to_numpy()
            quarter_pools[q][year] = (origin_rows.index, actual, predicted)
    assert [sorted(quarter_pools[q]) for q in range(1, 5)] == [list(range(2022,2027))]*2 + [list(range(2022,2026))]*2
    print('Eligible source years by quarter:', {q: sorted(pool) for q, pool in quarter_pools.items()}, flush=True)
    generation_path = ROOT / '2_Optimizer/optimizer/1_Dataset/1_Raw_data/B1M_historical_generation_resampled_Alpha.csv'
    gen = pd.read_csv(generation_path, parse_dates=['Date']).set_index('Date').resample('30min').mean() * 0.5
    assert len(gen.columns) == 100 and np.isfinite(gen.to_numpy()).all()

    static = {}
    jobs = []
    for index in range(100):
        selected = {q: int(rng.choice(sorted(quarter_pools[q]))) for q in range(1, 5)}

        reference_year = 2028 if calendar.isleap(selected[1]) else 2027
        dates = pd.date_range(f'{reference_year}-01-01', f'{reference_year+1}-01-01', freq='30min', inclusive='left')
        cfg = copy.deepcopy(config)
        cfg.update(optimization_start_date=f'01/01/{reference_year} 00:00',
                   optimization_end_date=f'31/12/{reference_year} 23:30')
        cfg = CsvTableStore._derived_configuration(cfg)
        loader = DynamicDataLoader(store=SnapshotStore(cfg, asset))
        if reference_year not in static:
            dataset = pd.DataFrame({'Date': dates})
            for frame in [loader.load_lgc(), loader.load_tariff(), loader.load_physical_constraints()]:
                dataset = dataset.merge(frame, on='Date', validate='one_to_one')
            assert len(dataset) == len(dates) and not dataset.isna().any().any()
            static[reference_year] = dataset
        actual_parts, forecast_parts = [], []
        for q in range(1, 5):
            source_dates, actual, forecast = quarter_pools[q][selected[q]]
            target = dates[dates.quarter == q]
            assert len(source_dates) == len(target)
            for field in ('month', 'day', 'hour', 'minute'):
                np.testing.assert_array_equal(getattr(source_dates, field), getattr(target, field))
            actual_parts.append(actual)
            forecast_parts.append(forecast)
        actual_values = np.concatenate(actual_parts)
        predicted_values = np.concatenate(forecast_parts)

        eligible_gen_years = [y for y in range(2027, 2057)
                              if calendar.isleap(y) == calendar.isleap(reference_year)]
        generation_year = int(rng.choice(eligible_gen_years))
        generation_curve = str(rng.choice(gen.columns))
        selected_gen = gen.loc[gen.index.year == generation_year, generation_curve]
        assert len(selected_gen) == len(dates)
        for field in ('month', 'day', 'hour', 'minute'):
            np.testing.assert_array_equal(getattr(selected_gen.index, field), getattr(dates, field))
        local_settings = dict(settings, report_start=dates[0].isoformat())
        inputs = dict(dataset=static[reference_year],
            price_actual=pd.DataFrame({'Date': dates, 'Forecast': actual_values}),
            price_predicted=pd.DataFrame({'Date': dates, 'Forecast': predicted_values[:, 0]}),
            generation=pd.DataFrame({'Date': dates, 'Generation': selected_gen.to_numpy()}),
            price_vintages=None, bess_sizes=loader.load_bess_sizes('F1'),
            items=[('Forecast', 'Generation', 0)], settings=local_settings)
        folder = run_dir / f'scenario-{index:03d}'
        folder.mkdir()
        write_shared_inputs(inputs, folder / 'inputs')
        np.save(folder / 'forecast_matrix.npy', predicted_values, allow_pickle=False)
        sampling = dict(scenario=index+1, quarter_source_years=selected,
            generation_year=generation_year, generation_curve=generation_curve,
            reference_year=reference_year, intervals=len(dates))
        write_json(folder / 'configuration.json', dict(configuration=cfg, runtime=local_settings,
            asset=asset, sampling=sampling))
        jobs.append(dict(folder=str(folder), **sampling))
    manifest = dict(asset='Alpha', scenarios=100, seed=SEED, jobs=jobs, resource_plan=plan,
        forecast_method='ML', source_forecast_hashes=hashes, generation_pool=str(generation_path),
        optimization_prices='48-hour forecast vintage available at each 30-minute decision',
        settlement_prices='Observed prices paired with the sampled forecast origins',
        seasonality='Price Q1 draws only Q1, Q2 only Q2, Q3 only Q3, Q4 only Q4. Generation uses one intact randomly selected year and one Monte Carlo curve per run. Month, day and hour preserved.',
        leap_days='Retained: use a leap reference calendar exactly when price Q1 is from 2024; sample an intact generation year with the same leap calendar.',
        boundary_forecasts='Forecast horizons crossing a bootstrapped quarter boundary retain the original forecast vintage; the next quarter settlement is the independently sampled quarter.',
        physical_model='Current Alpha F1 design. Each simulated year begins at age zero and configured initial SoC; state carries continuously across quarters.',
        resolution_minutes=30, dispatch_policy='Flexible', replan_minutes=30,
        planning_horizon_hours=48, revenue_metric='energy_revenue')
    write_json(run_dir / 'sampling_manifest.json', manifest)
    write_json(HERE / 'alpha_monte_carlo_job.json', dict(run_directory=str(run_dir), status='prepared', scenarios=100, workers=32))
    return run_dir, manifest

def load_half_hour_run_collection(paths):

    import numpy as np
    import pandas as pd
    from matplotlib.dates import date2num
    from revenue_analysis import validate_energy_export
    arrays, dates_list = [], []
    for source in map(Path, paths):
        metadata = validate_energy_export(source)
        assert metadata['scenario_count'] == 1
        frame = pd.read_csv(source, parse_dates=['interval_date'])
        dates = pd.DatetimeIndex(frame.pop('interval_date'))
        assert dates.equals(pd.date_range(dates[0], dates[-1], freq='30min'))
        assert frame.shape[1] == 1 and np.isfinite(frame.to_numpy()).all()
        arrays.append(np.column_stack([date2num(dates), frame.iloc[:, 0].to_numpy()]))
        dates_list.append(dates)
    dates = dates_list[0].append(dates_list[1:])
    raw = np.concatenate(arrays)
    return raw, dates, dict(simulations=len(paths), interval_minutes=30, points=len(raw),
        first_interval=dates.min(), last_interval=dates.max(), bess_design=0)

def load_hourly_run_collection(paths):

    import numpy as np
    import pandas as pd
    from matplotlib.dates import date2num
    from revenue_analysis import validate_energy_export
    arrays, dates_list = [], []
    for source in map(Path, paths):
        metadata = validate_energy_export(source)
        assert metadata['scenario_count'] == 1
        frame = pd.read_csv(source, parse_dates=['interval_date'])
        dates = pd.DatetimeIndex(frame.pop('interval_date'))
        assert dates.equals(pd.date_range(dates[0], dates[-1], freq='30min'))
        assert frame.shape[1] == 1 and np.isfinite(frame.to_numpy()).all()
        hours = dates.floor('h')
        assert pd.Series(1, index=hours).groupby(level=0).sum().eq(2).all()
        hourly = pd.Series(frame.iloc[:, 0].to_numpy(), index=hours).groupby(level=0).sum()
        np.testing.assert_allclose(hourly.sum(), frame.iloc[:, 0].sum(), rtol=1e-12, atol=1e-6)
        arrays.append(np.column_stack([date2num(hourly.index), hourly.to_numpy()]))
        dates_list.append(hourly.index)
    dates = dates_list[0].append(dates_list[1:])
    raw = np.concatenate(arrays)
    return raw, dates, dict(simulations=len(paths), hours=len(raw), points=len(raw),
        first_hour=dates.min(), last_hour=dates.max(), partial_hours=0, bess_design=0)

def report(run_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from matplotlib.lines import Line2D
    from matplotlib.ticker import StrMethodFormatter
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / 'sampling_manifest.json').read_text())
    paths = [Path(job['folder']) / 'optimization_results_detailed.csv' for job in manifest['jobs']]
    assert len(paths) == 100 and all((p.parent / 'completed.json').exists() for p in paths)
    solver_audit = []
    for job, path in zip(manifest['jobs'], paths):
        completion = json.loads((path.parent / 'completed.json').read_text())
        diagnostics = json.loads((path.parent / 'solver_stats.json').read_text())
        assert completion['quarter_energy_totals_verified']
        assert diagnostics['simulation_updates'] == diagnostics['lp_solves'] == job['intervals']
        assert diagnostics['committed_updates'] == 0
        solver_audit.append(dict(scenario=job['scenario'], **diagnostics))
    raw, dates, stats = load_half_hour_run_collection(paths)
    notebook_path = HERE / 'typical_day_raw_boxplots.ipynb'
    notebook = json.loads(notebook_path.read_text())
    ns = dict(Path=Path, np=np, pd=pd, plt=plt, Line2D=Line2D, StrMethodFormatter=StrMethodFormatter)
    for cell_index, name in [(2, 'grouped_boxes'), (4, 'plot_revenue_boxes')]:
        tree = ast.parse(''.join(notebook['cells'][cell_index]['source']))
        fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(notebook_path), 'exec'), ns)
    exec(''.join(notebook['cells'][3]['source']), ns)
    labels = [f'{slot // 2:02d}:{(slot % 2) * 30:02d}' for slot in range(48)]
    slots = dates.hour.to_numpy() * 2 + dates.minute.to_numpy() // 30
    boxes, percentiles, retained = ns['grouped_boxes'](raw, slots, range(48), labels)
    assert retained == sum(job['intervals'] for job in manifest['jobs'])
    levels = [0,1,2,3,4,5,20,35,50,65,80,95,96,97,98,99,100]
    table = pd.DataFrame(percentiles, index=labels, columns=[f'P{x}' for x in levels])
    table['Mean'] = [b['mean'] for b in boxes]
    table['Observations'] = [(slots == slot).sum() for slot in range(48)]
    assert np.isfinite(table.to_numpy()).all()
    assert (np.diff(percentiles, axis=1) >= 0).all()
    assert table['Observations'].nunique() == 1
    np.testing.assert_allclose((table['Mean'] * table['Observations']).sum(),
        raw[:, 1].sum(), rtol=1e-12, atol=1e-6)
    table.to_csv(HERE / 'alpha_100_runs_half_hourly_revenue_percentiles.csv', index_label='Interval start')
    for full_range, suffix in [(False, 'p1_p99'), (True, 'p0_p100')]:
        path = HERE / f'typical_day_half_hourly_energy_revenue_{suffix}.png'
        ns['plot_revenue_boxes'](boxes, percentiles, labels, 'Alpha: typical-day half-hourly energy revenue',
            'Time of day (30-minute interval start)', show_mean=True, full_range=full_range, save_path=path)
        fig = plt.gcf()
        assert fig.axes[1].get_ylim() == ((0.,100.) if full_range else (1.,99.))
        plt.close(fig)
        print('SAVED:', path, flush=True)
    write_json(HERE / 'alpha_100_runs_chart_provenance.json', dict(run_directory=str(run_dir),
        source_csvs=[str(p) for p in paths], statistics=stats, sampling=manifest, solver_audit=solver_audit,
        scheduling=json.loads((run_dir / 'scheduling.json').read_text()) if (run_dir / 'scheduling.json').exists() else manifest['resource_plan'],
        percentile_method='NumPy linear empirical quantiles; P0=min, P100=max; median=P50',
        solver_recovery='Initial primal feasibility tolerance 1e-8; an infeasibility cold retry uses 1e-7 with unchanged independent physical verification and constraint bounds.',
        model_sha256=hashlib.sha256((ROOT / '2_Optimizer/optimizer/rolling_lp.py').read_bytes()).hexdigest(),
        aggregation='Original 30-minute energy revenues pooled into 48 time-of-day slots; no hourly aggregation or tail filtering; equal observation weights.'))
    write_json(HERE / 'alpha_monte_carlo_job.json', dict(run_directory=str(run_dir), status='complete',
        scenarios=100, workers=manifest['resource_plan']['workers'], observations=retained))

    first = ''.join(notebook['cells'][1]['source'])
    first = '\n'.join(line for line in first.splitlines() if not line.startswith(('SOURCE_CSV =', 'validate_energy_export(SOURCE_CSV)', 'print("Available BESS designs:', 'SOURCE_MANIFEST =', 'SOURCE_CSVS =', 'from rerun_alpha_quarter_forecasts import')))
    first += '\nimport json\nfrom rerun_alpha_quarter_forecasts import load_hourly_run_collection, load_half_hour_run_collection\n'
    first += f'SOURCE_MANIFEST = Path({str(run_dir / "sampling_manifest.json")!r})\n'
    first += 'SOURCE_CSVS = [Path(job["folder"]) / "optimization_results_detailed.csv" for job in json.loads(SOURCE_MANIFEST.read_text())["jobs"]]\n'
    notebook['cells'][1]['source'] = first.splitlines(keepends=True)
    second = ''.join(notebook['cells'][2]['source'])
    replacement = '''raw, dates, stats = load_hourly_run_collection(SOURCE_CSVS)
hour_labels = [f"{hour:02d}:00" for hour in range(24)]
hourly_risk = hourly_risk_summary(raw, dates.hour.to_numpy())
hourly_contributions = hourly_revenue_contributions(raw, dates.hour.to_numpy())
boxes, hourly_percentiles, retained_points = grouped_boxes(
    raw, dates.hour.to_numpy(), range(24), hour_labels)
del raw

half_hour_raw, half_hour_dates, half_hour_stats = load_half_hour_run_collection(SOURCE_CSVS)
half_hour_labels = [f"{slot // 2:02d}:{(slot % 2) * 30:02d}" for slot in range(48)]
half_hour_slots = half_hour_dates.hour.to_numpy() * 2 + half_hour_dates.minute.to_numpy() // 30
half_hour_boxes, half_hour_percentiles, half_hour_retained = grouped_boxes(
    half_hour_raw, half_hour_slots, range(48), half_hour_labels)
del half_hour_raw

'''
    marker = 'with TemporaryDirectory(prefix="raw_hourly_boxplots_")'
    start = second.index(marker) if marker in second else second.index('raw, dates, stats = load_hourly_run_collection(SOURCE_CSVS)')
    end = second.index('print(f"BESS', start)
    second = second[:start] + replacement + second[end:]
    second = second.replace('Full P0–P100 data: {retained_points:,} observations in the typical-day views',
        'Full P0–P100 data: {half_hour_retained:,} half-hour observations across 48 typical-day slots')
    notebook['cells'][2]['source'] = second.splitlines(keepends=True)
    intro = ''.join(notebook['cells'][0]['source'])
    intro = intro.replace('is being regenerated from', 'uses results from').replace(
        'The source collection is pinned below after successful completion.',
        'The source collection is pinned below to these 100 completed runs.')
    notebook['cells'][0]['source'] = intro.splitlines(keepends=True)
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            cell['outputs'] = []
            cell['execution_count'] = None
    notebook_path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n')
    print('VERIFIED: 100 completed scenarios;', retained, 'half-hour observations in 48 slots; seasonality and quarterly energy reconciliation passed.', flush=True)

def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--report':
        report(Path(sys.argv[2]))
        return
    if len(sys.argv) == 3 and sys.argv[1] == '--retry':
        folder = Path(sys.argv[2])
        assert not (folder / 'completed.json').exists()
        print('RETRY:', folder, flush=True)
        print('COMPLETED:', solve_case(folder), flush=True)
        return
    run_dir, manifest = prepare()
    print('RUN DIRECTORY:', run_dir, flush=True)
    total = sum(job['intervals'] for job in manifest['jobs'])
    futures = {}
    with ProcessPoolExecutor(max_workers=32, mp_context=mp.get_context('spawn')) as pool:
        for job in manifest['jobs']:
            futures[pool.submit(solve_case, job['folder'])] = job
        completed = 0
        while futures:
            done, _ = wait(futures, timeout=15, return_when=FIRST_COMPLETED)
            for future in done:
                job = futures[future]
                try:
                    future.result()
                except Exception as error:
                    failures.append(dict(folder=job['folder'], error=str(error)))
                    print('FAILED:', json.dumps(failures[-1]), flush=True)
                else:
                    completed += 1
                del futures[future]
            windows = 0
            for job in manifest['jobs']:
                p = Path(job['folder']) / 'progress.json'
                if p.exists():
                    windows += json.loads(p.read_text())['completed_windows']
            state = dict(status='running', completed_scenarios=completed, total_scenarios=100,
                failed_scenarios=len(failures), completed_windows=windows, total_windows=total, workers=32)
            write_json(run_dir / 'progress.json', state)
            print('PROGRESS:', json.dumps(state), flush=True)
    if failures:
        write_json(run_dir / 'failures.json', failures)
        write_json(run_dir / 'progress.json', dict(state, status='incomplete'))
        raise RuntimeError(f'{len(failures)} scenarios failed; see {run_dir / "failures.json"}. Retry them before reporting.')
    write_json(run_dir / 'progress.json', dict(status='complete', completed_scenarios=100,
        total_scenarios=100, completed_windows=total, total_windows=total, workers=32))
    report(run_dir)

if __name__ == '__main__':
    main()
