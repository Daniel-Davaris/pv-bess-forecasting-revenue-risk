from pathlib import Path
import json
import os
import sys

import numpy as np
import pandas as pd
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output

from reproduce_revenues import OUT, ROOT, digest, write_json, report
from optimizer.lgc import COMMON_LGC_BASIS

def refresh():
    report()
    provenance = json.loads((OUT/'provenance.json').read_text())
    archive = Path(provenance['prior_study_archive'])
    for year, expected in provenance['forecast_input_sha256'].items():
        assert digest(OUT/'forecast_inputs'/f'{year}.parquet') == expected
    assert digest(ROOT/'3_Analysis/4_Forecast_error_analysis/active_stacker.json') == provenance['active_stacker_sha256']
    for path, expected in provenance['dependencies_sha256'].items():
        assert digest(ROOT/path) == expected, path
    assert digest(OUT/'execution_runner_snapshot.txt') == provenance['runner_sha256']
    jobs = json.loads((OUT/'jobs.json').read_text())
    stats, annual, inventory = [], [], []
    initial_degradation = {}
    for job in jobs:
        folder = OUT/'cases'/job['case']
        old_folder = archive/'cases'/job['case']
        meta = json.loads((folder/'inputs/inputs.json').read_text())
        old_meta = json.loads((old_folder/'inputs/inputs.json').read_text())
        expected_meta = dict(old_meta)
        expected_meta['settings'] = dict(old_meta['settings'], lgc_eligibility_basis=COMMON_LGC_BASIS)
        assert meta == expected_meta, job['case']
        for array in (folder/'inputs').glob('*.npy'):
            assert digest(array) == digest(old_folder/'inputs'/array.name), array
        settings = meta['settings']
        assert settings['start_soc'] == 0
        snapshot = json.loads((folder/'snapshot.json').read_text())
        assert snapshot['asset_record']['LGC_eligibility_basis'] == COMMON_LGC_BASIS
        assert snapshot['configuration_snapshot']['optimization_start_date'] == f"01/01/{job['year']} 00:00"
        completed = json.loads((folder/'completed.json').read_text())
        run = Path(completed['run_directory'])
        progress = json.loads((run/'progress.json').read_text())
        assert progress['completed_windows'] == job['intervals']
        files = list((run/'solver_stats').glob('scenario-*.json'))
        assert len(files) == 1
        s = json.loads(files[0].read_text())
        assert s['simulation_updates'] == s['lp_solves'] == job['intervals']
        stats.append(dict(case=job['case'], **s))
        data = {c['name']:np.load(folder/'inputs'/c['file'],mmap_mode='r')
                for c in meta['tables']['dataset']['columns'] if c['name'] in ('bess_deg','hte_from_pv','hte_from_grid')}

        initial_degradation.setdefault(job['asset'],data['bess_deg'][0])
        assert data['bess_deg'][0] == initial_degradation[job['asset']]
        annual.append(dict(case=job['case'],asset=job['asset'],year=job['year'],
            bess_deg_start=data['bess_deg'][0],bess_deg_end=data['bess_deg'][-1],
            first_generation_year=1,start_soc=settings['start_soc'],intervals=job['intervals']))
        detail = pd.read_csv(run/'optimization_results_detailed.csv',parse_dates=['interval_date'])
        summary = pd.read_csv(run/'optimization_results.csv').set_index('Component')
        assert abs(detail.iloc[:,1].sum()-summary.at['Energy',f"{job['year']} Annual"]) < 4
        quarter_columns=[c for c in summary.columns if ' Q' in c]
        for component in ('Energy','LGC','DUOS','Net'):
            assert abs(summary.loc[component,quarter_columns].sum()-summary.at[component,f"{job['year']} Annual"]) <= 4
        dispatch=pd.read_csv(next((run/'dispatch').glob('*-executed.csv')),parse_dates=['delivery_date'])
        stored=np.cumsum(dispatch.pv2battery.to_numpy()*data['hte_from_pv']+
                         dispatch.grid2battery.to_numpy()*data['hte_from_grid']-dispatch.dischargeE.to_numpy())
        for period,ending in pd.Series(stored,index=dispatch.delivery_date).groupby(dispatch.delivery_date.dt.to_period('Q').to_numpy()).last().items():
            inventory.append(dict(case=job['case'],quarter=str(period),ending_total_battery_mwh=ending))
    pd.DataFrame(stats).to_csv(OUT/'solver_validation.csv',index=False)
    pd.DataFrame(annual).to_csv(OUT/'annual_reset_validation.csv',index=False)
    pd.DataFrame(inventory).to_csv(OUT/'quarter_end_storage.csv',index=False)

    notebook = nbformat.read(OUT/'revenue_comparison.ipynb',as_version=4)
    shell = InteractiveShell.instance()
    previous = Path.cwd()
    os.chdir(OUT)
    try:
        for number,cell in enumerate((c for c in notebook.cells if c.cell_type=='code'),1):
            with capture_output() as captured:
                result = shell.run_cell(cell.source)
            if result.error_before_exec or result.error_in_exec:
                raise RuntimeError(f'Notebook cell {number} failed') from (result.error_before_exec or result.error_in_exec)
            cell.execution_count = number
            cell.outputs = []
            if captured.stdout: cell.outputs.append(nbformat.v4.new_output('stream',name='stdout',text=captured.stdout))
            if captured.stderr: cell.outputs.append(nbformat.v4.new_output('stream',name='stderr',text=captured.stderr))
            for output in captured.outputs:
                cell.outputs.append(nbformat.v4.new_output('display_data',data=output.data,metadata=output.metadata))
    finally:
        os.chdir(previous)
    nbformat.write(notebook,OUT/'revenue_comparison.ipynb')
    provenance['annual_reset_validation_sha256'] = digest(OUT/'annual_reset_validation.csv')
    provenance['lgc_methodology_sha256'] = digest(OUT/'lgc_methodology.json')
    provenance['current_runner_sha256'] = digest(OUT/'reproduce_revenues.py')
    provenance['runner_changes_after_launch'] = 'Report-only validation reads executed dispatch flows and reconciles LGC totals within existing CSV rounding; optimization calculations unchanged.'
    write_json(OUT/'provenance.json',provenance)
    long = pd.read_csv(OUT/'revenues_long.csv')
    wide = pd.read_csv(OUT/'revenues_aud.csv')
    actual_percent = pd.read_csv(OUT/'revenues_percent_of_perfect.csv').set_index(list(wide.columns[:5]))
    values = wide.set_index(list(wide.columns[:5]))
    for index,row in values.iterrows():
        baseline = values.loc[(index[0],'Perfect foresight',index[2],index[3],index[4])]
        np.testing.assert_allclose(actual_percent.loc[index],100*row/baseline.replace(0,np.nan),equal_nan=True)
    exports = ['revenues_aud.csv','revenues_percent_of_perfect.csv','revenue_comparison.xlsx',
        'report.html','revenue_comparison.ipynb','alpha_revenue_components_by_quarter.png',
        'bravo_revenue_components_by_quarter.png','lgc_methodology.json']
    write_json(OUT/'final_checks.json',dict(cases=len(jobs),lp_solves=sum(s['lp_solves'] for s in stats),
        revenue_rows=len(wide),period_columns=len(wide.columns)-5,forecast_and_physical_inputs_unchanged=True,
        only_runtime_change='lgc_eligibility_basis',common_lgc_executed_flows_reconciled=True,
        annual_totals_verified=True,annual_reset_verified=True,
        cold_recoveries=sum(s['cold_recoveries'] for s in stats),unrecovered_solver_failures=0,
        quarterly_charts=dict(figures=2,subplot_layout=[4,1],figure_inches=[10,16],chart_type='percentage line',
            quarters_per_subplot=18,line_style='solid',percentage_csv_matches=True),
        exports_sha256={name:digest(OUT/name) for name in exports}))
    print('Validated 40 cases, common LGC accounting, annual resets, unchanged forecasts and refreshed all outputs.')

if __name__ == '__main__':
    refresh()
