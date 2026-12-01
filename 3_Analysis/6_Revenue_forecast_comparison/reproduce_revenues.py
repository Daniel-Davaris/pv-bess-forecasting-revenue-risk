from pathlib import Path
import argparse
import copy
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'2_Optimizer'),str(ROOT/'3_Analysis/4_Forecast_error_analysis')]
import numpy as np
import pandas as pd
from optimizer.configuration import DynamicDataLoader, CsvTableStore
from optimizer.shared_inputs import write_shared_inputs, read_shared_inputs
from optimizer.lgc import COMMON_LGC_BASIS

RUNS = [dict(run='Run 1',run_id='NSW_20190101-20260701_8fc45d706a79',start='2022-01-01',end='2024-01-01'),
        dict(run='Run 2',run_id='NSW_20190101-20260701_dad9030248e2',start='2024-01-01',end='2026-01-01'),
        dict(run='Run 3',run_id='NSW_20190101-20260701_bbf05f310d25',start='2026-01-01',end='2026-07-01')]
METHODS = {'perfect':'Perfect foresight','ml':'ML','operating_protocol':'Moving average','naive':'Previous-day naive'}
OLD_NAMES = {'perfect':'Perfect foresight','ml':'ML','operating_protocol':'Moving average','naive':'Last 48 hours'}
ASSETS = ['Alpha',"Bravo"]
SOURCE_TEXT = Path('/home/ec2-user/.codex/attachments/b31a8056-9eb2-4a60-b6fb-b04fb41a4821/Pasted text.txt')
LGC_NOTE = ('Both assets use renewable generation after curtailment, including solar charging, '
    'with network-loss adjustment on direct and estimated eventual solar-battery exports. '
    'Grid charging/discharging earns no LGCs and does not subtract solar entitlement. '
    'Generation-time accrual assumes the solar input is net of solar auxiliaries, uses the configured PV injection '
    'factor as the MLF proxy, and assumes stored solar is eventually exported at current battery efficiencies. '
    'This is a CER-informed modelling approximation, not verified site certificate reconciliation. '
    'Existing asset-specific LGC prices are retained.')

def write_lgc_methodology():
    write_json(OUT/'lgc_methodology.json', {
        'basis': COMMON_LGC_BASIS, 'assets': ASSETS,
        'eligible_mwh_formula': 'PV_to_grid + PV_to_battery - (1 - MLF) * (PV_to_grid + PV_to_battery * eta_pv_charge * eta_discharge)',
        'revenue_formula': 'eligible_MWh * asset_LGC_price_at_generation',
        'notes': LGC_NOTE,
        'boundary_limitation': 'The network adjustment on stored solar is accrued at charging, not actual export; quarter/year boundary inventory and subsequent efficiency or MLF changes can differ from metered certificate-period quantities.',
        'reference': 'https://cer.gov.au/schemes/renewable-energy-target/large-scale-renewable-energy-target/large-scale-generation-certificates/calculate-large-scale-generation-certificate-entitlements/sub-metering-lgc-methodology-power-stations-utility-scale-battery-energy-storage-system',
        'reference_checked_utc': '2026-10-15'})

def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def write_json(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=str)+'\n');tmp.replace(path)

def original_cases():
    raw=SOURCE_TEXT.read_text(); (OUT/'original_pasted_results.txt').write_text(raw)
    rows=[];header=None
    for row in csv.reader(io.StringIO(raw),delimiter='\t'):
        if not row or not row[0].strip():continue
        if row[0]=='Asset': header=[' '.join(x.split()) for x in row];continue
        if '%' in row[5]:continue
        rec=dict(zip(header,row))
        for col in header[5:]:
            text=rec[col].replace('$','').replace(',','').replace(' ','')
            rec[col]=0.0 if text in ('','-') else float(text)
        rows.append(rec)
    old=pd.DataFrame(rows);old.to_csv(OUT/'original_revenues_aud.csv',index=False)
    base=ROOT/'2_Optimizer/optimizer/2_Optimizer/Optimization_data/configurations'
    candidates=[]
    for path in base.glob('*/run-*/configuration.json'):
        summary=path.parent/'optimization_results.csv'
        if summary.exists():candidates.append((path,json.loads(path.read_text()),pd.read_csv(summary)))
    matches={}
    for asset in ASSETS:
        for method,old_name in OLD_NAMES.items():
            ref=old.loc[(old.Asset==asset)&(old['Price model']==old_name)].set_index('Revenue component')
            best=None
            for p,snapshot,table in candidates:
                c=snapshot['configuration']
                if c['asset']!=asset:continue
                actual_method='perfect' if c.get('price_foresight')=='Perfect foresight' else c.get('forecast_method')
                if method!=actual_method:continue
                tab=table.set_index('Component');cols=list(old.columns[5:])
                if not set(cols).issubset(tab):continue
                delta=float(np.abs(np.abs(tab.loc[ref.index,cols].to_numpy())-np.abs(ref[cols].to_numpy())).max())
                if best is None or delta<best[0]:best=(delta,p,snapshot)
            if best is None or best[0]>2:raise ValueError(f'Cannot match original {asset}/{method}: {best}')
            matches[f'{asset}|{method}']={'max_original_rounding_delta_aud':best[0],'source_run':str(best[1].parent.relative_to(ROOT)),**best[2]}
    write_json(OUT/'original_case_matches.json',matches)
    return matches

def prepare_forecasts(run):
    from monthly_forecasts import load_monthly_forecasts
    monthly,provenance=load_monthly_forecasts(ROOT,run)
    source=ROOT/'1_ST_price_prediction/runs'/run['run_id']/'results/actual_vs_predicted_test_set.csv'
    cols=[f'{m}_h{h}' for m in ('naive','operating_protocol') for h in range(1,97)]+['actual_h1']
    tab=pd.read_csv(source,usecols=['forecast_origin',*cols],parse_dates=['forecast_origin']).set_index('forecast_origin').loc[monthly.index]
    assert np.isfinite(tab.to_numpy()).all()
    combined=tab.join(monthly[[f'predicted_h{h}' for h in range(1,97)]])
    assert combined.index.equals(pd.date_range(run['start'],run['end'],freq='30min',inclusive='left'))
    for year,g in combined.groupby(combined.index.year):
        g.to_parquet(OUT/'forecast_inputs'/f'{year}.parquet')
    provenance['baseline_source']=str(source.relative_to(ROOT));provenance['baseline_sha256']=digest(source)
    return provenance

class SnapshotStore:
    def __init__(self,configuration,asset):self.configuration=configuration;self.asset=asset
    def runtime(self,name=None):return {'configuration':copy.deepcopy(self.configuration),'asset':copy.deepcopy(self.asset)}

def prepare():
    if any((OUT/'cases').glob('*/run-*')):
        raise FileExistsError('Existing optimization runs found. Archive the cases folder before preparing a new study; use run to resume this study or report to rebuild its tables.')
    (OUT/'forecast_inputs').mkdir(exist_ok=True)
    write_lgc_methodology()
    matches=original_cases()
    print('Matched all eight original asset/method cases.',flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        provenance=list(pool.map(prepare_forecasts,RUNS))
    write_json(OUT/'forecast_provenance.json',provenance)
    active=ROOT/'3_Analysis/4_Forecast_error_analysis/active_stacker.json'
    write_json(OUT/'active_stacker_snapshot.json',json.loads(active.read_text()))
    store=CsvTableStore();jobs=[];input_hashes={}
    for year in range(2022,2027):
        f=pd.read_parquet(OUT/'forecast_inputs'/f'{year}.parquet'); dates=f.index
        input_hashes[str(year)]=digest(OUT/'forecast_inputs'/f'{year}.parquet')
        origins=np.repeat(dates.to_numpy(),96)
        deliveries=origins+np.tile(np.arange(96)*np.timedelta64(30,'m'),len(dates))
        index=pd.MultiIndex.from_arrays([origins,deliveries],names=['forecast_origin','Date'])
        vintages={method:pd.DataFrame({'Scenario 1':f[[f'{prefix}_h{h}' for h in range(1,97)]].to_numpy().ravel()},index=index)
                  for method,prefix in [('ml','predicted'),('naive','naive'),('operating_protocol','operating_protocol')]}
        actual=pd.DataFrame({'Date':dates,'Scenario 1':f.actual_h1.to_numpy()})
        for asset in ASSETS:

            template=matches[f'{asset}|ml'];config=copy.deepcopy(template['configuration'])
            config.update(optimization_start_date=f'01/01/{year} 00:00',optimization_end_date=dates[-1].strftime('%d/%m/%Y %H:%M'))
            config=CsvTableStore._derived_configuration(config)
            asset_record=store.runtime(asset+' config')['asset']
            loader=DynamicDataLoader(store=SnapshotStore(config,asset_record))
            generation=loader.load_generation('B1S');bess=loader.load_bess_sizes('F1')
            dataset=pd.DataFrame({'Date':dates})
            for source in [loader.load_lgc(),loader.load_tariff(),loader.load_physical_constraints()]:
                dataset=dataset.merge(source,on='Date',how='left',validate='one_to_one')
            assert not dataset.isna().any().any() and not generation.isna().any().any()
            np.testing.assert_array_equal(generation.Date,dates)
            for method in METHODS:
                source=matches[f'{asset}|{method}'];cfg=copy.deepcopy(config)
                cfg.update(price_foresight='Perfect foresight' if method=='perfect' else 'Realistic foresight',
                           price_source='A1' if method=='perfect' else 'A2',forecast_method=method,forecast_file='')
                settings=copy.deepcopy(source['runtime']);settings.update(report_start=f'{year}-01-01T00:00:00',forecast_method=method,
                    lgc_eligibility_basis=COMMON_LGC_BASIS)

                cfg['curtailment_penalty']=settings['curtailment_penalty'];cfg['trade_signal_penalty']=settings['trade_signal_penalty']
                price_predicted=actual if method=='perfect' else pd.DataFrame({'Date':dates,'Scenario 1':vintages[method]['Scenario 1'].to_numpy()[::96]})
                inputs=dict(dataset=dataset,price_actual=actual,price_predicted=price_predicted,price_vintages=vintages.get(method),
                            generation=generation,bess_sizes=bess,items=[('Scenario 1','Scenario 1',0)],settings=settings,
                            configuration_snapshot=cfg,selected_price_generation_pairs=[('Scenario 1','Scenario 1')],
                            price_generation_pool_size=1,subset_setting_saved=True)
                case=f"{asset.replace(' ','_').replace(chr(39),'')}_{method}_{year}"
                folder=OUT/'cases'/case;folder.mkdir(parents=True,exist_ok=True)
                shared=write_shared_inputs(inputs,folder/'inputs')
                write_json(folder/'snapshot.json',{'configuration_snapshot':cfg,'selected_price_generation_pairs':inputs['selected_price_generation_pairs'],
                    'price_generation_pool_size':1,'subset_setting_saved':True,'original_run':source['source_run'],'bess_sizes':bess.to_dict('records'),
                    'asset_record':asset_record,'year':year,'method':method,'asset':asset})
                jobs.append({'case':case,'year':year,'method':method,'asset':asset,'input_path':str(shared),'intervals':len(dates)})
                print('Prepared',case,len(dates),flush=True)
        del vintages,index
    write_json(OUT/'jobs.json',jobs)
    dependencies={str(p.relative_to(ROOT)):digest(p) for p in (ROOT/'2_Optimizer/optimizer').glob('*.py')}
    for asset in ASSETS:
        loader=DynamicDataLoader(asset+' config')
        for code in ['B1S','C1','D1','D2','E1','F1']:
            path=loader.resolve_source(code)
            dependencies[str(path.relative_to(ROOT))]=digest(path)
    for p in (ROOT/'2_Optimizer/optimizer/configuration_tables').glob('*.csv'):dependencies[str(p.relative_to(ROOT))]=digest(p)
    write_json(OUT/'provenance.json',dict(created_at_utc=datetime.now(timezone.utc).isoformat(),forecast_input_sha256=input_hashes,
        dependencies_sha256=dependencies,active_stacker_sha256=digest(active),jobs=len(jobs),
        runner_sha256=digest(Path(__file__)),
        period='2022-01-01 inclusive through 2026-07-01 exclusive',planning_hours=48,replan_minutes=30,
        annual_independence='Every calendar year starts with original initial SoC, empty cycle/demand history, and age-zero PV/BESS curves. Within-year degradation follows original curves. 2026 includes Jan-Jun only.',
        naive_definition='Current previous-day seasonal persistence, replacing the original Last 48 hours baseline.',
        moving_average_definition='Current operating_protocol forecast from the prediction pipeline.',
        parallelism='Independent asset/method/year processes; sequential rolling windows inside each case.'))
    print('Preparation complete: 40 independent annual cases.',flush=True)

def run_case(case):
    from optimizer.execution import run_optimizations
    folder=OUT/'cases'/case;inputs=read_shared_inputs(folder/'inputs/inputs.json')
    snap=json.loads((folder/'snapshot.json').read_text())
    inputs.update({k:snap[k] for k in ['configuration_snapshot','selected_price_generation_pairs','price_generation_pool_size','subset_setting_saved']})
    result=run_optimizations(None,inputs['items'],len(inputs['dataset']),folder/'optimization_results.csv',1,inputs=inputs)
    write_json(folder/'completed.json',dict(result.attrs))

def run_all(workers):
    jobs=json.loads((OUT/'jobs.json').read_text());pending=[j for j in jobs if not (OUT/'cases'/j['case']/'completed.json').exists()]
    from optimizer.resources import available_cpus
    workers=min(workers,available_cpus(),len(pending))
    if not pending:return report()
    print(f'Starting {len(pending)} cases on {workers} concurrent processes.',flush=True)
    def launch(job):
        folder=OUT/'cases'/job['case']
        with (folder/'run.log').open('w') as stream:
            p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'case','--case',job['case']],stdout=stream,stderr=subprocess.STDOUT)
        if p.returncode:raise RuntimeError(f"{job['case']} failed; see {folder/'run.log'}")
        return job['case']
    failures=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures={pool.submit(launch,j):j for j in pending}
        for future in as_completed(futures):
            try:print('Completed',future.result(),flush=True)
            except Exception as e:failures.append(str(e));print('FAILED',e,flush=True)
    if failures:raise RuntimeError('\n'.join(failures))
    report()

def report():
    write_lgc_methodology()
    jobs=json.loads((OUT/'jobs.json').read_text());rows=[];checks=[]
    for job in jobs:
        folder=OUT/'cases'/job['case'];completed=json.loads((folder/'completed.json').read_text())
        rd=Path(completed['run_directory']);table=pd.read_csv(rd/'optimization_results.csv').set_index('Component')
        detail=pd.read_csv(rd/'optimization_results_detailed.csv',parse_dates=['interval_date'])
        expected=pd.date_range(f"{job['year']}-01-01",'2026-07-01' if job['year']==2026 else f"{job['year']+1}-01-01",freq='30min',inclusive='left')
        assert pd.DatetimeIndex(detail.interval_date).equals(expected)
        meta=json.loads((folder/'inputs/inputs.json').read_text())
        assert meta['settings']['lgc_eligibility_basis'] == COMMON_LGC_BASIS
        data={c['name']:np.load(folder/'inputs'/c['file'],mmap_mode='r')
              for c in meta['tables']['dataset']['columns'] if c['name'] in ('hte_from_pv','hte2grid','LGC')}
        dispatch_files=list((rd/'dispatch').glob('*-executed.csv'))
        assert len(dispatch_files)==1
        dispatch=pd.read_csv(dispatch_files[0],parse_dates=['delivery_date'])
        assert pd.DatetimeIndex(dispatch.delivery_date).equals(expected) and dispatch.reported.all()
        pv=dispatch.pv2grid.to_numpy();charging=dispatch.pv2battery.to_numpy()

        lgc_mwh=pv+charging-(1-meta['settings']['tlf_pv_injection'])*(pv+charging*data['hte_from_pv']*data['hte2grid'])
        lgc_revenue=pd.Series(lgc_mwh*data['LGC'],index=expected)
        for quarter,value in lgc_revenue.groupby(expected.to_period('Q')).sum().items():
            assert abs(value-table.at['LGC',f'{quarter.year} Q{quarter.quarter}'])<1

        assert abs(lgc_revenue.sum()-table.at['LGC',f"{job['year']} Annual"])<4
        by_q=detail.set_index('interval_date').iloc[:,0].groupby(detail.interval_date.dt.to_period('Q').to_numpy()).sum()
        for period,value in by_q.items():assert abs(value-table.at['Energy',f'{period.year} Q{period.quarter}'])<1
        for col in table.columns.drop('Model'):
            assert abs(table.at['Net',col]-(table.at['Energy',col]+table.at['LGC',col]-table.at['DUOS',col]))<=4
        for component,row in table.iterrows():
            for period,value in row.drop('Model').items():
                rows.append({'Asset':job['asset'],'Price model':METHODS[job['method']],'Dispatch mode':'Flexible','Granularity':'30-minute',
                             'Revenue component':component,'Period':period.replace('2026 Annual','2026 H1 total'),'AUD':value})
        checks.append({'case':job['case'],'intervals':len(detail),'expected_intervals':len(expected),'run_directory':str(rd),
                       'energy_detail_matches_summary':True,'net_identity_within_rounding':True,
                       'common_lgc_executed_flows_reconciled':True})
    long=pd.DataFrame(rows);keys=['Asset','Price model','Dispatch mode','Granularity','Revenue component']
    periods=[]
    for year in range(2022,2027):periods.extend([f'{year} Q{q}' for q in range(1,3 if year==2026 else 5)]+[f'{year} H1 total' if year==2026 else f'{year} Annual'])
    wide=long.pivot(index=keys,columns='Period',values='AUD').reindex(columns=periods)
    order=pd.MultiIndex.from_tuples([(a,m,'Flexible','30-minute',c) for a in ASSETS for m in METHODS.values() for c in ['Energy','LGC','DUOS','Net']],names=keys)
    wide=wide.reindex(order);percent=wide.copy()
    for idx in percent.index:
        denominator=wide.loc[(idx[0],'Perfect foresight','Flexible','30-minute',idx[4])]
        percent.loc[idx]=100*wide.loc[idx]/denominator.replace(0,np.nan)
    long.to_csv(OUT/'revenues_long.csv',index=False);wide.to_csv(OUT/'revenues_aud.csv');percent.to_csv(OUT/'revenues_percent_of_perfect.csv')
    pd.DataFrame(checks).to_csv(OUT/'validation.csv',index=False)
    note='Independent calendar-year optimizations; each year resets state of charge, cycle and demand history, and PV/BESS age. 2026 is January–June only. All cases use 48-hour planning and 30-minute replanning. ML uses the current active monthly spike-aware stacker. Moving average is the operating-protocol forecast; naive now uses the previous-day profile. DUOS is a signed charge (negative means a credit); Net = Energy + LGC − DUOS. Percentages are component / perfect-foresight component × 100; a zero denominator is blank. Perfect foresight uses the same rolling 48-hour optimizer, not a full-year global optimum.'
    note += ' ' + LGC_NOTE
    html='<html><head><meta charset="utf-8"><title>Latest forecast revenue comparison</title><style>body{font-family:Arial;margin:24px}table{border-collapse:collapse;font-size:12px}th,td{border:1px solid #ccc;padding:5px;text-align:right}th{background:#eee}h2{margin-top:30px}</style></head><body><h1>Forecast revenue comparison, 2022–June 2026</h1><p>'+note+'</p>'
    for asset in ASSETS:
        html+='<h2>'+asset+' — AUD</h2>'+wide.loc[asset].reset_index().to_html(index=False,float_format=lambda x:f'{x:,.0f}',na_rep='—')
        html+='<h2>'+asset+' — % of perfect foresight</h2>'+percent.loc[asset].reset_index().to_html(index=False,float_format=lambda x:f'{x:.1f}%',na_rep='—')
    (OUT/'report.html').write_text(html+'</body></html>')
    try:
        with pd.ExcelWriter(OUT/'revenue_comparison.xlsx',engine='openpyxl') as writer:
            wide.reset_index().to_excel(writer,sheet_name='Revenue AUD',index=False)
            (percent/100).reset_index().to_excel(writer,sheet_name='Percent of perfect',index=False)
            pd.DataFrame({'Notes':[note]}).to_excel(writer,sheet_name='Method',index=False)
            pd.DataFrame(checks).to_excel(writer,sheet_name='Validation',index=False)
            for name in ['Revenue AUD','Percent of perfect']:
                ws=writer.sheets[name];ws.freeze_panes='F2';ws.auto_filter.ref=ws.dimensions
                for row in ws.iter_rows(min_row=2,min_col=6):
                    for cell in row:cell.number_format='#,##0;[Red](#,##0)' if name=='Revenue AUD' else '0.0%'
                for col in range(1,ws.max_column+1):
                    from openpyxl.utils import get_column_letter
                    ws.column_dimensions[get_column_letter(col)].width=22 if col<=5 else 16
    except ImportError:print('openpyxl unavailable; CSV/HTML produced.')
    write_json(OUT/'completed.json',{'completed_at_utc':datetime.now(timezone.utc).isoformat(),'cases':len(checks),'reported_intervals':sum(c['intervals'] for c in checks),'validation':'passed'})
    print('Saved all revenue tables and validated',len(checks),'cases.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','run','case','report']);parser.add_argument('--workers',type=int,default=40);parser.add_argument('--case')
    args=parser.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='run':run_all(args.workers)
    elif args.command=='case':run_case(args.case)
    else:report()
