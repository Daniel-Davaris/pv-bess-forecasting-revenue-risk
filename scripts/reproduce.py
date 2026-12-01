from pathlib import Path
import argparse,copy,gzip,json,os,shutil,subprocess,sys
import numpy as np,pandas as pd
ROOT=Path(__file__).resolve().parents[1]
ASSETS=('Alpha','Bravo')

def materialise():
 for source in (ROOT/'reproduction/data').rglob('*.csv.gz'):
  target=source.with_suffix('')
  if not target.exists():
   with gzip.open(source,'rb') as inp,target.open('wb') as out:shutil.copyfileobj(inp,out)

def load_forecasts(year):
 files=sorted((ROOT/'data/forecasts').glob(f'{year}Q*.parquet'))
 if not files:raise FileNotFoundError(f'No frozen forecasts for {year}')
 f=pd.concat([pd.read_parquet(p) for p in files]).sort_index()
 assert f.index.is_unique and len(f.columns)==289
 return f

def read_base(asset,year):
 path=ROOT/'data/dispatch_inputs'/f'{asset}_{year}'
 meta=json.loads(path.with_suffix('.json').read_text());tables={}
 with np.load(path.with_suffix('.npz'),allow_pickle=False) as arrays:
  for name,table in meta['tables'].items():
   cols={}
   for c in table['columns']:
    a=arrays[c['file'][:-4]].copy()
    cols[c['name']]=pd.Categorical.from_codes(a,c['categories'],ordered=c['ordered']) if 'categories' in c else a
   frame=pd.DataFrame(cols)
   if table['index_names']:frame=frame.set_index(table['index_names'])
   tables[name]=frame
 return meta,tables

def dispatch(asset,year,method,days,output):
 sys.path.insert(0,str(ROOT/'2_Optimizer'))
 from optimizer.configuration import CsvTableStore
 from optimizer.execution import run_optimizations
 meta,inputs=read_base(asset,year);f=load_forecasts(year)
 if days is not None:
  f=f.iloc[:days*48]
  for k in ['dataset','generation']:inputs[k]=inputs[k].iloc[:len(f)].copy()
 dates=f.index
 np.testing.assert_array_equal(inputs['dataset'].Date.to_numpy().astype('datetime64[ns]'),dates.to_numpy().astype('datetime64[ns]'))
 matches=json.loads((ROOT/'3_Analysis/6_Revenue_forecast_comparison/original_case_matches.json').read_text())
 source=matches[f'{asset}|{method}'];template=matches[f'{asset}|ml']
 settings=copy.deepcopy(source['runtime']);settings.update(report_start=dates[0].isoformat(),forecast_method=method,lgc_eligibility_basis=meta['settings']['lgc_eligibility_basis'],execution_mode='serial')
 cfg=copy.deepcopy(template['configuration']);cfg.update(optimization_start_date=dates[0].strftime('%d/%m/%Y %H:%M'),optimization_end_date=dates[-1].strftime('%d/%m/%Y %H:%M'))
 cfg=CsvTableStore._derived_configuration(cfg)
 cfg.update(price_foresight='Perfect foresight' if method=='perfect' else 'Realistic foresight',price_source='A1' if method=='perfect' else 'A2',forecast_method=method,forecast_file='',curtailment_penalty=settings['curtailment_penalty'],trade_signal_penalty=settings['trade_signal_penalty'])
 actual=pd.DataFrame({'Date':dates,'Scenario 1':f.actual_h1.to_numpy()})
 if method=='perfect':predicted=actual;vintages=None
 else:
  prefix={'ml':'predicted','naive':'naive','operating_protocol':'operating_protocol'}[method]
  origins=np.repeat(dates.to_numpy(),96);delivery=origins+np.tile(np.arange(96)*np.timedelta64(30,'m'),len(dates))
  index=pd.MultiIndex.from_arrays([origins,delivery],names=['forecast_origin','Date'])
  values=f[[f'{prefix}_h{h}' for h in range(1,97)]].to_numpy().ravel()
  vintages=pd.DataFrame({'Scenario 1':values},index=index)
  predicted=pd.DataFrame({'Date':dates,'Scenario 1':values[::96]})
 inputs.update(price_actual=actual,price_predicted=predicted,price_vintages=vintages,settings=settings,items=[tuple(x) for x in meta['items']],configuration_snapshot=cfg,selected_price_generation_pairs=[('Scenario 1','Scenario 1')],price_generation_pool_size=1,subset_setting_saved=True)
 output=Path(output);output.mkdir(parents=True,exist_ok=True)
 results=run_optimizations(None,inputs['items'],len(inputs['dataset']),output/'optimization_results.csv',1,inputs=inputs)
 report={'asset':asset,'year':year,'method':method,'intervals':len(f),'planning_hours':48,'replan_minutes':30,'result_metadata':dict(results.attrs)}
 (output/'reproduction.json').write_text(json.dumps(report,indent=2,default=str)+'\n');print(json.dumps(report,indent=2,default=str))

def figures(font_dir=None):
 materialise();output=ROOT/'build/figures';output.mkdir(parents=True,exist_ok=True)
 env={**os.environ,'MPLBACKEND':'Agg','RESEARCH_FIGURE_OUTPUT':str(output)}
 if font_dir:env['THESIS_FONT_DIR']=str(Path(font_dir).resolve())
 subprocess.run([sys.executable,str(ROOT/'reproduction/code/regenerate_all.py')],check=True,env=env)
 mapping=json.loads((ROOT/'data/figure_map.json').read_text());journal=ROOT/'build/journal_figures';journal.mkdir(exist_ok=True)
 for row in mapping:
  source=output/f'figure_{row["old_key"]:02d}.pdf'
  if not source.exists():raise FileNotFoundError(source)
  shutil.copy2(source,journal/row['file'])
 print(f'Generated {len(mapping)} journal figures in {journal}')

def verify():
 materialise();data=ROOT/'reproduction/data';revenues=pd.read_csv(data/'6_Revenue_forecast_comparison/revenues_long.csv')
 wide=revenues.pivot(index=['Asset','Price model','Period'],columns='Revenue component',values='AUD')
 err=float((wide.Net-wide.Energy-wide.LGC+wide.DUOS).abs().max());assert err==0
 advantages={}
 for asset in ASSETS:
  ml=wide.loc[(asset,'ML','2026 H1 total'),'Net'];avg=wide.loc[(asset,'Moving average','2026 H1 total'),'Net']
  value=100*(ml/avg-1);assert round(value,2)=={'Alpha':13.57,'Bravo':7.50}[asset];advantages[asset]=value
  for year in range(2022,2027):
   f=load_forecasts(year);meta,tables=read_base(asset,year)
   assert meta['settings']['replan_interval_minutes']==30 and meta['settings']['cycle_window_hours']==48
   np.testing.assert_array_equal(tables['dataset'].Date.to_numpy().astype('datetime64[ns]'),f.index.to_numpy().astype('datetime64[ns]'))
 p=data/'1_Revenue_distribution_analysis/alpha_hourly_contract_price_risk_annual_inputs.npz'
 with np.load(p,allow_pickle=False) as z:
  annual=z['merchant_annual_revenue'];delta=z['annual_export_mwh']*z['mean_market_prices']-z['annual_spot_export_receipts']
  observed=np.quantile(annual[:,None]+delta,.1,axis=0)
 table=pd.read_csv(data/'1_Revenue_distribution_analysis/alpha_hourly_contracting_mean_price_table.csv')
 np.testing.assert_allclose(observed,table['P-10'].to_numpy()[1:],rtol=0,atol=1e-6)
 report={'net_identity_max_error_aud':err,'H1_2026_ML_advantage_percent':advantages,'contracting_hours_verified':24,'annual_dispatch_samples':len(annual),'forecast_years_verified':5,'assets_verified':2,'figures':len(json.loads((ROOT/'data/figure_map.json').read_text()))}
 print(json.dumps(report,indent=2));(ROOT/'build').mkdir(exist_ok=True);(ROOT/'build/verification.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
 p=argparse.ArgumentParser();sp=p.add_subparsers(dest='command',required=True)
 sp.add_parser('verify');sp.add_parser('materialise');f=sp.add_parser('figures');f.add_argument('--font-dir')
 d=sp.add_parser('dispatch');d.add_argument('--asset',choices=ASSETS,default='Alpha');d.add_argument('--year',type=int,choices=range(2022,2027),default=2026);d.add_argument('--method',choices=['ml','naive','operating_protocol','perfect'],default='ml');d.add_argument('--days',type=int);d.add_argument('--output',default=str(ROOT/'build/dispatch'))
 a=p.parse_args()
 if a.command=='verify':verify()
 elif a.command=='materialise':materialise()
 elif a.command=='figures':figures(a.font_dir)
 else:dispatch(a.asset,a.year,a.method,a.days,a.output)
