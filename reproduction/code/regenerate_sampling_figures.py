from figure_style import *
from dataclasses import replace
from pathlib import Path
import pandas as pd,gzip,pickle,sys
from original_sampler import SamplingConfig,PlotStyle
from original_sampler.step_02_data import TimeSeriesLoader,CardDeckBuilder
from original_sampler.step_03_sampler import MonteCarloSampler
from original_sampler.step_04_analysis import DistributionAnalyzer,DistributionAnalysis
from original_sampler.step_05_visualization import DistributionPlotter
S=DATA/'sampling'
def configuration(slug):
 kw=json.loads((S/f'{slug}_config.json').read_text());kw['timeseries_path']=str((S/Path(kw['timeseries_path']).name).resolve());return SamplingConfig(**kw)
def styling(slug):
 kw=json.loads((S/f'{slug}_plot_style.json').read_text());kw['line_colors'].update({'P50':'#00DAA4','P5':'#FF5E00','P95':'#FF5E00'});kw['line_colors'].update({'Alpha':'#3532FF',"Bravo":'#3532FF'});kw.update(font_family='Times New Roman',base_font_size=9,figure_size=(WIDTH,3.7));return PlotStyle(**kw)
def draw(slug,config,analyses,start):
 for offset,(c,analysis) in enumerate(zip([config,replace(config,aggregation_level=config.secondary_aggregation_level,chart_period=config.secondary_chart_period)],analyses)):
  plotter=DistributionPlotter(c,analysis,styling(slug))
  for k,method in enumerate(['plot_source_benchmark','plot_cdf']):
   fig=getattr(plotter,method)();ax=fig.axes[0];label=ax.get_ylabel();label=label.replace(' average ',' average\n').replace(' (symmetric','\n(symmetric');ax.set_ylabel(label);ax.grid(axis='y',color='#d8dee4',linewidth=.4,alpha=.6);ax.set_axisbelow(True)
   if c.chart_period=='week':ax.set_xticks([1,13,26,39,52],['W01','W13','W26','W39','W52'])

   for a in fig.axes:
    for coll in a.collections:
     if type(coll).__name__=='QuadMesh':coll.set_rasterized(True)
   save(start+offset*2+k,fig)

def weighted_quantiles(values,weights,qs):
 order=np.argsort(values,kind='stable');v=values[order].astype('f8');w=weights[order];cw=np.cumsum(w,dtype='i8');rank=(cw[-1]-1)*np.asarray(qs);lo=np.floor(rank).astype('i8');hi=np.ceil(rank).astype('i8');a=v[np.searchsorted(cw,lo+1)];b=v[np.searchsorted(cw,hi+1)];return a+(b-a)*(rank-lo)
np.testing.assert_allclose(weighted_quantiles(np.array([3.,1.,7.]),np.array([5,2,4]),[0,.01,.05,.5,.95,1]),np.quantile(np.repeat([3.,1.,7.],[5,2,4]),[0,.01,.05,.5,.95,1]))

def price_analyses(config,raw,deck):
 sampler=MonteCarloSampler(config,deck);chosen=[]

 expected=np.array([124.77,62.94,93.80,127.22,127.22,93.80,127.22,93.80,62.94,124.77],dtype='f4')
 first=[]
 for sample in range(config.n_samples):
  rng=np.random.default_rng(np.random.SeedSequence(config.random_seed,spawn_key=(sample,)))
  years=[sampler.pick_complete_source_year(year,'nsw_price',rng) for year in config.output_years];chosen.append(years)
  if sample<10:first.append(sampler.build_year('nsw_price',years[0])[0])
 np.testing.assert_array_equal(np.array(first,dtype='f4'),expected)
 chosen=np.asarray(chosen);years,counts=np.unique(chosen,return_counts=True);multiplicity=dict(zip(years,counts));np.savez_compressed(S/'price_selected_years.npz',source_year_by_sample_and_target_year=chosen,target_years=config.output_years)
 original={int(year):sampler.build_year('nsw_price',int(year)).astype('f4') for year in years}
 levels=np.array([0,.01,.05,.1,.25,.5,.75,.9,.95,.99,1]);result=[]
 for period in ['week','day']:
  c=replace(config,aggregation_level='interval',chart_period=period);analyzer=DistributionAnalyzer(c,deck);groups={}
  for year,values in original.items():
   dates=pd.date_range(f'{year}-01-01',periods=len(values),freq='5min');keys=analyzer.interval_periods(dates)
   for key,idx in pd.Series(np.arange(len(values))).groupby(keys,sort=True).indices.items():
    groups.setdefault(key,[]).append((values[idx],int(multiplicity[year])))
  columns=tuple(sorted(groups));quantiles=[];total_counts=[]
  def pool(parts):
   return np.concatenate([v for v,w in parts]),np.concatenate([np.full(len(v),w,dtype='i8') for v,w in parts])
  for key in columns:
   values,weights=pool(groups[key]);quantiles.append(weighted_quantiles(values,weights,levels));total_counts.append(weights.sum())
  quantiles=np.asarray(quantiles).T;total_counts=np.asarray(total_counts);assert total_counts.sum()==3155904000
  lower,upper=quantiles[0].min(),quantiles[-1].max();central=max(float(np.percentile(np.abs(quantiles[[2,8]]),90)),(upper-lower)*1e-6,np.finfo(float).eps);linthresh=central if max(abs(lower),abs(upper))>8*central else None
  edges=np.linspace(lower,upper,257) if linthresh is None else central*np.sinh(np.linspace(np.arcsinh(lower/central),np.arcsinh(upper/central),257));edges[0],edges[-1]=lower,upper;hist=[]
  for key in columns:
   values,weights=pool(groups[key]);hist.append(np.histogram(values,bins=edges,weights=weights)[0])
  hist=np.asarray(hist).T;density=hist/(total_counts*np.diff(edges)[:,None]);cdf=np.cumsum(hist,axis=0)/total_counts;summaries,benchmark_period=analyzer.source_interval_quantiles(raw)
  result.append(DistributionAnalysis(source_benchmark=summaries['p50'],benchmark_period=benchmark_period,raw_curves_aggregated=analyzer.prepare_raw_curves(raw),samples_by_period=None,flattened_samples=None,columns=columns,p5=quantiles[2],p50=quantiles[5],p95=quantiles[8],density=np.where(density>0,density,np.nan),bin_centers=(edges[:-1]+edges[1:])/2,bin_edges=edges,cdf=cdf,minimum=quantiles[0],maximum=quantiles[-1],counts=total_counts,source_quantiles=summaries,percentile_levels=levels,percentile_values=quantiles,value_linthresh=linthresh))
  print('Price pool',period,'verified observations:',total_counts.sum(),'maximum group:',total_counts.max(),flush=True)
 return result

for slug,start,saved in [('alpha',24,'B1M_Alpha_original.csv'),('price',32,None)]:
 config=configuration(slug);cache=S/f'{slug}_analysis.pkl.gz'
 if cache.exists():
  with gzip.open(cache,'rb') as f:analyses=pickle.load(f)
 else:
  raw=TimeSeriesLoader(config,S).load();deck=CardDeckBuilder(config).build(raw)
  if saved:
   frame=pd.read_csv(S/saved);frame['Date']=pd.to_datetime(frame.Date);cols=[c for c in frame if c.startswith('Sample ')];frame[cols]=frame[cols].astype('f4');assert frame.shape==(17520,101);assert frame.Date.iloc[-1]==pd.Timestamp('2027-12-31 23:30');analyses=[]
   for c in [config,replace(config,aggregation_level=config.secondary_aggregation_level,chart_period=config.secondary_chart_period)]:analyses.append(DistributionAnalyzer(c,deck).analyze(raw,frame,n_bins=256))
  else:analyses=price_analyses(config,raw,deck)
  with gzip.open(cache,'wb') as f:pickle.dump(analyses,f)
  print(slug,'analysis saved',flush=True)
 draw(slug,config,analyses,start)
