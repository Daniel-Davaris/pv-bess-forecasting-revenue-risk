from figure_style import *
from matplotlib.ticker import PercentFormatter,MaxNLocator,FuncFormatter
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import pandas as pd
F=DATA/'2_Feature_selection_analysis';E=DATA/'4_Forecast_error_analysis';R=DATA/'1_Revenue_distribution_analysis'
METHODS={'ML':'#1f77b4','Previous-day naive':'#ff7f0e','Operating protocol':'#2ca02c','AEMO predispatch':'#d62728'}

shares=pd.read_csv(F/'feature_source_share_average_nsw.csv');meta=json.loads((F/'feature_source_share_average_nsw_provenance.json').read_text());colors=meta['source_colors'];sources=list(colors)
for n,target in enumerate(['normal','arcsinh','spikes','dips'],10):
 d=shares.loc[shares.target.eq(target)].pivot(index='horizon',columns='source',values='mean_share_pct').reindex(columns=sources);fig,ax=figure(3.8);fig.subplots_adjust(left=.20,right=.97,bottom=.13,top=.53);bottom=np.zeros(len(d))
 for source in sources:
  values=d[source].fillna(0).to_numpy();ax.bar(np.arange(1,97),values,bottom=bottom,width=.88,color=colors[source],edgecolor='white',linewidth=.08,label='_nolegend_' if source.startswith(('8.1','8.2')) else source);bottom+=values
 ax.set(xlim=(.35,96.65),ylim=(0,100),xlabel='Forecast horizon\n(30-minute increments)',ylabel='Mean share of top-100\nfeature gain (%)');ax.set_xticks([1,24,48,72,96],['h1','h24','h48','h72','h96']);ax.set_yticks([0,25,50,75,100]);heading(fig,target.capitalize()+' data-source importance by horizon');legend(fig,ax,.91,2,22)
 if target=='dips':fig.subplots_adjust(bottom=.28);footer(fig,'Equal average of 2 valid runs; Jan-Jun 2019 run excluded.',width=42)
 save(n,fig)

q=pd.read_csv(E/'forecast_errors_by_quarter.csv');sp=pd.read_csv(E/'forecast_spike_percentiles_by_quarter.csv');q['method']=q.method.replace({'Rolling fortnight':'Operating protocol'});sp['method']=sp.method.replace({'Rolling fortnight':'Operating protocol'});quarters=pd.period_range('2022Q1','2026Q2',freq='Q')
for n,metric,title,ylabel,ymax,note in [(15,'mae','Forecast MAE by quarter','MAE (AUD/MWh)',400,'Mean absolute error across available forecast pairs.'),(16,'rmse','Forecast RMSE by quarter','RMSE (AUD/MWh)',1000,'Root mean squared error across available forecast pairs.'),(17,'low','Low spike detection by quarter','Spike F1 score',1,'Trailing 365-day P96.30; training reference approximately $150/MWh.'),(18,'dip_f1','Dip detection by quarter','Dip F1 score',1,'Price-implied dips below 0 AUD/MWh; higher F1 is better.')]:
 fig,ax=figure(3.8);fig.subplots_adjust(bottom=.35,top=.76)
 for method,color in METHODS.items():
  d=sp.loc[sp.method.eq(method)&sp.level.eq('low')].sort_values('quarter_start') if metric=='low' else q.loc[q.method.eq(method)].sort_values('quarter_start');ax.plot(np.arange(18),d.f1 if metric=='low' else d[metric],color=color,marker='o',label='ML (spike-aware stacker)' if method=='ML' else method)
 ax.set(xlim=(-.35,17.35),ylim=(0,ymax),ylabel=ylabel,xlabel='Forecast issue quarter');ticks=[0,4,8,12,17];ax.set_xticks(ticks,[str(quarters[i]).replace('Q',' Q') for i in ticks],rotation=65,ha='right')
 for x in [7.5,15.5]:ax.axvline(x,color='#777777',lw=.5,ls=':')
 for x,label in [(3.5,'Run 1'),(11.5,'Run 2'),(16.5,'Run 3')]:ax.text(x,.97,label,transform=ax.get_xaxis_transform(),ha='center',va='top')
 heading(fig,title);legend(fig,ax,.925,2,21);footer(fig,'All methods: 0.5-29 h; identical available observations. '+note,width=52);save(n,fig)

s=pd.read_csv(R/'alpha_100_runs_half_hourly_revenue_percentiles.csv');allp=pd.read_csv(R/'alpha_100_runs_half_hourly_revenue_all_percentiles.csv');x=np.arange(48)
fig,ax=figure(3.5);fig.subplots_adjust(top=.74,bottom=.20)
for col,label,color,marker,ls in [('P5','P5','#dc2626','v','--'),('P50','P50 (median)','#2563eb','o','-'),('Mean','Mean','#7c3aed','D','-'),('P95','P95','#15803d','^','--')]:ax.plot(x,s[col],color=color,marker=marker,ls=ls,label=label)
ax.set_ylabel('Half-hour energy revenue ($)');money(ax);time_axis(ax);heading(fig,'Alpha: typical-day half-hourly energy revenue');legend(fig,ax,.86);save(36,fig)
freq=pd.read_csv(R/'alpha_100_runs_half_hourly_outcome_frequencies.csv');fig,ax=figure(3.5);fig.subplots_adjust(top=.74,bottom=.20);bottom=np.zeros(48)
for col,color in [('Loss','#ef4444'),('Zero','#d1d5db'),('Profit','#4ade80')]:ax.bar(x,freq[col+' %'],bottom=bottom,width=.8,color=color,label={'Loss':'Loss (< $0)','Zero':'Zero (= $0)','Profit':'Profit (> $0)'}[col]);bottom+=freq[col+' %']
ax.set(ylim=(0,100),ylabel='Share of all half-hour observations');ax.yaxis.set_major_formatter(PercentFormatter(100));time_axis(ax);heading(fig,'Alpha: half-hourly loss, zero and profit frequency');legend(fig,ax,.86,columns=3);save(37,fig)
for n,upper in [(38,98),(39,50)]:
 fig,ax=figure(3.7);fig.subplots_adjust(top=.62 if n==38 else .67,bottom=.18,left=.21,right=.96);edges=[2,5,10,20,30,40,50]+([60,70,80,90,95,98] if upper==98 else []);red=['#67000d','#a50f15','#de2d26','#fb6a4a','#fcae91','#fee5d9'];green=['#e5f5e0','#c7e9c0','#a1d99b','#74c476','#31a354','#006d2c'];colors=red+(green if upper==98 else [])
 for a,b,c in zip(edges[:-1],edges[1:],colors):ax.fill_between(x,allp[f'P{a}'],allp[f'P{b}'],color=c,lw=0)
 for lev,c in zip(edges, ['#67000d','#a50f15','#de2d26','#fb6a4a','#fcae91','#fee5d9','#15803d','#c7e9c0','#a1d99b','#74c476','#31a354','#006d2c','#00441b']):ax.plot(x,allp[f'P{lev}'],color=c,lw=.45,label=f'P{lev}' if lev!=50 else 'P50 (median)')
 ax.plot(x,s.Mean,color='#7c3aed',label='Mean');ax.set_ylabel('Half-hour energy revenue ($)');money(ax);time_axis(ax)
 if upper==98:ax.set_ylim(-500,2000)
 heading(fig,f'Alpha: typical-day half-hourly energy revenue (P2-P{upper} bands)');legend(fig,ax,.86,4 if upper==98 else 3,16);save(n,fig)
