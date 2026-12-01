from figure_style import *
from matplotlib.ticker import PercentFormatter,MaxNLocator,FuncFormatter
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import pandas as pd
F=DATA/'2_Feature_selection_analysis';E=DATA/'4_Forecast_error_analysis';R=DATA/'1_Revenue_distribution_analysis'
METHODS={'ML':'#1f77b4','Previous-day naive':'#ff7f0e','Operating protocol':'#2ca02c','AEMO predispatch':'#d62728'}

counts=pd.read_csv(F/'optimal_features_by_horizon_average.csv')
for n,target,color in [(6,'normal','#3532FF'),(7,'arcsinh','#8457e8'),(8,'spikes','#d95f02'),(9,'dips','#009e73')]:
 d=counts.loc[counts.target.eq(target)].sort_values('horizon');fig,ax=figure(3.3);fig.subplots_adjust(bottom=.23);ax.plot(d.hours_ahead,d.mean_feature_count,color=color);ax.set(xlim=(0,48),ylim=(0,None),xlabel='Forecast horizon (hours ahead)',ylabel='Mean selected feature count');ax.set_xticks(np.arange(0,49,12));heading(fig,f'NSW - {target}');footer(fig,'Mean selected feature count across three runs.');save(n,fig)

shares=pd.read_csv(F/'feature_source_share_average_nsw.csv');meta=json.loads((F/'feature_source_share_average_nsw_provenance.json').read_text());colors=meta['source_colors'];sources=list(colors)
for n,target in enumerate(['normal','arcsinh','spikes','dips'],10):
 d=shares.loc[shares.target.eq(target)].pivot(index='horizon',columns='source',values='mean_share_pct').reindex(columns=sources);fig,ax=figure(5.4);fig.subplots_adjust(left=.20,right=.97,bottom=.13,top=.64);bottom=np.zeros(len(d))
 for source in sources:
  values=d[source].fillna(0).to_numpy();ax.bar(np.arange(1,97),values,bottom=bottom,width=.88,color=colors[source],edgecolor='white',linewidth=.08,label='_nolegend_' if source.startswith(('8.1','8.2')) else source);bottom+=values
 ax.set(xlim=(.35,96.65),ylim=(0,100),xlabel='Forecast horizon\n(30-minute increments)',ylabel='Mean share of top-100 feature gain (%)');ax.set_xticks([1,24,48,72,96],['h1','h24','h48','h72','h96']);ax.set_yticks([0,25,50,75,100]);heading(fig,target.capitalize()+' data-source importance by horizon');legend(fig,ax,.935,2,22)
 if target=='dips':fig.subplots_adjust(bottom=.21);footer(fig,'Equal average of 2 valid runs; Jan-Jun 2019 run excluded.',width=42)
 save(n,fig)

q=pd.read_csv(E/'forecast_errors_by_quarter.csv');sp=pd.read_csv(E/'forecast_spike_percentiles_by_quarter.csv');q['method']=q.method.replace({'Rolling fortnight':'Operating protocol'});sp['method']=sp.method.replace({'Rolling fortnight':'Operating protocol'});quarters=pd.period_range('2022Q1','2026Q2',freq='Q')
for n,metric,title,ylabel,ymax,note in [(15,'mae','Forecast MAE by quarter','MAE (AUD/MWh)',400,'Mean absolute error across available forecast pairs.'),(16,'rmse','Forecast RMSE by quarter','RMSE (AUD/MWh)',1000,'Root mean squared error across available forecast pairs.'),(17,'low','Low spike detection by quarter','Spike F1 score',1,'Trailing 365-day P96.30; training reference approximately $150/MWh.'),(18,'dip_f1','Dip detection by quarter','Dip F1 score',1,'Price-implied dips below 0 AUD/MWh; higher F1 is better.')]:
 fig,ax=figure(4.2);fig.subplots_adjust(bottom=.30,top=.78)
 for method,color in METHODS.items():
  d=sp.loc[sp.method.eq(method)&sp.level.eq('low')].sort_values('quarter_start') if metric=='low' else q.loc[q.method.eq(method)].sort_values('quarter_start');ax.plot(np.arange(18),d.f1 if metric=='low' else d[metric],color=color,marker='o',label='ML (spike-aware stacker)' if method=='ML' else method)
 ax.set(xlim=(-.35,17.35),ylim=(0,ymax),ylabel=ylabel,xlabel='Forecast issue quarter');ticks=[0,4,8,12,17];ax.set_xticks(ticks,[str(quarters[i]).replace('Q',' Q') for i in ticks],rotation=65,ha='right')
 for x in [7.5,15.5]:ax.axvline(x,color='#777777',lw=.5,ls=':')
 for x,label in [(3.5,'Run 1'),(11.5,'Run 2'),(16.5,'Run 3')]:ax.text(x,.97,label,transform=ax.get_xaxis_transform(),ha='center',va='top')
 heading(fig,title);legend(fig,ax,.925,2,21);footer(fig,'All methods: 0.5-29 h; identical available observations. '+note,width=49);save(n,fig)

h=pd.read_csv(E/'48_hour_horizon/forecast_errors_48h_by_run_horizon.csv');coverage=pd.read_csv(E/'48_hour_horizon/forecast_origin_coverage.csv')
for n,metric,title,ylabel,note in [(19,'mae','Forecast MAE by lead time','MAE (AUD/MWh)',''),(20,'low_f1','Low spike detection by lead time','Spike F1 score','Trailing 365-day P96.30; training reference approximately $150/MWh.'),(21,'dip_f1','Dip detection by lead time','Dip F1 score','Price below 0 AUD/MWh; higher F1 is better.')]:
 fig,axes=plt.subplots(3,1,figsize=(WIDTH,7.2),sharex=True,sharey=True);fig.subplots_adjust(left=.22,right=.96,top=.82,bottom=.17,hspace=.36)
 for ax,run,period in zip(axes,['Run 1','Run 2','Run 3'],['2022-2023','2024-2025','Jan-Jun 2026']):
  for method,color in METHODS.items():
   d=h.loc[h.run.eq(run)&h.method.eq(method)].sort_values('horizon');ax.plot(d.lead_hours,d[metric],color=color,label=method if method!='AEMO predispatch' else 'AEMO predispatch\n(<=29 h)')
  ax.set_title(f'{run}: {period}\nML/baselines: '+f"{int(coverage.loc[coverage.run.eq(run),'included_origins'].iloc[0]):,} origins",loc='left');ax.set_xlim(0,48);ax.set_xticks([0,12,24,36,48]);ax.set_ylim(0,1 if metric.endswith('f1') else None);ax.set_ylabel(ylabel);ax.grid(alpha=.5)
 axes[-1].set_xlabel('Forecast lead (hours)');heading(fig,title);legend(fig,axes[0],.945,2,23);footer(fig,'AEMO: available observations; others: all issue times. '+note,width=47);save(n,fig)

r=pd.read_csv(DATA/'6_Revenue_forecast_comparison/revenues_long.csv');r=r.loc[r.Period.str.fullmatch(r'\d{4} Q[1-4]')].copy();r['quarter']=pd.PeriodIndex(r.Period.str.replace(' ',''),freq='Q')
for n,asset,title in [(22,'Alpha','Alpha'),(23,"Bravo",'Bravo')]:
 fig,axes=plt.subplots(4,1,figsize=(WIDTH,7.7),sharex=True);fig.subplots_adjust(left=.23,right=.96,top=.84,bottom=.18,hspace=.37)
 for ax,component in zip(axes,['Energy','LGC','DUOS','Net']):
  d=r.loc[r.Asset.eq(asset)&r['Revenue component'].eq(component)].pivot(index='quarter',columns='Price model',values='AUD').reindex(quarters);pct=d.div(d['Perfect foresight'].replace(0,np.nan),axis=0)*100
  if component=='DUOS':pct[['ML','Moving average','Previous-day naive']]=pct[['ML','Moving average','Previous-day naive']].fillna(0)
  ax.axhline(100,color='#222222',label='Perfect foresight (100%)')
  for method,color,marker in [('ML','#1f77b4','o'),('Moving average','#2ca02c','^'),('Previous-day naive','#ff7f0e','s')]:ax.plot(np.arange(18),pct[method],color=color,marker=marker,label=method,markerfacecolor='white',markeredgewidth=.5)
  ax.set_title('DUOS charges' if component=='DUOS' else component,loc='left');ax.set_ylabel('% of perfect\nforesight');ax.yaxis.set_major_formatter(PercentFormatter(100));ax.yaxis.set_major_locator(MaxNLocator(4));ax.grid(axis='y');ax.set_xlim(-.3,17.3)
 axes[-1].set_xticks([0,4,8,12,17],[str(quarters[i]).replace('Q','\nQ') for i in [0,4,8,12,17]],rotation=45,ha='right');axes[-1].set_xlabel('Calendar quarter');heading(fig,f'{title} - Relative quarterly revenue');legend(fig,axes[0],.95,2,22);footer(fig,'DUOS: lower charges cost less; undefined ratios shown as 0%. Independent yearly runs; asset age resets each January.',width=47);save(n,fig)

s=pd.read_csv(R/'alpha_100_runs_half_hourly_revenue_percentiles.csv');allp=pd.read_csv(R/'alpha_100_runs_half_hourly_revenue_all_percentiles.csv');x=np.arange(48)
fig,ax=figure(4.0);fig.subplots_adjust(top=.78,bottom=.20)
for col,label,color,marker,ls in [('P5','P5','#dc2626','v','--'),('P50','P50 (median)','#2563eb','o','-'),('Mean','Mean','#7c3aed','D','-'),('P95','P95','#15803d','^','--')]:ax.plot(x,s[col],color=color,marker=marker,ls=ls,label=label)
ax.set_ylabel('Half-hour energy revenue ($)');money(ax);time_axis(ax);heading(fig,'Alpha: typical-day half-hourly energy revenue');legend(fig,ax,.91);save(36,fig)
freq=pd.read_csv(R/'alpha_100_runs_half_hourly_outcome_frequencies.csv');fig,ax=figure(4.0);fig.subplots_adjust(top=.78,bottom=.20);bottom=np.zeros(48)
for col,color in [('Loss','#ef4444'),('Zero','#d1d5db'),('Profit','#4ade80')]:ax.bar(x,freq[col+' %'],bottom=bottom,width=.8,color=color,label={'Loss':'Loss (< $0)','Zero':'Zero (= $0)','Profit':'Profit (> $0)'}[col]);bottom+=freq[col+' %']
ax.set(ylim=(0,100),ylabel='Share of all half-hour observations');ax.yaxis.set_major_formatter(PercentFormatter(100));time_axis(ax);heading(fig,'Alpha: half-hourly loss, zero and profit frequency');legend(fig,ax,.91,columns=3);save(37,fig)
for n,upper in [(38,98),(39,50)]:
 fig,ax=figure(5.1 if n==38 else 4.7);fig.subplots_adjust(top=.69 if n==38 else .75,bottom=.18,left=.21,right=.96);edges=[2,5,10,20,30,40,50]+([60,70,80,90,95,98] if upper==98 else []);red=['#67000d','#a50f15','#de2d26','#fb6a4a','#fcae91','#fee5d9'];green=['#e5f5e0','#c7e9c0','#a1d99b','#74c476','#31a354','#006d2c'];colors=red+(green if upper==98 else [])
 for a,b,c in zip(edges[:-1],edges[1:],colors):ax.fill_between(x,allp[f'P{a}'],allp[f'P{b}'],color=c,lw=0)
 for lev,c in zip(edges, ['#67000d','#a50f15','#de2d26','#fb6a4a','#fcae91','#fee5d9','#15803d','#c7e9c0','#a1d99b','#74c476','#31a354','#006d2c','#00441b']):ax.plot(x,allp[f'P{lev}'],color=c,lw=.45,label=f'P{lev}' if lev!=50 else 'P50 (median)')
 ax.plot(x,s.Mean,color='#7c3aed',label='Mean');ax.set_ylabel('Half-hour energy revenue ($)');money(ax);time_axis(ax)
 if upper==98:ax.set_ylim(-500,2000)
 heading(fig,f'Alpha: typical-day half-hourly energy revenue (P2-P{upper} bands)');legend(fig,ax,.91,4 if upper==98 else 3,16);save(n,fig)

b=pd.read_csv(R/'Alpha_Hourly_Merchant_Revenue_Boxplots_Mean_Price_Overlay_Compact.csv');fig,ax=figure(4.8);fig.subplots_adjust(top=.71,bottom=.19);stats=[dict(med=row.P50,q1=row.P25,q3=row.P75,whislo=row.P5,whishi=row.P95,fliers=[]) for row in b.itertuples()];ax.bxp(stats,positions=np.arange(24),showfliers=False,widths=.65,patch_artist=True,boxprops={'facecolor':'#a7f3d0','edgecolor':'#15803d','linewidth':.6},medianprops={'color':'#15803d','linewidth':.7},whiskerprops={'color':'#52796f','linewidth':.5},capprops={'color':'#52796f','linewidth':.5});ax.plot(np.arange(24),b.Mean,'o',color='#1d4ed8',markersize=2,label='Mean');ax.plot(np.arange(24),b['Mean-price gross receipts ($)'],color='#2563eb',label='Mean price x actual exports\n(average)');ax.set_ylabel('Hourly energy revenue ($)');money(ax);time_axis(ax,False);heading(fig,'Alpha: merchant revenue distribution by hour');handles,labels=ax.get_legend_handles_labels();fig.legend([Patch(facecolor='#a7f3d0',edgecolor='#15803d'),Line2D([],[],color='#52796f'),Line2D([],[],color='#15803d'),*handles],['Box: P25-P75','Whiskers: P5-P95','Median (P50)',*labels],loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False,handlelength=1.2,handletextpad=.3,columnspacing=.5);footer(fig,'Each observation is one day\'s revenue for that hour; both half-hours are summed.',width=45);save(40,fig)

a=np.load(R/'alpha_hourly_contract_price_risk_annual_inputs.npz');risk=pd.read_csv(R/'alpha_hourly_contract_price_risk.csv');annual=a['merchant_annual_revenue'];base=np.quantile(annual,.1);mean=a['mean_market_prices'];vol=a['annual_export_mwh'];receipts=a['annual_spot_export_receipts'];discounts=risk['Maximum discount below mean ($/MWh)'].to_numpy();hour=17;grid=np.linspace(0,40,401);values=np.array([np.quantile(annual-receipts[:,hour]+(mean[hour]-d)*vol[:,hour],.1) for d in grid]);fig,ax=figure(4.9);fig.subplots_adjust(top=.75,bottom=.24,left=.25);lo,hi=values.min()-2500,values.max()+2500;ax.axhspan(base,hi,color='#d7efdf');ax.axhspan(lo,base,color='#f5d8d8');ax.plot(grid,values,color='#2563eb');ax.axhline(base,color='black',lw=.7);ax.axvline(discounts[hour],color='#777777',ls=':',lw=.6);ax.plot(discounts[hour],base,'o',color='black');ax.set(xlim=(0,40),ylim=(lo,hi),xlabel='Discount below the 5pm mean price\n($/MWh)',ylabel='Annual P10 net revenue ($/year)');money(ax,millions=True);ax.annotate(f'P10 benefit disappears\nDiscount: ${discounts[hour]:.2f}/MWh\nContract: ${mean[hour]-discounts[hour]:.2f}/MWh',xy=(discounts[hour],base),xytext=(.10,.87),textcoords='axes fraction',va='top',bbox={'facecolor':'white','edgecolor':'#777777','pad':3},arrowprops={'arrowstyle':'->','lw':.5});heading(fig,'Alpha: 5pm contract - the P10 break-even point');fig.legend([Patch(facecolor='#d7efdf'),Patch(facecolor='#f5d8d8')],['Better than merchant','Worse than merchant'],loc='upper center',bbox_to_anchor=(.5,.90),ncol=2,frameon=False,handlelength=1.2,columnspacing=.5);footer(fig,f'Merchant annual P10: ${base:,.0f}. Only 5pm-6pm is contracted; dispatch stays fixed. Increasing discount means lower contract price.',width=45);save(41,fig)
fig,ax=figure(6.5);fig.subplots_adjust(left=.18,right=.78,top=.82,bottom=.19);ax.grid(False)
for hour,d in enumerate(discounts):
 ax.fill_betweenx([hour-.43,hour+.43],-40,d,color='#d7efdf');ax.fill_betweenx([hour-.43,hour+.43],d,65,color='#f5d8d8');ax.plot(d,hour,'o',color='black');ax.text(d-2 if d>20 else d+1,hour,f'{d:+.2f}',va='center',ha='right' if d>20 else 'left',bbox={'facecolor':'white','edgecolor':'none','alpha':.85,'pad':.4});ax.text(1.03,hour,f'${mean[hour]-d:.2f}',transform=ax.get_yaxis_transform(),va='center')
ax.set(ylim=(23.6,-.6),xlim=(-40,65),xlabel='Discount below hourly mean price\n($/MWh)',ylabel='Hour contracted');ax.set_yticks(range(24),[f'{h:02d}:00' for h in range(24)]);ax.set_xticks([-40,0,40]);ax.text(1.03,1.02,'Break-even\n($/MWh)',transform=ax.transAxes,ha='left',va='bottom');heading(fig,'Alpha: where contracting stops improving P10');fig.legend([Patch(facecolor='#d7efdf'),Patch(facecolor='#f5d8d8'),Line2D([],[],marker='o',color='black',ls='')],['Better P10','Worse P10','Break-even'],loc='upper center',bbox_to_anchor=(.5,.945),ncol=2,frameon=False,handlelength=1.2,columnspacing=.5);footer(fig,'Each row contracts one hour; other hours remain merchant. Negative discount = premium above mean price.',width=45);save(42,fig)

t=pd.read_csv(R/'alpha_mean_price_all_combinations_p10.csv');meta=json.loads((R/'alpha_mean_price_all_combinations_p10.json').read_text());fig,ax=figure(6.9);fig.subplots_adjust(left=.23,right=.97,top=.84,bottom=.40);x=t['Plot contracted %'];ax.fill_between(x,t['Lowest P10'],t['Highest P10'],color='#e5e7eb')
for col,c in [('Highest P10','#15803d'),('Median P10','#7c3aed'),('Lowest P10','#b91c1c')]:ax.plot(x,t[col],color=c,label=col)
ax.axhline(meta['merchant_annual_P10'],color='#2563eb',ls='--',label='All merchant');ax.set(xlim=(0,100),xlabel='Contracted share of expected\ngross receipts (%)',ylabel='P10 annual revenue ($)');ax.set_xticks([0,25,50,75,100]);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));money(ax,millions=True)
for index,item in enumerate(meta['near_60_extremes']):
 c='#15803d' if index==0 else '#b91c1c';ax.plot(item['Contracted %'],item['P10 annual revenue'],'o',color=c);ax.annotate(f"{item['Selection']} near 60%\n${item['P10 annual revenue']:,.0f}\nat {item['Contracted %']:.2f}%",xy=(item['Contracted %'],item['P10 annual revenue']),xytext=(.04,.95 if index==0 else .11),textcoords='axes fraction',color=c,va='top' if index==0 else 'bottom',bbox={'facecolor':'white','edgecolor':c,'pad':2},arrowprops={'arrowstyle':'->','color':c,'lw':.5});fig.text(.08,.32-index*.085,fill(item['Selection']+' near 60% - contracted hours: '+', '.join(item['Hours']),43),ha='left',va='top',color=c)
heading(fig,'Alpha: contracting level and P10 annual revenue');legend(fig,ax,.94,2,22);footer(fig,'Mean-price x actual exports; all 16,777,216 combinations evaluated. Curves summarise 1% bands; highlighted portfolios are within 59-61%. Shading spans portfolio P10 values, not a confidence interval. Original dispatch retained; contract payments vary with exported MWh.',width=52);save(43,fig)
