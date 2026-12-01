from figure_style import *
from matplotlib.ticker import PercentFormatter,MaxNLocator,FuncFormatter
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import pandas as pd
F=DATA/'2_Feature_selection_analysis';E=DATA/'4_Forecast_error_analysis';R=DATA/'1_Revenue_distribution_analysis'
METHODS={'ML':'#1f77b4','Previous-day naive':'#ff7f0e','Operating protocol':'#2ca02c','AEMO predispatch':'#d62728'}

h=pd.read_csv(E/'48_hour_horizon/forecast_errors_48h_by_run_horizon.csv');coverage=pd.read_csv(E/'48_hour_horizon/forecast_origin_coverage.csv')
for n,metric,title,ylabel,note in [(19,'mae','Forecast MAE by lead time','MAE (AUD/MWh)',''),(20,'low_f1','Low spike detection by lead time','Spike F1 score','Trailing 365-day P96.30; training reference approximately $150/MWh.'),(21,'dip_f1','Dip detection by lead time','Dip F1 score','Price below 0 AUD/MWh; higher F1 is better.')]:
 if n!=21:continue
 fig,axes=plt.subplots(1,3,figsize=(160/25.4,3.3),sharex=True,sharey=True);fig.subplots_adjust(left=.085,right=.98,top=.64,bottom=.25,wspace=.30)
 for ax,run,period in zip(axes,['Run 1','Run 2','Run 3'],['2022-2023','2024-2025','Jan-Jun 2026']):
  for method,color in METHODS.items():
   d=h.loc[h.run.eq(run)&h.method.eq(method)].sort_values('horizon');ax.plot(d.lead_hours,d[metric],color=color,label=method if method!='AEMO predispatch' else 'AEMO predispatch\n(<=29 h)')
  ax.set_title(f'{run}: {period}\nML/baselines: '+f"{int(coverage.loc[coverage.run.eq(run),'included_origins'].iloc[0]):,} origins",loc='left');ax.set_xlim(0,48);ax.set_xticks([0,12,24,36,48]);ax.set_ylim(0,1 if metric.endswith('f1') else None);ax.set_ylabel(ylabel if ax is axes[0] else '');ax.grid(alpha=.5)
 fig.supxlabel('Forecast lead (hours)',y=.14);heading(fig,title);legend(fig,axes[0],.92,4,23);footer(fig,'AEMO: available observations; others: all issue times. '+note,width=95);save(n,fig)

b=pd.read_csv(R/'Alpha_Hourly_Merchant_Revenue_Boxplots_Mean_Price_Overlay_Compact.csv');fig,ax=plt.subplots(figsize=(160/25.4,3.7));ax.grid(axis='y');fig.subplots_adjust(left=.09,right=.98,top=.70,bottom=.30);stats=[dict(med=row.P50,q1=row.P25,q3=row.P75,whislo=row.P5,whishi=row.P95,fliers=[]) for row in b.itertuples()];ax.bxp(stats,positions=np.arange(24),showfliers=False,widths=.65,patch_artist=True,boxprops={'facecolor':'#a7f3d0','edgecolor':'#15803d','linewidth':.6},medianprops={'color':'#15803d','linewidth':.7},whiskerprops={'color':'#52796f','linewidth':.5},capprops={'color':'#52796f','linewidth':.5});ax.plot(np.arange(24),b.Mean,'o',color='#1d4ed8',markersize=2,label='Mean');ax.plot(np.arange(24),b['Mean-price gross receipts ($)'],color='#2563eb',label='Mean price x actual exports\n(average)');ax.set_ylabel('Hourly energy revenue ($)');money(ax);time_axis(ax,False);heading(fig,'Alpha: merchant revenue distribution by hour');handles,labels=ax.get_legend_handles_labels();fig.legend([Patch(facecolor='#a7f3d0',edgecolor='#15803d'),Line2D([],[],color='#52796f'),Line2D([],[],color='#15803d'),*handles],['Box: P25-P75','Whiskers: P5-P95','Median (P50)',*labels],loc='upper center',bbox_to_anchor=(.5,.86),ncol=2,frameon=False,handlelength=1.2,handletextpad=.3,columnspacing=.5);footer(fig,'Each observation is one day\'s revenue for that hour; both half-hours are summed.',width=100);save(40,fig)

t=pd.read_csv(R/'alpha_mean_price_all_combinations_p10.csv');meta=json.loads((R/'alpha_mean_price_all_combinations_p10.json').read_text());fig,ax=plt.subplots(figsize=(160/25.4,4.1));ax.grid(axis='y');fig.subplots_adjust(left=.10,right=.98,top=.76,bottom=.42);x=t['Plot contracted %'];ax.fill_between(x,t['Lowest P10'],t['Highest P10'],color='#e5e7eb')
for col,c in [('Highest P10','#15803d'),('Median P10','#7c3aed'),('Lowest P10','#b91c1c')]:ax.plot(x,t[col],color=c,label=col)
ax.axhline(meta['merchant_annual_P10'],color='#2563eb',ls='--',label='All merchant');ax.set(xlim=(0,100),xlabel='Contracted share of expected\ngross receipts (%)',ylabel='P10 annual revenue ($)');ax.set_xticks([0,25,50,75,100]);ax.xaxis.set_major_formatter(PercentFormatter(100,decimals=0));money(ax,millions=True)
for index,item in enumerate(meta['near_60_extremes']):
 c='#15803d' if index==0 else '#b91c1c';ax.plot(item['Contracted %'],item['P10 annual revenue'],'o',color=c);ax.annotate(f"{item['Selection']} near 60%\n${item['P10 annual revenue']:,.0f}\nat {item['Contracted %']:.2f}%",xy=(item['Contracted %'],item['P10 annual revenue']),xytext=(.04,.95 if index==0 else .11),textcoords='axes fraction',color=c,va='top' if index==0 else 'bottom',bbox={'facecolor':'white','edgecolor':c,'pad':2},arrowprops={'arrowstyle':'->','color':c,'lw':.5});fig.text(.06 if index==0 else .55,.24,fill(item['Selection']+' near 60% - contracted hours: '+', '.join(item['Hours']),43),ha='left',va='top',color=c)
heading(fig,'Alpha: contracting level and P10 annual revenue');legend(fig,ax,.86,2,22);footer(fig,'Mean-price x actual exports; all 16,777,216 combinations evaluated. Curves summarise 1% bands; highlighted portfolios are within 59-61%. Shading spans portfolio P10 values, not a confidence interval. Original dispatch retained; contract payments vary with exported MWh.',width=100);save(43,fig)
