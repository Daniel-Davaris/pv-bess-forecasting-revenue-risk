from pathlib import Path
import json,hashlib,os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter,MaxNLocator
ROOT=Path(__file__).resolve().parents[1]
OUT=Path(os.environ.get('RESEARCH_FIGURE_OUTPUT',ROOT.parent/'build/figures'));OUT.mkdir(parents=True,exist_ok=True)
for f in Path(os.environ.get('THESIS_FONT_DIR',ROOT/'fonts')).rglob('*'):font_manager.fontManager.addfont(str(f)) if f.suffix.lower()=='.ttf' else None
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'axes.titlesize':9,'axes.labelsize':9,'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'pdf.fonttype':42,'svg.fonttype':'path','axes.linewidth':.55,'lines.linewidth':.85,'lines.markersize':2.2,'grid.color':'#d8dee4','grid.linewidth':.4,'grid.alpha':.6,'axes.spines.top':False,'axes.spines.right':False})
r=pd.read_csv(ROOT/'data/6_Revenue_forecast_comparison/revenues_long.csv')
w=r.pivot(index=['Asset','Price model','Period'],columns='Revenue component',values='AUD')
assert np.allclose(w.Net,w.Energy+w.LGC-w.DUOS,rtol=0,atol=0)
quarters=pd.period_range('2022Q1','2026Q2',freq='Q')
r=r.loc[r.Period.str.fullmatch(r'\d{4} Q[1-4]')].copy();r['quarter']=pd.PeriodIndex(r.Period.str.replace(' ',''),freq='Q')
assert len(r)==2*4*4*18
methods=[('ML','#1f77b4','o'),('Moving average','#2ca02c','^'),('Previous-day naive','#ff7f0e','s')]
plotted=[]
for n,asset,title in [(22,'Alpha','Alpha'),(23,"Bravo",'Bravo')]:
 amounts={};pct={}
 for component in ['Energy','LGC','DUOS','Net']:
  d=r.loc[r.Asset.eq(asset)&r['Revenue component'].eq(component)].pivot(index='quarter',columns='Price model',values='AUD').reindex(quarters)
  assert d.notna().all().all()
  amounts[component]=d;pct[component]=d.div(d['Perfect foresight'].replace(0,np.nan),axis=0)*100
 assert not np.allclose(pct['Energy'].ML,pct['Net'].ML)
 same=np.r_[pct['Energy'].to_numpy().ravel(),pct['Net'].to_numpy().ravel()]
 common_ylim=(np.floor(same.min()/5)*5-2,102)
 fig,axes=plt.subplots(4,1,figsize=(77/25.4,6.7),sharex=True)
 fig.subplots_adjust(left=.24,right=.98,top=.81,bottom=.105,hspace=.48)
 for ax,component,label in zip(axes,['Energy','LGC','DUOS','Net'],['Energy revenue','LGC revenue','DUOS charges (lower is better)','Net revenue']):
  ax.axhline(100,color='#222222',label='Perfect foresight\n(100%)',lw=.7)
  for method,color,marker in methods:
   line,=ax.plot(np.arange(18),pct[component][method],color=color,marker=marker,label=method,markerfacecolor='white',markeredgewidth=.5)
   np.testing.assert_allclose(line.get_ydata(),pct[component][method],equal_nan=True)
   for i,q in enumerate(quarters):plotted.append({'Figure':n,'Asset':title,'Quarter':str(q),'Component':component,'Method':method,'AUD':amounts[component].loc[q,method],'Perfect_foresight_AUD':amounts[component].loc[q,'Perfect foresight'],'Percent_of_perfect_foresight':pct[component].loc[q,method]})
  ax.set_title(label,loc='left',pad=4)
  ax.set_ylabel('% of own\nbenchmark',labelpad=3)
  if component in ['Energy','Net']:ax.set_ylim(common_ylim)
  ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0));ax.yaxis.set_major_locator(MaxNLocator(4));ax.grid(axis='y');ax.set_axisbelow(True);ax.set_xlim(-.3,17.3)
 axes[-1].set_xticks(np.arange(18),[f'Q{q.quarter}' for q in quarters],rotation=90,ha='center')
 axes[-1].tick_params(axis='x',which='major',length=2.5,width=.45,pad=2)
 for ax in axes:
  ax.grid(axis='x',which='major',color='#b8c3cd',linewidth=.4,alpha=.65)
 years=axes[-1].secondary_xaxis('bottom',functions=(lambda x:x,lambda x:x))
 years.spines['bottom'].set_position(('outward',20))
 years.set_xticks([1.5,5.5,9.5,13.5,16.5],['2022','2023','2024','2025','2026'])
 years.tick_params(axis='x',which='major',length=0,pad=3)
 years.set_xticks([-.3,3.5,7.5,11.5,15.5,17.3],minor=True)
 years.tick_params(axis='x',which='minor',length=3,width=.45)
 years.spines['bottom'].set_linewidth(.45)
 fig.text(.5,.98,f'{title} - Relative quarterly revenue',ha='center',va='top')
 fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.946),ncol=2,frameon=False,handlelength=1.4,handletextpad=.35,columnspacing=.6,labelspacing=.35)
 fig.canvas.draw()
 for ext in ['pdf','svg','png']:fig.savefig(OUT/f'figure_{n:02d}.{ext}',dpi=600,facecolor='white')
 fig.savefig(OUT/f'preview-{n}.png',dpi=150,facecolor='white');plt.close(fig)
pd.DataFrame(plotted).to_csv(OUT/'plotted_values.csv',index=False)
print('Saved figures 22 and 23',flush=True)
