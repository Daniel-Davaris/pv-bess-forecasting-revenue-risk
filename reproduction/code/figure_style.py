from pathlib import Path
from textwrap import fill
import json,hashlib,os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; FIGURES=Path(os.environ.get('RESEARCH_FIGURE_OUTPUT',ROOT.parent/'build/figures')); FIGURES.mkdir(parents=True,exist_ok=True)
WIDTH=7.7/2.54
FONT=9
for f in Path(os.environ.get('THESIS_FONT_DIR',ROOT/'fonts')).rglob('*'):font_manager.fontManager.addfont(str(f)) if f.suffix.lower()=='.ttf' else None
plt.rcParams.update({'font.family':'Times New Roman','font.size':FONT,'axes.titlesize':FONT,'axes.labelsize':FONT,'xtick.labelsize':FONT,'ytick.labelsize':FONT,'legend.fontsize':FONT,'legend.title_fontsize':FONT,'figure.titlesize':FONT,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'path','axes.linewidth':.55,'lines.linewidth':.85,'lines.markersize':2.2,'grid.color':'#d8dee4','grid.linewidth':.4,'grid.alpha':.6,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','axes.unicode_minus':True,'mathtext.fontset':'custom','mathtext.rm':'Times New Roman','mathtext.it':'Times New Roman:italic','mathtext.bf':'Times New Roman:bold'})

def figure(height=3.5):
 fig,ax=plt.subplots(figsize=(WIDTH,height));fig.subplots_adjust(left=.20,right=.96,bottom=.16,top=.84);ax.set_axisbelow(True);ax.grid(axis='y');return fig,ax

def heading(fig,text,y=.98):fig.text(.5,y,fill(text,44),ha='center',va='top')
def footer(fig,text,y=.02,width=48):fig.text(.5,y,fill(text,width),ha='center',va='bottom',linespacing=1.1)
def legend(fig,ax,y=.92,columns=2,wrap=23):
 h,l=ax.get_legend_handles_labels();return fig.legend(h,['\n'.join(fill(line,wrap) for line in x.splitlines()) for x in l],loc='upper center',bbox_to_anchor=(.5,y),ncol=columns,frameon=False,handlelength=1.4,handletextpad=.35,columnspacing=.65,labelspacing=.35)
def save(number,fig):
 for t in fig.findobj(match=Text):t.set_fontfamily('Times New Roman');t.set_fontsize(FONT)
 fig.canvas.draw()
 if not fig.get_layout_engine():
  for _ in range(3):
   renderer=fig.canvas.get_renderer();boxes=[]
   for ax in fig.axes:
    for t in [ax.xaxis.label,ax.yaxis.label,ax.title,*ax.get_xticklabels(),*ax.get_yticklabels()]:
     if not t.get_visible() or not t.get_text().strip():continue
     if t in ax.get_yticklabels() and not min(ax.get_ylim())<=t.get_position()[1]<=max(ax.get_ylim()):continue
     if t in ax.get_xticklabels() and not min(ax.get_xlim())<=t.get_position()[0]<=max(ax.get_xlim()):continue
     boxes.append(t.get_window_extent(renderer))
   if not boxes:break
   dxl=max(0,2-min(b.x0 for b in boxes))/fig.bbox.width
   dxr=max(0,max(b.x1 for b in boxes)-fig.bbox.width+2)/fig.bbox.width
   dyb=max(0,2-min(b.y0 for b in boxes))/fig.bbox.height
   dyt=max(0,max(b.y1 for b in boxes)-fig.bbox.height+2)/fig.bbox.height
   if max(dxl,dxr,dyb,dyt)<.001:break
   q=fig.subplotpars;fig.subplots_adjust(left=q.left+dxl,right=q.right-dxr,bottom=q.bottom+dyb,top=q.top-dyt);fig.canvas.draw()
 renderer=fig.canvas.get_renderer();bad=[]
 for t in fig.findobj(match=Text):
  if not t.get_visible() or not t.get_text().strip():continue
  if any(t in a.get_yticklabels() and not min(a.get_ylim())<=t.get_position()[1]<=max(a.get_ylim()) for a in fig.axes):continue
  if any(t in a.get_xticklabels() and not min(a.get_xlim())<=t.get_position()[0]<=max(a.get_xlim()) for a in fig.axes):continue
  b=t.get_window_extent(renderer)
  if b.x0 < -1 or b.y0 < -1 or b.x1 > fig.bbox.width+1 or b.y1 > fig.bbox.height+1:bad.append(t.get_text())
 for ext in ['pdf','svg','png']:fig.savefig(FIGURES/f'figure_{number:02d}.{ext}',dpi=600)
 plt.close(fig);print('Saved figure',number, 'clipped text: '+str(bad) if bad else '',flush=True)

def money(ax,millions=False):
 from matplotlib.ticker import FuncFormatter
 ax.yaxis.set_major_formatter(FuncFormatter((lambda x,p:f'${x/1e6:.2f}m') if millions else (lambda x,p:f'${x:,.0f}')))

def time_axis(ax,half=True):
 ax.set_xlim(-.5,47.5 if half else 23.5);ticks=np.arange(0,48 if half else 24,6 if half else 3);ax.set_xticks(ticks,[f'{int(t/(2 if half else 1)):02d}:00' for t in ticks],rotation=45,ha='right');ax.set_xlabel('Time of day (30-minute interval start)' if half else 'Hour of day')
