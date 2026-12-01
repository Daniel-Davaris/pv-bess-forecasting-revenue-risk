from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib import font_manager
import os
b=Path(__file__).resolve().parents[2]
out=Path(os.environ.get('RESEARCH_FIGURE_OUTPUT',b/'build/figures'));out.mkdir(parents=True,exist_ok=True)
for p in Path(os.environ.get('THESIS_FONT_DIR',b/'fonts')).rglob('*'): font_manager.fontManager.addfont(str(p)) if p.suffix.lower()=='.ttf' else None
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'pdf.fonttype':42,'svg.fonttype':'path'})
fig,ax=plt.subplots(figsize=(160/25.4,145/25.4));fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,160),ylim=(145,0),aspect='equal');ax.axis('off')
for x,y,r,c in [(62,73,60,'#3b75a0'),(120,45,38,'#e09a38'),(120,101,38,'#46936d')]:
 ax.add_patch(Circle((x,y),r,facecolor=c,alpha=.10,edgecolor='none'))
 ax.add_patch(Circle((x,y),r,fill=False,edgecolor=c,lw=.8))
def t(x,y,s,bold=False,ha='left'):
 return ax.text(x,y,s,ha=ha,va='center',weight='bold' if bold else 'normal',color='#172b3a',linespacing=1.1)
t(62,23,'Electricity Price\nForecasting (EPF)',True,'center')
groups=[(36,'Model inputs',[(42,'Feature generation and selection'),(46.5,'Forecasts as inputs')]),(55,'Pre-processing',[(61,'Spike processing'),(65.5,'Seasonal trend decomposition')]),(74,'Models',[(80,'Hybrid approach'),(84.5,'Statistical approach'),(89,'Machine learning approach'),(93.5,'Hyperparameter tuning')]),(103,'Applications',[(109,'Result interpretability'),(113.5,'Spike prediction'),(118,'Point forecasting'),(122.5,'Probabilistic forecasting')])]
for y,name,children in groups:
 parent=20 if y<100 else 32
 t(parent,y,name,True)
 trunk=parent+3
 ax.plot([trunk,trunk],[y+3,children[-1][0]],color='#667987',lw=.5)
 for cy,label in children:
  ax.plot([trunk,trunk+3],[cy,cy],color='#667987',lw=.5)
  t(trunk+4.5,cy,label)
t(136,40,'LP',True,'center');t(136,109,'PPA',True,'center')
t(133,73,'Quantitative\nrisk',False,'center')
t(102,43,'Revenue\nevaluation',False,'center')
t(101,103,'Merchant risk\ninterpretability',False,'center')
t(108,73,'Asset\nDevelopment',True,'center').set_fontsize(11)
fig.canvas.draw()
for ext in ['pdf','svg','png']: fig.savefig(out/f'figure_02.{ext}',dpi=600,facecolor='white')
fig.savefig(out/'figure_02_preview.png',dpi=150,facecolor='white')
