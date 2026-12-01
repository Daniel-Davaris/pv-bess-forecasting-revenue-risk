from figure_style import *
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
vectors=np.load(DATA/'target_vector_data.npz',allow_pickle=False)
fig,grid=plt.subplots(5,2,figsize=(160/25.4,5.6),sharex=True);axes=grid.ravel()[:9];grid.ravel()[9].axis('off');fig.subplots_adjust(left=.04,right=.98,bottom=.08,top=.91,hspace=1.05,wspace=.15)
titles=['(a) Raw price','(b) Inverse-hyperbolic-sine-transformed price','(c) Transformed price capped at the training 97th percentile','(d) Positive price-spike observations','(e) Negative-price observations','(f) Chronological weights','(g) Chronological weights with 3x positive-spike weighting','(h) Chronological weights with 10x positive-spike weighting','(i) Chronological weights with 7x negative-price weighting']
for i,(ax,title) in enumerate(zip(axes,titles)):
 ax.add_patch(PathPatch(MPath(vectors[f'line_{i}'],vectors[f'codes_{i}']),fill=False,edgecolor=vectors[f'color_{i}'],linewidth=.45,alpha=.9));ax.set(xlim=(0,1),ylim=(0,1));ax.set_title(fill(title,43),loc='left',pad=3);ax.set_yticks([.25,.75]);ax.tick_params(axis='y',labelleft=False,length=1.5);ax.grid(axis='y');ax.spines[['top','right']].set_visible(False)
for panel,colour in [(3,'#D55E00'),(4,'#009E73')]:
 pts=vectors[f'scatter_{panel}'];axes[panel].scatter(pts[:,0],pts[:,1],s=.8,color=colour,lw=0,zorder=5)
for ax in axes:ax.tick_params(axis='x',labelbottom=False)
for ax in [axes[7],axes[8]]:ax.set_xticks(vectors['year_tick_positions'],['2019','2020','2021','2022','2023','2024']);ax.tick_params(axis='x',labelbottom=True);ax.set_xlabel('Year')
fig.text(.55,.16,'All panels share the same chronological axis.',ha='left',va='center')
save(14,fig)
