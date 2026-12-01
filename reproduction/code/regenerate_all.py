from pathlib import Path
import os,subprocess,sys
root=Path(__file__).resolve().parent
for name in ['regenerate_diagrams_and_transforms.py','regenerate_statistical_figures.py','regenerate_sampling_figures.py','regenerate_compact_panels.py','regenerate_wide_panels.py','regenerate_target_wide.py','regenerate_wide_diagrams.py','draw_venn.py','regenerate_revenue_figures.py']:
 subprocess.run([sys.executable,str(root/name)],check=True,env={**os.environ,'MPLBACKEND':'Agg'})
