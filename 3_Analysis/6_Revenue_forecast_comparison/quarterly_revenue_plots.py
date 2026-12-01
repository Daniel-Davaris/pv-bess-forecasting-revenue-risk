from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

OUT = Path(__file__).resolve().parent
ASSETS = {'Alpha': 'alpha', "Bravo": 'bravo'}
METHODS = {'Perfect foresight': '#222222', 'ML': '#1f77b4',
           'Moving average': '#2ca02c', 'Previous-day naive': '#ff7f0e'}
COMPONENTS = ['Energy', 'LGC', 'DUOS', 'Net']

def create_charts():
    source = OUT / 'revenues_long.csv'
    data = pd.read_csv(source)
    data = data.loc[data.Period.str.fullmatch(r'\d{4} Q[1-4]')].copy()
    data['quarter'] = pd.PeriodIndex(data.Period.str.replace(' ', ''), freq='Q')
    quarters = pd.period_range('2022Q1', '2026Q2', freq='Q')
    assert not data.duplicated(['Asset', 'Price model', 'Revenue component', 'quarter']).any()
    assert len(data) == len(ASSETS) * len(METHODS) * len(COMPONENTS) * len(quarters)
    assert np.isfinite(data.AUD).all()
    for path in (Path.home() / '.local/share/fonts/times-new-roman').iterdir():
        if path.suffix.lower() in {'.ttf', '.otf'}:
            font_manager.fontManager.addfont(str(path))
    font_manager.findfont('Times New Roman', fallback_to_default=False)
    outputs = []
    duos_zero_fills = 0
    with plt.rc_context({'font.family': 'Times New Roman', 'font.size': 12,
                         'axes.labelsize': 16, 'axes.titlesize': 16}):
        for asset, slug in ASSETS.items():
            fig, axes = plt.subplots(4, 1, figsize=(10, 16), sharex=True)
            x = np.arange(len(quarters))
            ticks = np.r_[np.arange(0, len(quarters)-2, 2), len(quarters)-1]
            for ax, component in zip(axes.flat, COMPONENTS):
                selected = data.loc[data.Asset.eq(asset) & data['Revenue component'].eq(component)]
                pivot = selected.pivot(index='quarter', columns='Price model', values='AUD').reindex(quarters)
                assert pivot.notna().all().all(), (asset, component)
                denominator = pivot['Perfect foresight'].replace(0, np.nan)
                percentages = pivot.div(denominator, axis=0) * 100
                if component == 'DUOS':

                    plotted_methods = [m for m in METHODS if m != 'Perfect foresight']
                    duos_zero_fills += int(percentages[plotted_methods].isna().sum().sum())
                    percentages[plotted_methods] = percentages[plotted_methods].fillna(0.)
                assert np.isfinite(percentages.to_numpy()[percentages.notna().to_numpy()]).all()
                ax.axhline(100, color=METHODS['Perfect foresight'], linewidth=1.2,
                           linestyle='-', label='Perfect foresight (100%)')
                for method, marker in [('ML', 'o'), ('Moving average', '^'), ('Previous-day naive', 's')]:
                    values = percentages[method].to_numpy()
                    line, = ax.plot(x, values, color=METHODS[method], label=method,
                                    linestyle='-', linewidth=1.7, marker=marker,
                                    markersize=4, markerfacecolor='white', markeredgewidth=1)
                    np.testing.assert_allclose(line.get_ydata(), values, equal_nan=True)
                finite = percentages.to_numpy()[np.isfinite(percentages.to_numpy())]
                lo, hi = min(100, finite.min()), max(100, finite.max())
                padding = max((hi-lo)*.08, 1.0)
                ax.set_ylim(lo-padding, hi+padding)
                if np.allclose(finite, 100):
                    ax.text(.02, .85, 'All price models = 100%', transform=ax.transAxes,
                            fontsize=12, ha='left')
                ax.set_title('DUOS charges' if component=='DUOS' else component, pad=8)
                ax.set_ylabel('Charges as % of\nperfect foresight' if component=='DUOS'
                              else '% of perfect foresight', labelpad=8)
                ax.set_xlim(-.3, len(quarters)-.7)
                ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
                ax.set_xticks(ticks, [f'{quarters[i].year}\nQ{quarters[i].quarter}' for i in ticks])
                ax.tick_params(axis='x', labelbottom=ax is axes[-1], labelsize=12)
                ax.tick_params(axis='y', labelsize=12)
                ax.locator_params(axis='y', nbins=5)
                ax.grid(axis='y', alpha=.22, linewidth=.6)
                ax.set_axisbelow(True)
                ax.spines[['top', 'right']].set_visible(False)
            fig.suptitle(f'{asset} — Relative quarterly revenue', fontsize=20, y=.99)
            fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center',
                       bbox_to_anchor=(.52,.96), ncol=2, frameon=False, fontsize=16,
                       columnspacing=1.8, handlelength=2.3)
            fig.supxlabel('Calendar quarter', fontsize=16, y=.05)
            fig.text(.5,.015,'DUOS: lower charges cost less; undefined ratios shown as 0%.\n'
                     'Independent yearly runs; asset age resets each January.',
                     ha='center',fontsize=16)
            fig.subplots_adjust(left=.12, right=.98, top=.895, bottom=.10,
                                hspace=.22)
            path=OUT/f'{slug}_revenue_components_by_quarter.png'
            fig.savefig(path,dpi=300,facecolor='white')
            plt.close(fig)
            outputs.append(path)
    payload = {'source': source.name, 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
               'period_start': str(quarters[0]), 'period_end': str(quarters[-1]),
               'quarters_per_subplot':len(quarters), 'subplots_per_figure':4,'series_per_subplot':4,
               'figure_inches':[10,16], 'subplot_layout':[4,1], 'chart_type':'percentage line', 'line_style':'solid', 'reference_percent':100,
               'dpi':300,'metric':'Quarterly component / same-quarter perfect foresight component × 100; undefined DUOS percentages displayed as 0%; annual summaries excluded.',
               'duos_undefined_points_displayed_as_zero':duos_zero_fills,
               'raw_percentage_csv_zero_denominators':'Remain undefined; zero filling applies only to the DUOS chart series.',
               'outputs': {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs}}
    (OUT/'quarterly_revenue_plots_provenance.json').write_text(json.dumps(payload,indent=2)+'\n')

    report = OUT/'report.html'
    if report.exists():
        html=report.read_text()
        html=re.sub(r'<!-- quarterly charts start -->.*?<!-- quarterly charts end -->', '', html, flags=re.S)
        images='<!-- quarterly charts start --><section><h2>Quarterly components as percentages of perfect foresight</h2>'
        images+='<p>Undefined DUOS percentages are displayed as 0% in these charts. The percentage tables retain blanks for zero benchmark charges.</p>'
        for asset,path in zip(ASSETS,outputs):
            images+=f'<img src="{path.name}" alt="{asset}: four quarterly revenue components, 2022 Q1–2026 Q2" style="display:block;width:1000px;max-width:100%;height:auto;margin:24px 0">'
        images+='</section><!-- quarterly charts end -->'
        html=html.replace('</body>',images+'</body>')
        report.write_text(html)
    return outputs

if __name__=='__main__':
    for path in create_charts():
        print(path)
