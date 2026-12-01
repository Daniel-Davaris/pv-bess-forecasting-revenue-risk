import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'typical_day_half_hourly_loss_zero_profit_frequency.png'

def main():
    provenance = json.loads((HERE / 'alpha_100_runs_chart_provenance.json').read_text())
    paths = provenance['source_csvs']
    assert len(paths) == len(set(paths)) == 100
    counts = np.zeros((48, 3), dtype=np.int64)
    revenue_sums = np.zeros(48)
    for path in paths:
        frame = pd.read_csv(path, parse_dates=['interval_date'])
        dates = frame.pop('interval_date')
        assert frame.shape[1] == 1
        values = frame.iloc[:, 0].to_numpy()
        assert np.isfinite(values).all()
        assert dates.dt.minute.isin([0, 30]).all()
        slots = (dates.dt.hour * 2 + dates.dt.minute // 30).to_numpy()
        for column, mask in enumerate([values < 0, values == 0, values > 0]):
            counts[:, column] += np.bincount(slots[mask], minlength=48)
        revenue_sums += np.bincount(slots, weights=values, minlength=48)
    observations = counts.sum(axis=1)
    summary = pd.read_csv(HERE / 'alpha_100_runs_half_hourly_revenue_percentiles.csv')
    labels = [f'{slot // 2:02d}:{slot % 2 * 30:02d}' for slot in range(48)]
    assert summary['Interval start'].tolist() == labels
    np.testing.assert_array_equal(observations, summary['Observations'])
    np.testing.assert_allclose(revenue_sums / observations, summary['Mean'], rtol=1e-10, atol=1e-8)
    percentages = counts / observations[:, None] * 100
    np.testing.assert_allclose(percentages.sum(axis=1), 100)
    table = pd.DataFrame({'Interval start': labels, 'Observations': observations})
    for column, name in enumerate(['Loss', 'Zero', 'Profit']):
        table[f'{name} count'] = counts[:, column]
        table[f'{name} %'] = percentages[:, column]
    table.to_csv(HERE / 'alpha_100_runs_half_hourly_outcome_frequencies.csv', index=False)

    for font in (Path.home() / '.local/share/fonts/times-new-roman').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    style = {'font.family': 'Times New Roman', 'font.size': 36,
             'axes.titlesize': 36, 'axes.labelsize': 36,
             'xtick.labelsize': 36, 'ytick.labelsize': 36,
             'legend.fontsize': 36}
    colors = ['#ef4444', '#d1d5db', '#4ade80']
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(19.5, 19.5))
        positions = np.arange(48)
        bottom = np.zeros(48)
        for column, color in enumerate(colors):
            ax.bar(positions, percentages[:, column], bottom=bottom,
                   width=.8, color=color, linewidth=0, zorder=2)
            bottom += percentages[:, column]
        ax.set_ylim(0, 100)
        ax.set_xlim(-.5, 47.5)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.set_ylabel('Share of all half-hour observations')
        ax.set_xlabel('Time of day (30-minute interval start)')
        ax.set_title('Alpha: half-hourly loss, zero and profit frequency', pad=18)
        ax.set_xticks(positions[::2], [f"{hour % 12 or 12}{'am' if hour < 12 else 'pm'}"
                                      for hour in range(24)], rotation=0)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
        for position in positions:
            hourly = position % 2 == 0
            ax.axvline(position, color='#64748b', linewidth=.7 if hourly else .5,
                       linestyle=':', alpha=.35 if hourly else .2, zorder=2.5)
        cmap = ListedColormap(colors)
        indicator = fig.colorbar(
            matplotlib.cm.ScalarMappable(norm=BoundaryNorm([0, 1, 2, 3], 3), cmap=cmap),
            ax=ax, fraction=.025, pad=.025, shrink=.8, aspect=30, ticks=[.5, 1.5, 2.5])
        indicator.set_ticklabels(['Loss\n(< $0)', 'Zero\n(= $0)', 'Profit\n(> $0)'])
        indicator.set_label('Revenue outcome')
        from chart_layout import large_text_layout
        large_text_layout(fig, ax)
        fig.savefig(OUTPUT, dpi=300, facecolor='white')
        plt.close(fig)
    print(f'{OUTPUT}\n100 runs; {observations.sum():,} observations; {observations[0]:,} per slot.')

if __name__ == '__main__':
    main()
