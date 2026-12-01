import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import matplotlib.patheffects as path_effects
from matplotlib.colors import LinearSegmentedColormap, Normalize, ListedColormap, BoundaryNorm
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'typical_day_half_hourly_energy_revenue_gradient_p0_p100.png'

def main(lower=None, upper=None, summary_lines=False, decile_lines=False, banded=False, ymax=None,
         mean_price_overlay=False):
    if lower is None:
        lower = 5 if banded else 0
    if upper is None:
        upper = 50 if banded else 100
    if banded:
        if not 0 <= lower <= 5:
            raise ValueError('Banded charts require a lower percentile between P0 and P5.')
        if not 50 <= upper <= 100:
            raise ValueError('Banded charts require an upper percentile between P50 and P100.')
        decile_lines = True
    summary_lines = summary_lines or decile_lines
    if not 0 <= lower < upper <= 100:
        raise ValueError('The percentile range must be increasing and lie within P0–P100.')
    output = OUTPUT.with_name(f'typical_day_half_hourly_energy_revenue_gradient_p{lower}_p{upper}.png')
    if banded:
        output = output.with_name(output.name.replace('_gradient_', '_bands_'))
    if summary_lines:
        suffix = '_with_p5_p10_p20_p30_p40_p50_mean.png' if decile_lines else '_with_p5_p50_mean.png'
        if banded and lower < 5:
            suffix = suffix.replace('_with_', f'_with_p{lower}_')
        if banded and upper > 50:
            suffix = '_with_percentile_lines_and_mean.png'
        output = output.with_name(output.stem + suffix)
    if ymax is not None:
        output = output.with_name(output.stem + f'_capped_{ymax:g}.png')
    if mean_price_overlay:
        output = HERE / 'Alpha_Merchant_Bands_With_Mean_Price_Overlay.png'
    provenance = json.loads((HERE / 'alpha_100_runs_chart_provenance.json').read_text())
    paths = provenance['source_csvs']
    if len(paths) != 100:
        raise ValueError('Expected exactly 100 source runs.')
    samples = [[] for _ in range(48)]
    for path in paths:
        frame = pd.read_csv(path, parse_dates=['interval_date'])
        dates = frame.pop('interval_date')
        if frame.shape[1] != 1 or not np.isfinite(frame.to_numpy()).all():
            raise ValueError('Expected one finite revenue series per run.')
        slots = dates.dt.hour * 2 + dates.dt.minute // 30
        for slot in range(48):
            samples[slot].append(frame.iloc[:, 0].to_numpy()[slots == slot])
    samples = [np.concatenate(parts) for parts in samples]
    levels = np.arange(101)
    quantiles = np.array([np.percentile(values, levels) for values in samples])
    summary = pd.read_csv(HERE / 'alpha_100_runs_half_hourly_revenue_percentiles.csv')
    np.testing.assert_array_equal([len(values) for values in samples], summary['Observations'])
    for level in (0, 2, 5, 20, 50, 95, 98, 100):
        np.testing.assert_allclose(quantiles[:, level], summary[f'P{level}'])
    assert (np.diff(quantiles, axis=1) >= 0).all()
    export = pd.DataFrame(quantiles, columns=[f'P{level}' for level in levels])
    export.insert(0, 'Interval start', summary['Interval start'])
    export.to_csv(HERE / 'alpha_100_runs_half_hourly_revenue_all_percentiles.csv', index=False)

    if mean_price_overlay:
        annual_inputs = np.load(HERE / 'alpha_hourly_contract_price_risk_annual_inputs.npz')
        hourly_prices = annual_inputs['mean_market_prices']
        volumes = []
        annual_volumes = []
        for folder in sorted((HERE / 'alpha_contract_price_dispatch_cache').glob('scenario-*')):
            with np.load(folder / 'flows.npz') as data:
                daily_volume = data['settlement_export_mwh'].reshape(-1, 48)
                volumes.append(daily_volume)
                annual_volumes.append(daily_volume.reshape(-1, 24, 2).sum(axis=(0, 2)))
        assert len(volumes) == 100
        np.testing.assert_allclose(annual_volumes, annual_inputs['annual_export_mwh'], atol=1e-9)
        volumes = np.concatenate(volumes)
        assert volumes.shape == (len(samples[0]), 48)
        price_receipts = volumes * np.repeat(hourly_prices, 2)[None, :]
        overlay = price_receipts.mean(axis=0)
        np.testing.assert_allclose(overlay.sum() * len(volumes) / 100,
                                   (annual_inputs['annual_export_mwh'] * hourly_prices).sum(axis=1).mean())
        overlay_data = export.copy()
        overlay_data['Merchant mean net revenue ($)'] = summary['Mean'].to_numpy()
        overlay_data['Mean settlement-adjusted export (MWh)'] = volumes.mean(axis=0)
        overlay_data['Hourly mean price ($/MWh)'] = np.repeat(hourly_prices, 2)
        overlay_data['Mean-price gross export receipts ($)'] = overlay
        overlay_data.to_csv(output.with_suffix('.csv'), index=False)
        output.with_suffix('.json').write_text(json.dumps({
            'source': 'Same 100 original annual runs; verified settlement-adjusted export volumes.',
            'overlay': 'For each half-hour slot, average across all pooled days of actual exported MWh multiplied by the fixed arithmetic mean market price for its hour.',
            'volume': 'Settlement-adjusted exported MWh; same original dispatch.',
            'price': 'One pooled arithmetic mean market price for each hour, shared by its two half-hour slots.',
            'aggregation': 'Mean receipt per half-hour, not annual total and not median.',
            'comparison': 'Overlay is gross contract export receipts. Merchant bands and purple mean are net energy revenue including imports. Overlay does not subtract import costs.',
            'display_limit': 'Upper y-axis limit $2000; no prices or observations are capped.',
        }, indent=2) + '\n')

    for font in (Path.home() / '.local/share/fonts/times-new-roman').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    cmap = LinearSegmentedColormap.from_list('revenue_percentiles', [
        (0, '#99000d'), (.25, '#ef6a6a'), (.5, '#fffaf7'),
        (.75, '#75ce96'), (1, '#005a32'),
    ], N=256)
    norm = Normalize(0, 100)
    style = {'font.family': 'Times New Roman', 'font.size': 36,
             'axes.titlesize': 36, 'axes.labelsize': 36,
             'xtick.labelsize': 36, 'ytick.labelsize': 36,
             'legend.fontsize': 36}
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(19.5, 19.5))
        positions = np.arange(48)
        band_edges = [5, 10, 20, 30, 40, 50]
        band_colors = ['#a50f15', '#de2d26', '#fb6a4a', '#fcae91', '#fee5d9']
        if banded and lower < 5:
            band_edges.insert(0, lower)
            band_colors.insert(0, '#67000d')
        upper_edges = [edge for edge in [60, 70, 80, 90, 95, 98, 100] if 50 < edge < upper] + ([upper] if upper > 50 else [])
        if banded and upper > 50:
            green_colors = ['#e5f5e0', '#c7e9c0', '#a1d99b', '#74c476', '#31a354', '#006d2c', '#00441b']
            band_edges.extend(upper_edges)
            band_colors.extend(green_colors[:len(upper_edges)])
        if banded:
            for start, end, color in zip(band_edges[:-1], band_edges[1:], band_colors):
                ax.fill_between(positions, quantiles[:, start], quantiles[:, end],
                                color=color, linewidth=0, antialiased=False)
        else:
            for level in range(lower, upper):
                ax.fill_between(positions, quantiles[:, level], quantiles[:, level + 1],
                                color=cmap(norm(level + .5)), linewidth=0, antialiased=False)
        if summary_lines:
            lines = [
                (quantiles[:, 5], 'P5', '#171717', '--'),
                (quantiles[:, 50], 'P50 (median)', '#2563eb', '-'),
                (summary['Mean'].to_numpy(), 'Mean', '#7c3aed', '-'),
            ]
            if decile_lines:
                lines[1:1] = [
                    (quantiles[:, 10], 'P10', '#007f86', '--'),
                    (quantiles[:, 20], 'P20', '#b36b00', '-.'),
                    (quantiles[:, 30], 'P30', '#166534', ':'),
                    (quantiles[:, 40], 'P40', '#334155', (0, (5, 2, 1, 2))),
                ]
            if banded and lower < 5:
                lines.insert(0, (quantiles[:, lower], f'P{lower}', band_colors[0], '-'))
            if banded and upper > 50:
                lines[-1:-1] = [(quantiles[:, edge], f'P{edge}', '#15803d', '-') for edge in upper_edges]
            for values, label, colour, linestyle in lines:
                if banded and label != 'Mean':

                    line_colors = dict(zip([f'P{edge}' for edge in band_edges[:-1]], band_colors))

                    for edge in upper_edges:
                        line_colors[f'P{edge}'] = band_colors[band_edges.index(edge) - 1]
                    line_colors['P50 (median)'] = '#15803d'
                    colour, linestyle = line_colors[label], '-'
                line, = ax.plot(positions, values, label=label, color=colour,
                                linestyle=linestyle, linewidth=2.5 if label == 'P5' else 2,
                                zorder=4 if label == 'P5' else 3)
                if label == 'P5' and not banded:
                    line.set_path_effects([
                        path_effects.Stroke(linewidth=4.5, foreground='white'),
                        path_effects.Normal(),
                    ])
                elif label in {'P10', 'P20', 'P30', 'P40'} and not banded:
                    line.set_path_effects([
                        path_effects.Stroke(linewidth=3.5, foreground='white'),
                        path_effects.Normal(),
                    ])
            if mean_price_overlay:
                line, = ax.plot(positions, overlay, color='#111827', linewidth=4.5,
                                label='Mean-price', zorder=8)
                line.set_path_effects([path_effects.Stroke(linewidth=7, foreground='white'),
                                      path_effects.Normal()])
            ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01),
                      ncol=7 if len(lines) > 8 else len(lines), frameon=False, columnspacing=1.2)
        ax.set_xticks(positions[::2], [f"{hour % 12 or 12}{'am' if hour < 12 else 'pm'}"
                                      for hour in range(24)], rotation=0)
        ax.set_xlabel('Time of day (30-minute interval start)')
        ax.set_ylabel('Half-hour energy revenue ($)')
        title = f'Alpha: typical-day half-hourly energy revenue (P{lower}–P{upper}'
        title += ' bands)' if banded else (' shading)' if summary_lines else ')')
        ax.set_title(title, pad=(75 if banded and upper > 50 else 45) if summary_lines else 18)
        ax.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#64748b', linewidth=.9, alpha=.5)

        for position in positions[::2]:
            ax.axvline(position, color='#475569', linewidth=1.0,
                       linestyle='--', alpha=.6, zorder=2)
        for position in positions[1::2]:
            ax.axvline(position, color='#64748b', linewidth=.8,
                       linestyle=':', alpha=.5, zorder=2)
        ax.margins(x=.01)
        if ymax is not None:
            ax.set_ylim(top=ymax)
        if banded:
            visible_cmap = ListedColormap(band_colors)
            scale = matplotlib.cm.ScalarMappable(
                norm=BoundaryNorm(band_edges, visible_cmap.N), cmap=visible_cmap)
            colorbar = fig.colorbar(scale, ax=ax, pad=.02, fraction=.025,
                                   aspect=30, spacing='uniform' if upper > 50 else 'proportional', drawedges=True)
            ticks = band_edges
        else:
            visible_cmap = LinearSegmentedColormap.from_list('visible_percentiles',
                                                           cmap(norm(np.linspace(lower, upper, 256))))
            colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=Normalize(lower, upper), cmap=visible_cmap),
                                   ax=ax, pad=.02, fraction=.025, aspect=30)
            ticks = [lower] + [p for p in [10, 20, 35, 50, 65, 80, 90] if lower < p < upper] + [upper]
        colorbar.set_ticks(ticks, labels=[f'P{level}' for level in ticks])
        colorbar.set_label('Revenue percentile', fontsize=36)
        colorbar.ax.tick_params(labelsize=36)
        from chart_layout import large_text_layout
        large_text_layout(fig, ax)
        if mean_price_overlay:
            fig.subplots_adjust(bottom=.24)
            note = fig.text(.5, .065, 'Black line: mean(actual half-hour exports × hourly mean price).',
                            ha='center', va='center', fontsize=36)
            fig.text(.5, .03, 'Gross export receipts; merchant bands include import costs.',
                     ha='center', va='center', fontsize=36)
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            assert not ax.xaxis.label.get_window_extent(renderer).overlaps(note.get_window_extent(renderer))
        fig.savefig(output, dpi=300, facecolor='white')
        if mean_price_overlay:
            fig.savefig(output.with_suffix('.pdf'), facecolor='white')
        plt.close(fig)
    if mean_price_overlay:
        import shutil
        for suffix in ['.png', '.pdf', '.csv']:
            shutil.copy2(output.with_suffix(suffix), Path('/mnt/data') / output.with_suffix(suffix).name)
    print(output)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--lower', type=int, default=None)
    parser.add_argument('--upper', type=int, default=None)
    parser.add_argument('--summary-lines', action='store_true')
    parser.add_argument('--decile-lines', action='store_true')
    parser.add_argument('--banded', action='store_true', help='Solid fills between P5, P10, P20, P30, P40 and P50.')
    parser.add_argument('--ymax', type=float, help='Upper display limit in dollars; does not change the data.')
    parser.add_argument('--mean-price-overlay', action='store_true',
                        help='Overlay mean actual half-hour export volume times the fixed hourly mean price.')
    args = parser.parse_args()
    main(args.lower, args.upper, args.summary_lines, args.decile_lines, args.banded, args.ymax,
         args.mean_price_overlay)
