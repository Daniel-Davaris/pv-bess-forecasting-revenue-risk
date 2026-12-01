from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'alpha_100_runs_half_hourly_revenue_percentiles.csv'
OUTPUT = HERE / 'typical_day_half_hourly_energy_revenue_p5_p50_mean_p95.png'

def plot_summary(source=SOURCE, output=OUTPUT, include_p95=True, include_p10=False, include_p20=False):
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.ticker import StrMethodFormatter

    table = pd.read_csv(source)
    labels = [f'{slot // 2:02d}:{slot % 2 * 30:02d}' for slot in range(48)]
    if table['Interval start'].tolist() != labels:
        raise ValueError('Expected all 48 half-hour slots in chronological order.')
    if include_p10 and 'P10' not in table:
        import json
        provenance = json.loads((HERE / 'alpha_100_runs_chart_provenance.json').read_text())
        paths = provenance['source_csvs']
        if len(paths) != 100:
            raise ValueError('Expected exactly 100 source runs.')
        samples = [[] for _ in range(48)]
        for path in paths:
            frame = pd.read_csv(path, parse_dates=['interval_date'])
            dates = frame.pop('interval_date')
            if frame.shape[1] != 1:
                raise ValueError('Expected one revenue series per run.')
            slots = dates.dt.hour * 2 + dates.dt.minute // 30
            for slot in range(48):
                samples[slot].append(frame.iloc[:, 0].to_numpy()[slots == slot])
        samples = [np.concatenate(values) for values in samples]
        np.testing.assert_array_equal([len(values) for values in samples], table['Observations'])
        for column, quantile in [('P5', .05), ('P50', .5)]:
            np.testing.assert_allclose([np.quantile(values, quantile) for values in samples], table[column])
        table['P10'] = [np.quantile(values, .1) for values in samples]
    columns = ['P5', 'P50', 'Mean'] + (['P10'] if include_p10 else []) + (['P20'] if include_p20 else []) + (['P95'] if include_p95 else [])
    if not np.isfinite(table[columns].to_numpy()).all():
        raise ValueError('Revenue statistics must be finite.')

    for font in (Path.home() / '.local/share/fonts/times-new-roman').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    with plt.rc_context({
        'font.family': 'Times New Roman',
        'font.size': 36,
        'axes.titlesize': 36,
        'axes.labelsize': 36,
        'xtick.labelsize': 36,
        'ytick.labelsize': 36,
        'legend.fontsize': 36,
    }):
        fig, ax = plt.subplots(figsize=(19.5, 19.5))
        positions = np.arange(48)
        series = [
            ('P5', 'P5', '#dc2626', 'v', '--'),
            ('P10', 'P10', '#d97706', 's', '-.'),
            ('P20', 'P20', '#0891b2', '^', ':'),
            ('P50', 'P50 (median)', '#2563eb', 'o', '-'),
            ('Mean', 'Mean', '#7c3aed', 'D', '-'),
            ('P95', 'P95', '#15803d', '^', '--'),
        ]
        series = [item for item in series if item[0] in columns]
        for column, label, colour, marker, linestyle in series:
            ax.plot(positions, table[column].to_numpy(), label=label,
                    color=colour, marker=marker, markersize=4,
                    linewidth=1.6, linestyle=linestyle)
        tick_labels = []
        for slot in range(48):
            hour, minute = divmod(slot, 2)
            tick_labels.append(f"{hour % 12 or 12}{':30' if minute else ''}{'am' if hour < 12 else 'pm'}")
        ax.set_xticks(positions[::2], tick_labels[::2], rotation=0, ha='center')
        ax.set_xlabel('Time of day (30-minute interval start)')
        ax.set_ylabel('Half-hour energy revenue ($)')
        ax.set_title('Alpha: typical-day half-hourly energy revenue', pad=45)
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=len(series), frameon=False)
        ax.yaxis.set_major_formatter(StrMethodFormatter('${x:,.0f}'))
        ax.axhline(0, color='grey', linewidth=.7, zorder=0)
        ax.grid(axis='y', alpha=.2)
        from chart_layout import large_text_layout
        large_text_layout(fig, ax)
        fig.savefig(output, dpi=300, facecolor='white')
    return fig

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--without-p95', action='store_true')
    parser.add_argument('--with-p10', action='store_true')
    parser.add_argument('--with-p20', action='store_true')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = HERE / 'typical_day_half_hourly_energy_revenue_p5_p50_mean.png' if args.without_p95 else OUTPUT
    if args.with_p10:
        output = output.with_name(output.name.replace('p5_p50', 'p5_p10_p50'))
    if args.with_p20:
        output = output.with_name(output.name.replace('_p50', '_p20_p50'))
    plt.close(plot_summary(output=output, include_p95=not args.without_p95, include_p10=args.with_p10, include_p20=args.with_p20))
    print(output)
