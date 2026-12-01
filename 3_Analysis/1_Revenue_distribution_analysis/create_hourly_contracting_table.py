import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_hex
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HERE = Path(__file__).resolve().parent
STEM = HERE / 'alpha_100_runs_hourly_contracting_table'

def main():
    provenance = json.loads((HERE / 'alpha_100_runs_chart_provenance.json').read_text())
    paths = provenance['source_csvs']
    assert len(paths) == len(set(paths)) == 100
    hourly_totals, day_counts, hourly_samples = [], [], []
    for path in paths:
        frame = pd.read_csv(path, parse_dates=['interval_date'])
        dates = pd.DatetimeIndex(frame.pop('interval_date'))
        expected = pd.date_range(f'{dates[0].year}-01-01', f'{dates[0].year + 1}-01-01',
                                 freq='30min', inclusive='left')
        assert dates.equals(expected), f'Incomplete year: {path}'
        assert frame.shape[1] == 1 and np.isfinite(frame.to_numpy()).all()
        values = frame.iloc[:, 0].to_numpy()
        daily_hourly = values.reshape(-1, 24, 2).sum(axis=2)
        hourly_samples.append(daily_hourly)
        totals = daily_hourly.sum(axis=0)
        np.testing.assert_allclose(totals.sum(), values.sum(), rtol=1e-12, atol=1e-6)
        hourly_totals.append(totals)
        day_counts.append(len(values) // 48)
    hourly_totals = np.array(hourly_totals)
    day_counts = np.array(day_counts)
    hour_means = hourly_totals.sum(axis=0) / day_counts.sum()

    hourly_samples = np.concatenate(hourly_samples, axis=0)
    assert hourly_samples.shape == (day_counts.sum(), 24)
    hour_medians = np.median(hourly_samples, axis=0)
    original = hourly_totals.sum(axis=1)
    summary = pd.read_csv(HERE / 'alpha_100_runs_half_hourly_revenue_percentiles.csv')
    np.testing.assert_allclose(hour_means, summary['Mean'].to_numpy().reshape(24, 2).sum(axis=1))
    np.testing.assert_allclose(day_counts.sum(), summary['Observations'].to_numpy())
    columns = ['Contracted hour', 'Revenue contracted %', 'Total contracted revenue',
               'P-5 (VaR)', 'P-10', 'P-20', 'P-50', 'P-95', 'P5 CVaR']
    wb = Workbook()
    wb.remove(wb.active)
    baseline = None
    for basis, rates in [('median', hour_medians), ('mean', hour_means)]:
        fixed = day_counts[:, None] * rates
        median_fixed = np.median(fixed, axis=0)
        rows = []
        outcomes = {'All hours uncontracted': original}
        for hour in [None, *range(24)]:
            if hour is None:
                label, share, payment, annual = 'All hours uncontracted', 0., 0., original
            else:
                label = f"{hour % 12 or 12}{'am' if hour < 12 else 'pm'}"
                payment = median_fixed[hour]
                share = payment / median_fixed.sum()
                annual = original - hourly_totals[:, hour] + fixed[:, hour]
                np.testing.assert_allclose(annual - original,
                                           fixed[:, hour] - hourly_totals[:, hour], atol=1e-8)
                outcomes[label] = annual
            p5, p10, p20, p50, p95 = np.quantile(annual, [.05, .1, .2, .5, .95])
            cvar = np.sort(annual)[:5].mean()
            assert cvar <= p5 <= p10 <= p20 <= p50 <= p95
            rows.append([label, share, payment, p5, p10, p20, p50, p95, cvar])
        table = pd.DataFrame(rows, columns=columns)
        np.testing.assert_allclose(table['Revenue contracted %'].sum(), 1)
        assert np.isfinite(table.iloc[:, 1:].to_numpy()).all()
        if baseline is None:
            baseline = table.iloc[0].copy()
        else:
            pd.testing.assert_series_equal(table.iloc[0], baseline)
        stem = STEM.with_name(STEM.name + '_' + basis)
        table.to_csv(stem.with_suffix('.csv'), index=False)
        pd.DataFrame(outcomes, index=[Path(path).parent.name for path in paths]).to_csv(
            HERE / f'alpha_100_runs_hourly_contracting_{basis}_annual_outcomes.csv', index_label='Run')
        render_table(table, basis, stem, wb)
    methods = wb.create_sheet('Method')
    for note in [
        'Two separate tables: each uses its own pooled hourly contract rate (mean or median).',
        'Sum the paired half-hours first, then pool every day from all 100 annual runs for each hour of day.',
        'For each contracted row and run: annual total = original annual revenue - original revenue for that hour + days in that run × contract rate.',
        'All other hours retain their original outcomes. Dispatch is not reoptimised.',
        'Total contracted revenue is the median annual fixed payment, preserving 365/366-day years.',
        'Revenue contracted % uses the sum of the 24 fixed payments in the same table as its denominator.',
        'P5/P10/P20/P50/P95 are NumPy linear empirical quantiles of the 100 annual outcomes after the applicable contract.',
        'P5 CVaR is average annual revenue of exactly the five lowest annual outcomes (revenue convention).',
        'The all-uncontracted baseline is identical in both tables.',
        f'{day_counts.sum():,} days; {int((day_counts == 366).sum())} leap-year runs; all runs retained.',
        'Revenue includes net energy export/import; excludes LGC and DUOS.',
        'Text colours scale independently within each column of each table: low = red, high = green.',
        'Colour indicates numeric magnitude, not whether contracting a particular hour is desirable.',
        'CSV contracted shares are fractions; PNG and Excel display percentages.',
    ]:
        methods.append([note])
    methods.column_dimensions['A'].width = 130
    for row in methods:
        row[0].font = Font(name='Times New Roman', size=16)
        row[0].alignment = Alignment(wrap_text=True)
        methods.row_dimensions[row[0].row].height = 48
    wb.save(STEM.with_suffix('.xlsx'))
    print(STEM.with_suffix('.xlsx'))

def render_table(table, basis, stem, wb):
    columns = table.columns.tolist()
    rows = table.values.tolist()
    cmap = LinearSegmentedColormap.from_list('text_scale', ['#b91c1c', '#a16207', '#15803d'])
    colors = []
    for column in columns[1:]:
        values = table[column].to_numpy()
        span = np.ptp(values)
        scaled = (values - values.min()) / span if span else np.full(len(values), .5)
        colors.append([to_hex(cmap(min(int(value * 20), 19) / 19)) for value in scaled])
    colors = np.array(colors).T
    def dollars(value):
        rounded = round(value)
        return f'-${abs(rounded):,}' if rounded < 0 else f'${rounded:,}'

    display_rows = [[row[0], f'{row[1]:.2%}', *[dollars(value) for value in row[2:]]]
                    for row in rows]
    notes = [
        f'100 annual runs; every metric in this table uses contracts at the pooled hourly {basis}. Dispatch is unchanged.',
        'P5 CVaR = average annual revenue of the worst 5 runs. Fixed payments shown are median annual payments.',
        'Text colours scale independently within each numeric column: low = red, high = green.',
    ]
    for font in (Path.home() / '.local/share/fonts/times-new-roman').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    with plt.rc_context({'font.family': 'Times New Roman', 'font.size': 16}):
        fig, ax = plt.subplots(figsize=(26, 15))
        ax.axis('off')
        headers = ['Contracted hour', 'Revenue\ncontracted %', 'Total contracted\nrevenue',
                   'P-5 (VaR)', 'P-10', 'P-20', 'P-50', 'P-95', 'P5 CVaR']
        chart = ax.table(cellText=display_rows, colLabels=headers,
                         colWidths=[.18, .10, .13, .10, .095, .095, .10, .10, .10],
                         cellLoc='right', bbox=[0, .09, 1, .85])
        chart.auto_set_font_size(False)
        chart.set_fontsize(16)
        for (r, c), cell in chart.get_celld().items():
            cell.set_edgecolor('#d1d5db')
            cell.set_linewidth(.6)
            cell.PAD = .08
            if r == 0:
                cell.set_facecolor('#e5e7eb')
                cell.get_text().set_weight('bold')
                cell.get_text().set_ha('center' if c else 'left')
            else:
                cell.set_facecolor('#f3f4f6' if r == 1 else ('#fafafa' if r % 2 else 'white'))
                if c:
                    cell.get_text().set_color(colors[r - 1, c - 1])
                else:
                    cell.get_text().set_ha('left')
                if r == 1:
                    cell.get_text().set_weight('bold')
        ax.text(.5, .975, f'Alpha: annual revenue with one hour contracted at the {basis} — 100 runs',
                transform=ax.transAxes, ha='center', va='center', fontsize=16)
        for i, note in enumerate(notes):
            ax.text(0, .065 - i * .022, note, transform=ax.transAxes, fontsize=16, va='top')
        fig.subplots_adjust(left=.02, right=.98, top=.99, bottom=.02)
        fig.savefig(stem.with_suffix('.png'), dpi=300, facecolor='white')
        plt.close(fig)

    ws = wb.create_sheet(f'{basis.title()} contracted')
    ws.append(columns)
    for row in rows:
        ws.append(row)
    ws.freeze_panes = 'B2'
    ws.auto_filter.ref = f'A1:{get_column_letter(len(columns))}{len(rows) + 1}'
    for row in ws:
        for cell in row:
            cell.font = Font(name='Times New Roman', size=16, bold=cell.row <= 2)
            cell.alignment = Alignment(horizontal='left' if cell.column == 1 else 'right', vertical='center')
            cell.border = Border(bottom=Side(style='hair', color='D1D5DB'))
            if cell.row == 1:
                cell.fill = PatternFill('solid', fgColor='E5E7EB')
                cell.alignment = Alignment(horizontal='left' if cell.column == 1 else 'center', vertical='center', wrap_text=True)
            elif cell.row == 2:
                cell.fill = PatternFill('solid', fgColor='F3F4F6')
            if cell.row > 1 and cell.column > 1:
                cell.number_format = '0.00%' if cell.column == 2 else '[>=0.5]"$"#,##0;[<=-0.5]-"$"#,##0;"$0"'
                cell.font = Font(name='Times New Roman', size=16, bold=cell.row == 2,
                                 color=colors[cell.row - 2, cell.column - 2][1:])
    for c, width in enumerate([31, 25, 30, 21, 21, 21, 21, 21, 21], 1):
        ws.column_dimensions[get_column_letter(c)].width = width
    for r in range(1, 27):
        ws.row_dimensions[r].height = 54 if r == 1 else 27
    for c in range(2, len(columns) + 1):
        letter = get_column_letter(c)
        extent = f'{letter}$2:{letter}$26'
        position = f'IFERROR(({letter}2-MIN({extent}))/(MAX({extent})-MIN({extent})),0.5)'
        for band in range(20):
            comparator = '<=' if band == 19 else '<'
            formula = f'AND(ISNUMBER({letter}2),{position}>={band / 20},{position}{comparator}{(band + 1) / 20})'
            ws.conditional_formatting.add(f'{letter}2:{letter}26', FormulaRule(
                formula=[formula], font=Font(color=to_hex(cmap(band / 19))[1:]), stopIfTrue=True))
    print(stem.with_suffix('.png'))

if __name__ == '__main__':
    main()
