from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
from chart_layout import large_text_layout

HERE = Path(__file__).resolve().parent
STEM = HERE / 'alpha_hourly_contract_price_risk'
CACHE = HERE / 'alpha_contract_price_dispatch_cache'

def quantile(values):
    return float(np.quantile(values, .1, method='linear'))

def threshold(intercept, volume, target):

    if not np.any(volume > 1e-9):
        return np.nan, 'No export exposure'
    def difference(k):
        return quantile(intercept + k * volume) - target
    lo, hi = -1000., 1000.
    while difference(lo) >= 0 and abs(lo) < 1e9:
        lo *= 2
    while difference(hi) < 0 and hi < 1e9:
        hi *= 2
    if difference(lo) >= 0:
        return np.nan, 'P10 never falls below merchant within search range'
    if difference(hi) < 0:
        return np.nan, 'No break-even within search range'
    for _ in range(100):
        mid = (lo + hi) / 2
        if difference(mid) >= 0:
            hi = mid
        else:
            lo = mid
    k = (lo + hi) / 2
    np.testing.assert_allclose(difference(k), 0, atol=1e-6)
    assert difference(k-.01) <= 1e-6 and difference(k+.01) >= -1e-6

    order = np.argsort(intercept + k * volume)
    rank = .1 * (len(volume)-1)
    left, fraction = int(np.floor(rank)), rank % 1
    pair = order[left:left+2]
    weights = np.array([1-fraction, fraction])
    slope = float(weights @ volume[pair])
    if slope > 1e-9:
        analytic = (target - weights @ intercept[pair]) / slope
        np.testing.assert_allclose(analytic, k, atol=1e-5)
    return k, 'Verified crossing' if slope > 1e-9 else 'P10 plateau boundary'

def calculate():
    provenance = json.loads((HERE/'alpha_100_runs_chart_provenance.json').read_text())
    original_audit = {item['scenario']: item for item in provenance['solver_audit']}
    folders = sorted(Path(provenance['run_directory']).glob('scenario-*'))
    assert len(folders) == 100
    original, exports, receipts, daily_prices, audits = [], [], [], [], []
    for folder in folders:
        audit = json.loads((CACHE/folder.name/'verified.json').read_text())
        assert audit['solver_stats']['verification_failures'] == 0
        raw = (folder/'energy_revenue.bin').read_bytes()
        assert hashlib.sha256(raw).hexdigest() == audit['original_revenue_sha256']
        data = np.load(CACHE/folder.name/'flows.npz')
        baseline = np.frombuffer(raw, dtype='<f8')
        dates = pd.DatetimeIndex(data['dates'])
        assert dates.equals(pd.date_range(dates[0], dates[-1], freq='30min'))
        assert len(dates) in (17520, 17568) and dates[0].dayofyear == 1
        volume = data['settlement_export_mwh']
        price = data['settlement_price']
        assert (volume >= 0).all()
        np.testing.assert_allclose(baseline, data['energy_revenue'], rtol=0, atol=5.001e-5)
        original.append(baseline.sum())
        exports.append(volume.reshape(-1, 24, 2).sum(axis=(0, 2)))
        receipts.append((volume * price).reshape(-1, 24, 2).sum(axis=(0, 2)))
        daily_prices.append(price.reshape(-1, 24, 2).mean(axis=2))
        audits.append(audit)
    original, exports, receipts = map(np.array, (original, exports, receipts))
    daily_prices = np.concatenate(daily_prices)
    reference_mean = daily_prices.mean(axis=0)
    reference_median = np.median(daily_prices, axis=0)
    merchant = quantile(original)
    old_table = pd.read_csv(HERE/'alpha_100_runs_hourly_contracting_table_mean.csv')
    np.testing.assert_allclose(merchant, old_table['P-10'].iloc[0], rtol=0, atol=1e-6)
    intercept = original[:, None] - receipts
    rows, sensitivity = [], []
    rates = {'Mean': reference_mean, 'Median': reference_median,
             **{f'Mean - ${d}/MWh': reference_mean-d for d in (10, 20, 30)}}
    discount_grid = np.arange(-100., 201.)
    for h in range(24):
        label = f"{h % 12 or 12}{'am' if h < 12 else 'pm'}"
        k, status = threshold(intercept[:, h], exports[:, h], merchant)
        row = {'Hour': h, 'Contracted hour': label,
            'Break-even price ($/MWh)': k,
            'Mean market price ($/MWh)': reference_mean[h],
            'Median market price ($/MWh)': reference_median[h],
            'Maximum discount below mean ($/MWh)': reference_mean[h]-k,
            'Mean annual contracted export (MWh)': exports[:, h].mean(),
            'Export-weighted mean spot price ($/MWh)': (receipts[:, h].sum()/exports[:, h].sum()
                if exports[:, h].sum() > 0 else np.nan),
            'Merchant annual P10 ($)': merchant, 'Threshold status': status}
        for name, price in rates.items():
            annual = intercept[:, h] + price[h] * exports[:, h]

            if h == 17 and name == 'Mean':
                folder = folders[0]
                data = np.load(CACHE/folder.name/'flows.npz')
                direct = np.fromfile(folder/'energy_revenue.bin', dtype='<f8')
                mask = pd.DatetimeIndex(data['dates']).hour == h
                direct = direct + np.where(mask, (price[h]-data['settlement_price'])
                    * data['settlement_export_mwh'], 0.)
                np.testing.assert_allclose(direct.sum(), annual[0], rtol=0, atol=1e-6)
            row[f'{name}: annual P10 ($)'] = quantile(annual)
            row[f'{name}: P10 change ($)'] = quantile(annual)-merchant
        rows.append(row)
        values = np.quantile(intercept[:, h, None] + exports[:, h, None]
            * (reference_mean[h]-discount_grid)[None, :], .1, axis=0)
        assert (np.diff(values) <= 1e-7).all()
        sensitivity.extend({'Hour': h, 'Contracted hour': label,
            'Discount below mean ($/MWh)': d, 'Contract price ($/MWh)': reference_mean[h]-d,
            'Annual P10 ($)': value, 'P10 change ($)': value-merchant}
            for d, value in zip(discount_grid, values))
    table = pd.DataFrame(rows)
    table.to_csv(STEM.with_suffix('.csv'), index=False)
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(STEM.with_name(STEM.name+'_sensitivity').with_suffix('.csv'), index=False)
    np.savez_compressed(STEM.with_name(STEM.name+'_annual_inputs').with_suffix('.npz'),
        merchant_annual_revenue=original, annual_export_mwh=exports,
        annual_spot_export_receipts=receipts, mean_market_prices=reference_mean,
        median_market_prices=reference_median)
    method = {
        'asset_label': 'Alpha', 'source_asset': 'Alpha', 'source_run_directory': provenance['run_directory'],
        'scenarios': 100, 'intervals': sum(a['intervals'] for a in audits),
        'merchant_annual_P10': merchant,
        'contract': 'One recurring hour per day, all actual exports in both half-hours, all other hours merchant.',
        'volume_basis': 'Settlement-adjusted MWh: PV export * PV injection TLF + battery export * battery injection TLF.',
        'formula': 'R_i,h(K) = R_i,merchant - sum_h(P_i,t E_i,t) + K sum_h(E_i,t)',
        'risk_measure': '10th percentile of 100 annual revenues; larger is better. numpy linear quantile.',
        'threshold': 'Minimum K such that P10(R_h(K)) >= P10(R_merchant), verified by bisection and local analytic interpolation.',
        'mean_and_median': 'Arithmetic mean and median of daily hourly spot prices pooled over all scenarios; each hourly price averages its two half-hours. Not export-weighted.',
        'dispatch': 'Same original forecast-based flexible dispatch, replayed only to recover export volumes. No reoptimization for contracts.',
        'costs': 'Spot import costs remain unchanged. Uses energy revenue, as previous charts/tables; excludes LGC and separate DUOS totals.',
        'rounding': 'Original interval revenues were saved to four decimals. Baseline uses those saved values; export replacement uses full precision.',
        'scope': 'In-sample estimate with 100 simulated years; per-hour thresholds do not apply to portfolios of contracted hours.',
        'maximum_interval_replay_revenue_difference': max(a['maximum_revenue_difference'] for a in audits),
        'maximum_absolute_annual_replay_revenue_difference': max(abs(a['annual_revenue_difference']) for a in audits),
        'matching_original_solver_iteration_counts': sum(a['solver_stats']['simplex_iterations'] ==
            original_audit[i+1]['simplex_iterations'] for i, a in enumerate(audits)),
        'original_model_sha256': provenance['model_sha256'],
        'price_cap': 'No settlement price cap applied; prior $2000 chart limit was a display limit.',
        'analysis_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'replay_script_sha256': hashlib.sha256((HERE/'recover_contract_export_volumes.py').read_bytes()).hexdigest(),
        'rolling_lp_sha256': hashlib.sha256((HERE.parents[1]/'2_Optimizer/optimizer/rolling_lp.py').read_bytes()).hexdigest(),
    }
    STEM.with_suffix('.json').write_text(json.dumps(method, indent=2)+'\n')
    with pd.ExcelWriter(STEM.with_suffix('.xlsx'), engine='openpyxl') as writer:
        table.to_excel(writer, sheet_name='Hourly thresholds', index=False)
        sensitivity.to_excel(writer, sheet_name='Price sensitivity', index=False)
        pd.DataFrame(method.items(), columns=['Item', 'Definition']).to_excel(writer, sheet_name='Method', index=False)
        from openpyxl.styles import Font, Alignment
        for ws in writer.book.worksheets:
            ws.freeze_panes='C2'
            ws.auto_filter.ref=ws.dimensions
            for cell in ws[1]:
                cell.font=Font(bold=True)
                cell.alignment=Alignment(wrap_text=True)
                ws.column_dimensions[cell.column_letter].width=25
            ws.row_dimensions[1].height=60
            for row in ws.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, (float, np.floating)):
                        cell.number_format='#,##0.00;[Red]-#,##0.00'
        writer.book['Method'].column_dimensions['B'].width=115
        for row in writer.book['Method'].iter_rows(min_row=2):
            row[1].alignment=Alignment(wrap_text=True, vertical='top')
            writer.book['Method'].row_dimensions[row[1].row].height=45

        from matplotlib.colors import LinearSegmentedColormap, to_hex
        cmap = LinearSegmentedColormap.from_list('column_font', ['#b91c1c', '#374151', '#15803d'])
        ws = writer.book['Hourly thresholds']
        for col in range(3, len(table.columns)+1):
            cells = [ws.cell(row, col) for row in range(2, ws.max_row+1)]
            numeric = [cell for cell in cells if isinstance(cell.value, (int, float)) and np.isfinite(cell.value)]
            if not numeric:
                continue
            lo, hi = min(cell.value for cell in numeric), max(cell.value for cell in numeric)
            for cell in numeric:
                value = (cell.value-lo)/(hi-lo) if hi > lo else .5
                cell.font = Font(color=to_hex(cmap(value))[1:])
    print(table[['Contracted hour', 'Break-even price ($/MWh)',
        'Mean market price ($/MWh)', 'Maximum discount below mean ($/MWh)',
        'Mean: P10 change ($)', 'Median: P10 change ($)']].to_string(index=False))

def plot():
    table = pd.read_csv(STEM.with_suffix('.csv'))
    for font in (Path.home()/'.local/share/fonts/times-new-roman').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    style = {'font.family': 'Times New Roman', 'font.size': 36,
        'axes.titlesize': 36, 'axes.labelsize': 36, 'xtick.labelsize': 36,
        'ytick.labelsize': 36, 'legend.fontsize': 36}
    x = table['Hour'].to_numpy()*2
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(19.5, 19.5))
        for column, label, color, marker in [
            ('Break-even price ($/MWh)', 'P10 break-even price', '#b91c1c', 's'),
            ('Mean market price ($/MWh)', 'Mean market price', '#7c3aed', 'D'),
            ('Median market price ($/MWh)', 'Median market price', '#15803d', 'o')]:
            ax.plot(x, table[column], label=label, color=color, marker=marker, linewidth=3, markersize=8)
        ax.set_title('Alpha: contract price where P10 matches merchant')
        ax.set_ylabel('Contract electricity price ($/MWh)')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'${v:,.0f}'))
        format_axis(fig, ax, x, table)
        fig.savefig(STEM.with_name(STEM.name+'_break_even').with_suffix('.png'), dpi=300, facecolor='white')
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(19.5, 19.5))
        for basis, color, marker in [('Mean', '#7c3aed', 'D'), ('Median', '#15803d', 'o'),
                ('Mean - $10/MWh', '#2563eb', 's'), ('Mean - $20/MWh', '#d97706', '^'),
                ('Mean - $30/MWh', '#b91c1c', 'v')]:
            ax.plot(x, table[f'{basis}: P10 change ($)'], label=basis,
                color=color, marker=marker, linewidth=3, markersize=8)
        ax.axhline(0, color='#111827', linewidth=2.5, linestyle='--', label='All merchant')
        ax.set_title('Alpha: effect of contract price on annual P10')
        ax.set_ylabel('P10 revenue change versus merchant ($/year)')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'${v/1000:,.0f}k'))
        format_axis(fig, ax, x, table)
        fig.savefig(STEM.with_name(STEM.name+'_comparison').with_suffix('.png'), dpi=300, facecolor='white')
        plt.close(fig)

def format_axis(fig, ax, x, table):
    ax.set_xticks(x, table['Contracted hour'], rotation=0)
    ax.set_xlabel('Contracted hour (one hour per day)')
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#64748b', alpha=.55, linewidth=1)
    ax.grid(axis='x', color='#64748b', alpha=.5, linewidth=1, linestyle=':')
    ax.legend()
    large_text_layout(fig, ax, legend_columns=2)

if __name__ == '__main__':
    calculate()
    plot()
