import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, PercentFormatter

HERE = Path(__file__).resolve().parent
STEM = HERE / 'alpha_mean_price_all_combinations_p10'
SOURCE = HERE / 'alpha_hourly_contract_price_risk_annual_inputs.npz'
LEFT = RIGHT = BASELINE = None

def subset_sums(values):
    result = np.zeros((1 << len(values), *values.shape[1:]))
    for h, value in enumerate(values):
        size = 1 << h
        result[size:2 * size] = result[:size] + value
    return result

def worker(start):
    stop = min(start + 32, 4096)
    outcomes = (BASELINE[None, None, :] + LEFT[start:stop, None, :]
                + RIGHT[None, :, :]).reshape(-1, 100)
    outcomes.partition((9, 10), axis=1)

    return start, .1 * outcomes[:, 9] + .9 * outcomes[:, 10]

def load_inputs():
    a = np.load(SOURCE)
    base = a['merchant_annual_revenue']
    payments = a['annual_export_mwh'] * a['mean_market_prices'][None, :]
    deltas = payments - a['annual_spot_export_receipts']
    weights = payments.mean(axis=0)
    return base, payments, deltas, weights / weights.sum()

def calculate():
    global LEFT, RIGHT, BASELINE
    BASELINE, payments, deltas, weights = load_inputs()
    assert deltas.shape == (100, 24) and np.all(weights > 0)

    RIGHT = subset_sums(deltas[:, :12].T)
    LEFT = subset_sums(deltas[:, 12:].T)
    metrics = np.lib.format.open_memmap(STEM.with_suffix('.npy'), mode='w+',
                                       dtype='float64', shape=(1 << 24, 2))
    metrics[:, 0] = np.clip(subset_sums(weights) * 100, 0, 100)
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 1),
                             mp_context=multiprocessing.get_context('fork')) as pool:
        futures = [pool.submit(worker, start) for start in range(0, 4096, 32)]
        for completed, future in enumerate(as_completed(futures), 1):
            start, p10 = future.result()
            offset = start * 4096
            metrics[offset:offset + len(p10), 1] = p10
            if completed % 16 == 0:
                print(f'Evaluated {completed * 131072:,} / {1 << 24:,} portfolios', flush=True)
    metrics.flush()

    masks = np.unique(np.r_[0, (1 << 24) - 1, 1 << np.arange(24),
                           np.random.default_rng(412).integers(0, 1 << 24, 200)])
    choices = ((masks[:, None] >> np.arange(24)) & 1)
    direct = BASELINE[None, :] + choices @ deltas.T
    np.testing.assert_allclose(metrics[masks, 1], np.quantile(direct, .1, axis=1), atol=1e-7)
    np.testing.assert_allclose(metrics[masks, 0], choices @ weights * 100, atol=1e-10)
    previous = pd.read_csv(HERE / 'alpha_hourly_contract_price_risk.csv')
    np.testing.assert_allclose(metrics[1 << np.arange(24), 1], previous['Mean: annual P10 ($)'], atol=1e-6)
    print('Verified endpoints, all 24 single-hour portfolios and 200 random portfolios.', flush=True)

def summarize():
    metrics = np.load(STEM.with_suffix('.npy'), mmap_mode='r')
    base, payments, deltas, weights = load_inputs()
    counts = 0
    rows = []

    interior_share = metrics[1:-1, 0]
    bin_id = np.minimum(np.floor(interior_share).astype(np.uint8), 99)
    for b in range(100):
        eligible = np.flatnonzero(bin_id == b) + 1
        p10 = metrics[eligible, 1]
        if not len(p10):
            continue
        counts += len(p10)
        best = int(eligible[np.argmax(p10)])
        worst = int(eligible[np.argmin(p10)])
        rows.append([b + .5, b, b + 1, len(p10), p10.min(), np.median(p10), p10.max(), worst, best])
    assert counts + 2 == 1 << 24
    for mask, position in [(0, 0), ((1 << 24) - 1, 100)]:
        p = metrics[mask, 1]
        rows.append([position, position, position, 1, p, p, p, mask, mask])
    summary = pd.DataFrame(rows, columns=['Plot contracted %', 'Band minimum %', 'Band maximum %',
                                         'Combinations', 'Lowest P10', 'Median P10', 'Highest P10',
                                         'Worst mask', 'Best mask']).sort_values('Plot contracted %')
    summary.to_csv(STEM.with_suffix('.csv'), index=False)
    eligible = np.flatnonzero((metrics[:, 0] >= 59) & (metrics[:, 0] <= 61))
    near_p10 = metrics[eligible, 1]
    highlights = []
    for name, idx in [('Highest P10', np.argmax(near_p10)), ('Lowest P10', np.argmin(near_p10))]:
        mask = int(eligible[idx])
        hours = [h for h in range(24) if mask & (1 << h)]
        annual = base + deltas[:, hours].sum(axis=1)
        q = np.quantile(annual, [.05, .10, .20, .50, .95])
        np.testing.assert_allclose(q[1], metrics[mask, 1], atol=1e-7)
        highlights.append({
            'Selection': name, 'Mask': mask, 'Contracted %': float(metrics[mask, 0]),
            'Hours': [f"{h % 12 or 12}{'am' if h < 12 else 'pm'}" for h in hours],
            'Hour numbers': hours,
            'Mean annual contract receipts': float(payments[:, hours].sum(axis=1).mean()),
            'Mean annual net revenue': float(annual.mean()),
            **{f'P{p} annual revenue': float(v) for p, v in zip([5, 10, 20, 50, 95], q)},
        })
    pd.DataFrame([{**h, 'Hours': ', '.join(h['Hours']), 'Hour numbers': ', '.join(map(str, h['Hour numbers']))}
                  for h in highlights]).to_csv(STEM.with_name(STEM.name + '_60_percent').with_suffix('.csv'), index=False)
    meta = {
        'source': str(SOURCE), 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'evaluated_combinations': 1 << 24, 'scenarios': 100,
        'contract': 'One fixed pooled arithmetic mean market price per recurring hour, applied to actual settlement-adjusted exported MWh.',
        'annual_formula': 'R_i(S) = R_i(merchant) + sum_h_in_S (K_h * E_i,h - spot_export_receipts_i,h)',
        'share_formula': '100 * mean_i(sum_h_in_S K_h * E_i,h) / mean_i(sum_all_h K_h * E_i,h)',
        'share_denominator_mean_annual_all_hour_contract_receipts': float(payments.sum(axis=1).mean()),
        'share_interpretation': 'Share of expected gross receipts under full mean-price contracting; not share of hours, energy, or realised annual net revenue.',
        'mean_price_basis': 'Pooled arithmetic mean of daily hourly market prices; not export-weighted.',
        'chart_bands': 'Contiguous one-percentage-point bands [0,1), [1,2), ..., [99,100]; plotted at band midpoints. No-contract and all-contract endpoints shown separately.',
        'shading': 'Full range of portfolio P10 values in each band; not a confidence interval.',
        'near_60_range': [59, 61], 'near_60_combinations': int(len(eligible)),
        'near_60_extremes': highlights, 'merchant_annual_P10': float(np.quantile(base, .1)),
        'quantile': 'NumPy linear empirical P10 over 100 annual net energy revenues.',
        'dispatch': 'Original forecast-based dispatch retained. Spot import costs unchanged. No contract reoptimisation.',
        'limitations': 'Rates and ranking use the same 100 scenarios: in-sample results. Excludes LGC and separate DUOS. No settlement-price cap.',
        'all_combination_data': 'NPY row index is the 24-bit hour mask (bit 0 = 12am); column 0 = contracted share in percent; column 1 = annual revenue P10 in dollars.',
    }
    STEM.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps({'merchant_p10': meta['merchant_annual_P10'], 'near60_count': len(eligible),
                      'highlights': highlights}, indent=2), flush=True)

def plot():
    table = pd.read_csv(STEM.with_suffix('.csv'))
    meta = json.loads(STEM.with_suffix('.json').read_text())
    for font in (Path.home() / '.local/share/fonts/times-new-roman').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    with plt.rc_context({'font.family': 'Times New Roman', 'font.size': 36,
                         'axes.labelsize': 36, 'xtick.labelsize': 36, 'ytick.labelsize': 36,
                         'legend.fontsize': 36}):
        fig, ax = plt.subplots(figsize=(23, 23))
        x = table['Plot contracted %'].to_numpy()
        ax.fill_between(x, table['Lowest P10'], table['Highest P10'], color='#e5e7eb', zorder=1)
        for col, color, label in [('Highest P10', '#15803d', 'Highest P10'),
                                  ('Median P10', '#7c3aed', 'Median P10'),
                                  ('Lowest P10', '#b91c1c', 'Lowest P10')]:
            ax.plot(x, table[col], color=color, lw=3, label=label)
        ax.axhline(meta['merchant_annual_P10'], color='#2563eb', ls='--', lw=2.5, label='All merchant')
        for index, h in enumerate(meta['near_60_extremes']):
            color = '#15803d' if index == 0 else '#b91c1c'
            ax.scatter(h['Contracted %'], h['P10 annual revenue'], s=350,
                       color=color, edgecolor='white', linewidth=2, zorder=6)
            ax.annotate(f"{h['Selection']} near 60%\n${h['P10 annual revenue']:,.0f} at {h['Contracted %']:.2f}%",
                        xy=(h['Contracted %'], h['P10 annual revenue']),
                        xytext=(.04, .94 if index == 0 else .12), textcoords='axes fraction',
                        color=color, va='top' if index == 0 else 'bottom',
                        bbox=dict(boxstyle='round,pad=.25', facecolor='white', edgecolor=color, alpha=.97),
                        arrowprops=dict(arrowstyle='->', color=color, lw=2.5), zorder=8)
        ax.set_xlim(0, 100)
        ax.set_xticks(np.arange(0, 101, 10))
        ax.set_xticks(np.arange(5, 100, 10), minor=True)
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'${value / 1e6:.2f}m'))
        ax.set_xlabel('Contracted share of expected gross receipts (%)', labelpad=15)
        ax.set_ylabel('P10 annual revenue ($)', labelpad=15)
        ax.grid(which='major', color='#64748b', linewidth=1, alpha=.55)
        ax.grid(which='minor', axis='x', color='#64748b', ls=':', linewidth=.8, alpha=.4)
        ax.set_axisbelow(True)
        title = fig.suptitle('Alpha: contracting level and P10 annual revenue', y=.977)
        legend = fig.legend(*ax.get_legend_handles_labels(), loc='upper center',
                            bbox_to_anchor=(.53, .944), ncol=2, frameon=False)
        fig.subplots_adjust(left=.135, right=.97, bottom=.36, top=.855)
        for index, h in enumerate(meta['near_60_extremes']):
            color = '#15803d' if index == 0 else '#b91c1c'
            hours = h['Hours']
            split = (len(hours) + 1) // 2
            lines = [', '.join(hours[:split]), ', '.join(hours[split:])]
            text = f"{h['Selection']} near 60% — contracted hours:\n" + '\n'.join(lines)
            fig.text(.15 if index == 0 else .57, .285, text, ha='left', va='top',
                     color=color, fontsize=36, linespacing=1.25)
        fig.text(.5, .113, 'Mean-price × actual exports; all 16,777,216 combinations evaluated.\n'
                 'Curves summarise 1% bands; highlighted portfolios are within 59–61%.',
                 ha='center', va='center', fontsize=36, linespacing=1.3)
        fig.text(.5, .045, 'Shading spans portfolio P10 values, not a confidence interval.\n'
                 'Original dispatch retained; contract payments vary with exported MWh.',
                 ha='center', va='center', fontsize=36, linespacing=1.3)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        assert not title.get_window_extent(renderer).overlaps(legend.get_window_extent(renderer))
        fig.savefig(STEM.with_suffix('.png'), dpi=300, facecolor='white')
        fig.savefig(STEM.with_suffix('.pdf'), facecolor='white')
        plt.close(fig)
    print(STEM.with_suffix('.png'), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--summarize-only', action='store_true')
    args = parser.parse_args()
    if not args.plot_only:
        if not args.summarize_only:
            calculate()
        summarize()
    plot()
