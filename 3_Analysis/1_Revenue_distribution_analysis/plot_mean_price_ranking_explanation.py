from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
STEM = HERE / 'alpha_mean_price_hour_ranking_explained'

def hour_label(h):
    return f"{h % 12 or 12}{'am' if h < 12 else 'pm'}"

def money(v, signed=False):
    sign = ('+' if v >= 0 else '−') if signed else ('−' if v < 0 else '')
    return f'{sign}${abs(v):,.0f}'

def main():
    data = np.load(HERE / 'alpha_hourly_contract_price_risk_annual_inputs.npz')
    baseline = data['merchant_annual_revenue']
    energy = data['annual_export_mwh']
    spot = data['annual_spot_export_receipts']
    price = data['mean_market_prices']
    payments = energy * price[None, :]
    annual = baseline[:, None] - spot + payments
    merchant_mean, contract_mean = spot.mean(axis=0), payments.mean(axis=0)
    capture = spot.sum(axis=0) / energy.sum(axis=0)
    median_base = np.median(baseline)
    p50 = np.median(annual, axis=0)
    change = p50 - median_base
    order = np.argsort(-merchant_mean)
    merchant_rank = np.argsort(np.argsort(-merchant_mean)) + 1
    contract_rank = np.argsort(np.argsort(-contract_mean)) + 1
    p50_rank = np.argsort(np.argsort(-p50)) + 1
    np.testing.assert_allclose(contract_mean - merchant_mean,
                               energy.mean(axis=0) * (price - capture), atol=1e-8)
    expected = pd.read_csv(HERE / 'alpha_hourly_contracting_mean_price_table.csv')
    np.testing.assert_allclose(p50, expected['P-50'].iloc[1:], atol=1e-7)
    assert order[0] == 17 and np.argmax(contract_mean) == 17 and np.argmax(p50) == 7
    df = pd.DataFrame({
        'Hour': [hour_label(h) for h in range(24)],
        'Merchant gross receipts rank': merchant_rank,
        'Mean-price gross receipts rank': contract_rank,
        'Single-hour PPA annual P50 rank': p50_rank,
        'Mean annual settlement-adjusted exports (MWh)': energy.mean(axis=0),
        'Merchant capture price ($/MWh)': capture,
        'Mean contract price ($/MWh)': price,
        'Mean merchant gross receipts ($/year)': merchant_mean,
        'Mean contract gross receipts ($/year)': contract_mean,
        'Change in mean annual revenue ($)': contract_mean - merchant_mean,
        'Annual P50 with one hour contracted ($)': p50,
        'Annual P50 change versus merchant ($)': change,
    }).sort_values('Merchant gross receipts rank')
    df.to_csv(STEM.with_suffix('.csv'), index=False)

    for font in (Path.home() / '.local/share/fonts/times-new-roman').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    with plt.rc_context({'font.family': 'Times New Roman', 'font.size': 36,
                         'axes.labelsize': 36, 'xtick.labelsize': 36, 'ytick.labelsize': 36,
                         'legend.fontsize': 36}):
        fig = plt.figure(figsize=(30, 30))
        left = fig.add_axes([.12, .345, .385, .47])
        right = fig.add_axes([.585, .345, .385, .47], sharey=left)
        y = np.arange(24)
        for ax in [left, right]:
            ax.set_ylim(23.7, -.7)
            ax.set_axisbelow(True)
            ax.grid(axis='x', color='#64748b', alpha=.5, lw=1)
            ax.grid(axis='y', color='#94a3b8', alpha=.23, lw=.8)
            for h in [17, 18, 7]:
                row = np.flatnonzero(order == h)[0]
                ax.axhspan(row - .43, row + .43, color='#f1f5f9', zorder=0)
        left.hlines(y, merchant_mean[order], contract_mean[order], color='#94a3b8', lw=3)
        left.scatter(merchant_mean[order], y, color='#d97706', marker='o', s=130,
                     zorder=3, label='Merchant receipts')
        left.scatter(contract_mean[order], y, color='#2563eb', marker='D', s=105,
                     zorder=4, label='Mean-price receipts')
        left.set_yticks(y, [f'{hour_label(h)}  (#{merchant_rank[h]})' for h in order])
        left.set_xlim(-10000, 530000)
        left.set_xticks([0, 100000, 200000, 300000, 400000, 500000])
        left.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'${v / 1000:.0f}k'))
        left.set_xlabel('Average annual gross receipts for that hour', labelpad=18)
        left.legend(loc='lower right', frameon=True, facecolor='white', edgecolor='#cbd5e1')
        right.barh(y, change[order], color=np.where(change[order] >= 0, '#15803d', '#b91c1c'),
                   height=.57, zorder=3)
        right.axvline(0, color='#334155', lw=2)
        right.set_xlim(-130000, 65000)
        right.set_xticks([-100000, -50000, 0, 50000])
        right.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _: '0' if v == 0 else f"{'+' if v > 0 else '−'}${abs(v) / 1000:.0f}k"))
        right.tick_params(axis='y', left=False, labelleft=False)
        right.set_xlabel('Change in total annual P50 versus no PPA', labelpad=18)
        for h in [7, 17, 18]:
            row = np.flatnonzero(order == h)[0]

            xpos = max(change[h], 0) + 2500
            right.text(xpos, row, f'#{p50_rank[h]}: {money(change[h], True)}',
                       va='center', ha='left', color='#15803d' if change[h] > 0 else '#b91c1c')

        fig.suptitle('Alpha: why the highest-earning hour is not the best hour to contract', y=.978, fontsize=36)
        fig.text(.5, .944, 'Same export volumes in all 100 runs; only the export settlement price changes.',
                 ha='center', va='center')
        fig.text(.3125, .857, '1. Which hour earns the most?', ha='center', va='center')
        fig.text(.7775, .857, '2. Which hour gives the highest annual P50?', ha='center', va='center')
        fig.text(.3125, .83, '5pm remains #1 under both pricing methods.', ha='center', va='center')
        fig.text(.7775, .83, f'7am ranks #1; merchant P50 = {money(median_base)}.', ha='center', va='center')

        fig.text(.5, .281, 'Why: the mean market price differs from the price actually captured by exports.',
                 ha='center', va='center')
        fig.text(.5, .251, 'Change in average receipts = average exported MWh × (contract price − merchant capture price)',
                 ha='center', va='center')

        tax = fig.add_axes([.08, .105, .86, .117])
        tax.axis('off')
        rows = [[hour_label(h), f'${capture[h]:.2f}', f'${price[h]:.2f}',
                 money(contract_mean[h] - merchant_mean[h], True), money(change[h], True)]
                for h in [7, 17, 18]]
        table = tax.table(cellText=rows,
                          colLabels=['Hour', 'Capture price\n($/MWh)', 'Contract price\n($/MWh)',
                                     'Mean annual\nrevenue change', 'Annual P50\nchange'],
                          colWidths=[.10, .20, .20, .25, .25], cellLoc='center', bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(36)
        for (r, c), cell in table.get_celld().items():
            cell.set_height(.34 if r == 0 else .22)
            cell.set_edgecolor('#cbd5e1')
            cell.set_linewidth(1)
            cell.set_facecolor('#e2e8f0' if r == 0 else '#f8fafc')
            if r and c >= 3:
                cell.get_text().set_color('#15803d' if r == 1 else '#b91c1c')
        fig.text(.5, .071, 'Capture price = total merchant export receipts ÷ total exported MWh. Contract price = arithmetic hourly mean.',
                 ha='center', va='center')
        fig.text(.5, .043, 'P50 is recalculated across 100 annual totals; its change need not equal the change in average receipts.',
                 ha='center', va='center')
        fig.text(.5, .018, 'One recurring hour contracted at a time; all other hours merchant. Dispatch and import costs unchanged.',
                 ha='center', va='center')
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for text in fig.texts:
            box = text.get_window_extent(renderer)
            assert box.x0 >= 0 and box.x1 <= fig.bbox.width, text.get_text()
        fig.savefig(STEM.with_suffix('.png'), dpi=300, facecolor='white')
        fig.savefig(STEM.with_suffix('.pdf'), facecolor='white')
        plt.close(fig)
    STEM.with_suffix('.json').write_text(json.dumps({
        'source': 'alpha_hourly_contract_price_risk_annual_inputs.npz',
        'comparison': 'Mean gross export receipts by hour versus change in annual net-revenue P50 when contracting that hour.',
        'capture_price': 'Total pooled spot export receipts / total settlement-adjusted exported MWh, separately by hour.',
        'contract_price': 'Pooled arithmetic mean hourly market price, not volume-weighted.',
        'exact_identity': 'Mean contract receipts - mean merchant receipts = mean annual exported MWh * (contract price - capture price).',
        'p50_method': 'numpy median of baseline annual net revenue minus selected-hour spot export receipts plus selected-hour fixed-price actual-volume receipts.',
        'scope': '100 original scenarios, fixed dispatch and import costs; each P50 contracts just one hour. In-sample comparisons.',
    }, indent=2) + '\n')
    print(STEM.with_suffix('.png'))

if __name__ == '__main__':
    main()
