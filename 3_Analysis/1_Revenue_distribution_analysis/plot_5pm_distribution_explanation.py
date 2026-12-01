from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
STEM = HERE / 'Alpha_Why_5pm_Is_Worst_To_Contract_At_P50'

def dollars(v, signed=False):
    return f"{('+' if v >= 0 else '−') if signed else ''}${abs(v):,.0f}"

def main():
    a = np.load(HERE / 'alpha_hourly_contract_price_risk_annual_inputs.npz')
    price = a['mean_market_prices'][17]
    merchant, contracted = [], []
    for folder in sorted((HERE / 'alpha_contract_price_dispatch_cache').glob('scenario-*')):
        d = np.load(folder / 'flows.npz')
        e = d['settlement_export_mwh'].reshape(-1, 24, 2)[:, 17, :]
        p = d['settlement_price'].reshape(-1, 24, 2)[:, 17, :]
        r = d['energy_revenue'].reshape(-1, 24, 2)[:, 17, :]
        merchant.append(r.sum(axis=1))
        contracted.append((r + (price - p) * e).sum(axis=1))
    m, c = np.concatenate(merchant), np.concatenate(contracted)
    tail = m >= np.quantile(m, .9)
    change = c - m
    lower_gain, tail_change, net = change[~tail].sum()/100, change[tail].sum()/100, change.sum()/100
    tail_share = m[tail].sum()/m.sum()
    base = a['merchant_annual_revenue']
    annual = base - a['annual_spot_export_receipts'][:, 17] + price * a['annual_export_mwh'][:, 17]
    np.testing.assert_allclose(net, (annual-base).mean(), atol=1e-7)
    np.testing.assert_allclose(lower_gain+tail_change, net, atol=1e-7)
    qs = np.linspace(0, 99, 496)
    mq, cq = np.quantile(m, qs/100), np.quantile(c, qs/100)
    pd.DataFrame({'Percentile': qs, 'Merchant 5pm daily revenue': mq,
                  'Mean-price 5pm daily revenue': cq}).to_csv(STEM.with_suffix('.csv'), index=False)
    meta = {
        'source': 'Verified dispatch cache of 100 original annual runs',
        'interval': '5pm–6pm: sum of both half-hour intervals, net energy revenue',
        'pooled_days': len(m), 'fixed_contract_price_per_MWh': float(price),
        'top_10_percent_day_share_of_5pm_merchant_revenue': float(tail_share),
        'fraction_of_days_improved_by_contract': float(np.mean(change > 1e-6)),
        'mean_annual_change_on_lower_90_percent_days': float(lower_gain),
        'mean_annual_change_on_top_10_percent_days': float(tail_change),
        'mean_annual_net_change': float(net),
        'merchant_median_daily_5pm_revenue': float(np.median(m)),
        'contract_median_daily_5pm_revenue': float(np.median(c)),
        'merchant_annual_P50': float(np.median(base)),
        '5pm_contracted_annual_P50': float(np.median(annual)),
        'annual_P10_change': float(np.quantile(annual,.1)-np.quantile(base,.1)),
        'tail_definition': 'Rank pooled days by original merchant 5pm–6pm net revenue. Apply that same day membership to both settlement methods.',
        'annual_contributions': 'Sum changes within each pooled day group, divided by 100 scenarios. These are mean annual contributions, not changes in annual quantiles.',
        'scope': 'Only 5pm–6pm exports contracted; other hours merchant. Same export volumes, dispatch and import costs. Quantile curves independently rank each distribution; equal percentiles need not represent the same day.',
        'display': 'Daily curve stops at P99 for readability; all days including the highest 1% enter the calculations.',
    }
    STEM.with_suffix('.json').write_text(json.dumps(meta, indent=2)+'\n')
    for font in (Path.home()/'.local/share/fonts/times-new-roman').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    with plt.rc_context({'font.family': 'Times New Roman', 'font.size': 36, 'text.parse_math': False,
                         'axes.labelsize': 36, 'xtick.labelsize': 36,
                         'ytick.labelsize': 36, 'legend.fontsize': 36}):
        fig = plt.figure(figsize=(28,28))
        fig.suptitle('Alpha: why a lucrative merchant hour can be costly to contract', y=.974, fontsize=36)
        fig.text(.5,.933, '5pm earns so much because a small number of days deliver very large receipts.', ha='center')
        fig.text(.5,.892, f'The highest-revenue 10% of 5pm hours produce {tail_share:.0%} of its merchant revenue.',
                 ha='center', color='#7c3aed', bbox=dict(facecolor='#f5f3ff', edgecolor='#ddd6fe', pad=14))
        left = fig.add_axes([.12,.485,.35,.31])
        left.plot(qs,mq,color='#7c3aed',lw=4,label='Merchant')
        left.plot(qs,cq,color='#2563eb',lw=4,label='Mean-price contract')
        left.axvspan(90,99,color='#fee2e2',alpha=.8,zorder=0)
        left.set_xlim(0,99)
        left.set_ylim(0,21000)
        left.set_xticks([0,25,50,75,90,99])
        left.set_xticklabels(['P0','P25','P50','P75','P90','P99'])
        left.set_yticks([0,5000,10000,15000,20000])
        left.yaxis.set_major_formatter(FuncFormatter(lambda v,_: dollars(v)))
        left.set_ylabel('Daily 5pm–6pm revenue ($)',labelpad=15)
        left.set_xlabel('Position in the daily revenue distribution',labelpad=15)
        left.grid(color='#94a3b8',alpha=.4)
        left.set_axisbelow(True)
        left.legend(loc='upper left',frameon=False)
        left.annotate('Large merchant\nreceipts disappear',xy=(98, np.quantile(m,.98)),
                      xytext=(32,10000),arrowprops=dict(arrowstyle='->',color='#7c3aed',lw=2),
                      color='#7c3aed')
        fig.text(.295,.826,'1. The upper tail makes 5pm valuable',ha='center')

        right=fig.add_axes([.64,.485,.31,.31])
        values=np.array([lower_gain,tail_change,net])
        right.bar(np.arange(3),values,color=['#15803d','#b91c1c','#b91c1c'],width=.58)
        right.axhline(0,color='#334155',lw=2)
        right.set_ylim(-290000,215000)
        right.set_yticks([-200000,-100000,0,100000,200000])
        right.yaxis.set_major_formatter(FuncFormatter(lambda v,_: '0' if v==0 else f"{'+' if v>0 else '−'}${abs(v)/1000:.0f}k"))
        right.set_xticks([0,1,2],['Other 90%\nof days','Top 10%\nof days','Net\nchange'])
        right.set_ylabel('Change in average annual revenue ($)',labelpad=14)
        right.grid(axis='y',color='#94a3b8',alpha=.4)
        right.set_axisbelow(True)
        for i,value in enumerate(values):
            right.text(i,value+(9000 if value>0 else -9000),dollars(value,True),ha='center',
                       va='bottom' if value>0 else 'top',color='#15803d' if value>0 else '#b91c1c')
        fig.text(.795,.826,'2. Lost upside exceeds the gains',ha='center')
        fig.text(.5,.415,f'Contracting improves 5pm revenue on {np.mean(change>1e-6):.0%} of days — but the losses on peak days are much larger.',
                 ha='center')
        fig.text(.5,.367,'3. A better median day does not guarantee a better median year',ha='center')
        box=dict(boxstyle='round,pad=.65',facecolor='#f8fafc',edgecolor='#cbd5e1')
        fig.text(.27,.285, f'Median DAILY 5pm revenue\n{dollars(np.median(m))}  →  {dollars(np.median(c))}\nImproves under the contract',
                 ha='center',va='center',color='#15803d',bbox=box,linespacing=1.6)
        fig.text(.75,.285, f'Median ANNUAL project revenue\n{dollars(np.median(base))}  →  {dollars(np.median(annual))}\nFalls by {dollars(np.median(base)-np.median(annual))}',
                 ha='center',va='center',color='#b91c1c',bbox=box,linespacing=1.6)
        fig.text(.5,.182,'Each year adds up ordinary days AND peak days. Losing large peak receipts can outweigh many small gains.',ha='center')
        fig.text(.5,.146,'This makes 5pm the worst single hour to contract for annual P50 in these 100 runs.',ha='center')
        fig.text(.5,.109,f'It still improves annual P10 by {dollars(meta["annual_P10_change"])}: downside protection comes at the cost of upside.',ha='center')
        fig.text(.5,.066,'Same exports; fixed hourly contract price $316.46/MWh. Other hours, dispatch and import costs unchanged.',ha='center')
        fig.text(.5,.035,'Daily curve shows P0–P99; all days enter the totals. Bars show mean changes; annual P50 is recalculated separately.',ha='center')
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        for text in fig.texts:
            bbox=text.get_window_extent(renderer)
            assert bbox.x0>=0 and bbox.x1<=fig.bbox.width,text.get_text()
        fig.savefig(STEM.with_suffix('.png'),dpi=300,facecolor='white')
        fig.savefig(STEM.with_suffix('.pdf'),facecolor='white')
        plt.close(fig)
    for ext in ['.png','.pdf']:
        shutil.copy2(STEM.with_suffix(ext),Path('/mnt/data')/(STEM.name+ext))
    print(json.dumps(meta,indent=2))

if __name__=='__main__':
    main()
