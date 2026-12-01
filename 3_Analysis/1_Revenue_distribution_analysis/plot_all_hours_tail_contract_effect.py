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
STEM = HERE / 'Alpha_All_Hours_Contracting_Distribution_Effect'

def label(h):
    return f"{h % 12 or 12}{'am' if h < 12 else 'pm'}"

def dollars(value):
    return f"{'+' if value >= 0 else '−'}${abs(value):,.0f}"

def main():
    a = np.load(HERE / 'alpha_hourly_contract_price_risk_annual_inputs.npz')
    k = a['mean_market_prices']
    merchant, contracted = [], []
    for folder in sorted((HERE / 'alpha_contract_price_dispatch_cache').glob('scenario-*')):
        d = np.load(folder / 'flows.npz')
        volume = d['settlement_export_mwh'].reshape(-1, 24, 2)
        price = d['settlement_price'].reshape(-1, 24, 2)
        revenue = d['energy_revenue'].reshape(-1, 24, 2)
        merchant.append(revenue.sum(axis=2))
        contracted.append((revenue+(k[None, :, None]-price)*volume).sum(axis=2))
    merchant, contracted = np.concatenate(merchant), np.concatenate(contracted)
    difference = contracted-merchant
    upper = np.empty(24)
    n = len(merchant)
    for h in range(24):

        cutoff = np.partition(merchant[:, h], n-int(np.ceil(.1*n)))[n-int(np.ceil(.1*n))]
        high, tied = merchant[:, h] > cutoff, merchant[:, h] == cutoff
        tail_weights = high.astype(float)
        tail_weights[tied] = (.1*n-high.sum())/tied.sum()
        assert np.all((tail_weights >= 0) & (tail_weights <= 1))
        np.testing.assert_allclose(tail_weights.sum(), .1*n)
        upper[h] = (difference[:, h]*tail_weights).sum()/100
    mean_change = difference.sum(axis=0)/100
    lower = mean_change-upper
    baseline = a['merchant_annual_revenue']
    annual = baseline[:, None]-a['annual_spot_export_receipts']+a['annual_export_mwh']*k
    p50_change = np.median(annual,axis=0)-np.median(baseline)
    np.testing.assert_allclose(mean_change, annual.mean(axis=0)-baseline.mean(), atol=1e-7)
    np.testing.assert_allclose(lower+upper, mean_change, atol=1e-7)
    old = pd.read_csv(HERE/'alpha_hourly_contracting_mean_price_table.csv')
    np.testing.assert_allclose(p50_change, old['P-50'].iloc[1:].to_numpy()-old['P-50'].iloc[0], atol=1e-7)
    df = pd.DataFrame({
        'Hour': [label(h) for h in range(24)],
        'Other 90% of days: mean annual revenue change ($)': lower,
        'Highest-revenue 10% of days: mean annual revenue change ($)': upper,
        'Mean annual revenue change ($)': mean_change,
        'Annual P50 change ($)': p50_change,
        'Merchant median daily hourly revenue ($)': np.median(merchant,axis=0),
        'Contract median daily hourly revenue ($)': np.median(contracted,axis=0),
        'Fraction of days with higher revenue': (difference > 1e-6).mean(axis=0),
    })
    df.to_csv(STEM.with_suffix('.csv'),index=False)
    for font in (Path.home()/'.local/share/fonts/times-new-roman').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    with plt.rc_context({'font.family':'Times New Roman','font.size':36,'text.parse_math':False,
                         'axes.labelsize':36,'xtick.labelsize':36,'ytick.labelsize':36,'legend.fontsize':36}):
        fig,ax=plt.subplots(figsize=(34,34))
        x=np.arange(24)
        ax.bar(x-.19,lower,width=.36,color='#16a34a',label='Other 90% of days: contribution to mean change',zorder=3)
        ax.bar(x+.19,upper,width=.36,color='#ef4444',label='Highest-revenue 10%: contribution to mean change',zorder=3)
        ax.plot(x,mean_change,color='#7c3aed',marker='D',markersize=8,lw=3,
                label='Change in mean annual revenue (sum of bars)',zorder=5)
        ax.plot(x,p50_change,color='#2563eb',marker='o',markersize=9,lw=3,
                label='Change in annual P50 (recalculated)',zorder=6)
        ax.axhline(0,color='#334155',lw=2,zorder=2)
        ax.set_xlim(-.7,23.7)
        ax.set_ylim(-280000,210000)
        ax.set_xticks(x,[label(h) for h in range(24)])
        ax.set_yticks([-250000,-200000,-150000,-100000,-50000,0,50000,100000,150000,200000])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:'$0' if v==0 else f"{'+' if v>0 else '−'}${abs(v)/1000:.0f}k"))
        ax.set_xlabel('Hour contracted — each hour evaluated separately',labelpad=22)
        ax.set_ylabel('Change in annual revenue versus fully merchant ($)',labelpad=20)
        ax.grid(axis='y',color='#64748b',lw=1,alpha=.5)
        ax.grid(axis='x',color='#94a3b8',lw=.8,ls=':',alpha=.45)
        ax.set_axisbelow(True)
        ax.annotate('7am: ordinary-day gains\noutweigh lost peak receipts',
                    xy=(7,mean_change[7]),xytext=(2.1,125000),
                    arrowprops=dict(arrowstyle='->',color='#15803d',lw=2.5),
                    bbox=dict(facecolor='white',edgecolor='#15803d',boxstyle='round,pad=.4'),
                    color='#15803d',ha='left',va='center')
        ax.annotate('5pm: lost peak receipts\noutweigh ordinary-day gains',
                    xy=(17.19,upper[17]),xytext=(8.1,-205000),
                    arrowprops=dict(arrowstyle='->',color='#b91c1c',lw=2.5),
                    bbox=dict(facecolor='white',edgecolor='#b91c1c',boxstyle='round,pad=.4'),
                    color='#b91c1c',ha='center',va='center')
        title=fig.suptitle('Alpha: how mean-price contracting changes revenue across all hours',y=.974,fontsize=36)
        subtitle=fig.text(.5,.938,'Same export volumes. Gains on ordinary days can be outweighed by losses on a few peak days.',ha='center')
        legend=fig.legend(*ax.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.54,.909),
                          ncol=1,frameon=False)
        fig.subplots_adjust(left=.13,right=.975,bottom=.235,top=.795)
        fig.text(.5,.165,'Above zero = more revenue; below zero = less revenue. Green and red identify day groups, not the sign of change.',ha='center')
        fig.text(.5,.118,f'At 5pm: {dollars(lower[17])} on other days {dollars(upper[17])} on peak days = {dollars(mean_change[17])} in mean annual revenue.',ha='center')
        fig.text(.5,.078,f'Annual P50 changes separately: 7am {dollars(p50_change[7])}; 5pm {dollars(p50_change[17])}. P50 is not the sum of daily medians.',ha='center')
        fig.text(.5,.038,'100 runs; day groups ranked by merchant revenue within each hour. Only that hour is contracted; dispatch and import costs unchanged.',ha='center')
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        assert not title.get_window_extent(renderer).overlaps(legend.get_window_extent(renderer))
        assert not subtitle.get_window_extent(renderer).overlaps(legend.get_window_extent(renderer))
        ticks=[t.get_window_extent(renderer) for t in ax.get_xticklabels()]
        assert all(not l.overlaps(r) for l,r in zip(ticks,ticks[1:]))
        for text in fig.texts:
            bounds=text.get_window_extent(renderer)
            assert bounds.x0>=0 and bounds.x1<=fig.bbox.width,text.get_text()
        fig.savefig(STEM.with_suffix('.png'),dpi=300,facecolor='white')
        fig.savefig(STEM.with_suffix('.pdf'),facecolor='white')
        plt.close(fig)
    STEM.with_suffix('.json').write_text(json.dumps({
        'source':'alpha_hourly_contract_price_risk_annual_inputs.npz and verified dispatch cache',
        'scenarios':100,'pooled_days':n,
        'contract':'Fixed arithmetic mean hourly market price applied to actual settlement-adjusted exported MWh. One recurring hour at a time.',
        'bars':'For each hour, group pooled days by original merchant hourly revenue. Compute the change in each group and divide the pooled total by 100 to obtain mean annual contributions.',
        'tail':'Exactly 10% of pooled days by weight; ties at the cutoff allocated fractionally and equally. Same day weights apply before and after contracting.',
        'mean_line':'Sum of both bars for each hour; validated against all 100 annual portfolio outcomes.',
        'p50_line':'Median of the 100 annual contracted outcomes minus median annual merchant revenue. Not computed by adding or annualising daily medians.',
        'scope':'Both half-hours summed into each hour. Net energy revenue, unchanged dispatch and import costs; all other hours merchant.',
    },indent=2)+'\n')
    for suffix in ['.png','.pdf','.csv']:
        shutil.copy2(STEM.with_suffix(suffix),Path('/mnt/data')/(STEM.name+suffix))
    print(df.to_string(index=False))
    print(STEM.with_suffix('.png'))

if __name__=='__main__':
    main()
