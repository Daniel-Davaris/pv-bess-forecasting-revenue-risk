from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
STEM = HERE/'alpha_hourly_contract_price_risk'

def main():
    table = pd.read_csv(STEM.with_suffix('.csv'))
    data = np.load(STEM.with_name(STEM.name+'_annual_inputs').with_suffix('.npz'))
    annual = data['merchant_annual_revenue']
    volume = data['annual_export_mwh']
    receipts = data['annual_spot_export_receipts']
    mean = data['mean_market_prices']
    baseline = np.quantile(annual, .1)
    discounts = table['Maximum discount below mean ($/MWh)'].to_numpy()
    for h, discount in enumerate(discounts):
        def change(d):
            return np.quantile(annual-receipts[:, h]+(mean[h]-d)*volume[:, h], .1)-baseline
        np.testing.assert_allclose(change(discount), 0, atol=1e-6)
        assert change(discount-.01) > 0 > change(discount+.01)
    for font in (Path.home()/'.local/share/fonts/times-new-roman').glob('*.TTF'):
        font_manager.fontManager.addfont(str(font))
    style = {'font.family': 'Times New Roman', 'font.size': 36,
             'axes.labelsize': 36, 'axes.titlesize': 36,
             'xtick.labelsize': 36, 'ytick.labelsize': 36, 'legend.fontsize': 36}
    green, red = '#15803d', '#b91c1c'
    with plt.rc_context(style):

        fig, ax = plt.subplots(figsize=(19.5, 19.5))
        fig.subplots_adjust(left=.13, right=.77, bottom=.13, top=.80)
        title = fig.suptitle('Alpha: where contracting stops improving P10', y=.98)
        legend = fig.legend(handles=[Patch(facecolor='#d7efdf', label='Better P10'),
            Patch(facecolor='#f5d8d8', label='Worse P10'),
            Line2D([], [], marker='o', color='black', linestyle='', markersize=12, label='Break-even')],
            ncol=3, loc='upper center', bbox_to_anchor=(.5,.945), frameon=False)
        fig.text(.5, .875, 'Each row contracts one hour; other hours remain merchant.', ha='center')
        fig.text(.5, .845, 'Negative discount = premium above mean price.', ha='center')
        for h, d in enumerate(discounts):
            ax.fill_betweenx([h-.43,h+.43], -40, d, color='#d7efdf')
            ax.fill_betweenx([h-.43,h+.43], d, 65, color='#f5d8d8')
            ax.plot(d, h, 'o', color='black', markersize=10, zorder=5)
            ax.text(d+2, h, f'{d:+.2f}', va='center', ha='left',
                bbox=dict(facecolor='white', edgecolor='none', alpha=.9, pad=1), zorder=6)
            ax.text(1.045, h, f"${table.loc[h, 'Break-even price ($/MWh)']:.2f}",
                transform=ax.get_yaxis_transform(), va='center', ha='left')
        ax.text(1.045, 1.015, 'Break-even\nprice ($/MWh)',
            transform=ax.transAxes, ha='left', va='bottom')
        ax.axvline(0, color='#475569', linestyle='--', linewidth=2)
        ax.set_xlim(-40,65)
        ax.set_ylim(23.6,-.6)
        ax.set_yticks(range(24), table['Contracted hour'])
        ax.set_xticks([-40,-20,0,20,40,60])
        ax.set_xlabel('Discount below hourly mean price ($/MWh)', labelpad=18)
        ax.set_ylabel('Hour contracted', labelpad=15)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#64748b', alpha=.45, linewidth=1)
        check_layout(fig, title, legend)
        fig.savefig(HERE/'alpha_contract_loss_points_all_hours.png', dpi=300, facecolor='white')
        plt.close(fig)

        h = 17
        d = discounts[h]
        price = table.loc[h, 'Break-even price ($/MWh)']
        x = np.sort(np.r_[np.linspace(0,40,801), d])
        y = np.quantile(annual[:,None]-receipts[:,h,None]
            +(mean[h]-x)[None,:]*volume[:,h,None], .1, axis=0)
        fig, ax = plt.subplots(figsize=(19.5,19.5))
        fig.subplots_adjust(left=.21,right=.97,bottom=.15,top=.80)
        title = fig.suptitle('Alpha: 5pm contract — the P10 break-even point', y=.98)
        fig.text(.5,.935, f'Merchant annual P10: ${baseline:,.0f}', ha='center')
        fig.text(.5,.900, 'Only 5pm–6pm is contracted; dispatch stays fixed.', ha='center')
        legend = fig.legend(handles=[Patch(facecolor='#d7efdf', label='Better than merchant'),
            Patch(facecolor='#f5d8d8', label='Worse than merchant')],
            ncol=2, loc='upper center', bbox_to_anchor=(.5,.87), frameon=False)
        ax.set_ylim(baseline-40000,baseline+30000)
        ax.axhspan(baseline,baseline+30000,color='#d7efdf')
        ax.axhspan(baseline-40000,baseline,color='#f5d8d8')
        ax.axhline(baseline,color='black',linewidth=3)
        ax.plot(x,y,color='#2563eb',linewidth=4)
        ax.axvline(d,color='black',linewidth=2,linestyle='--')
        ax.plot(d,baseline,'o',color='black',markersize=15,zorder=5)
        ax.annotate(f'P10 benefit disappears\nDiscount: ${d:.2f}/MWh\nContract price: ${price:.2f}/MWh',
            xy=(d,baseline),xytext=(20,baseline+21000),ha='left',va='top',
            bbox=dict(facecolor='white',edgecolor='#374151',boxstyle='round,pad=.4'),
            arrowprops=dict(arrowstyle='->',color='black',linewidth=2,
                connectionstyle='angle3,angleA=180,angleB=90'))
        ax.text(39,baseline+1300,f'Fully merchant P10: ${baseline:,.0f}',ha='right',va='bottom')
        ax.set_xlim(0,40)
        ax.set_xticks(np.arange(0,41,5))
        ax.set_xlabel('Discount below the 5pm mean price ($/MWh)\nIncreasing discount → lower contract price',labelpad=20)
        ax.set_ylabel('Annual P10 revenue ($/year)',labelpad=20)
        ax.set_yticks(np.arange(1290000,1350001,10000))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_: f'${v:,.0f}'))
        ax.set_axisbelow(True)
        ax.grid(color='#64748b',alpha=.4,linewidth=1)
        check_layout(fig,title,legend)
        fig.savefig(HERE/'alpha_contract_loss_point_5pm.png',dpi=300,facecolor='white')
        plt.close(fig)
    print('Verified 24 zero crossings; saved all-hour loss points and 5pm sensitivity PNGs.')

def check_layout(fig,title,legend):
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    assert not title.get_window_extent(renderer).overlaps(legend.get_window_extent(renderer))
    for ax in fig.axes:
        for figure_text in fig.texts:
            for axes_text in ax.texts:
                assert not figure_text.get_window_extent(renderer).overlaps(axes_text.get_window_extent(renderer)), axes_text.get_text()
        label=ax.yaxis.label.get_window_extent(renderer)
        assert all(not label.overlaps(t.get_window_extent(renderer)) for t in ax.get_yticklabels())
        for text in [*ax.texts,ax.xaxis.label,ax.yaxis.label,*ax.get_xticklabels(),*ax.get_yticklabels()]:
            box=text.get_window_extent(renderer)
            assert fig.bbox.contains(box.x0,box.y0) and fig.bbox.contains(box.x1,box.y1), text.get_text()

if __name__=='__main__':
    main()
