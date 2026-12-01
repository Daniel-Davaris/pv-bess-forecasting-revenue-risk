import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STEM = HERE / 'alpha_mean_contract_combinations_59_to_61_percent'

def main():
    source = HERE / 'alpha_100_runs_hourly_contracting_mean_annual_outcomes.csv'
    table = pd.read_csv(HERE / 'alpha_100_runs_hourly_contracting_table_mean.csv')
    annual = pd.read_csv(source, index_col=0)
    labels = table['Contracted hour'].iloc[1:].tolist()
    assert annual.shape == (100, 25) and annual.columns[1:].tolist() == labels
    baseline = annual['All hours uncontracted'].to_numpy()
    deltas = annual[labels].to_numpy() - baseline[:, None]

    np.testing.assert_allclose(deltas.mean(axis=0), 0., atol=1e-7)
    weights = table['Revenue contracted %'].iloc[1:].to_numpy()
    payments = table['Total contracted revenue'].iloc[1:].to_numpy()
    np.testing.assert_allclose(weights, payments / payments.sum(), atol=1e-14)
    shares = np.zeros(1 << 24)
    for hour, weight in enumerate(weights):
        size = 1 << hour
        shares[size:2 * size] = shares[:size] + weight
    masks = np.flatnonzero((shares >= .59) & (shares <= .61)).astype(np.uint32)
    selected_shares = shares[masks]
    del shares
    metrics = np.empty((len(masks), 6))
    counts = np.empty(len(masks), dtype=np.int8)
    for start in range(0, len(masks), 4096):
        end = min(start + 4096, len(masks))
        chosen = ((masks[start:end, None] >> np.arange(24)) & 1).astype(float)
        outcomes = baseline[None, :] + chosen @ deltas.T
        q = np.quantile(outcomes, [.05, .1, .2], axis=1).T
        means = outcomes.mean(axis=1)
        np.testing.assert_allclose(means, baseline.mean(), atol=1e-7, rtol=1e-12)
        assert np.all(np.diff(q, axis=1) >= 0)
        counts[start:end] = chosen.sum(axis=1)
        metrics[start:end, :3] = q
        metrics[start:end, 3] = means
        metrics[start:end, 4] = chosen @ payments
        metrics[start:end, 5] = np.partition(outcomes, 4, axis=1)[:, :5].mean(axis=1)
    result = pd.DataFrame({
        'Combination ID': masks,
        'Number of hours': counts,
        'Revenue contracted %': selected_shares * 100,
        'Total contracted revenue': metrics[:, 4],
        'P5 annual revenue': metrics[:, 0],
        'P10 annual revenue': metrics[:, 1],
        'P20 annual revenue': metrics[:, 2],
        'Mean annual revenue': metrics[:, 3],
        'P5 CVaR annual revenue': metrics[:, 5],
    })

    result.insert(1, 'Contracted hours', [
        '; '.join(label for hour, label in enumerate(labels) if int(mask) & (1 << hour))
        for mask in masks])
    result.sort_values(['P5 annual revenue', 'P10 annual revenue', 'Combination ID'],
                       ascending=[False, False, True], inplace=True)
    result.insert(0, 'Rank by P5', np.arange(1, len(result) + 1))
    result.to_csv(STEM.with_suffix('.csv'), index=False, float_format='%.8f')
    shortlists = []
    for metric in ['P5 annual revenue', 'P10 annual revenue', 'P20 annual revenue']:
        top = result.nlargest(10, metric).copy()
        top.insert(0, 'Selection', f'Top 10 by {metric}')
        shortlists.append(top)
    minimum_hours = int(counts.min())
    simple = result[result['Number of hours'] == minimum_hours].copy()
    simple.insert(0, 'Selection', f'All {minimum_hours}-hour combinations')
    shortlists.append(simple)
    closest = result.assign(distance=(result['Revenue contracted %'] - 60).abs()).nsmallest(10, 'distance').drop(columns='distance')
    closest.insert(0, 'Selection', 'Closest to 60%')
    shortlists.append(closest)
    shortlist = pd.concat(shortlists, ignore_index=True)
    shortlist.to_csv(STEM.with_name(STEM.name + '_shortlist.csv'), index=False, float_format='%.8f')
    report = {
        'eligible_combinations': len(result), 'all_possible_subsets': 1 << 24,
        'contracted_share_bounds_percent': [59, 61],
        'minimum_number_of_hours': minimum_hours, 'minimum_hour_combinations': len(simple),
        'annual_outcomes_per_combination': 100,
        'baseline': dict(zip(['P5', 'P10', 'P20'], np.quantile(baseline, [.05, .1, .2]))),
        'baseline_mean': float(baseline.mean()),
        'best_by_p5': result.iloc[0].to_dict(),
        'best_by_p10': result.loc[result['P10 annual revenue'].idxmax()].to_dict(),
        'best_by_p20': result.loc[result['P20 annual revenue'].idxmax()].to_dict(),
        'method': 'For each run: baseline annual revenue + sum(single-hour contracted annual revenue - baseline). Quantiles calculated over those 100 combined annual totals using NumPy linear interpolation.',
        'contracted_share': 'Sum of selected mean-table shares. Denominator is the sum of all 24 median annual fixed payments, matching the mean table.',
        'hours': 'Each label denotes the start of a full one-hour window every day; e.g. 5pm covers 5–6pm.',
        'dispatch': 'Original dispatch retained; fixed payment replaces merchant energy revenue for each selected hour.',
        'cvar': 'Mean annual revenue of exactly the worst five annual outcomes.',
        'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'scope': 'All subsets of the 24 hours; no restrictions on consecutive hours or number of contracted hours.',
        'ranking_note': 'Rankings are in-sample across these 100 runs; not an out-of-sample performance guarantee.',
    }
    STEM.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    print('SIMPLE COMBINATIONS:\n' + simple.to_string(index=False), flush=True)
    print(STEM.with_suffix('.csv'), flush=True)

if __name__ == '__main__':
    main()
