from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from threadpoolctl import threadpool_limits

from selection_cv import label_and_params, validation_score

def count_policies(scores, horizons=96, bands=8):
    if horizons % bands:
        raise ValueError("Band count must divide the horizon count")
    means = scores.groupby(['objective', 'horizon', 'n_features'], as_index=False).score.mean()
    best = means.loc[means.groupby(['objective', 'horizon']).score.idxmin()]
    width = horizons // bands
    rows = []
    for objective, group in best.groupby('objective'):
        budgets = group.set_index('horizon').n_features
        if set(budgets.index) != set(range(horizons)):
            raise ValueError(f"Incomplete search for {objective}")
        for h in range(horizons):
            representative = (h // width) * width + (width - 1) // 2
            for policy, budget in [('per_horizon', budgets[h]), ('eight_bands', budgets[representative])]:
                rows.append(dict(objective=objective, horizon=h, policy=policy,
                                 representative_horizon=representative + 1,
                                 n_features=int(budget)))
    return pd.DataFrame(rows), means

def compare(run_directory, *, train_rows=30000, validation_rows=10000, workers=5, threads=2, rounds=200):
    run = Path(run_directory).resolve()
    saved = json.loads((run/'run.json').read_text())
    cfg = SimpleNamespace(**saved['configuration'])
    methodology = json.loads((run/'selection/purged_cv/methodology.json').read_text())
    if methodology['status'] != 'complete':
        raise ValueError('Use a completed selection search')
    scores = pd.read_csv(run/'selection/purged_cv/scores.csv')
    horizons = int(cfg.HORIZON_LENGTH_IN_HOURS*60/cfg.HORIZON_GRANULARITY_IN_MINUTES)
    choices, means = count_policies(scores, horizons)
    out = run/'analysis'/('horizon_count_comparison_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    out.mkdir(parents=True)
    choices.to_csv(out/'count_choices.csv', index=False)
    cv = choices.merge(means, on=['objective','horizon','n_features'], validate='many_to_one')
    cv.to_csv(out/'cv_scores_by_horizon.csv', index=False)
    cv.groupby(['objective','policy'], as_index=False).score.mean().to_csv(out/'cv_summary.csv',index=False)
    reps = sorted(choices.representative_horizon.unique() - 1)
    fits = scores.drop_duplicates(['objective','horizon','fold','effective_n_features'])
    cost = {'full_search_validation_fits':len(fits),
            'representative_search_validation_fits':int(fits.horizon.isin(reps).sum()),
            'fold_ranking_fits_unchanged':len(methodology['folds'])*horizons*len(scores.objective.unique()),
            'note':'Fit counts, not measured speedup. All horizon rankings and training correlations remain required.'}
    (out/'search_cost.json').write_text(json.dumps(cost,indent=2))

    feature_path = run/'features/0_all_features.parquet'
    index = pd.DatetimeIndex(pd.read_parquet(feature_path,columns=[]).index)
    target = pd.read_parquet(run/'targets/Targets.parquet').reindex(index)
    horizon_names = [f'target_h{i+1}' for i in range(horizons)]
    finite = np.isfinite(target[horizon_names]).all(axis=1).to_numpy()
    horizon_delta = pd.Timedelta(hours=cfg.HORIZON_LENGTH_IN_HOURS)
    train_mask = ((index >= pd.Timestamp(cfg.TRAIN_START)) & (index < pd.Timestamp(cfg.TRAIN_END))
                  & (index + horizon_delta < pd.Timestamp(cfg.VALID_START)) & finite)
    valid_mask = ((index >= pd.Timestamp(cfg.VALID_START))
                  & (index + horizon_delta < pd.Timestamp(cfg.TEST_START)) & finite)
    rng = np.random.default_rng(20261012)
    train_positions = np.sort(rng.choice(np.flatnonzero(train_mask), min(train_rows,int(train_mask.sum())), replace=False))
    valid_positions = np.sort(rng.choice(np.flatnonzero(valid_mask), min(validation_rows,int(valid_mask.sum())), replace=False))
    positions = np.concatenate([train_positions,valid_positions])
    dates = index[positions]
    n_train = len(train_positions)
    if not n_train or not len(valid_positions):
        raise ValueError('Empty train/validation samples')
    labels = target.iloc[positions][horizon_names].to_numpy(dtype=np.float32)
    del target
    pd.DataFrame({'Date':dates,'split':['train']*n_train+['validation']*len(valid_positions)}).to_csv(out/'sampled_origins.csv',index=False)

    rankings = {o:pd.read_parquet(run/f'selection/FEATURES_RANKED_ORDERED_UNIQUE_{o}.parquet')
                for o in scores.objective.unique()}
    names = sorted(set().union(*(set(r.index) for r in rankings.values())))
    lookup = {name:i for i,name in enumerate(names)}
    matrix = np.empty((len(dates),len(names)),dtype=np.float32)
    dataset = ds.dataset(feature_path,format='parquet')
    index_col = dataset.schema.pandas_metadata['index_columns'][0]
    predicate = (ds.field(index_col)>=dates.min()) & (ds.field(index_col)<=dates.max())
    scanner = dataset.scanner(columns=names+[index_col],filter=predicate,batch_size=4096,
                              batch_readahead=1,fragment_readahead=1)
    written = 0
    print(f'Comparison output: {out}',flush=True)
    print(f'Loading {len(dates):,} sampled rows × {len(names):,} columns',flush=True)
    for batch in scanner.to_batches():
        if not batch.num_rows:
            continue
        frame = batch.to_pandas()
        lo,hi = dates.searchsorted(frame.index[0]), dates.searchsorted(frame.index[-1],side='right')
        if hi>lo:
            selected = frame.reindex(dates[lo:hi])
            matrix[lo:hi] = selected[names].to_numpy(dtype=np.float32)
            written += hi-lo
    if written != len(dates):
        raise ValueError(f'Only loaded {written}/{len(dates)} sampled rows')
    manifest = dict(status='running',source_run=saved['run_id'],source_selection_rows=cfg.FEATURE_SELECTION_SUBSAMPLE_AMOUNT,
                    train_rows=n_train,validation_rows=len(valid_positions),rounds=rounds,workers=workers,threads=threads,
                    representative_lead_hours=[float((h+1)*cfg.HORIZON_GRANULARITY_IN_MINUTES/60) for h in reps],
                    train_first=str(dates[0]),train_last=str(dates[n_train-1]),
                    validation_first=str(dates[n_train]),validation_last=str(dates[-1]),
                    max_horizon_purge_hours=cfg.HORIZON_LENGTH_IN_HOURS,
                    seed=20261012,model='selection-CV direct LightGBM models; fixed rounds; no early stopping',
                    limitations='Sampled validation diagnostic, not final production stack. CV scores reuse count-selection data. No 2022+ test observations used.')
    (out/'comparison.json').write_text(json.dumps(manifest,indent=2))
    policies = choices.set_index(['objective','horizon','policy']).n_features.to_dict()
    tasks = [(o,h) for o in rankings for h in range(horizons)]
    results=[]
    print(f'Running {len(tasks)} paired horizon comparisons with {workers} workers × {threads} threads',flush=True)
    started=time.perf_counter()

    def fit_pair(task):
        objective,h = task
        ranking=rankings[objective]
        ordered=ranking.iloc[:,h].sort_values(kind='stable').index.tolist()
        label,params=label_and_params(objective,labels[:n_train,h],cfg)
        params.update(num_threads=threads,histogram_pool_size=256,bin_construct_sample_cnt=100000)
        evaluated={}; records=[]
        for policy in ('per_horizon','eight_bands'):
            budget=policies[objective,h,policy]
            count=min(budget,len(ordered))
            if count not in evaluated:
                columns=[lookup[name] for name in ordered[:count]]
                x=np.ascontiguousarray(matrix[:n_train,columns])
                model=lgb.train(params,lgb.Dataset(x,label=label,params=params),num_boost_round=rounds)
                predicted=model.predict(np.ascontiguousarray(matrix[n_train:,columns]),num_threads=threads)
                score=validation_score(objective,labels[n_train:,h],predicted,cfg)
                evaluated[count]=score
            records.append(dict(objective=objective,horizon=h+1,lead_hours=(h+1)*cfg.HORIZON_GRANULARITY_IN_MINUTES/60,
                                policy=policy,n_features=budget,effective_n_features=count,score=evaluated[count]))
        return records

    with threadpool_limits(limits=1,user_api='blas'),ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(fit_pair,t) for t in tasks]
        for i,future in enumerate(as_completed(futures),1):
            results.extend(future.result())
            pd.DataFrame(results).to_csv(out/'validation_scores_by_horizon.csv',index=False)
            if i%8==0 or i==len(tasks):
                print(f'{i}/{len(tasks)} pairs finished; elapsed {time.perf_counter()-started:.1f}s',flush=True)
    table=pd.DataFrame(results)
    summary=table.groupby(['objective','policy'],as_index=False).score.mean()
    summary.to_csv(out/'validation_summary.csv',index=False)
    comparison=summary.pivot(index='objective',columns='policy',values='score')
    comparison['band_change_percent']=100*(comparison.eight_bands/comparison.per_horizon-1)
    comparison.to_csv(out/'validation_comparison.csv')
    manifest.update(status='complete',fit_elapsed_seconds=time.perf_counter()-started)
    (out/'comparison.json').write_text(json.dumps(manifest,indent=2))
    write_report(out)
    print(comparison.to_string(),flush=True)
    print('Completed:',out,flush=True)
    return out

def write_report(output):

    from html import escape
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    output = Path(output)
    manifest = json.loads((output/'comparison.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Validation comparison has not completed')
    costs = json.loads((output/'search_cost.json').read_text())
    validation = pd.read_csv(output/'validation_scores_by_horizon.csv')
    comparison = pd.read_csv(output/'validation_comparison.csv').set_index('objective')
    cv = pd.read_csv(output/'cv_summary.csv').pivot(index='objective',columns='policy',values='score')
    cv['band_change_percent'] = 100*(cv.eight_bands/cv.per_horizon-1)
    labels = {'normal':'Price MAE (AUD/MWh)', 'arcsinh':'Arcsinh MAE',
              'spikes':'Spike log loss', 'dips':'Dip log loss'}
    fig, axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for ax, objective in zip(axes.ravel(), labels):
        for policy, label in [('per_horizon','Separate count per horizon'),('eight_bands','Eight representative horizons')]:
            rows = validation.loc[(validation.objective==objective)&(validation.policy==policy)].sort_values('horizon')
            ax.plot(rows.lead_hours, rows.score, label=label, linewidth=1.4)
        ax.set(title=labels[objective],xlabel='Forecast lead (hours)',ylabel='Error (lower is better)')
        ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8)
    fig.suptitle('Feature-count policies: July–December 2021 validation')
    fig.savefig(output/'validation_by_horizon.png',dpi=180)
    fig.savefig(output/'validation_by_horizon.svg')
    plt.close(fig)
    reduction = 100*(1-costs['representative_search_validation_fits']/costs['full_search_validation_fits'])
    total_full = costs['full_search_validation_fits']+costs['fold_ranking_fits_unchanged']
    total_representative = costs['representative_search_validation_fits']+costs['fold_ranking_fits_unchanged']
    columns = ['per_horizon','eight_bands','band_change_percent']
    def table(frame):
        return frame[columns].rename(columns={'per_horizon':'Per-horizon count', 'eight_bands':'Eight bands',
                                              'band_change_percent':'Change (%)'}).to_html(float_format=lambda x:f'{x:.6g}',border=0)
    svg = (output/'validation_by_horizon.svg').read_text()
    svg = svg[svg.index('<svg'):]
    html = f'''<!doctype html><html><head><meta charset="utf-8"><title>Feature-count comparison</title>
<style>body{{font:16px system-ui,sans-serif;max-width:1100px;margin:40px auto;padding:0 24px;color:#172435;line-height:1.5}}table{{border-collapse:collapse;margin:24px 0}}th,td{{padding:9px 18px;border-bottom:1px solid #ddd;text-align:right}}th:first-child{{text-align:left}}svg{{width:100%;height:auto}}code{{background:#eee;padding:2px 5px}}h1,h2{{line-height:1.2}}</style></head><body>
<h1>Per-horizon versus eight-band feature counts</h1>
<p>Source run: <code>{escape(manifest['source_run'])}</code>. Counts selected using {manifest['source_selection_rows']:,} observations from the 2019 feature-selection period.</p>
<h2>Later validation period</h2>
<p>Positive changes mean eight bands performed worse. Results average the score equally across 96 horizons. Normal: price MAE; arcsinh: transformed-price MAE; spikes and dips: binary log loss.</p>
{table(comparison)}
{svg}
<h2>Controlled comparison</h2>
<p>Eight fixed six-hour bands use representative lead times of {escape(str(manifest['representative_lead_hours']))} hours. Each representative's CV-selected count is applied within its band. Both policies keep the same horizon-specific feature rankings.</p>
<p>Both use the same {manifest['train_rows']:,} sampled training origins ({manifest['train_first']} through {manifest['train_last']}) and {manifest['validation_rows']:,} sampled validation origins ({manifest['validation_first']} through {manifest['validation_last']}). Training targets end strictly before validation starts. Validation targets end before 2022. Models use {manifest['rounds']} fixed boosting rounds, identical seeds and no validation-based early stopping.</p>
<p><strong>Scope:</strong> This is a sampled diagnostic with the direct models used for feature-count CV, not a comparison of the final production models or residual stack. It does not establish a statistically significant difference, nor does it evaluate 2022 onward. Validation findings may guide development but are not an untouched final test.</p>
<h2>Search work</h2>
<p>Candidate-count evaluation fits: {costs['full_search_validation_fits']:,} → {costs['representative_search_validation_fits']:,} ({reduction:.1f}% fewer). Fold-ranking fits remain {costs['fold_ranking_fits_unchanged']:,}. Including those rankings: {total_full:,} → {total_representative:,} fits ({100*(1-total_representative/total_full):.1f}% fewer). Correlation calculations, preparation and later model training remain. These are fit-count estimates, not measured wall-clock speedups.</p>
<h2>Original CV selection scores</h2>
<p>These use the same folds that chose the counts, so they favour the flexible per-horizon policy and are not independent performance estimates.</p>
{table(cv)}
<p>Source tables: <a href="validation_comparison.csv">validation comparison CSV</a>, <a href="validation_scores_by_horizon.csv">per-horizon validation CSV</a>, <a href="count_choices.csv">count choices</a>, <a href="comparison.json">methodology</a>.</p>
</body></html>'''
    (output/'report.html').write_text(html)
    return output/'report.html'
