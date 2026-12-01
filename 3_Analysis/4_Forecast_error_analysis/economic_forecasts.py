from pathlib import Path
import json
import numpy as np
import pandas as pd

def apply_economic_forecasts(root,run,baseline,baseline_source,digest,active,dispatch_policy=None):
    root=Path(root);experiment=root/active['experiment_directory'];folder=experiment/run['run_id']
    receipt=json.loads((folder/'receipt.json').read_text());inputs=json.loads((folder/'inputs_receipt.json').read_text())
    checks={
        'code_sha256':root/'1_ST_price_prediction/EPF/economic_forecast.py',
        'runner_sha256':experiment/'run_experiment.py',
        'inputs_receipt_sha256':folder/'inputs_receipt.json',
        'predictions_sha256':folder/'predictions.parquet'}
    for key,path in checks.items():
        if receipt[key]!=digest(path):raise ValueError(f'Stale economic forecast dependency: {path}')
    raw=root/'3_Analysis/5_Spike_dip_stacker_review/spike_stacker_experiment'/run['run_id']
    source_checks={'source_sha256':raw/'inputs.parquet',
                  'protocol_sha256':root/'1_ST_price_prediction/runs'/run['run_id']/'results/operating_protocol_forecasts.parquet',
                  'observed_sha256':raw.parent/'observed_prices.parquet',
                  'feature_sha256':folder/'features.npy','target_sha256':folder/'targets.npy',
                  'origins_sha256':folder/'origins.npy','feature_names_sha256':folder/'features.json'}
    for key,path in source_checks.items():
        if inputs[key]!=digest(path):raise ValueError(f'Stale economic training input: {path}')

    from stacker_forecasts import apply_active_stacker
    previous=json.loads((experiment/'before/active_stacker.json').read_text())
    predecessor_prices,predecessor=apply_active_stacker(root,run,baseline,baseline_source,digest,active=previous)
    predictions=pd.read_parquet(folder/'predictions.parquet');columns=[f'predicted_h{h}' for h in range(1,97)]
    if not predictions.index.equals(baseline.index) or list(predictions.columns)!=columns or not np.isfinite(predictions.to_numpy()).all():
        raise ValueError('Economic predictions have incomplete/invalid origin coverage')
    for cutoff in pd.date_range(run['start'],run['end'],freq='MS',inclusive='left'):
        month=folder/cutoff.strftime('%Y-%m');r=json.loads((month/'receipt.json').read_text())
        for key in ('code_sha256','runner_sha256','inputs_receipt_sha256'):
            if r[key]!=receipt[key]:raise ValueError(f'Changed monthly economic model: {month}')
        if (pd.Timestamp(r['cutoff'])!=cutoff or pd.Timestamp(r['latest_label_end'])>=cutoff or
            pd.Timestamp(r['fit_latest_label_end'])>=pd.Timestamp(r['tune_start']) or
            pd.Timestamp(r['tune_latest_label_end'])>=pd.Timestamp(r['selection_start'])):
            raise ValueError(f'Invalid economic-model temporal split: {month}')
        if r['model_sha256']!=digest(month/'model.joblib') or r['predictions_sha256']!=digest(month/'predictions.parquet'):
            raise ValueError(f'Changed economic model artifact: {month}')
        expected=predictions.loc[(predictions.index>=cutoff)&(predictions.index<cutoff+pd.DateOffset(months=1))]
        pd.testing.assert_frame_equal(pd.read_parquet(month/'predictions.parquet'),expected,check_exact=True)
    metadata=dict(model_version=receipt['model_version'],source=str((folder/'predictions.parquet').relative_to(root)),
        sha256=receipt['predictions_sha256'],code_sha256=receipt['code_sha256'],months=receipt['months'],
        base_components='unchanged',event_calibrations='unchanged',predecessor_provenance=predecessor,
        objective='Expected prices and profile shape; causal historical battery-value selection')
    if active.get('kind')=='economic_blend':
        blend=root/active['blend_directory'];r=json.loads((blend/run['run_id']/'receipt.json').read_text())
        policy=json.loads((blend/'blend_protocol.json').read_text())
        if (r['parent_predictions_sha256']!=receipt['predictions_sha256'] or
            r['previous_predictions_sha256']!=predecessor['sha256'] or
            r['protocol_sha256']!=digest(blend/'blend_protocol.json') or
            r['predictions_sha256']!=digest(blend/run['run_id']/'predictions.parquet') or
            policy['code_sha256']!=digest(blend/'prepare_blend.py')):
            raise ValueError('Stale economic horizon-blend dependency')
        weights=np.asarray(policy['weights']);expected=np.clip((np.arange(1,97)/2-6)/10,0,1)
        np.testing.assert_array_equal(weights,expected)
        p=pd.read_parquet(blend/run['run_id']/'predictions.parquet')
        reconstructed=predecessor_prices[columns].to_numpy()*(1-weights)+predictions.to_numpy()*weights
        np.testing.assert_array_equal(p.to_numpy(),reconstructed.astype('float32'))
        if not p.index.equals(predictions.index) or not p.columns.equals(predictions.columns):raise ValueError('Horizon blend coverage mismatch')
        predictions=p
        metadata=dict(model_version=r['model_version'],source=str((blend/run['run_id']/'predictions.parquet').relative_to(root)),
            sha256=r['predictions_sha256'],months=receipt['months'],base_components='unchanged',event_calibrations='unchanged',
            economic_parent=metadata,blend='Previous ML through 6h; linear transition; economic model from 16h.')
    if active.get('kind')=='economic_policy':
        if dispatch_policy not in (None,'Flexible','Daily commitment','Legacy blocks'):
            raise ValueError(f'Unknown dispatch policy: {dispatch_policy}')
        use_economic=dispatch_policy=='Daily commitment'
        if not use_economic:predictions=predecessor_prices[columns]
        metadata=dict(model_version=active['model_version'],dispatch_policy=dispatch_policy or 'Flexible',
            selected_head='economic' if use_economic else 'previous_ml',
            source=metadata['source'] if use_economic else predecessor['source'],
            sha256=metadata['sha256'] if use_economic else predecessor['sha256'],
            economic_head=metadata,point_head=predecessor)
    result=baseline.copy();result[columns]=predictions
    return result,metadata
