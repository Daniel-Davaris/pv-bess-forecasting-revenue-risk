from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from EPF.economic_forecast import build_features,predict_candidate,combine_policy,digest

def predict_saved_month(model_directory,components,operating_protocol,observed_end_prices,*,previous_prices=None):

    folder=Path(model_directory);receipt=json.loads((folder/'receipt.json').read_text())
    if receipt['model_sha256']!=digest(folder/'model.joblib'):
        raise ValueError('Economic model artifact changed')
    if receipt['code_sha256']!=digest(Path(__file__).with_name('economic_forecast.py')):
        raise ValueError('Economic model feature code changed; refit before inference')
    cutoff=pd.Timestamp(receipt['cutoff']);dates=pd.DatetimeIndex(components.index)
    if len(dates)==0 or dates.min()<cutoff or pd.Timestamp(receipt['latest_label_end'])>=dates.min():
        raise ValueError('Economic model training labels overlap forecast origins')
    package=joblib.load(folder/'model.joblib')
    x,names=build_features(components,operating_protocol,observed_end_prices)
    if names!=package['feature_names']:raise ValueError('Economic feature names/order changed')
    base=x[:,:,names.index('operating_protocol')]
    candidates=dict(protocol=base,base_l1=x[:,:,names.index('base_l1')],mean_14d=x[:,:,names.index('mean_14d')])
    for kind,model in package['models'].items():
        candidates[kind]=predict_candidate(model,kind,x.reshape(-1,len(names)),base.ravel()).reshape(base.shape)
    prediction=combine_policy(candidates,package['policy'])
    if previous_prices is not None:
        previous=np.asarray(previous_prices,dtype=float)
        if previous.shape!=prediction.shape or not np.isfinite(previous).all():raise ValueError('Invalid previous-model forecasts')
        weight=np.clip((np.arange(1,97)/2-6)/10,0,1)
        prediction=previous*(1-weight)+prediction*weight
    if not np.isfinite(prediction).all():raise ValueError('Nonfinite economic price prediction')
    return pd.DataFrame(prediction.astype('float32'),index=dates,columns=[f'predicted_h{h}' for h in range(1,97)])
