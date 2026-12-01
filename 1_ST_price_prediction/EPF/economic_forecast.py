from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import sparse
from scipy.optimize import linprog
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

COMPONENTS = ('base_l1','base_l2','spike_probability','spike_mae','spike_q90',
              'dip_probability','dip_mae','dip_q10')
VERSION = 1
PARAMS = dict(n_estimators=450, learning_rate=.035, num_leaves=15,
              max_depth=5, min_child_samples=350, reg_lambda=100,
              colsample_bytree=.9, subsample=.9, subsample_freq=1,
              max_bin=127, random_state=20261015, n_jobs=4,
              force_col_wise=True, verbosity=-1, objective='regression_l2')

def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def causal_profiles(observed_end_prices, origins, horizons=96):

    raw=observed_end_prices.sort_index()
    raw=raw.reindex(pd.date_range(raw.index.min(),raw.index.max(),freq='30min'))
    slot=raw.index.hour*2+raw.index.minute//30
    profiles={}
    for days in (7,14,28,56):
        profiles[days]=raw.groupby(slot).transform(lambda s:s.rolling(days,min_periods=max(2,days//4)).mean())
    ends=origins.to_numpy()[:,None]+np.arange(1,horizons+1)[None,:]*np.timedelta64(30,'m')
    steps=(np.arange(1,horizons+1)-1)//48+1
    latest=ends-steps[None,:]*np.timedelta64(1,'D')
    assert (latest<=origins.to_numpy()[:,None]).all()
    ix=pd.DatetimeIndex(latest.ravel())
    result={f'mean_{days}d':s.reindex(ix).to_numpy().reshape(-1,horizons).astype('float32') for days,s in profiles.items()}
    result['previous_day']=raw.reindex(ix).to_numpy().reshape(-1,horizons).astype('float32')
    week=ends-np.timedelta64(7,'D')
    result['previous_week']=raw.reindex(pd.DatetimeIndex(week.ravel())).to_numpy().reshape(-1,horizons).astype('float32')
    return result

def build_features(frame, protocol, observed):
    origins=pd.DatetimeIndex(frame.index); n=len(origins); h=np.arange(1,97)
    arrays={name:frame[[f'{name}_h{k}' for k in h]].to_numpy('float32') for name in COMPONENTS}
    arrays['operating_protocol']=np.asarray(protocol,dtype='float32')
    arrays.update(causal_profiles(observed,origins))
    arrays['aemo']=frame[[f'predispatch_rrp_nsw_h{k}' for k in h]].to_numpy('float32')
    arrays['aemo_missing']=~np.isfinite(arrays['aemo'])
    ends=origins.to_numpy()[:,None]+h[None,:]*np.timedelta64(30,'m')
    t=pd.DatetimeIndex(ends.ravel()); hour=(t.hour+t.minute/60).to_numpy().reshape(n,96)
    dow=t.dayofweek.to_numpy().reshape(n,96); doy=t.dayofyear.to_numpy().reshape(n,96)
    arrays.update(hour_sin=np.sin(2*np.pi*hour/24),hour_cos=np.cos(2*np.pi*hour/24),
                  dow_sin=np.sin(2*np.pi*dow/7),dow_cos=np.cos(2*np.pi*dow/7),
                  annual_sin=np.sin(2*np.pi*doy/365.25),annual_cos=np.cos(2*np.pi*doy/365.25),
                  weekend=(dow>=5),lead=np.broadcast_to(h/2,(n,96)),
                  origin_hour=np.broadcast_to((origins.hour+origins.minute/60).to_numpy()[:,None],(n,96)))
    for name in ('base_l1','base_l2','operating_protocol','mean_14d','mean_28d'):
        a=arrays[name]; center=np.nanmean(a,axis=1,keepdims=True)
        arrays[name+'_centered']=a-center
        arrays[name+'_rank']=pd.DataFrame(a).rank(axis=1,pct=True).to_numpy('float32')
    for name in ('base_l1','base_l2','aemo','spike_mae','dip_mae','mean_7d','mean_28d'):
        arrays[name+'_minus_protocol']=arrays[name]-arrays['operating_protocol']
    arrays['spike_expected_gap']=arrays['spike_probability']*np.maximum(arrays['spike_mae']-arrays['base_l1'],0)
    arrays['dip_expected_gap']=arrays['dip_probability']*np.minimum(arrays['dip_mae']-arrays['base_l1'],0)
    names=list(arrays)
    x=np.stack([arrays[k] for k in names],axis=-1).astype('float32')
    assert not np.isinf(x).any()
    assert np.isfinite(arrays['operating_protocol']).all()
    return x,names

def fit_candidate(kind,x,y,baseline,dates,fit,tune,iterations=None):
    target=y-baseline
    if kind=='shape':

        target=y
    if kind=='ridge':
        z=np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.)
        z=np.clip(z,-20000,20000)
        model=make_pipeline(StandardScaler(),Ridge(alpha=1000.))
        model.fit(z[fit],target[fit])
        return model,1
    hp=dict(PARAMS)
    if kind=='mean_flexible':hp.update(num_leaves=31,min_child_samples=150,reg_lambda=30)
    if iterations is not None:hp['n_estimators']=iterations
    model=lgb.LGBMRegressor(**hp)
    kwargs={}
    if tune is not None:
        kwargs.update(eval_set=[(x[tune],target[tune])],callbacks=[lgb.early_stopping(40,verbose=False)])
    model.fit(x[fit],target[fit],**kwargs)
    return model,max(1,int(model.best_iteration_ or hp['n_estimators']))

def predict_candidate(model,kind,x,baseline):
    if kind=='ridge':
        z=np.clip(np.nan_to_num(x,nan=0.,posinf=0.,neginf=0.),-20000,20000)
        return baseline+model.predict(z)
    return baseline+model.predict(x,num_threads=4)

class BatterySelectionProxy:

    def __init__(self):
        import highspy
        self.hs=highspy; self.h=highspy.Highs()
        for key,value in [('output_flag',False),('threads',1),('solver','simplex'),
                          ('primal_feasibility_tolerance',1e-8),('dual_feasibility_tolerance',1e-8)]:
            self.h.setOptionValue(key,value)
        n=48; size=n*3; rows=[]; cols=[]; values=[]; lo=[]; hi=[]
        def row(items,lower,upper):
            i=len(lo);lo.append(lower);hi.append(upper)
            for j,v in items: rows.append(i);cols.append(j);values.append(v)
        for t in range(n):
            items=[(2*n+t,1),(t,-.95),(n+t,1/.95)]
            if t:items.append((2*n+t-1,-1))
            row(items,2. if t==0 else 0.,2. if t==0 else 0.)
            row([(t,1),(n+t,1)],0.,.5)
        row([(n+t,1/.95) for t in range(n)],0.,4.)
        row([(3*n-1,1)],2.,2.)
        a=sparse.coo_matrix((values,(rows,cols)),shape=(len(lo),size)).tocsr()
        self.h.addVars(size,np.zeros(size),np.r_[np.full(2*n,.5),np.full(n,4.)])
        self.h.addRows(len(lo),np.array(lo),np.array(hi),a.nnz,a.indptr.astype('int32'),a.indices.astype('int32'),a.data)
        self.ids=np.arange(size,dtype='int32')
    def dispatch(self,forecast):
        p=np.asarray(forecast,dtype=float)
        assert p.shape==(48,) and np.isfinite(p).all()
        self.h.changeColsCost(144,self.ids,np.r_[p,-p,np.zeros(48)])
        self.h.run()
        if self.h.getModelStatus()!=self.hs.HighsModelStatus.kOptimal:raise RuntimeError('Selection battery LP failed')
        x=np.array(self.h.getSolution().col_value)
        if (x<-1e-6).any() or not np.isclose(x[-1],2.,atol=1e-6):raise RuntimeError('Invalid selection battery schedule')
        return x[48:96]-x[:48]
    def score(self,forecast,actual):
        return float(self.dispatch(forecast)@actual)

def select_policy(candidates,truth):

    proxy=BatterySelectionProxy(); baseline=candidates['protocol']
    options={('protocol',0.):baseline}
    for name,values in candidates.items():
        if name=='protocol':continue
        for alpha in (.25,.5,.75,1.):options[(name,alpha)]=baseline+alpha*(values-baseline)
    results=[]
    for (name,alpha),p in options.items():
        profits=np.array([proxy.score(pred,y) for pred,y in zip(p,truth)])
        results.append(dict(candidate=name,alpha=alpha,profit=float(profits.mean()),
                            mae=float(np.abs(p-truth).mean()),days=len(truth)))
    ranked=sorted(results,key=lambda r:(r['profit'],-r['mae']),reverse=True)
    selected=ranked[:3]
    return selected,results

def combine_policy(candidates,policy):
    baseline=candidates['protocol']
    return np.mean([baseline+p['alpha']*(candidates[p['candidate']]-baseline) for p in policy],axis=0)
