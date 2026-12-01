from dataclasses import dataclass
from pathlib import Path
import hashlib,json,os,sys
import joblib,numpy as np,pandas as pd,lightgbm as lgb,pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from EPF.temporal_validation import available_before

COMPONENTS={
 'base_l1':('normal','full_range_regressor_clipped_MAE_loss'),
 'base_l2':('arcsinh','full_range_regressor_unclipped_RMSE_loss'),
 'spike_probability':('spikes','positive_spike_classifier_binary_loss'),
 'spike_mae':('spikes','positive_spike_regressor_unclipped_mae_loss'),
 'spike_q90':('spikes','positive_spike_regressor_unclipped_quantile_loss'),
 'dip_probability':('dips','negative_spike_classifer_unclipped_binary_loss'),
 'dip_mae':('dips','negative_spike_regressor_unclipped_mae_loss'),
 'dip_q10':('dips','negative_spike_regressor_unclipped_quantile_loss'),
}
TIME_NAMES=['tgt_sin_hour','tgt_cos_hour','tgt_sin_dow','tgt_cos_dow','tgt_is_weekend','tgt_is_evening','tgt_is_daytime','tgt_is_overnight']
VERSION=6

def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def save_atomic(obj,path):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
 joblib.dump(obj,tmp);os.replace(tmp,path)

def calendar(index,h,interval=30):
 t=pd.DatetimeIndex(index)+pd.Timedelta(minutes=h*interval);hr=t.hour+t.minute/60;dow=t.dayofweek
 return np.column_stack([np.sin(2*np.pi*hr/24),np.cos(2*np.pi*hr/24),np.sin(2*np.pi*dow/7),np.cos(2*np.pi*dow/7),dow>=5,(hr>=17)&(hr<21),(hr>=7)&(hr<17),(hr<7)|(hr>=21)]).astype('float32')

def frame_period(path,start,end,columns=None):
 idx=pq.read_schema(path).pandas_metadata['index_columns'][0]
 return pd.read_parquet(path,columns=columns,filters=[(idx,'>=',pd.Timestamp(start)),(idx,'<',pd.Timestamp(end))])

def expanding_blocks(index,start,end,count=3):
 dates=pd.DatetimeIndex(index);boundaries=pd.date_range(pd.Timestamp(start),pd.Timestamp(end),periods=count+1)
 return [(a,b,np.flatnonzero((dates>=a)&(dates<b))) for a,b in zip(boundaries[:-1],boundaries[1:])]

def inner_split(index,cutoff,purge_hours=48,days=60):
 dates=pd.DatetimeIndex(index);stop=pd.Timestamp(cutoff);tune_start=stop-pd.Timedelta(days=days)
 fit=available_before(dates,tune_start,purge_hours)
 tune=(dates>=tune_start)&available_before(dates,stop,purge_hours)
 refit=available_before(dates,stop,purge_hours)
 if fit.sum()<100 or tune.sum()<50:raise ValueError('Insufficient history for nested chronological fitting')
 assert dates[fit].max()+pd.Timedelta(hours=purge_hours)<tune_start
 assert dates[refit].max()+pd.Timedelta(hours=purge_hours)<stop
 return fit,tune,refit

@dataclass
class ComponentModel:
 estimator:object
 columns:list
 metadata:dict
 constant:float|None=None
 @property
 def n_features_in_(self):return len(self.columns)
 @property
 def feature_name_(self):return self.columns
 def _check(self,x):
  if isinstance(x,pd.DataFrame) and x.columns.tolist()!=self.columns:raise ValueError('Component feature names/order differ from the fitted artifact')
  if x.shape[1]!=len(self.columns):raise ValueError('Component input width differs')
 def predict(self,x,**kwargs):
  self._check(x)
  prediction = np.full(len(x),self.constant) if self.constant is not None else self.estimator.predict(np.asarray(x),**kwargs)
  return np.arcsinh(prediction/self.metadata['scale']) if self.metadata.get('output_transform') == 'raw' else prediction
 def predict_proba(self,x,**kwargs):
  self._check(x)
  if self.constant is not None:
   p=np.full(len(x),self.constant);return np.column_stack([1-p,p])
  return self.estimator.predict_proba(np.asarray(x),**kwargs)

def labels_weights(raw,component,v,cap=None):
 raw=np.asarray(raw);weights=np.exp(np.linspace(0,1.5,len(raw))).astype('float32')
 if component.endswith('probability'):
  label=(raw>v.SPIKE_THRESHOLD) if component.startswith('spike') else (raw<v.DIP_THRESHOLD)
 else:
  label=np.arcsinh((np.minimum(raw,cap) if component=='base_l1' else raw)/v.PRICE_TRANSFORM_SCALE)
  event=raw<v.DIP_THRESHOLD if component.startswith('dip') else raw>v.SPIKE_THRESHOLD
  factor=7 if component.startswith('dip') else 10 if component.startswith('spike') else 3
  weights*=np.where(event,factor,1)
 return np.asarray(label,'float32'),weights

def fit_component(x,raw,dates,cutoff,component,params,columns,v,threads):
 fit,tune,refit=inner_split(dates,cutoff,v.HORIZON_LENGTH_IN_HOURS)
 binary=component.endswith('probability');cls=lgb.LGBMClassifier if binary else lgb.LGBMRegressor
 base={**params,'n_jobs':threads,'num_threads':threads,'force_col_wise':True,'verbosity':-1}
 event=(raw<v.DIP_THRESHOLD) if component.startswith('dip') else (raw>v.SPIKE_THRESHOLD)
 expert=component.startswith(('spike','dip')) and not binary
 variants=[('weighted_full','arcsinh')]
 if expert and (fit&event).sum()>=100 and (tune&event).sum()>=20:
  variants.append(('conditional_event','arcsinh'))
  if component.endswith('mae'):variants.append(('conditional_huber','raw'))
 class_weights=sorted(set([1.,float(base.get('scale_pos_weight',1))])) if binary else [None]
 choices=[];candidate_audit=[]
 cap=float(np.quantile(raw[fit],.97))
 for variant,transform in variants:
  tr=fit&event if variant.startswith('conditional') else fit

  va=tune&event if expert and (tune&event).sum()>=20 else tune
  y,w=labels_weights(raw[tr],component,v,cap);yt,_=labels_weights(raw[va],component,v,cap)
  if transform=='raw':y=raw[tr];yt=raw[va]
  for weight in class_weights:
   hp=dict(base)
   if binary:hp['scale_pos_weight']=weight
   if variant=='conditional_huber':hp.update(objective='huber',metric='mae',alpha=.9)
   if binary and len(np.unique(y))<2:
    probability=(y.sum()+1)/(len(y)+2);best=1;score=float(-np.mean(yt*np.log(probability)+(1-yt)*np.log1p(-probability)))
   else:
    model=cls(**hp).fit(x[tr],y,sample_weight=w,eval_X=x[va],eval_y=yt,callbacks=[lgb.early_stopping(75,verbose=False)])
    best=max(1,int(model.best_iteration_));pred=model.predict_proba(x[va])[:,1] if binary else model.predict(x[va])
    if binary:
     pred=np.clip(pred,1e-7,1-1e-7);score=float(-np.mean(yt*np.log(pred)+(1-yt)*np.log1p(-pred)))
    else:
     price=pred if transform=='raw' else np.sinh(pred)*v.PRICE_TRANSFORM_SCALE
     truth=np.minimum(raw[va],cap) if component=='base_l1' else raw[va]
     if component.endswith(('q90','q10')):
      alpha=hp['alpha'];error=truth-price;score=float(np.maximum(alpha*error,(alpha-1)*error).mean())
     else:score=float(np.mean((truth-price)**2)) if component=='base_l2' else float(np.abs(truth-price).mean())
   choices.append((score,best,hp,variant,transform))
   candidate_audit.append(dict(score=score,iterations=best,class_weight=weight,variant=variant,output_transform=transform))
 score,best,hp,variant,transform=min(choices,key=lambda z:z[0])
 tr=refit&event if variant.startswith('conditional') else refit
 cap=float(np.quantile(raw[refit],.97));yf,wf=labels_weights(raw[tr],component,v,cap)
 if transform=='raw':yf=raw[tr]
 constant=None;model=None
 if binary and len(np.unique(yf))<2:constant=float((yf.sum()+1)/(len(yf)+2))
 else:model=cls(**{**hp,'n_estimators':best}).fit(x[tr],yf,sample_weight=wf)
 metadata={'version':VERSION,'component':component,'available_before':str(cutoff),'latest_label_end':str(dates[refit].max()+pd.Timedelta(hours=v.HORIZON_LENGTH_IN_HOURS)),
           'inner_tune_start':str(pd.Timestamp(cutoff)-pd.Timedelta(days=60)),'clip_p97':cap,'scale':v.PRICE_TRANSFORM_SCALE,'best_iteration':best,
           'class_weight':hp.get('scale_pos_weight'),'inner_score':score,'variant':variant,'output_transform':transform,'inner_candidates':candidate_audit}
 return ComponentModel(model,list(columns),metadata,constant)

def predict_components(models,features,index,h,v,threads=2):
 output={}
 for name,model in models.items():
  names=model.columns[:-8]
  x=pd.DataFrame(np.column_stack([features[names].to_numpy('float32'),calendar(index,h,v.HORIZON_GRANULARITY_IN_MINUTES)]),index=index,columns=model.columns)
  output[name]=(model.predict_proba(x,num_threads=threads)[:,1] if name.endswith('probability') else np.sinh(model.predict(x,num_threads=threads))*v.PRICE_TRANSFORM_SCALE).astype('float32')
 return output

def train_components(v):
 from EPF.runtime import parallel_plan,bounded_map
 from EPF.progress import tqdm
 masks={o:pd.read_parquet(v.SELECTED_FEATURES_DIR/f'FEATURES_OPTIMAL_AMOUNT_{o}.parquet') for o in ['normal','arcsinh','spikes','dips']}
 selected={o:{h:f.loc[f[f'h{h}'].astype(bool),'feature'].tolist() for h in range(1,v.HORIZON_COUNT+1)} for o,f in masks.items()}
 columns=sorted({n for by_h in selected.values() for names in by_h.values() for n in names})
 features=frame_period(v.FEATURES_DATASET_PATH,v.TRAIN_START,v.TEST_START,columns).astype('float32')
 features=features.loc[((features.index>=v.TRAIN_START)&(features.index<v.TRAIN_END))|((features.index>=v.VALID_START)&(features.index<v.TEST_START))]

 features=features.loc[features.index.floor(f'{v.HORIZON_GRANULARITY_IN_MINUTES}min')==features.index]
 targets=frame_period(v.AGG_TARGET_DATASET_PATH,v.TRAIN_START,v.TEST_START).reindex(features.index)
 if not np.isfinite(targets.to_numpy()).all():raise ValueError('Missing timestamp-aligned training targets')
 dates=features.index;valid=dates[(dates>=v.VALID_START)&available_before(dates,v.TEST_START,v.HORIZON_LENGTH_IN_HOURS)]
 blocks=expanding_blocks(valid,v.VALID_START,v.TEST_START)
 hp=json.loads(v.HYPERPARAMETERS_PATH.read_text());v.TRAINED_MODELS_PATH.mkdir(parents=True,exist_ok=True);v.HOLISTIC_MODEL_DIR.mkdir(parents=True,exist_ok=True)
 dependencies={'schema_version':VERSION,'configuration':v.RUN_CONFIG,'selected_features':{o:{str(h):names for h,names in hs.items()} for o,hs in selected.items()},
  'training_origin_cadence_minutes':v.HORIZON_GRANULARITY_IN_MINUTES,
  'severity_feature_policy':'union_of_event_and_arcsinh_selections',
  'features_sha256':digest(v.FEATURES_DATASET_PATH),'targets_sha256':digest(v.AGG_TARGET_DATASET_PATH),'hyperparameters_sha256':digest(v.HYPERPARAMETERS_PATH),'code_sha256':digest(__file__)}
 workers,threads=parallel_plan(v.HORIZON_COUNT,min_threads=4,max_workers=47,memory_per_worker_gib=max(3,len(features)*max(len(c) for d in selected.values() for c in d.values())*16/2**30+1));threads=min(4,threads)
 def fit_horizon(h):
  dest=v.HOLISTIC_MODEL_DIR/'oof'/f'h{h:02d}.joblib';key=hashlib.sha256(json.dumps(dependencies,sort_keys=True,default=str).encode()).hexdigest()
  if dest.exists():
   old=joblib.load(dest)
   if old['key']==key and old.get('model_sha256') and all((v.TRAINED_MODELS_PATH/n).exists() and digest(v.TRAINED_MODELS_PATH/n)==sha for n,sha in old['model_sha256'].items()):return old
  result=pd.DataFrame(index=valid);records=[];y=targets[f'target_h{h}'].to_numpy('float32')
  for name,(obj,filename) in COMPONENTS.items():
   names=selected[obj][h]
   if name.startswith(('spike','dip')) and not name.endswith('probability'):

    names=list(dict.fromkeys(names+selected['arcsinh'][h]))
   columns=names+TIME_NAMES
   x=np.column_stack([features[names].to_numpy('float32'),calendar(dates,h,v.HORIZON_GRANULARITY_IN_MINUTES)])
   prediction=np.full(len(valid),np.nan,'float32')
   for start,end,positions in blocks:
    if not len(positions):continue
    model=fit_component(x,y,dates,start,name,hp[filename],columns,v,threads)
    ix=dates.get_indexer(valid[positions]);z=model.predict_proba(x[ix],num_threads=threads)[:,1] if name.endswith('probability') else np.sinh(model.predict(x[ix],num_threads=threads))*v.PRICE_TRANSFORM_SCALE
    prediction[positions]=z;records.append({'horizon':h,'fold_start':str(start),'fold_end':str(end),**model.metadata})
   result[f'{name}_h{h}']=prediction
   final=fit_component(x,y,dates,v.TEST_START,name,hp[filename],columns,v,threads)
   save_atomic(final,v.TRAINED_MODELS_PATH/f'h{h:02d}_{filename}.joblib');records.append({'horizon':h,'fold_start':'final',**final.metadata})
   print(f'Completed h{h:02d} {name}: three OOF folds and final refit',flush=True)
  if not np.isfinite(result.to_numpy()).all():raise ValueError(f'Incomplete OOF predictions at h{h}')
  payload={'key':key,'predictions':result,'records':records,'model_sha256':{f'h{h:02d}_{filename}.joblib':digest(v.TRAINED_MODELS_PATH/f'h{h:02d}_{filename}.joblib') for _,filename in COMPONENTS.values()}};save_atomic(payload,dest);return payload
 results=list(tqdm(bounded_map(fit_horizon,range(1,v.HORIZON_COUNT+1),workers),total=v.HORIZON_COUNT,desc='Chronological component horizons'))
 predictions=pd.concat([r['predictions'] for r in results],axis=1)
 predictions=predictions[[f'{name}_h{h}' for h in range(1,v.HORIZON_COUNT+1) for name in COMPONENTS]]
 predictions.to_parquet(v.VALIDATION_COMPONENT_PREDICTIONS_PATH)
 pd.DataFrame([r for output in results for r in output['records']]).to_json(v.HOLISTIC_MODEL_DIR/'component_fit_audit.json',orient='records',indent=2)
 dependencies['component_sha256']={p.name:digest(p) for p in sorted(v.TRAINED_MODELS_PATH.glob('h*.joblib'))}
 save_atomic(dependencies,v.HOLISTIC_MODEL_DIR/'component_manifest.joblib')

META_NAMES=['base_l1','base_l2','spike_mae','spike_q90','dip_mae','dip_q10','spike_probability','dip_probability','spike_logit','dip_logit','base_l2_minus_l1','spike_mae_positive_gap','spike_q90_positive_gap','dip_mae_negative_gap','dip_q10_negative_gap','weighted_spike_mae_gap','weighted_spike_q90_gap','weighted_dip_mae_gap','weighted_dip_q10_gap']

def meta_frame(c,index=None,h=None,interval=30,context=False,seasonal=None):
 c={k:np.asarray(z,dtype='float32') for k,z in c.items()};base=c['base_l1']
 for event in ['spike','dip']:
  p=np.clip(c[event+'_probability'],1e-6,1-1e-6);c[event+'_probability']=p;c[event+'_logit']=np.log(p/(1-p))
 for name in ['spike_mae','spike_q90','dip_mae','dip_q10']:
  positive=name.startswith('spike');gap=np.maximum(c[name]-base,0) if positive else np.minimum(c[name]-base,0)
  c[name+('_positive_gap' if positive else '_negative_gap')]=gap;c['weighted_'+name+'_gap']=c[name.split('_')[0]+'_probability']*gap
 c['base_l2_minus_l1']=c['base_l2']-base
 f=pd.DataFrame({name:c[name] for name in META_NAMES},index=index)
 if context:
  f['lead_hours']=h*interval/60
  for j,name in enumerate(TIME_NAMES):f[name]=calendar(index,h,interval)[:,j]
 if seasonal is not None:
  for name,values in seasonal.items():f[name]=values
 return f

@dataclass
class ResidualModel:
 estimator:object
 columns:list
 shrinkage:float=1.
 @property
 def feature_name_(self):return self.columns
 def predict(self,x,**kwargs):
  if isinstance(x,pd.DataFrame):x=x[self.columns]
  if self.estimator is None:return np.zeros(len(x))
  if isinstance(self.estimator,lgb.LGBMRegressor):return self.shrinkage*self.estimator.predict(x,**kwargs)
  return self.shrinkage*self.estimator.predict(x)

@dataclass
class EventCalibration:
 model:object
 classes:list
 constant:object=None
 spike_threshold:float=.5
 dip_threshold:float=.5
 mode:str='joint_logistic'
 fit_window_days:int|None=None
 def probabilities(self,spike,dip):
  if self.mode=='raw_projection':
   out=np.column_stack([dip,np.maximum(1-np.asarray(dip)-np.asarray(spike),0),spike]);return out/out.sum(axis=1,keepdims=True)
  x=event_inputs(spike,dip);out=np.zeros((len(x),3))
  p=np.tile(self.constant,(len(x),1)) if self.constant is not None else self.model.predict_proba(x)
  out[:,self.classes]=p
  return out
 def decisions(self,p):return event_decisions(p,self.spike_threshold,self.dip_threshold)

def event_inputs(spike,dip):
 p=np.clip(np.column_stack([dip,spike]),1e-6,1-1e-6);return np.log(p/(1-p))

def event_decisions(p,spike_threshold,dip_threshold):
 scores=np.column_stack([p[:,0]/dip_threshold,p[:,2]/spike_threshold]);winner=scores.argmax(axis=1);active=scores.max(axis=1)>=1
 return (active&(winner==1)),(active&(winner==0))

def fscore(truth,pred,beta=1):
 truth=np.asarray(truth,bool);pred=np.asarray(pred,bool);tp=np.sum(truth&pred);den=beta**2*truth.sum()+pred.sum()
 return float((1+beta**2)*tp/den) if den else np.nan

def fit_calibration(spike,dip,raw,fit,tune,v):
 label=np.where(raw<v.DIP_THRESHOLD,0,np.where(raw>v.SPIKE_THRESHOLD,2,1));classes=np.unique(label[fit])
 if len(classes)<2:
  cal=EventCalibration(None,list(classes),np.ones(len(classes)))
 else:
  model=LogisticRegression(C=1,max_iter=1000).fit(event_inputs(spike[fit],dip[fit]),label[fit]);cal=EventCalibration(model,list(model.classes_))
 return tune_event_thresholds(cal,spike,dip,raw,tune,v)

def tune_event_thresholds(cal,spike,dip,raw,tune,v):
 p=cal.probabilities(spike[tune],dip[tune]);y=raw[tune];grid=np.r_[.005,np.arange(.02,1,.02),.995]

 for _ in range(2):
  for event in ['spike','dip']:
   choices=[]
   for t in grid:
    a=t if event=='spike' else cal.spike_threshold;b=t if event=='dip' else cal.dip_threshold
    sp,dp=event_decisions(p,a,b);score=np.nanmean([fscore(y>v.SPIKE_THRESHOLD,sp),fscore(y<v.DIP_THRESHOLD,dp)])
    choices.append((score,t))
   score,t=max(choices,key=lambda r:(-np.inf if np.isnan(r[0]) else r[0],r[1]))
   setattr(cal,event+'_threshold',float(t))
 return cal

def seasonals(raw,index,h,interval=30):
 delivery=pd.DatetimeIndex(index)+pd.Timedelta(minutes=h*interval);result={}
 for days,name in [(1,'previous_day'),(7,'previous_week')]:

  period=pd.Timedelta(days=days);steps=np.ceil((delivery-index)/period).astype(int)
  lookup=delivery-steps*period
  assert np.all(lookup<=index)
  result[name]=raw.reindex(lookup).to_numpy('float32')
 return result

def observed_prices(v):
 frame=pd.read_parquet(v.TARGET_DATASET_PATH,columns=[v.SELECTED_TARGET_COLUMN_NAME]).sort_index()
 return frame.iloc[:,0].rolling(v.FEATURE_STEPS_PER_HORIZON,min_periods=v.FEATURE_STEPS_PER_HORIZON).mean()

def fit_stackers(v):
 from EPF.runtime import parallel_plan,bounded_map
 from EPF.progress import tqdm
 oof=pd.read_parquet(v.VALIDATION_COMPONENT_PREDICTIONS_PATH)
 manifest=joblib.load(v.HOLISTIC_MODEL_DIR/'component_manifest.joblib')
 if manifest['schema_version']!=VERSION:raise ValueError('Rebuild chronological component predictions first')
 index=oof.index;actual=frame_period(v.AGG_TARGET_DATASET_PATH,v.VALID_START,v.TEST_START).reindex(index)
 b1=index[int(len(index)*.6)];b2=index[int(len(index)*.8)]
 fit=available_before(index,b1,v.HORIZON_LENGTH_IN_HOURS)
 tune=(index>=b1)&available_before(index,b2,v.HORIZON_LENGTH_IN_HOURS)
 choose=(index>=b2)&available_before(index,v.TEST_START,v.HORIZON_LENGTH_IN_HOURS)
 if min(fit.sum(),tune.sum(),choose.sum())<100:raise ValueError('Insufficient independent meta fit/tune/selection rows')
 raw=observed_prices(v);frames={};components={};calibrations={};cal_records=[]
 for h in range(1,v.HORIZON_COUNT+1):
  c={n:oof[f'{n}_h{h}'].to_numpy() for n in COMPONENTS};components[h]=c
  frames[h]=meta_frame(c,index,h,v.HORIZON_GRANULARITY_IN_MINUTES,True,seasonals(raw,index,h,v.HORIZON_GRANULARITY_IN_MINUTES))
  if not np.isfinite(frames[h].to_numpy()).all():raise ValueError('Incomplete OOF meta/baseline inputs')
  y=actual[f'target_h{h}'].to_numpy();cal=fit_calibration(c['spike_probability'],c['dip_probability'],y,fit,tune,v)
  raw_cal=tune_event_thresholds(EventCalibration(None,[0,1,2],mode='raw_projection'),c['spike_probability'],c['dip_probability'],y,tune,v)
  truth_class=np.where(y[choose]<v.DIP_THRESHOLD,0,np.where(y[choose]>v.SPIKE_THRESHOLD,2,1))
  truth_onehot=np.eye(3)[truth_class]
  candidate_calibrators=[raw_cal,cal]

  for days in (30,60):
   recent=fit & (index>=b1-pd.Timedelta(days=days))
   if recent.sum()>=100 and len(np.unique(np.where(y[recent]<v.DIP_THRESHOLD,0,np.where(y[recent]>v.SPIKE_THRESHOLD,2,1))))>=2:
    candidate=fit_calibration(c['spike_probability'],c['dip_probability'],y,recent,tune,v)
    candidate.fit_window_days=days;candidate_calibrators.append(candidate)
  calibration_scores=[float(np.mean(np.sum((candidate.probabilities(c['spike_probability'][choose],c['dip_probability'][choose])-truth_onehot)**2,axis=1))) for candidate in candidate_calibrators]
  cal=candidate_calibrators[int(np.argmin(calibration_scores))];calibrations[h]=cal
  p=cal.probabilities(c['spike_probability'][choose],c['dip_probability'][choose]);sp,dp=cal.decisions(p)
  for event,truth,pred,col in [('spike',y[choose]>v.SPIKE_THRESHOLD,sp,2),('dip',y[choose]<v.DIP_THRESHOLD,dp,0)]:
   prob=c[event+'_probability'][choose]
   cal_records.append(dict(horizon=h,event=event,calibration_method=cal.mode,fit_window_days=cal.fit_window_days,calibration_candidates=json.dumps([{'method':candidate.mode,'fit_window_days':candidate.fit_window_days,'joint_brier':score} for candidate,score in zip(candidate_calibrators,calibration_scores)]),raw_joint_brier=calibration_scores[0],logistic_joint_brier=calibration_scores[1],threshold=getattr(cal,event+'_threshold'),selection_f1=fscore(truth,pred),raw_brier=float(np.mean((prob-truth)**2)),calibrated_brier=float(np.mean((p[:,col]-truth)**2))))
 pd.DataFrame(cal_records).to_csv(v.HOLISTIC_MODEL_DIR/'event_calibration_validation.csv',index=False)
 params=dict(objective='regression_l1',metric='mae',n_estimators=800,learning_rate=.03,num_leaves=15,max_depth=4,min_child_samples=100,subsample=.8,subsample_freq=1,colsample_bytree=.9,reg_alpha=.1,reg_lambda=5,random_state=1729,force_col_wise=True,verbosity=-1,n_jobs=2,num_threads=2)

 context_names=META_NAMES+['lead_hours']+TIME_NAMES
 candidates={};candidate_specs={};validation_predictions={};diagnostics=[]
 tasks=[('separate', [h],META_NAMES,'tree') for h in frames]
 tasks += [('linear', [h],META_NAMES,'linear') for h in frames]
 tasks += [('pooled',list(frames),META_NAMES+['lead_hours'],'tree'),('pooled_calendar',list(frames),context_names,'tree'),('pooled_calendar_seasonal',list(frames),context_names+['previous_day','previous_week'],'tree')]
 for band in np.array_split(list(frames),min(8,len(frames))):tasks.append(('band_calendar',list(band),context_names,'tree'))
 workers,threads=parallel_plan(len(tasks),min_threads=2,max_workers=32,memory_per_worker_gib=3)
 def train_candidate(task):
  name,hs,cols,kind=task
  x=pd.concat([frames[h][cols] for h in hs],ignore_index=True)
  base=np.concatenate([components[h]['base_l1'] for h in hs]);y=np.concatenate([actual[f'target_h{h}'].to_numpy() for h in hs]);residual=y-base
  tr=np.tile(fit,len(hs));tu=np.tile(tune,len(hs));ch=np.tile(choose,len(hs))
  if kind=='linear':
   choices=[]
   for alpha in (10.,100.,1000.):
    model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)).fit(x.loc[tr],residual[tr]);choices.append((np.abs(model.predict(x.loc[tu])-residual[tu]).mean(),alpha,model))
   _,best,model=min(choices,key=lambda z:z[0]);hp={'alpha':best}
  else:
   model=lgb.LGBMRegressor(**params).fit(x.loc[tr],residual[tr],eval_X=x.loc[tu],eval_y=residual[tu],callbacks=[lgb.early_stopping(60,verbose=False)])
   hp={'iterations':max(1,int(model.best_iteration_))}
  pred=model.predict(x)
  alphas=[0.,.25,.5,.75,1.]
  alpha=min(alphas,key=lambda a:np.abs(a*pred[tu]-residual[tu]).mean())
  return task,hp,alpha,base+alpha*pred
 results=list(tqdm(bounded_map(train_candidate,tasks,min(workers,16)),total=len(tasks),desc='Residual candidate comparisons'))
 for task,hp,alpha,pred in results:
  name,hs,cols,kind=task;key=f'{name}_{hs[0]}'
  candidate_specs[key]=(task,hp,alpha)
  for j,h in enumerate(hs):
   z=pred[j*len(index):(j+1)*len(index)];y=actual[f'target_h{h}'].to_numpy()
   row=dict(horizon=int(h),candidate=key,kind=name,shrinkage=alpha,selection_mae=float(np.abs(z[choose]-y[choose]).mean()),spike_f1=fscore(y[choose]>v.SPIKE_THRESHOLD,z[choose]>v.SPIKE_THRESHOLD),dip_f1=fscore(y[choose]<v.DIP_THRESHOLD,z[choose]<v.DIP_THRESHOLD))
   diagnostics.append(row);validation_predictions[key,h]=z

 for h,c in components.items():
  y=actual[f'target_h{h}'].to_numpy();z=c['base_l1'];key=f'base_{h}'
  candidate_specs[key]=( ('base',[h],META_NAMES,'none'),{},0.)
  diagnostics.append(dict(horizon=h,candidate=key,kind='base',shrinkage=0.,selection_mae=float(np.abs(z[choose]-y[choose]).mean()),spike_f1=fscore(y[choose]>v.SPIKE_THRESHOLD,z[choose]>v.SPIKE_THRESHOLD),dip_f1=fscore(y[choose]<v.DIP_THRESHOLD,z[choose]<v.DIP_THRESHOLD)))
  validation_predictions[key,h]=z
 scores=pd.DataFrame(diagnostics);scores.to_csv(v.HOLISTIC_MODEL_DIR/'residual_candidate_validation.csv',index=False)
 selected={};chosen_rows=[]
 for h in frames:
  group=scores[scores.horizon==h];reference=group[group.kind=='separate'].iloc[0]
  eligible=np.ones(len(group),bool)
  for event in ('spike','dip'):
   ref=reference[event+'_f1']
   if np.isfinite(ref):eligible&=group[event+'_f1'].isna().to_numpy()|(group[event+'_f1'].to_numpy()>=ref-.05)
  options=group.loc[eligible];winner=options.sort_values(['selection_mae','candidate']).iloc[0]
  selected[h]=winner.candidate;chosen_rows.append({'horizon':h,'candidate':winner.candidate,'selection_mae':winner.selection_mae,'selection_spike_f1':winner.spike_f1,'selection_dip_f1':winner.dip_f1})

 def refit(key):
  (name,hs,cols,kind),hp,alpha=candidate_specs[key]
  if kind=='none':return key,ResidualModel(None,cols,0.)
  x=pd.concat([frames[h][cols] for h in hs],ignore_index=True);r=np.concatenate([actual[f'target_h{h}'].to_numpy()-components[h]['base_l1'] for h in hs])
  model=(make_pipeline(StandardScaler(),Ridge(alpha=hp['alpha'])) if kind=='linear' else lgb.LGBMRegressor(**{**params,'n_estimators':hp['iterations']})).fit(x,r)
  return key,ResidualModel(model,cols,alpha)
 final_models=dict(tqdm(bounded_map(refit,sorted(set(selected.values())),min(workers,16)),total=len(set(selected.values())),desc='Refitting selected residuals'))
 stackers=[final_models[selected[h]] for h in frames]
 v.RESIDUAL_STACKERS_DIR.mkdir(parents=True,exist_ok=True)
 for h,model in enumerate(stackers,1):save_atomic(model,v.RESIDUAL_STACKERS_DIR/f'h{h:02d}_residual_stacker.joblib')
 chosen=pd.DataFrame(chosen_rows);chosen.to_csv(v.RESIDUAL_STACKER_DIAGNOSTICS_PATH,index=False)
 manifest.update(approach='chronological_oof_residual_selection',stackers=stackers,event_calibrations=[calibrations[h] for h in frames],candidate_selection=chosen_rows,
                 meta_split={'fit_label_end_before':str(b1),'tune_start':str(b1),'tune_label_end_before':str(b2),'selection_start':str(b2),'label_end_before':str(v.TEST_START),'event_f1_guard_absolute':.05},
                 price_transform_scale=v.PRICE_TRANSFORM_SCALE,spike_threshold=v.SPIKE_THRESHOLD,dip_threshold=v.DIP_THRESHOLD)
 save_atomic(manifest,v.FINAL_PARAMS_PATH)

 pd.concat([f.rename(columns={c:f'{c}_h{h}' for c in f}) for h,f in frames.items()],axis=1).to_parquet(v.VALIDATION_META_FEATURES_PATH)

def verify_package(package,v,verify_components=True):
 if package.get('schema_version')!=VERSION:raise ValueError('Legacy model package: retrain using chronological OOF workflow')
 for setting,key in [('PRICE_TRANSFORM_SCALE','price_transform_scale'),('SPIKE_THRESHOLD','spike_threshold'),('DIP_THRESHOLD','dip_threshold')]:
  if package[key]!=getattr(v,setting):raise ValueError(f'Model configuration mismatch: {setting}')
 if package['configuration']['TARGET_REGION'] != v.TARGET_REGION:
  raise ValueError('Model region mismatch')
 for key in ('TRAIN_START','TRAIN_END','VALID_START','TEST_START','HORIZON_LENGTH_IN_HOURS','HORIZON_GRANULARITY_IN_MINUTES','FEATURE_GRANULARITY_IN_MINUTES'):
  if package['configuration'].get(key)!=v.RUN_CONFIG.get(key):raise ValueError(f'Model configuration mismatch: {key}')
 if len(package['stackers'])!=v.HORIZON_COUNT or len(package['event_calibrations'])!=v.HORIZON_COUNT:
  raise ValueError('Model horizon count mismatch')
 if verify_components:
  for filename,expected in package['component_sha256'].items():
   if digest(v.TRAINED_MODELS_PATH/filename)!=expected:raise ValueError(f'Component checksum mismatch: {filename}')
 return package
