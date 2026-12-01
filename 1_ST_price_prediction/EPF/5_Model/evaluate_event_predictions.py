from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,log_loss
from EPF import variables as v
from EPF.causal_models import fscore

def main():
 columns=['forecast_origin']+[f'{prefix}_h{h}' for h in range(1,v.HORIZON_COUNT+1) for prefix in ('actual','predicted','spike_probability_raw','dip_probability_raw','spike_probability','dip_probability','spike_detected','dip_detected')]
 f=pd.read_csv(v.ACTUAL_VS_PREDICTED_TEST_SET,usecols=columns,parse_dates=['forecast_origin'])
 records=[]
 for h in range(1,v.HORIZON_COUNT+1):
  y=f[f'actual_h{h}'].to_numpy();pred=f[f'predicted_h{h}'].to_numpy()
  for event,truth,implied in [('spike',y>v.SPIKE_THRESHOLD,pred>v.SPIKE_THRESHOLD),('dip',y<v.DIP_THRESHOLD,pred<v.DIP_THRESHOLD)]:
   p=f[f'{event}_probability_h{h}'].to_numpy();raw=f[f'{event}_probability_raw_h{h}'].to_numpy();valid=np.isfinite(y)&np.isfinite(p)&np.isfinite(pred)
   t=truth[valid];prob=p[valid];uncal=raw[valid]
   for method,z in [('price_implied',implied[valid]),('event_detector',f[f'{event}_detected_h{h}'].to_numpy()[valid]>=.5)]:
    tp=int(np.sum(t&z));n=int(z.sum());count=int(t.sum())
    records.append(dict(run=v.RUN_ID,horizon=h,lead_hours=h*v.HORIZON_GRANULARITY_IN_MINUTES/60,event=event,method=method,n=int(valid.sum()),actual_events=count,predicted_events=n,precision=tp/n if n else np.nan,recall=tp/count if count else np.nan,f1=fscore(t,z),f2=fscore(t,z,2),brier=float(np.mean((prob-t)**2)),raw_brier=float(np.mean((uncal-t)**2)),average_precision=float(average_precision_score(t,prob)) if count else np.nan,log_loss=float(log_loss(t,prob,labels=[False,True])),prevalence=float(t.mean())))
 out=pd.DataFrame(records);out.to_csv(v.MODEL_RESULTS_DIR/'event_detection_metrics_by_horizon.csv',index=False)

 out.groupby(['run','event','method'],as_index=False)[['precision','recall','f1','f2','brier','raw_brier','average_precision','log_loss']].mean().to_csv(v.MODEL_RESULTS_DIR/'event_detection_summary.csv',index=False)
 print(out.groupby(['event','method'])[['f1','brier','raw_brier']].mean())

if __name__=='__main__':main()
