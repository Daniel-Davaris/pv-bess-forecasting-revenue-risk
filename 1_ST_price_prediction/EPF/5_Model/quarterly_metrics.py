from dataclasses import dataclass, field
from pathlib import Path
import re

import numpy as np
import pandas as pd

from EPF.progress import tqdm
from EPF.run_storage import atomic_text

METHOD_NAMES = {'predicted':'residual_stacker','value_signal':'value_signal',
                'naive':'naive_previous_day','operating_protocol':'operating_protocol',
                'aemo_predispatch':'aemo_predispatch'}
ERROR_METRICS = ('mae','rmse','r2','mbe','wmape','spike_mae','dip_mae','normal_mae',
                 'spike_precision','spike_recall','spike_f2','dip_precision','dip_recall')

@dataclass
class Accumulator:
    expected: int = 0
    n: int = 0
    mean_actual: float = 0.
    m2_actual: float = 0.
    absolute: float = 0.
    squared: float = 0.
    signed: float = 0.
    absolute_actual: float = 0.
    counts: dict = field(default_factory=lambda:dict(spike=0,dip=0,normal=0))
    errors: dict = field(default_factory=lambda:dict(spike=0.,dip=0.,normal=0.))
    predicted_events: dict = field(default_factory=lambda:dict(spike=0,dip=0))
    true_positives: dict = field(default_factory=lambda:dict(spike=0,dip=0))

    def update(self, actual, predicted, spike, dip):
        self.expected += actual.size
        valid = np.isfinite(actual) & np.isfinite(predicted)
        y, p = actual[valid].astype(np.float64), predicted[valid].astype(np.float64)
        n = len(y)
        if not n:
            return
        mean = float(y.mean()); delta = mean-self.mean_actual
        total = self.n+n
        self.m2_actual += float(np.sum((y-mean)**2)) + delta*delta*self.n*n/total
        self.mean_actual += delta*n/total
        self.n = total
        err = p-y; absolute = np.abs(err)
        self.absolute += float(absolute.sum()); self.squared += float(np.sum(err*err))
        self.signed += float(err.sum()); self.absolute_actual += float(np.abs(y).sum())
        actual_events = {'spike':y>spike, 'dip':y<dip}
        actual_events['normal'] = ~(actual_events['spike'] | actual_events['dip'])
        for event, mask in actual_events.items():
            self.counts[event] += int(mask.sum())
            self.errors[event] += float(absolute[mask].sum())
        for event, forecast in [('spike',p>spike),('dip',p<dip)]:
            self.predicted_events[event] += int(forecast.sum())
            self.true_positives[event] += int((forecast & actual_events[event]).sum())

    def metrics(self):
        def ratio(a,b): return a/b if b else np.nan
        result = dict(n=self.n, n_expected_within_range=self.expected,
                      availability_within_range_pct=100*ratio(self.n,self.expected),
                      **dict.fromkeys(ERROR_METRICS,np.nan))
        if self.n:
            r2 = (1-self.squared/self.m2_actual if self.m2_actual>0 else float(self.squared==0)) if self.n>=2 else np.nan
            result.update(mae=self.absolute/self.n,rmse=np.sqrt(self.squared/self.n),r2=r2,
                          mbe=self.signed/self.n,wmape=100*self.absolute/(self.absolute_actual+1e-8))
        for event in ('spike','dip','normal'):
            result[event+'_n'] = self.counts[event]
            result[event+'_mae'] = ratio(self.errors[event],self.counts[event])
        for event in ('spike','dip'):
            tp=self.true_positives[event]; actual=self.counts[event]; predicted=self.predicted_events[event]
            result[event+'_predicted_n']=predicted
            result[event+'_precision']=ratio(tp,predicted)
            result[event+'_recall']=ratio(tp,actual)
        result['spike_f2']=ratio(5*self.true_positives['spike'],4*self.counts['spike']+self.predicted_events['spike'])
        return result

def generate_report(settings, *, chunk_rows=4096, aemo_max_horizon=None, progress=True):

    source = Path(settings.ACTUAL_VS_PREDICTED_TEST_SET)
    output = Path(settings.MODEL_RESULTS_DIR)
    output.mkdir(parents=True,exist_ok=True)
    columns = pd.read_csv(source,nrows=0).columns
    parsed = {}
    for column in columns:
        match=re.fullmatch(r'(.+)_h(\d+)',column)
        if match:
            parsed.setdefault(match[1],set()).add(int(match[2]))
    horizons=int(settings.HORIZON_COUNT)
    if not set(range(1,horizons+1)).issubset(parsed.get('actual',set())):
        raise ValueError('Prediction archive is missing actual-price horizons')
    methods=[m for m in parsed if m in METHOD_NAMES]  
    if not methods:
        raise ValueError('No prediction methods in archive')
    limits={m:min(horizons,aemo_max_horizon) if m=='aemo_predispatch' and aemo_max_horizon is not None else horizons for m in methods}
    for method,limit in limits.items():
        if not set(range(1,limit+1)).issubset(parsed[method]):
            raise ValueError(f'Missing forecast columns for {method}')
    accumulators={}; origins_read=0; last_origin=None
    start,end=pd.Timestamp(settings.TEST_START),pd.Timestamp(settings.PIPELINE_END_DATE)
    used=['forecast_origin']+[f'actual_h{h}' for h in range(1,horizons+1)]
    used += [f'{m}_h{h}' for m in methods for h in range(1,limits[m]+1)]
    reader=pd.read_csv(source,usecols=used,dtype={c:'float32' for c in used if c!='forecast_origin'},
                       parse_dates=['forecast_origin'],chunksize=chunk_rows)
    with tqdm(desc='Quarterly error report',unit='origins',disable=not progress) as bar:
        for chunk in reader:
            if chunk.empty:
                continue
            dates=chunk.forecast_origin
            if dates.isna().any() or not dates.is_monotonic_increasing or dates.duplicated().any() or (
                    last_origin is not None and dates.iloc[0]<=last_origin):
                raise ValueError('Forecast origins must be sorted, unique and nonmissing')
            last_origin=dates.iloc[-1]
            chunk=chunk.loc[(dates>=start)&(dates<end)]
            if chunk.empty:
                continue
            dates=chunk.forecast_origin.reset_index(drop=True)
            origins_read+=len(chunk)
            actual=chunk[[f'actual_h{h}' for h in range(1,horizons+1)]].to_numpy()
            years=dates.dt.year.to_numpy(); quarters=dates.dt.quarter.to_numpy()
            groups=list(dict.fromkeys(zip(years,quarters)))
            for method in methods:
                limit=limits[method]
                predicted=chunk[[f'{method}_h{h}' for h in range(1,limit+1)]].to_numpy()
                for year,quarter in groups:
                    mask=(years==year)&(quarters==quarter)
                    acc=accumulators.setdefault((int(year),int(quarter),method),Accumulator())
                    acc.update(actual[mask,:limit],predicted[mask],settings.SPIKE_THRESHOLD,settings.DIP_THRESHOLD)
            bar.update(len(chunk))
    if not origins_read:
        raise ValueError('No forecast origins in the configured test period')
    rows=[]
    for (year,quarter,method),acc in accumulators.items():
        metrics=acc.metrics()
        rows.append(dict(year=year,quarter=f'Q{quarter}',model=METHOD_NAMES.get(method,method),
                         **{name:metrics[name] for name in ERROR_METRICS}))
    table=pd.DataFrame(rows).sort_values(['year','quarter','model']).reset_index(drop=True)
    report=output/'benchmark_metrics_by_year_quarter.csv'
    atomic_text(report,table.to_csv(index=False))

    for name in ('benchmark_metrics_by_year_season.csv','benchmark_metrics_by_year.csv',
                 'benchmark_metrics_overall.csv','seasonal_error_report.html','seasonal_error_report.json'):
        (output/name).unlink(missing_ok=True)
    print(f'Saved quarterly error metrics: {report} ({len(table)} rows)',flush=True)
    return report
