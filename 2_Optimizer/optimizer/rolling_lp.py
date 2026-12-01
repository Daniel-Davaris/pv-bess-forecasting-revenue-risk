from types import SimpleNamespace
import time
import numpy as np
import pandas as pd
from optimizer.dispatch_policy import DISPATCH_VARIABLES
from optimizer.lgc import COMMON_LGC_BASIS, renewable_lgc_factors

FLOW_NAMES = ('stored_charge', 'pv2grid', 'pv2battery', 'curtailment', 'dischargeE', 'grid2battery')
TOU = ('Peak', 'Shoulder', 'Off-peak', 'Sun Soaker')

class SolutionVerificationError(RuntimeError):
    pass

def rates(settings):
    return np.array([settings.demand_charge_peak, settings.demand_charge_shoulder,
                     settings.demand_charge_off_peak, settings.export_charge_sun_soaker], dtype=float)

def history_cycles(dates, history, hours):
    if not history:
        return np.zeros(len(dates))
    stamps = pd.DatetimeIndex([d for d, _ in history]).as_unit('ns').asi8
    order = np.argsort(stamps, kind='stable')
    cumulative = np.r_[0., np.cumsum(np.array([v for _, v in history])[order])]
    thresholds = pd.DatetimeIndex(dates).as_unit('ns').asi8 - pd.Timedelta(hours=hours).value
    first = np.searchsorted(stamps[order], thresholds, side='right')
    return cumulative[-1] - cumulative[first]

def physical_values(frame, flows, initial_soc, bess_mwh, power, history, settings):

    n = len(frame)
    f = {k: np.asarray(flows[k], dtype=float) for k in DISPATCH_VARIABLES}
    if any(len(v) != n or not np.isfinite(v).all() for v in f.values()):
        raise ValueError('Committed dispatch contains missing or non-finite flows')
    cap = bess_mwh * frame.bess_deg.to_numpy()
    if not np.isfinite(cap).all() or np.any(cap <= 0):
        raise ValueError('Effective battery capacity must be positive and finite')
    pv, grid, discharge = f['pv2battery'], f['grid2battery'], f['dischargeE']
    delivered = discharge * frame.hte2grid.to_numpy()
    charge = pv*frame.hte_from_pv.to_numpy() + grid*frame.hte_from_grid.to_numpy()
    stored = initial_soc*bess_mwh + np.cumsum(charge-discharge)

    def check(label, lhs, rhs, equal=False):
        lhs, rhs = np.broadcast_arrays(lhs, rhs)
        tolerance = 1e-7 * (1 + np.maximum(np.abs(lhs), np.abs(rhs)))
        delta = np.abs(lhs-rhs) if equal else lhs-rhs
        bad = (~np.isfinite(delta)) | (delta > tolerance)
        if np.any(bad):
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(f'Committed dispatch infeasible at {frame.Date.iloc[i]}: {label}; '
                             f'value={lhs.flat[i]:.12g}, limit={rhs.flat[i]:.12g}. Schedule was not revised.')
    for name, values in f.items():
        check(f'{name} nonnegative', -values, 0.)
    check('generation balance', f['pv2grid']+pv+f['curtailment'], frame.Generation.to_numpy(), equal=True)
    check('minimum state of charge', -stored, 0.)
    check('maximum state of charge', stored, cap)
    check('charging capacity', pv+grid, cap)
    check('discharging capacity', discharge, cap)
    check('battery power', charge+delivered, power)
    check('export connection', f['pv2grid']+delivered, frame.project_poi_export_limit_mwh_per_interval.to_numpy())
    check('import connection', grid, frame.project_poi_import_limit_mwh_per_interval.to_numpy())
    dates = pd.DatetimeIndex(frame.Date)
    hours = getattr(settings, 'cycle_window_hours', 48)
    cycles = discharge/cap
    past = history_cycles(dates, history, hours)
    first = dates.searchsorted(dates-pd.Timedelta(hours=hours), side='right')
    cumulative = np.r_[0., np.cumsum(cycles)]
    past += cumulative[1:] - cumulative[first]
    check('rolling cycle allowance', past, settings.cycles_per_day*hours/24)
    return stored

def numerical_window(frame, flows, stored, retained, peaks, settings):

    n = len(frame)
    dates = pd.DatetimeIndex(frame.Date)
    year_month = list(zip(dates.year, dates.month))
    months = sorted(set(year_month))
    f = {name: np.asarray(flows[name], dtype=float) for name in DISPATCH_VARIABLES}
    price = frame.Predicted_price.to_numpy()*settings.price_escalation_factor
    export = f['dischargeE']*frame.hte2grid.to_numpy()
    if settings.lgc_eligibility_basis == COMMON_LGC_BASIS:
        direct_factor, storage_factor = renewable_lgc_factors(settings.tlf_pv_injection,
            frame.hte_from_pv.to_numpy(), frame.hte2grid.to_numpy())
        eligible = direct_factor*f['pv2grid'] + storage_factor*f['pv2battery']
    elif settings.lgc_eligibility_basis == 'Generation':
        eligible = frame.Generation.to_numpy()
    elif settings.lgc_eligibility_basis == 'Renewable dispatched':
        eligible = f['pv2grid']+f['pv2battery']
    else:
        eligible = f['pv2grid']+export-f['grid2battery']*settings.grid_import_penalty
        if settings.lgc_eligibility_basis != 'Net export':
            eligible *= settings.tlf_pv_injection
    components = {
        'exporting_energy_revenue': (f['pv2grid']*settings.tlf_pv_injection+export*settings.tlf_bess_injection)*price,
        'lgc_revenue': eligible*frame.LGC.to_numpy(),
        'importing_energy_cost': -f['grid2battery']*(price*settings.tlf_bess_withdrawal+frame.Import_charge.to_numpy()),
        'curtailed_energy_penalty': -f['curtailment']*settings.curtailment_penalty,
    }
    component_map = {name: dict(enumerate(values)) for name, values in components.items()}

    return SimpleNamespace(dataset_window_subset=frame, retained_interval_count=retained,
        window_year_month=year_month, window_months=months, monthly_peak_state=peaks,
        objective_component_map=component_map, stored_charge=np.asarray(stored), **f)

def execute_committed(frame, commitments, initial_soc, bess_mwh, power, history, peaks, settings):
    dates = pd.DatetimeIndex(frame.Date)
    commitments.validate_execution(dates, dates[0])
    flows = {name: np.array([commitments.rows[d][name] for d in dates]) for name in DISPATCH_VARIABLES}
    stored = physical_values(frame,flows,initial_soc,bess_mwh,power,history,settings)
    for i, date in enumerate(dates):
        if date in commitments.stored_charge:
            planned = commitments.stored_charge[date]

            if not np.isclose(stored[i], planned, atol=1e-6, rtol=1e-7):
                raise ValueError(f'Committed state-of-charge balance mismatch at {date}: '
                                 f'planned={planned:.12g}, flow-derived={stored[i]:.12g} MWh')
            stored[i] = planned
    return numerical_window(frame,flows,stored,len(frame),peaks,settings)

class PersistentDispatchLP:

    def __init__(self, settings):
        import highspy
        self.hs = highspy
        self.settings = settings
        self.signature = None

        self.primal_tolerance = 1e-10 if getattr(settings, 'dispatch_policy', '') == 'Daily commitment' else 1e-8
        self.stats = dict(lp_solves=0, model_builds=0, hot_starts=0, simplex_iterations=0,
                          solve_seconds=0., update_seconds=0., cold_retries=0, cold_recoveries=0,
                          verification_failures=0, cycle_roundoff_windows=0,
                          tolerance_retries=0, tolerance_recoveries=0)

    def _build(self, n, months, month_slots, first):
        hs = self.hs
        self.h = hs.Highs()
        for option, value in [('output_flag',False),('threads',1),('solver','simplex'),
                              ('time_limit',float(getattr(self.settings,'solver_time_limit_seconds',300))),
                              ('primal_feasibility_tolerance',self.primal_tolerance),('dual_feasibility_tolerance',1e-8)]:
            self._ok(self.h.setOptionValue(option,value))
        if getattr(self.settings, 'dispatch_policy', '') == 'Daily commitment':

            self._ok(self.h.setOptionValue('presolve', 'off'))

            self._ok(self.h.setOptionValue('primal_residual_tolerance', self.primal_tolerance))

            self._ok(self.h.setOptionValue('simplex_strategy', 4))
            self._ok(self.h.setOptionValue('simplex_update_limit', 1))
        self.cols = {name: np.arange(i*n,(i+1)*n,dtype=np.int32) for i,name in enumerate(FLOW_NAMES)}

        self.cycle_cols = np.arange(6*n,7*n,dtype=np.int32)
        self.peak_cols = np.arange(7*n,7*n+4*len(months),dtype=np.int32).reshape(-1,4)
        self.width = 7*n+4*len(months)
        starts, indices, values, row_ids = [0], [], [], []
        self.row_groups = {}; dynamic = {'pv':[], 'grid':[], 'export':[], 'cycle':[]}
        def row(group, entries):
            r = len(starts)-1
            self.row_groups.setdefault(group,[]).append(r)
            for column, value in entries:
                if isinstance(value,tuple):
                    kind,i,scale=value
                    dynamic[kind].append((len(values),i,scale));value=scale
                indices.append(int(column));values.append(float(value));row_ids.append(r)
            starts.append(len(values))
        c = self.cols
        for i in range(n):
            row('generation',[(c['pv2grid'][i],1),(c['pv2battery'][i],1),(c['curtailment'][i],1)])
            balance=[(c['stored_charge'][i],1),(c['dischargeE'][i],1),
                     (c['pv2battery'][i],('pv',i,-1)),(c['grid2battery'][i],('grid',i,-1))]
            if i:balance.append((c['stored_charge'][i-1],-1))
            row('soc',balance)
            row('power',[(c['pv2battery'][i],('pv',i,1)),(c['grid2battery'][i],('grid',i,1)),(c['dischargeE'][i],('export',i,1))])
            row('charge',[(c['pv2battery'][i],1),(c['grid2battery'][i],1)])
            row('export',[(c['pv2grid'][i],1),(c['dischargeE'][i],('export',i,1))])
            accumulation=[(self.cycle_cols[i],1),(c['dischargeE'][i],('cycle',i,-1))]
            if i:accumulation.append((self.cycle_cols[i-1],-1))
            row('cycle_accumulation',accumulation)
            rolling=[(self.cycle_cols[i],1)]
            if first[i]:rolling.append((self.cycle_cols[first[i]-1],-1))
            row('cycles',rolling)
            for label_index,label in enumerate(TOU):
                entry = ([(c['pv2grid'][i],1),(c['dischargeE'][i],('export',i,1))]
                         if label=='Sun Soaker' else [(c['grid2battery'][i],1)])
                row('peak_'+label,entry+[(self.peak_cols[month_slots[i],label_index],-1)])
        self.starts=np.asarray(starts,dtype=np.int32);self.indices=np.asarray(indices,dtype=np.int32)
        self.rows=np.asarray(row_ids,dtype=np.int32);self.base_values=np.asarray(values)
        self.dynamic={k:np.array(v,dtype=int).reshape(-1,3) for k,v in dynamic.items()}
        self.row_groups={k:np.asarray(v,dtype=np.int32) for k,v in self.row_groups.items()}
        self.height=len(starts)-1;self.loaded=False
        self.stats['model_builds']+=1

    def _ok(self,status):
        if status == self.hs.HighsStatus.kError:
            raise RuntimeError('HiGHS rejected a rolling LP update')

    def _solve_window(self, origin, verify=None):

        started = time.perf_counter()
        limit = float(getattr(self.settings, 'solver_time_limit_seconds', 300))
        attempts = []
        tolerance_retry = False
        self.stats['lp_solves'] += 1
        try:
            for attempt in range(2):

                remaining = max(0., limit - (time.perf_counter() - started))
                self._ok(self.h.setOptionValue('time_limit', self.h.getRunTime() + remaining))
                run_status = self.h.run()
                status = self.h.getModelStatus()
                info = self.h.getInfo()
                self.stats['simplex_iterations'] += max(0, info.simplex_iteration_count)
                verification_error = None
                if (run_status != self.hs.HighsStatus.kError
                        and status == self.hs.HighsModelStatus.kOptimal):
                    try:
                        result = verify() if verify is not None else None
                    except SolutionVerificationError as error:
                        verification_error = str(error)
                        self.stats['verification_failures'] += 1
                    else:
                        self.stats['cold_recoveries'] += attempt
                        self.stats['tolerance_recoveries'] += int(tolerance_retry)
                        return result
                attempts.append(
                    f"{'cold retry' if attempt else 'initial solve'}: "
                    f"{self.h.modelStatusToString(status)} (run status={run_status.name}, "
                    f"primal infeasibility={info.max_primal_infeasibility:.6g}, "
                    f"dual infeasibility={info.max_dual_infeasibility:.6g})"
                    + (f"; verification failed: {verification_error}" if verification_error else ""))
                remaining = limit - (time.perf_counter() - started)
                if (attempt or remaining <= 0 or (verification_error is None and status not in (
                        self.hs.HighsModelStatus.kUnknown, self.hs.HighsModelStatus.kSolveError,
                        self.hs.HighsModelStatus.kInfeasible))):
                    break

                self._ok(self.h.clearSolver())
                if (status == self.hs.HighsModelStatus.kInfeasible and verification_error is None
                        and getattr(self.settings, 'dispatch_policy', '') != 'Daily commitment'):

                    self._ok(self.h.setOptionValue('primal_feasibility_tolerance', 1e-7))
                    tolerance_retry = True
                    self.stats['tolerance_retries'] += 1
                self._ok(self.h.setOptionValue('time_limit', remaining))
                self.stats['cold_retries'] += 1
            raise RuntimeError(f'HiGHS did not solve window {origin} to optimality: '
                               + '; '.join(attempts))
        finally:
            self.stats['solve_seconds'] += time.perf_counter() - started
            self._ok(self.h.setOptionValue('time_limit', limit))
            self._ok(self.h.setOptionValue('primal_feasibility_tolerance', self.primal_tolerance))

    def solve(self,frame,initial_soc,bess_mwh,power,retained,peaks,history,commitments=None):
        started=time.perf_counter();s=self.settings;n=len(frame)
        if s.prediction_signal_transform != 1:
            raise ValueError('Persistent intraday LP requires normal predicted prices')
        dates=pd.DatetimeIndex(frame.Date);months=sorted(set(zip(dates.year,dates.month)))
        month_slots=tuple(months.index((d.year,d.month)) for d in dates)
        hours=getattr(s,'cycle_window_hours',48)
        first=dates.searchsorted(dates-pd.Timedelta(hours=hours),side='right')
        signature=(n,len(months),month_slots,tuple(first))
        if signature!=self.signature:
            self._build(n,months,month_slots,first);self.signature=signature
        c=self.cols
        cap=bess_mwh*frame.bess_deg.to_numpy(dtype=float)
        pv_eff=frame.hte_from_pv.to_numpy(dtype=float);grid_eff=frame.hte_from_grid.to_numpy(dtype=float)
        export_eff=frame.hte2grid.to_numpy(dtype=float)
        if not np.isfinite(cap).all() or (cap<=0).any():raise ValueError('Battery capacity must be positive and finite')
        values=self.base_values.copy()

        cycle_scale = bess_mwh if getattr(s, 'dispatch_policy', '') == 'Daily commitment' else 1.
        for kind,array in [('pv',pv_eff),('grid',grid_eff),('export',export_eff),('cycle',cycle_scale/cap)]:
            slots=self.dynamic[kind]
            values[slots[:,0]]=array[slots[:,1]]*slots[:,2]
        lower=np.zeros(self.width);upper=np.full(self.width,np.inf)
        upper[c['stored_charge']]=cap;upper[c['dischargeE']]=cap
        upper[c['grid2battery']]=frame.project_poi_import_limit_mwh_per_interval.to_numpy()
        previous=np.array([[peaks.get((m,label),0.) for label in TOU] for m in months])
        lower[self.peak_cols.ravel()]=previous.ravel()
        if commitments is not None and commitments.enabled:
            commitments.validate_execution(dates[:retained],dates[0])
            for i,date in enumerate(dates):
                if date in commitments.rows:
                    for name,amount in commitments.rows[date].items():lower[c[name][i]]=upper[c[name][i]]=amount
                    if date in commitments.stored_charge:
                        lower[c['stored_charge'][i]]=upper[c['stored_charge'][i]]=commitments.stored_charge[date]
        row_lower=np.full(self.height,-np.inf);row_upper=np.full(self.height,np.inf);r=self.row_groups
        row_lower[r['generation']]=row_upper[r['generation']]=frame.Generation.to_numpy()
        row_lower[r['soc']]=row_upper[r['soc']]=0.
        row_lower[r['soc'][0]]=row_upper[r['soc'][0]]=initial_soc*bess_mwh
        row_lower[r['cycle_accumulation']]=row_upper[r['cycle_accumulation']]=0.
        row_upper[r['power']]=power;row_upper[r['charge']]=cap
        row_upper[r['export']]=frame.project_poi_export_limit_mwh_per_interval.to_numpy()
        allowance=s.cycles_per_day*hours/24
        cycle_budget=allowance-history_cycles(dates,history,hours)

        roundoff=(cycle_budget<0)&(cycle_budget>=-1e-8*max(1.,abs(allowance)))
        if roundoff.any():self.stats['cycle_roundoff_windows']+=1
        row_upper[r['cycles']]=np.where(roundoff,0.,cycle_budget)*cycle_scale
        labels=frame.ToU_label.to_numpy()
        for label in TOU:row_upper[r['peak_'+label]]=np.where(labels==label,0.,np.inf)
        cost=np.zeros(self.width);price=frame.Predicted_price.to_numpy()*s.price_escalation_factor
        lgc=frame.LGC.to_numpy();offset=0.
        cost[c['pv2grid']]=price*s.tlf_pv_injection
        cost[c['dischargeE']]=price*export_eff*s.tlf_bess_injection
        cost[c['grid2battery']]=-price*s.tlf_bess_withdrawal-frame.Import_charge.to_numpy()
        cost[c['curtailment']]=-s.curtailment_penalty
        if s.lgc_eligibility_basis == COMMON_LGC_BASIS:
            direct_factor, storage_factor = renewable_lgc_factors(s.tlf_pv_injection, pv_eff, export_eff)
            cost[c['pv2grid']] += direct_factor*lgc
            cost[c['pv2battery']] += storage_factor*lgc
        elif s.lgc_eligibility_basis=='Generation':offset=float(np.dot(frame.Generation,lgc))
        elif s.lgc_eligibility_basis=='Renewable dispatched':
            cost[c['pv2grid']]+=lgc;cost[c['pv2battery']]+=lgc
        else:
            factor=1. if s.lgc_eligibility_basis=='Net export' else s.tlf_pv_injection
            cost[c['pv2grid']]+=factor*lgc;cost[c['dischargeE']]+=factor*lgc*export_eff
            cost[c['grid2battery']]-=factor*lgc*s.grid_import_penalty
        if s.optimize_with_duos:
            charges=rates(s)*60/s.operation_granularity_in_minutes
            cost[self.peak_cols.ravel()]=-np.tile(charges,len(months));offset+=float((previous*charges).sum())
        if not np.isfinite(cost).all() or not np.isfinite(values).all() or any(np.isnan(a).any() for a in [lower,upper,row_lower,row_upper]):
            raise ValueError('Non-finite rolling LP input')
        if not self.loaded:
            lp=self.hs.HighsLp();lp.num_col_=self.width;lp.num_row_=self.height
            lp.col_cost_=cost;lp.col_lower_=lower;lp.col_upper_=upper
            lp.row_lower_=row_lower;lp.row_upper_=row_upper;lp.offset_=offset;lp.sense_=self.hs.ObjSense.kMaximize
            lp.a_matrix_.format_=self.hs.MatrixFormat.kRowwise
            lp.a_matrix_.start_=self.starts;lp.a_matrix_.index_=self.indices;lp.a_matrix_.value_=values
            self._ok(self.h.passModel(lp));self.loaded=True
        else:
            columns=np.arange(self.width,dtype=np.int32);rows=np.arange(self.height,dtype=np.int32)
            self._ok(self.h.changeColsCost(self.width,columns,cost))
            self._ok(self.h.changeColsBounds(self.width,columns,lower,upper))
            self._ok(self.h.changeRowsBounds(self.height,rows,row_lower,row_upper))
            self._ok(self.h.changeObjectiveOffset(offset))
            for position in np.flatnonzero(values!=self.previous_values):
                self._ok(self.h.changeCoeff(int(self.rows[position]),int(self.indices[position]),float(values[position])))
            self.stats['hot_starts']+=1
        self.previous_values=values
        self.stats['update_seconds']+=time.perf_counter()-started
        def verify():
            solution=np.asarray(self.h.getSolution().col_value)
            if getattr(s, 'dispatch_policy', '') == 'Daily commitment':
                activity = np.bincount(self.rows, weights=values*solution[self.indices], minlength=self.height)
                row_error = np.maximum(row_lower-activity, activity-row_upper)
                col_error = np.maximum(lower-solution, solution-upper)
                if np.max(row_error) > self.primal_tolerance or np.max(col_error) > self.primal_tolerance:
                    raise SolutionVerificationError(
                        'original LP residual exceeds immutable-schedule precision: '
                        f'row={np.max(row_error):.12g}, bound={np.max(col_error):.12g}, '
                        f'tolerance={self.primal_tolerance:.12g}')
            flows={name:solution[c[name]].copy() for name in DISPATCH_VARIABLES}

            try:
                calculated=physical_values(frame,flows,initial_soc,bess_mwh,power,history,s)
            except ValueError as error:
                raise SolutionVerificationError(str(error)) from error
            stored=solution[c['stored_charge']]
            matches=np.isclose(calculated,stored,atol=1e-6,rtol=1e-7)
            if not matches.all():
                i=int(np.flatnonzero(~matches)[0])
                raise SolutionVerificationError(
                    f'state-of-charge balance at {dates[i]}: solver={stored[i]:.12g}, '
                    f'flow-derived={calculated[i]:.12g}, residual={stored[i]-calculated[i]:.12g} MWh')
            return solution,flows
        solution,flows=self._solve_window(dates[0], verify)
        result=numerical_window(frame,flows,solution[c['stored_charge']],retained,peaks,s)
        result.objective_value=self.h.getObjectiveValue()
        return result
