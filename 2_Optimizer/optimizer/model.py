from concurrent.futures import CancelledError
from types import SimpleNamespace
import numpy as np
import pandas as pd
from pulp import *
from optimizer.execution import QuarterlyRevenueTotals
from optimizer.optimizer_inputs import select_optimization_case, select_price_vintage
from optimizer.dispatch_policy import Commitments, stride, report_offset, DISPATCH_VARIABLES
from optimizer.lgc import COMMON_LGC_BASIS, renewable_lgc_factors

def configure(runtime):
    global settings
    settings = SimpleNamespace(**runtime)

def post_process_window_logic(self):

    def compute_interval_assumed_revenue():

        interval_assumed_revenue = [0.0] * len(self.dataset_window_subset)
        interval_demand_charges = [0.0] * len(self.dataset_window_subset)
        stored_charge = [value(v) for v in self.stored_charge]
        date = [v for v in self.dataset_window_subset['Date']]

        for component_name, interval_exprs in self.objective_component_map.items():

            if component_name == "monthly_import_export_penalties":
                continue
            for i, expr in interval_exprs.items():
                if i is not None and 0 <= i < len(self.dataset_window_subset):
                    interval_assumed_revenue[i] += value(expr) or 0.0

        charges = {'Peak': settings.demand_charge_peak, 'Shoulder': settings.demand_charge_shoulder,
                   'Off-peak': settings.demand_charge_off_peak, 'Sun Soaker': settings.export_charge_sun_soaker}
        retained_months = sorted(set(self.window_year_month[:self.retained_interval_count]))
        for ym in retained_months:
            indices = [i for i in range(self.retained_interval_count) if self.window_year_month[i] == ym]
            penalty = 0.0
            for tou, rate in charges.items():
                selected = [i for i in indices if self.dataset_window_subset.ToU_label.iloc[i] == tou]
                previous = self.monthly_peak_state.get((ym, tou), 0.0)
                flows = [(value(self.pv2grid[i]) or 0) + (value(self.dischargeE[i]) or 0) * self.dataset_window_subset.hte2grid.iloc[i]
                         if tou == 'Sun Soaker' else (value(self.grid2battery[i]) or 0) for i in selected]
                penalty += (max([previous, *flows]) - previous) * rate * 60 / settings.operation_granularity_in_minutes
            interval_demand_charges[indices[0]] = -penalty
            if settings.optimize_with_duos:
                interval_assumed_revenue[indices[0]] -= penalty
        return interval_assumed_revenue, interval_demand_charges, stored_charge, date

    def compute_interval_actual_revenue(window_demand_charges):

        n = len(self.dataset_window_subset)
        actual_price = self.dataset_window_subset["Actual_price"].to_numpy() * settings.price_escalation_factor
        lgc = self.dataset_window_subset["LGC"].to_numpy()
        import_charge = self.dataset_window_subset["Import_charge"].to_numpy()
        hte2grid = self.dataset_window_subset["hte2grid"].to_numpy()
        generation = self.dataset_window_subset["Generation"].to_numpy()

        pv2grid_v = np.array([value(v) or 0.0 for v in self.pv2grid[:n]])
        pv2battery_v = np.array([value(v) or 0.0 for v in self.pv2battery[:n]])
        dischargeE_v = np.array([value(v) or 0.0 for v in self.dischargeE[:n]])
        grid2battery_v = np.array([value(v) or 0.0 for v in self.grid2battery[:n]])
        dischargeE_eff = dischargeE_v * hte2grid

        energy_revenue = (
            (pv2grid_v * settings.tlf_pv_injection + dischargeE_eff * settings.tlf_bess_injection) * actual_price
            - grid2battery_v * (actual_price * settings.tlf_bess_withdrawal + import_charge)
        )
        if settings.lgc_eligibility_basis == COMMON_LGC_BASIS:
            direct, stored = renewable_lgc_factors(settings.tlf_pv_injection,
                self.dataset_window_subset["hte_from_pv"].to_numpy(), hte2grid)
            lgc_eligible_volume = direct * pv2grid_v + stored * pv2battery_v
        elif settings.lgc_eligibility_basis == "Generation":
            lgc_eligible_volume = generation
        elif settings.lgc_eligibility_basis == "Renewable dispatched":
            lgc_eligible_volume = pv2grid_v + pv2battery_v
        elif settings.lgc_eligibility_basis == "Net export":
            lgc_eligible_volume = pv2grid_v + dischargeE_eff - grid2battery_v * settings.grid_import_penalty
        else:
            lgc_eligible_volume = (pv2grid_v + dischargeE_eff - grid2battery_v * settings.grid_import_penalty) * settings.tlf_pv_injection
        lgc_revenue = lgc_eligible_volume * lgc
        revenue_expression = energy_revenue + lgc_revenue

        duos_in_objective = np.array(window_demand_charges) if settings.optimize_with_duos else 0.0
        return revenue_expression + duos_in_objective, energy_revenue, lgc_revenue, pv2grid_v, pv2battery_v, grid2battery_v, dischargeE_eff

    interval_assumed_revenue, interval_demand_charges, interval_stored_charge, interval_date = compute_interval_assumed_revenue()
    interval_actual_revenue, interval_energy_revenue, interval_lgc_revenue, interval_pv2grid, interval_pv2battery, interval_grid2battery, interval_discharge_to_grid = compute_interval_actual_revenue(interval_demand_charges)

    optimization_interval_results = pd.DataFrame({
            "interval_date":interval_date,
            "interval_stored_charge": interval_stored_charge,
            "interval_assumed_revenue": interval_assumed_revenue,
            "interval_actual_revenue": interval_actual_revenue,
            "interval_energy_revenue": interval_energy_revenue,
            "interval_lgc_revenue": interval_lgc_revenue,
            "interval_duos_charges": -np.array(interval_demand_charges),
            "interval_pv2grid": interval_pv2grid,
            "interval_pv2battery": interval_pv2battery,
            "interval_grid2battery": interval_grid2battery,
            "interval_discharge_to_grid": interval_discharge_to_grid,
            "interval_grid_exports": interval_pv2grid + interval_discharge_to_grid,
            "interval_tou_label": self.dataset_window_subset["ToU_label"].to_numpy(),
        })

    return optimization_interval_results

def export_outut_to_csv(retained_outputs, price_col_indexer, bess_duration_h):
    totals = QuarterlyRevenueTotals()
    totals.add(retained_outputs)
    return totals.to_frame(price_col_indexer, bess_duration_h)

def _interval_constraint_A(Lp, gen, pv2grid, pv2battery, curtailment, i):

    Lp += pv2grid + pv2battery + curtailment == gen, f"Ballance_PV_output_{i}"

    return Lp

def _interval_constraint_B(Lp, pv2battery_eff, grid2battery_eff, dischargeE, previous_interval_mwh, stored_charge,i):

    Lp += previous_interval_mwh + (pv2battery_eff + grid2battery_eff) - dischargeE == stored_charge, f"Ballance_BESS_charge_{i}"

    return Lp

def _interval_constraint_C(Lp, pv2battery_eff, grid2battery_eff, dischargeE_eff, bess_energy_limit_per_interval_mw,i):

    Lp += pv2battery_eff + grid2battery_eff + dischargeE_eff <= bess_energy_limit_per_interval_mw, f"Restrict_BESS_by_BESS_capacity_{i}"

    return Lp

def _interval_constraint_D(Lp, stored_charge, bess_max_eff, chargeE, dischargeE, gen_exportable_now, pv2battery, gen_exportable,i):

    Lp += stored_charge <= bess_max_eff, f"Restrict_stored_charge_by_physcial_limit_{i}"

    Lp += chargeE <= bess_max_eff, f"Restrict_chargeE_by_physcial_limit_{i}"

    Lp += dischargeE <= bess_max_eff, f"Restrict_dischargeE_by_physcial_limit_{i}"

    return Lp

def _interval_constraint_E(Lp, pv2grid, dischargeE_eff, project_poi_export_limit_mwh_per_interval, grid2battery, project_poi_import_limit_mwh_per_interval,i):

    Lp += pv2grid + dischargeE_eff <= project_poi_export_limit_mwh_per_interval, f"Restrict_grid_exports_by_grid_capacity_{i}"

    Lp += grid2battery <= project_poi_import_limit_mwh_per_interval, f"Restrict_grid_imports_by_grid_capacity_{i}"

    return Lp

def _interval_constraint_F(Lp, charge_signal, discharge_signal, chargeE, dischargeE,i):

    if charge_signal == True:
        Lp += dischargeE == 0, f"Restrict_BESS_by_dischargeE_mutuality_{i}"

    if discharge_signal == True:
        Lp += chargeE == 0, f"Restrict_BESS_by_chargeE_mutuality_{i}"

    return Lp

def _interval_constraint_G(Lp, sun_soaker, grid2battery,i):

    if sun_soaker == True:
        Lp += grid2battery == 0,f"Restrict_importing_by_sunsoaker_{i}"

    return Lp

def _interval_constraint_H(Lp, tou_label, grid2battery, imports_max_peak, imports_max_shoulder, imports_max_offpeak, exports_max_sunsoaker, dischargeE_eff, pv2grid,i): 

        if tou_label == "Peak":
            Lp += grid2battery <= imports_max_peak, f"Restrict_onpeak_grid_imports_by_max_{i}"

        elif tou_label == "Shoulder":
            Lp += grid2battery <= imports_max_shoulder, f"Restrict_shoulder_grid_imports_by_max_{i}"

        elif tou_label == "Off-peak":
            Lp += grid2battery <= imports_max_offpeak, f"Restrict_peak_grid_imports_by_max_{i}"

        elif tou_label == "Sun Soaker":
            Lp += pv2grid + dischargeE_eff <= exports_max_sunsoaker, f"Restrict_sunsoaker_grid_exports_by_max_{i}"

        return Lp

def _window_constraint_A(Lp, window_cycle_budget, total_window_cycles, executed_lookback_cycles, retained_window_cycles):

    Lp += total_window_cycles <= window_cycle_budget, f"Restrict_BESS_by_cycle_limit"
    Lp += executed_lookback_cycles + retained_window_cycles <= window_cycle_budget, f"Restrict_rolling_BESS_by_cycle_limit"

    return Lp

def _interval_penalty_A(bess_capacity_remaining, charge_signal, trade_signal_penalty):

    if charge_signal:
        charge_signal_penalty = bess_capacity_remaining * trade_signal_penalty

        return charge_signal_penalty

def _interval_penalty_B(discharge_signal, trade_signal_penalty, stored_charge):

    if discharge_signal:
        discharge_signal_penalty = stored_charge * trade_signal_penalty

        return discharge_signal_penalty

def _interval_penalty_C(curtailment, curtailment_penalty):
    curtailed_energy_penalty = curtailment * curtailment_penalty

    return curtailed_energy_penalty

def _monthly_penalty_A(import_charge_peak, import_charge_shoulder, import_charge_off_peak, export_charge_sun_soaker, grid2battery_max_peak, grid2battery_max_shoulder, grid2battery_max_offpeak, export_max):

    interval_energy_to_mw = 60 / settings.operation_granularity_in_minutes
    demand_penalty = interval_energy_to_mw * ((import_charge_peak * grid2battery_max_peak) + (import_charge_shoulder * grid2battery_max_shoulder) + (import_charge_off_peak * grid2battery_max_offpeak) + (export_charge_sun_soaker * export_max))

    return demand_penalty

def _interval_expression(price, lgc_price, lgc_eligible_volume, grid2battery, pv2grid, dischargeE_eff, import_charge, charge_signal, discharge_signal, charge_signal_penalty, discharge_signal_penalty, curtailed_energy_penalty):

    objective_components = {
        "exporting_energy_revenue": (pv2grid * settings.tlf_pv_injection + dischargeE_eff * settings.tlf_bess_injection) * price,
        "lgc_revenue": lgc_eligible_volume * lgc_price,
        "importing_energy_cost": -(grid2battery * (price * settings.tlf_bess_withdrawal + import_charge)),
        "curtailed_energy_penalty": -curtailed_energy_penalty,
        "charge_signal_penalty": -charge_signal_penalty if charge_signal else 0,
        "discharge_signal_penalty": -discharge_signal_penalty if discharge_signal else 0,
    }

    interval_expression = lpSum(objective_components.values())

    return interval_expression, objective_components

def _objective(self):

    duos_penalty = lpSum(self.monthly_import_export_penalties) if settings.optimize_with_duos else 0
    self.Lp += lpSum(self.interval_objective_expressions) - duos_penalty, "Total_window_revenue"

    return self.Lp

def _interval_level_logic(self, i):

    generation = self.dataset_window_subset['Generation'].iloc[i]

    charge_signal = False
    discharge_signal = False
    charge_signal_penalty = 0
    discharge_signal_penalty = 0

    predicted_price = self.dataset_window_subset["Predicted_price"].iloc[i] * settings.price_escalation_factor

    if settings.prediction_signal_transform == 2:

        if settings.predicted_price_type == 2:
            predicted_price = 0.0
            charge_signal = (self.dataset_window_subset["BESS_instruction"][i]) == 1
            discharge_signal = (self.dataset_window_subset["BESS_instruction"][i]) == 2

        elif settings.predicted_price_type == 3:
            charge_signal = (self.dataset_window_subset["BESS_instruction"][i]) == 1
            discharge_signal = (self.dataset_window_subset["BESS_instruction"][i]) == 2

    lgc_price = self.dataset_window_subset["LGC"].iloc[i]
    import_charge = self.dataset_window_subset["Import_charge"][i]
    tou_label = self.dataset_window_subset["ToU_label"].iloc[i]
    gen_exportable = self.dataset_window_subset['Generation_exportable'][i]

    pv2grid = self.pv2grid[i]
    pv2battery = self.pv2battery[i]
    curtailment = self.curtailment[i]
    grid2battery = self.grid2battery[i]
    dischargeE = self.dischargeE[i]
    stored_charge = self.stored_charge[i]

    year_month = self.window_year_month[i] 

    chargeE = self.pv2battery[i] + self.grid2battery[i]
    pv2battery_eff = pv2battery * self.dataset_window_subset["hte_from_pv"].iloc[i]
    grid2battery_eff = grid2battery * self.dataset_window_subset["hte_from_grid"].iloc[i]
    dischargeE_eff = dischargeE * self.dataset_window_subset["hte2grid"].iloc[i]

    def _previous_interval():
        previous_window_ending_mwh = self.window_start_soc * self.bess_mwh
        previous_interval_mwh = previous_window_ending_mwh if i == 0 else self.stored_charge[i - 1]
        return previous_interval_mwh

    previous_interval_mwh = _previous_interval()

    bess_max_eff = self.bess_mwh * self.dataset_window_subset["bess_deg"].iloc[i]
    bess_capacity_remaining = bess_max_eff - self.stored_charge[i]

    gen_exportable_now = self.dataset_window_subset['Generation_exportable'][i] > 0
    sun_soaker = self.dataset_window_subset["ToU_label"].iloc[i] != "Sun Soaker"

    self.Lp = _interval_constraint_A(self.Lp, generation, pv2grid, pv2battery, curtailment, i)
    self.constraint_map[f"Ballance_PV_output_{i}"] = i

    self.Lp = _interval_constraint_B(self.Lp, pv2battery_eff, grid2battery_eff, dischargeE, previous_interval_mwh, stored_charge, i)
    self.constraint_map[f"Ballance_BESS_charge_{i}"] = i

    self.Lp = _interval_constraint_C(self.Lp, pv2battery_eff, grid2battery_eff, dischargeE_eff, self.bess_energy_limit_per_interval_mw, i)
    self.constraint_map[f"Restrict_BESS_by_BESS_capacity_{i}"] = i

    self.Lp = _interval_constraint_D(self.Lp, stored_charge, bess_max_eff, chargeE, dischargeE, gen_exportable_now, pv2battery, gen_exportable, i)
    self.constraint_map[f"Restrict_stored_charge_by_physcial_limit_{i}"] = i
    self.constraint_map[f"Restrict_chargeE_by_physcial_limit_{i}"] = i
    self.constraint_map[f"Restrict_dischargeE_by_physcial_limit_{i}"] = i

    self.Lp = _interval_constraint_E(self.Lp, pv2grid, dischargeE_eff, self.dataset_window_subset["project_poi_export_limit_mwh_per_interval"].iloc[i], grid2battery, self.dataset_window_subset["project_poi_import_limit_mwh_per_interval"].iloc[i], i)
    self.constraint_map[f"Restrict_grid_by_grid_capacity_{i}"] = i

    if settings.prediction_signal_transform == 2 and settings.predicted_price_type != 1:
        self.Lp = _interval_constraint_F(self.Lp, charge_signal, discharge_signal, chargeE, dischargeE, i)
        self.constraint_map[f"Restrict_BESS_by_dischargeE_mutuality_{i}"] = i
        self.constraint_map[f"Restrict_BESS_by_chargeE_mutuality_{i}"] = i

    self.Lp = _interval_constraint_H(self.Lp, tou_label, grid2battery, self.imports_max_peak[year_month], self.imports_max_shoulder[year_month], self.imports_max_offpeak[year_month], self.exports_max_sunsoaker[year_month], dischargeE_eff, pv2grid, i)
    self.constraint_map[f"Restrict_monthly_grid_max_{i}"] = i

    if settings.prediction_signal_transform == 2 and settings.predicted_price_type != 1:
        charge_signal_penalty = _interval_penalty_A(bess_capacity_remaining, charge_signal, settings.trade_signal_penalty)
        discharge_signal_penalty = _interval_penalty_B(discharge_signal, settings.trade_signal_penalty, stored_charge)

    curtailed_energy_penalty = _interval_penalty_C(curtailment, settings.curtailment_penalty)

    if settings.lgc_eligibility_basis == COMMON_LGC_BASIS:
        direct, stored = renewable_lgc_factors(settings.tlf_pv_injection,
            self.dataset_window_subset["hte_from_pv"].iloc[i], self.dataset_window_subset["hte2grid"].iloc[i])
        lgc_eligible_volume = direct * pv2grid + stored * pv2battery
    elif settings.lgc_eligibility_basis == "Generation":
        lgc_eligible_volume = generation
    elif settings.lgc_eligibility_basis == "Renewable dispatched":
        lgc_eligible_volume = pv2grid + pv2battery
    elif settings.lgc_eligibility_basis == "Net export":
        lgc_eligible_volume = pv2grid + dischargeE_eff - grid2battery * settings.grid_import_penalty
    else:
        lgc_eligible_volume = (pv2grid + dischargeE_eff - grid2battery * settings.grid_import_penalty) * settings.tlf_pv_injection

    interval_expression, interval_objective_components = _interval_expression(predicted_price, lgc_price, lgc_eligible_volume, grid2battery, pv2grid, dischargeE_eff, import_charge, charge_signal, discharge_signal, charge_signal_penalty, discharge_signal_penalty, curtailed_energy_penalty)
    for component_name, component_expr in interval_objective_components.items():
        self.objective_component_map.setdefault(component_name, {})[i] = component_expr
    self.interval_objective_expressions.append(interval_expression)

    return self

def _window_level_logic(self):
    if getattr(settings, 'dispatch_policy', 'Legacy blocks') != 'Legacy blocks':

        hours = getattr(settings, 'cycle_window_hours', 48)
        budget = settings.cycles_per_day * hours / 24
        dates = pd.to_datetime(self.dataset_window_subset.Date)
        cycles = [self.dischargeE[i] / (self.bess_mwh * self.dataset_window_subset.bess_deg.iloc[i])
                  for i in self.dataset_index_range]
        for i, date in enumerate(dates):
            cutoff = date - pd.Timedelta(hours=hours)
            first = dates.searchsorted(cutoff, side='right')
            executed = sum(amount for timestamp, amount in self.executed_cycle_history if timestamp > cutoff)
            self.Lp += executed + lpSum(cycles[first:i + 1]) <= budget, f'Rolling_cycles_{i}'
        return self
    total_window_cycles = lpSum([self.dischargeE[i] / (self.bess_mwh * self.dataset_window_subset["bess_deg"].iloc[i]) for i in self.dataset_index_range])
    retained_window_cycles = lpSum([self.dischargeE[i] / (self.bess_mwh * self.dataset_window_subset["bess_deg"].iloc[i]) for i in range(self.retained_interval_count)])
    self.Lp = _window_constraint_A(self.Lp, self.window_cycle_budget, total_window_cycles, self.executed_lookback_cycles, retained_window_cycles)

    return self

class Optimizer():

    def __init__(self, dataset_window_subset:pd.DataFrame, window_start_soc:float, dataset_index_range:range, bess_mwh, bess_energy_limit_per_interval_mw, retained_interval_count:int, monthly_peak_state:dict, executed_lookback_cycles:float, commitments=None, executed_cycle_history=None):
        self.dataset_window_subset = dataset_window_subset
        self.window_start_soc = window_start_soc
        self.dataset_index_range = dataset_index_range
        self.interval_objective_expressions = []
        self.monthly_import_export_penalties = []
        self.objective_component_map = {}
        self.constraint_map = {}
        self.retained_interval_count = retained_interval_count
        self.monthly_peak_state = monthly_peak_state
        self.executed_lookback_cycles = executed_lookback_cycles
        self.executed_cycle_history = executed_cycle_history or []
        self.commitments = commitments

        self.bess_mwh = bess_mwh
        self.bess_energy_limit_per_interval_mw = bess_energy_limit_per_interval_mw

        self.window_months, self.window_year_month = self._calculate_years_months()
        self.window_cycle_budget = self._calculate_cycle_budget(settings.number_of_intervals_per_window)
        self._main_loop()

    def _calculate_years_months(self):
        window_dates = pd.to_datetime(self.dataset_window_subset["Date"])
        window_year_month = list(zip(window_dates.dt.year.to_numpy(), window_dates.dt.month.to_numpy()))
        window_months = sorted(set(window_year_month))
        return window_months, window_year_month

    def _calculate_cycle_budget(self, interval_count):
        periods_per_day = 24 * (60 / settings.operation_granularity_in_minutes)
        days_in_window = interval_count / periods_per_day
        return settings.cycles_per_day * days_in_window

    def _main_loop(self):

        self.Lp = LpProblem("Optimization", LpMaximize)

        self.stored_charge = [LpVariable(f"stored_charge_{i}", lowBound=0) for i in self.dataset_index_range]
        self.pv2grid = [LpVariable(f"pv2grid_{i}", lowBound=0) for i in self.dataset_index_range]
        self.pv2battery = [LpVariable(f"pv2battery_{i}", lowBound=0) for i in self.dataset_index_range]
        self.curtailment = [LpVariable(f"curtailment_{i}", lowBound=0) for i in self.dataset_index_range]
        self.dischargeE = [LpVariable(f"dischargeE_{i}", lowBound=0) for i in self.dataset_index_range]
        self.grid2battery = [LpVariable(f"grid2battery_{i}", lowBound=0, upBound=self.dataset_window_subset["project_poi_import_limit_mwh_per_interval"].iloc[i],) for i in self.dataset_index_range]
        previous_peak = lambda ym, kind: float(self.monthly_peak_state.get((ym, kind), 0.0))
        self.imports_max_peak = {ym: LpVariable(f"imports_max_peak_{ym[0]}_{ym[1]:02d}", lowBound=previous_peak(ym, "Peak")) for ym in self.window_months}
        self.imports_max_shoulder = {ym: LpVariable(f"imports_max_shoulder_{ym[0]}_{ym[1]:02d}", lowBound=previous_peak(ym, "Shoulder")) for ym in self.window_months}
        self.imports_max_offpeak = {ym: LpVariable(f"imports_max_offpeak_{ym[0]}_{ym[1]:02d}", lowBound=previous_peak(ym, "Off-peak")) for ym in self.window_months}
        self.exports_max_sunsoaker = {ym: LpVariable(f"exports_max_sunsoaker_{ym[0]}_{ym[1]:02d}", lowBound=previous_peak(ym, "Sun Soaker")) for ym in self.window_months}

        for ym in self.window_months:

            total_monthly_penalty = _monthly_penalty_A(settings.demand_charge_peak,settings.demand_charge_shoulder,settings.demand_charge_off_peak,settings.export_charge_sun_soaker,self.imports_max_peak[ym],self.imports_max_shoulder[ym],self.imports_max_offpeak[ym],self.exports_max_sunsoaker[ym])
            previous_monthly_penalty = _monthly_penalty_A(settings.demand_charge_peak,settings.demand_charge_shoulder,settings.demand_charge_off_peak,settings.export_charge_sun_soaker,previous_peak(ym, "Peak"),previous_peak(ym, "Shoulder"),previous_peak(ym, "Off-peak"),previous_peak(ym, "Sun Soaker"))
            monthly_import_export_penalty = total_monthly_penalty - previous_monthly_penalty
            self.monthly_import_export_penalties.append(monthly_import_export_penalty)
            first_interval_of_month = self.window_year_month.index(ym)
            self.objective_component_map.setdefault("monthly_import_export_penalties", {})[first_interval_of_month] = -monthly_import_export_penalty

        for i in self.dataset_index_range:
            _interval_level_logic(self, i)

        _window_level_logic(self)
        if self.commitments is not None:
            self.commitments.apply(self)

        self.Lp = _objective(self)

        from optimizer.precise_cbc import PreciseCBC
        solver = PreciseCBC if getattr(settings, 'dispatch_policy', '') == 'Daily commitment' else PULP_CBC_CMD
        self.model = self.Lp.solve(solver(
            msg=False, threads=1,
            timeLimit=getattr(settings, "solver_time_limit_seconds", 300),
        ))
        if self.Lp.status != LpStatusOptimal:
            origin = self.dataset_window_subset["Date"].iloc[0]
            raise RuntimeError(
                f"CBC did not solve window {origin} to optimality: "
                f"{LpStatus[self.Lp.status]}. Check the inputs or solver time limit."
            )

def create_optimisation(inputs, item=None, progress_callback=None, stop_event=None, interval_callback=None, commitment_callback=None, dispatch_callback=None, diagnostics_callback=None):

    _, bess_mwh, bess_energy_limit_per_interval_mw, scenario_label, bess_row, price_column = select_optimization_case(inputs, item, start=0, stop=0)
    dataset = inputs["dataset"]  

    length_of_window_minus_lookahead = stride(vars(settings))
    commitments = Commitments(vars(settings))
    from optimizer.rolling_lp import PersistentDispatchLP, execute_committed
    persistent = (PersistentDispatchLP(settings) if getattr(settings, 'dispatch_policy', '') in ('Flexible', 'Daily commitment')
                  and getattr(settings, 'use_persistent_lp', True) else None)
    direct_execution = getattr(settings, 'execute_locked_schedule_directly', True)
    diagnostics = dict(simulation_updates=0, lp_solves=0, committed_updates=0,
                       solver_backend='persistent HiGHS' if persistent is not None else 'CBC')
    output_offset = report_offset(inputs)

    if length_of_window_minus_lookahead <= 0:
        raise ValueError("The optimization window must be longer than its lookahead.")
    quarterly_totals = QuarterlyRevenueTotals()
    monthly_peak_state = {}
    executed_cycle_history = []
    window_start_soc = settings.start_soc
    window_interval_stride = length_of_window_minus_lookahead

    for i, start_interval in enumerate(range(0, len(dataset), window_interval_stride)):

        retained_count = min(window_interval_stride, len(dataset)-start_interval)
        direct = direct_execution and commitments.can_execute(dataset.Date.iloc[start_interval:start_interval+retained_count])
        stop_interval = min(start_interval + (retained_count if direct else settings.number_of_intervals_per_window), len(dataset))
        if stop_event is not None and stop_event.is_set():
            raise CancelledError("Optimization stopped before the next window.")
        if progress_callback is not None:
            progress_callback(advance=0, detail=f"{scenario_label}: update {i + 1} ({'execute commitment' if direct else 'solve LP'}), {dataset['Date'].iloc[start_interval]}")
        dataset_window_subset, *_ = select_optimization_case(inputs, item, start=start_interval, stop=stop_interval)

        if inputs.get("price_vintages") is not None:
            dataset_window_subset["Predicted_price"] = select_price_vintage(inputs, price_column, dataset_window_subset["Date"])
        dataset_index_range = range(len(dataset_window_subset))
        retained_interval_count = min(length_of_window_minus_lookahead, len(dataset_window_subset))

        window_origin = pd.Timestamp(dataset_window_subset["Date"].iloc[0])
        retained_hours = retained_interval_count * settings.operation_granularity_in_minutes / 60
        total_window_hours = settings.number_of_intervals_per_window * settings.operation_granularity_in_minutes / 60
        history_hours = (getattr(settings, 'cycle_window_hours', 48)
                         if getattr(settings, 'dispatch_policy', 'Legacy blocks') != 'Legacy blocks'
                         else max(total_window_hours - retained_hours, 0))
        lookback_start = window_origin - pd.Timedelta(hours=history_hours)
        executed_cycle_history = [(date, cycles) for date, cycles in executed_cycle_history if date >= lookback_start]
        executed_lookback_cycles = sum(cycles for _, cycles in executed_cycle_history)

        try:
            if direct:
                Optimization = execute_committed(dataset_window_subset, commitments, window_start_soc,
                    bess_mwh, bess_energy_limit_per_interval_mw, executed_cycle_history, monthly_peak_state, settings)
                diagnostics['committed_updates'] += 1
            elif persistent is not None:
                Optimization = persistent.solve(dataset_window_subset, window_start_soc, bess_mwh,
                    bess_energy_limit_per_interval_mw, retained_interval_count, monthly_peak_state,
                    executed_cycle_history, commitments)
                diagnostics['lp_solves'] += 1
            else:
                Optimization = Optimizer(dataset_window_subset=dataset_window_subset, window_start_soc=window_start_soc, dataset_index_range=dataset_index_range, bess_mwh=bess_mwh, bess_energy_limit_per_interval_mw=bess_energy_limit_per_interval_mw, retained_interval_count=retained_interval_count, monthly_peak_state=monthly_peak_state, executed_lookback_cycles=executed_lookback_cycles, commitments=commitments, executed_cycle_history=executed_cycle_history)
                diagnostics['lp_solves'] += 1
        except Exception as error:
            from optimizer.solver_diagnostics import save_failed_window
            snapshot = save_failed_window(dataset_window_subset, window_start_soc, bess_mwh,
                bess_energy_limit_per_interval_mw, retained_interval_count, monthly_peak_state,
                executed_cycle_history, commitments, vars(settings), scenario_label, error)
            raise RuntimeError(f'{error} Exact failed-window inputs and state: {snapshot}') from error
        diagnostics['simulation_updates'] += 1
        captured = commitments.capture(Optimization) if not direct else []
        if captured and commitment_callback is not None:
            commitment_callback(pd.DataFrame(captured))

        optimization_output = post_process_window_logic(Optimization)

        optimization_output["Window"] = i

        retained_optimization_output = optimization_output.iloc[:retained_interval_count].copy()
        executed_cycle_history.extend(
            (pd.Timestamp(dataset_window_subset["Date"].iloc[j]), value(Optimization.dischargeE[j]) / (bess_mwh * dataset_window_subset["bess_deg"].iloc[j]))
            for j in range(retained_interval_count)
        )
        last_retained_stored_charge_mwh = retained_optimization_output["interval_stored_charge"].iloc[-1]
        window_start_soc = last_retained_stored_charge_mwh / bess_mwh

        retained_dates = pd.to_datetime(retained_optimization_output["interval_date"])
        retained_year_month = list(zip(retained_dates.dt.year, retained_dates.dt.month))
        for ym in sorted(set(retained_year_month)):
            month_mask = np.array([value == ym for value in retained_year_month])
            month_output = retained_optimization_output.loc[month_mask]
            for tou in ("Peak", "Shoulder", "Off-peak"):
                values = month_output.loc[month_output["interval_tou_label"] == tou, "interval_grid2battery"]
                if not values.empty:
                    monthly_peak_state[(ym, tou)] = max(monthly_peak_state.get((ym, tou), 0.0), float(values.max()))
            values = month_output.loc[month_output["interval_tou_label"] == "Sun Soaker", "interval_grid_exports"]
            if not values.empty:
                monthly_peak_state[(ym, "Sun Soaker")] = max(monthly_peak_state.get((ym, "Sun Soaker"), 0.0), float(values.max()))

        skip = max(0, output_offset - start_interval)
        reported = retained_optimization_output.iloc[skip:]
        if len(reported):
            quarterly_totals.add(reported)
            if interval_callback is not None:
                interval_callback(start_interval + skip - output_offset, reported)
        if dispatch_callback is not None:
            dispatch = pd.DataFrame({name: [value(var) for var in getattr(Optimization, name)[:retained_interval_count]]
                                     for name in DISPATCH_VARIABLES})
            dispatch.insert(0, 'delivery_date', dataset_window_subset.Date.iloc[:retained_interval_count].to_numpy())
            dispatch['stored_charge'] = [value(var) for var in Optimization.stored_charge[:retained_interval_count]]
            dispatch['reported'] = np.arange(start_interval, start_interval + retained_interval_count) >= output_offset
            dispatch_callback(dispatch)
        commitments.discard_executed(window_origin + pd.Timedelta(minutes=retained_interval_count * settings.operation_granularity_in_minutes))

        last_month = retained_year_month[-1]
        monthly_peak_state = {key: peak for key, peak in monthly_peak_state.items() if key[0] >= last_month}

        del Optimization, optimization_output, retained_optimization_output

        if progress_callback is not None:
            progress_callback()

    if persistent is not None:
        diagnostics.update(persistent.stats)
    if diagnostics_callback is not None:
        diagnostics_callback(diagnostics)
    return quarterly_totals.to_frame(scenario_label, bess_row["BESS_Duration_h"])

