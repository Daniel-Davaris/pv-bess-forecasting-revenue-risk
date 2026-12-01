import numpy as np
import pandas as pd

POLICIES = ("Legacy blocks", "Flexible", "Daily commitment")
DISPATCH_VARIABLES = ("pv2grid", "pv2battery", "grid2battery", "dischargeE", "curtailment")

def clock_delta(clock):
    return pd.to_timedelta(str(clock) + ":00")

def trading_start(date, clock="04:00"):
    date = pd.Timestamp(date)
    offset = clock_delta(clock)
    return (date - offset).normalize() + offset

def commitment_deadline(delivery_start, clock="12:30"):
    return pd.Timestamp(delivery_start).normalize() - pd.Timedelta(days=1) + clock_delta(clock)

def simulation_start(report_start, configuration):
    if (configuration.get("dispatch_policy") or "Legacy blocks") != "Daily commitment":
        return pd.Timestamp(report_start)

    block = trading_start(report_start, configuration.get("delivery_start_time") or "04:00")
    return commitment_deadline(block, configuration.get("commitment_time") or "12:30")

def operating_settings(record):
    policy = record.get('dispatch_policy') or 'Legacy blocks'
    if policy not in POLICIES:
        raise ValueError(f'Unknown dispatch policy: {policy}')
    result = dict(dispatch_policy=policy,
                  planning_horizon_hours=float(record.get('planning_horizon_hours') or 48),
                  replan_interval_minutes=int(record.get('replan_interval_minutes') or record.get('optimization_granularity_in_minutes') or 5),
                  commitment_time=record.get('commitment_time') or '12:30',
                  delivery_start_time=record.get('delivery_start_time') or '04:00',
                  forecast_run_directory=str(record.get('forecast_run_directory') or ''),
                  forecast_method=record.get('forecast_method') or 'value_signal')
    if policy == 'Legacy blocks':
        return result
    granularity = int(record['optimization_granularity_in_minutes'])
    horizon, replan = result['planning_horizon_hours'], result['replan_interval_minutes']
    if not np.isfinite(horizon) or not 0 < horizon <= 72 or (horizon * 60) % granularity:
        raise ValueError('Planning horizon must be positive, no more than 72 hours, and align with intervals.')
    if replan < granularity or replan % granularity or 1440 % replan or replan > horizon * 60:
        raise ValueError('Replanning must align with operating intervals, divide a day, and fit inside the planning horizon.')
    if record.get('prediction_signal_transform', 'Normal predicted value') != 'Normal predicted value':
        raise ValueError('Intraday policies require Normal predicted value; full-day binary signals are not causal.')
    if policy == 'Flexible':
        return result
    for name in ('commitment_time', 'delivery_start_time'):
        import re
        if not re.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d', result[name]):
            raise ValueError(f'{name} must use HH:MM.')
        if clock_delta(result[name]).total_seconds() / 60 % granularity:
            raise ValueError(f'{name} must align with the operating granularity.')
    lead = 24 + (clock_delta(result['delivery_start_time']) - clock_delta(result['commitment_time'])).total_seconds() / 3600
    if lead * 60 % replan:
        raise ValueError('Replanning must land on both the commitment deadline and delivery start.')
    if policy == 'Daily commitment' and horizon < lead + 24:
        raise ValueError(f'Planning horizon must cover the entire commitment block ({lead + 24:g} hours).')
    return result

def stride(settings):
    if settings.get("dispatch_policy", "Legacy blocks") != "Legacy blocks":
        return int(settings["replan_interval_minutes"] / settings["operation_granularity_in_minutes"])
    return int(settings["number_of_intervals_per_window"] -
               settings["optimization_avoid_edge_effect_total_hours"] * 60 / settings["operation_granularity_in_minutes"])

def report_offset(inputs):
    start = inputs["settings"].get("report_start")
    return int(inputs["dataset"]["Date"].searchsorted(pd.Timestamp(start))) if start else 0

class Commitments:
    def __init__(self, settings):
        self.settings = settings
        self.enabled = settings.get("dispatch_policy") == "Daily commitment"
        self.rows = {}

        self.stored_charge = {}

    def validate_execution(self, dates, origin):
        if not self.enabled:
            return
        origin = pd.Timestamp(origin)
        for date in pd.to_datetime(dates):
            deadline = commitment_deadline(trading_start(date, self.settings["delivery_start_time"]), self.settings["commitment_time"])
            report_start = pd.Timestamp(self.settings.get("report_start") or origin)
            if date >= report_start and deadline < origin and date not in self.rows:
                raise ValueError(f"Missing committed dispatch for {date}; initialize from its preceding commitment deadline {deadline}.")

    def can_execute(self, dates):
        dates = pd.DatetimeIndex(dates)
        if not self.enabled or not len(dates):
            return False
        self.validate_execution(dates, dates[0])
        is_deadline = dates[0] - dates[0].normalize() == clock_delta(self.settings['commitment_time'])
        return not is_deadline and all(date in self.rows for date in dates)

    def apply(self, model):
        if not self.enabled:
            return
        self.validate_execution(model.dataset_window_subset.Date.iloc[:model.retained_interval_count],
                                model.dataset_window_subset.Date.iloc[0])
        for i, date in enumerate(pd.to_datetime(model.dataset_window_subset.Date)):
            if date in self.rows:
                for name, amount in self.rows[date].items():
                    model.Lp += getattr(model, name)[i] == amount, f"Committed_{name}_{i}"
                if date in self.stored_charge:
                    model.Lp += model.stored_charge[i] == self.stored_charge[date], f"Committed_stored_charge_{i}"

    def capture(self, model):
        if not self.enabled:
            return []
        from pulp import value
        origin = pd.Timestamp(model.dataset_window_subset.Date.iloc[0])
        if origin - origin.normalize() != clock_delta(self.settings["commitment_time"]):
            return []
        start = origin.normalize() + pd.Timedelta(days=1) + clock_delta(self.settings["delivery_start_time"])
        stop = start + pd.Timedelta(days=1)
        captured = []
        for i, date in enumerate(pd.to_datetime(model.dataset_window_subset.Date)):
            if start <= date < stop:
                amounts = {name: float(value(getattr(model, name)[i]) or 0) for name in DISPATCH_VARIABLES}
                if not all(np.isfinite(list(amounts.values()))):
                    raise ValueError(f"Invalid committed dispatch at {date}")
                if date in self.rows:
                    raise ValueError(f"Attempt to overwrite committed dispatch at {date}")
                self.rows[date] = amounts
                stored = float(value(model.stored_charge[i]))
                if not np.isfinite(stored):
                    raise ValueError(f"Invalid committed state of charge at {date}")
                self.stored_charge[date] = stored
                captured.append({"committed_at": origin, "delivery_date": date,
                                 **amounts, "stored_charge": stored})
        return captured

    def discard_executed(self, next_origin):
        self.rows = {date: row for date, row in self.rows.items() if date >= next_origin}
        self.stored_charge = {date: stored for date, stored in self.stored_charge.items() if date >= next_origin}
