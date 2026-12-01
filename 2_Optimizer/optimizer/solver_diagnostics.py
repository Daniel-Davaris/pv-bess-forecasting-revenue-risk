import json
from pathlib import Path
import tempfile

import pandas as pd

def save_failed_window(frame, initial_soc, capacity, power, retained, peaks,
                       history, commitments, settings, scenario, error):
    directory = Path(settings.get('solver_diagnostics_directory') or
                     Path(__file__).resolve().parents[1] / 'diagnostics' / 'solver_failures')
    directory.mkdir(parents=True, exist_ok=True)
    origin = pd.Timestamp(frame.Date.iloc[0])
    target = Path(tempfile.mkdtemp(prefix=f'window-{origin:%Y%m%dT%H%M%S}-', dir=directory))
    frame.to_parquet(target / 'inputs.parquet', index=False)
    state = dict(scenario=scenario, origin=origin.isoformat(), initial_soc=float(initial_soc),
                 capacity_mwh=float(capacity), power_mwh_per_interval=float(power),
                 retained_intervals=int(retained), settings=settings,
                 monthly_peaks=[dict(year=ym[0], month=ym[1], label=label, value=float(v))
                                for (ym, label), v in peaks.items()],
                 cycle_history=[(pd.Timestamp(d).isoformat(), float(v)) for d, v in history],
                 commitments={pd.Timestamp(d).isoformat(): {k: float(v) for k, v in flows.items()}
                              for d, flows in commitments.rows.items()},
                 committed_stored_charge={pd.Timestamp(d).isoformat(): float(v)
                                          for d, v in commitments.stored_charge.items()},
                 error=repr(error))
    (target / 'state.json').write_text(json.dumps(state, indent=2, default=str) + '\n')
    return target
