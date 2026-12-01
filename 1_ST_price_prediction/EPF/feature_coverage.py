import re
import numpy as np

def coverage_selection(names, missing_fraction, has_valid, first_valid_pos,
                       index, latest_start):
    native = np.array([bool(re.fullmatch(r'(?:predispatch|pdpasa)_.+_h\d+', n)) for n in names])
    first_times = np.asarray(index)[first_valid_pos]
    too_late = first_times > np.datetime64(latest_start)

    drop = ~np.asarray(has_valid) | ((np.asarray(missing_fraction) > .5) | too_late) & ~native
    keep = np.flatnonzero(~drop)
    required_history = keep[~native[keep]]
    cutoff = int(np.max(np.asarray(first_valid_pos)[required_history])) if len(required_history) else 0
    return keep, cutoff
