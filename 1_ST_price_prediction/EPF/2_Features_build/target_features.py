from __future__ import annotations

import numpy as np
import pandas as pd

from EPF import variables

TARGET_TIME_FEATURE_NAMES = [
    "tgt_sin_hour",
    "tgt_cos_hour",
    "tgt_sin_dow",
    "tgt_cos_dow",
    "tgt_is_weekend",
    "tgt_is_evening",
    "tgt_is_daytime",
    "tgt_is_overnight",
]

def compute_target_time_feats(idx: pd.DatetimeIndex, h: int) -> np.ndarray:

    interval = variables.HORIZON_GRANULARITY_IN_MINUTES
    total_m = idx.hour * 60 + idx.minute + h * interval
    t_hr = (total_m % 1440) / 60.0
    t_dow = (idx.dayofweek + total_m // 1440) % 7
    return np.column_stack([
        np.sin(2 * np.pi * t_hr / 24.0),
        np.cos(2 * np.pi * t_hr / 24.0),
        np.sin(2 * np.pi * t_dow / 7.0),
        np.cos(2 * np.pi * t_dow / 7.0),
        (t_dow >= 5),
        ((t_hr >= 17.0) & (t_hr < 21.0)),
        ((t_hr >= 7.0) & (t_hr < 17.0)),
        ((t_hr < 7.0) | (t_hr >= 21.0)),
    ]).astype(np.float32)

def append_target_time_feats(X: pd.DataFrame, h: int) -> pd.DataFrame:

    extra = pd.DataFrame(
        compute_target_time_feats(X.index, h),
        index=X.index,
        columns=TARGET_TIME_FEATURE_NAMES,
    )
    return pd.concat([X.astype(np.float32), extra], axis=1)
