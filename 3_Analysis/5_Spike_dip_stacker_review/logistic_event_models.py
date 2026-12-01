from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

def design(x, level):
    boundary = x[f"threshold_{level}"].to_numpy().clip(1)
    names = ["aemo_price", "base_l1", "base_l2", "spike_mae", "spike_q90",
             "observed_previous", "observed_max_3h", "observed_mean_24h", "observed_max_24h",
             "previous_day", "previous_week"]
    columns = {name: np.arcsinh(x[name].to_numpy() / boundary) for name in names}
    columns.update(spike_logit=x.spike_logit.to_numpy(), dip_logit=x.dip_logit.to_numpy(),
                   aemo_missing=x.aemo_missing.to_numpy(), lead=x.lead_hours.to_numpy() / 48,
                   hour_sin=x.tgt_sin_hour.to_numpy(), hour_cos=x.tgt_cos_hour.to_numpy(),
                   weekend=x.tgt_is_weekend.to_numpy())

    columns["aemo_lead"] = columns["aemo_price"] * columns["lead"]
    return np.nan_to_num(np.column_stack(list(columns.values())), nan=0., posinf=20., neginf=-20.)

@dataclass
class LogisticGate:
    model: object
    level: str

    def predict_proba(self, x, **kwargs):
        with threadpool_limits(limits=4, user_api="blas"):
            return self.model.predict_proba(design(x, self.level))

def fit_gate(x, y, thresholds, mask, dates):
    models = []
    for j, level in enumerate(["low", "medium", "high"]):
        truth = y > thresholds[:, j]
        count = int(truth[mask].sum())
        if count == 0 or count == mask.sum():
            models.append(float((count + 1) / (mask.sum() + 2)))
            continue
        xx = design(x.loc[mask], level)
        age = (dates[mask].max() - dates[mask]).total_seconds().to_numpy() / 86400
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=300, solver="lbfgs"))
        with threadpool_limits(limits=4, user_api="blas"):
            model.fit(xx, truth[mask], logisticregression__sample_weight=np.exp2(-age / 365))
        models.append(LogisticGate(model, level))
    return models
