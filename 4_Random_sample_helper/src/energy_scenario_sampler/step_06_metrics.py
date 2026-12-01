from __future__ import annotations

import numpy as np
import pandas as pd

from .step_04_analysis import IntervalSamples

class MetricsCalculator:
    @staticmethod
    def calculate(
        samples_by_period: pd.DataFrame | IntervalSamples,
        reference: pd.Series,
        *,
        reference_label: str,
        include_summary: bool,
    ) -> pd.DataFrame:
        rows: list[dict[str, object]] = []
        for period in samples_by_period.columns:
            if period not in reference.index:
                continue
            target = reference.loc[period]
            distribution = samples_by_period[period]
            count_below = (distribution <= target).sum()
            count = distribution.count()
            percentile = count_below / count * 100 if count else np.nan
            standard_deviation = distribution.std()
            z_score = (
                (target - distribution.mean()) / standard_deviation
                if standard_deviation and not np.isnan(standard_deviation)
                else np.nan
            )
            rows.append(
                {
                    "Period": period,
                    reference_label: round(target, 2),
                    "number_of_values_below_x": round(count_below, 1),
                    "Percentile": round(percentile, 1),
                    "distribution.min()": round(distribution.min(), 2),
                    "distribution.mean()": round(distribution.mean(), 2),
                    "distribution.max()": round(distribution.max(), 2),
                    "Z_score": round(z_score, 2),
                }
            )
        result = pd.DataFrame(rows)
        if include_summary and not result.empty:
            result.loc[len(result)] = {
                "Period": "All periods",
                reference_label: round(result[reference_label].mean(), 2),
                "Percentile": round(result["Percentile"].mean(), 1),
                "Z_score": round(result["Z_score"].mean(), 2),
            }
        return result
