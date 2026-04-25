from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


@dataclass
class MonitoringReport:
    mae: float
    rmse: float
    bias: float
    drift_score: float
    needs_retraining: bool


def evaluate_live_performance(y_true: pd.Series, y_pred: pd.Series, baseline_feature_mean: Dict[str, float], live_features: pd.DataFrame) -> MonitoringReport:
    errors = y_true.to_numpy() - y_pred.to_numpy()
    drift_values = []
    for column, baseline_mean in baseline_feature_mean.items():
        if column in live_features.columns:
            live_mean = float(pd.to_numeric(live_features[column], errors="coerce").mean())
            drift_values.append(abs(live_mean - baseline_mean) / (abs(baseline_mean) + 1e-8))

    drift_score = float(np.mean(drift_values)) if drift_values else 0.0
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    bias = float(np.mean(errors))
    return MonitoringReport(mae=mae, rmse=rmse, bias=bias, drift_score=drift_score, needs_retraining=drift_score > 0.25 or abs(bias) > mae)
