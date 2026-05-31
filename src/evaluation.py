"""Evaluation metrics for demand prediction and autoscaling quality."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute standard forecasting metrics."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    denom = np.maximum(np.asarray(y_true), 1.0)
    smape = float(np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + 1e-9)))
    return {"mae": mae, "rmse": rmse, "smape": smape, "r2": float(r2_score(y_true, y_pred))}


def autoscaling_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    safety_factor: float = 1.10,
    unit_capacity: float = 65.0,
) -> dict[str, float]:
    """Estimate operational autoscaling outcomes from demand predictions.

    The model converts predicted invocations into provisioned instances. It then
    estimates underprovisioning risk, overprovisioning waste, and a simple cost
    proxy. This is not a cloud billing model; it is a controlled research metric.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    provisioned_capacity = np.ceil(np.maximum(1, y_pred * safety_factor / unit_capacity)) * unit_capacity
    shortage = np.maximum(0, y_true - provisioned_capacity)
    excess = np.maximum(0, provisioned_capacity - y_true)
    cold_start_events = shortage / unit_capacity
    cost_proxy = provisioned_capacity / unit_capacity
    return {
        "underprovision_rate": float(np.mean(shortage > 0)),
        "mean_shortage": float(np.mean(shortage)),
        "mean_excess_capacity": float(np.mean(excess)),
        "cold_start_proxy": float(np.mean(cold_start_events)),
        "mean_capacity_units": float(np.mean(cost_proxy)),
    }


def combined_report(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | str]:
    """Combine forecasting and autoscaling metrics into one flat report."""
    report: dict[str, float | str] = {"method": name}
    report.update(regression_metrics(y_true, y_pred))
    report.update(autoscaling_metrics(y_true, y_pred))
    return report


def make_report_dataframe(reports: list[dict[str, float | str]]) -> pd.DataFrame:
    """Create an ordered metrics dataframe."""
    cols = [
        "method",
        "mae",
        "rmse",
        "smape",
        "r2",
        "underprovision_rate",
        "mean_shortage",
        "mean_excess_capacity",
        "cold_start_proxy",
        "mean_capacity_units",
    ]
    return pd.DataFrame(reports)[cols]
