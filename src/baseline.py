"""Baseline reactive autoscaling model."""

from __future__ import annotations

import numpy as np
import pandas as pd


class ReactiveMovingAverageScaler:
    """Predict next demand from recent local invocation history only.

    This resembles a simple reactive cloud autoscaler: it ignores graph topology,
    provider metadata, and upstream demand propagation.
    """

    def __init__(self, lag_columns: tuple[str, ...] = ("inv_lag_1", "inv_lag_2", "inv_lag_3")):
        self.lag_columns = lag_columns

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ReactiveMovingAverageScaler":
        """The moving-average baseline has no learned parameters."""
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return row-wise moving-average forecasts."""
        available = [c for c in self.lag_columns if c in X.columns]
        if not available:
            raise ValueError("Expected at least one invocation lag column in X.")
        return X[available].mean(axis=1).to_numpy()
