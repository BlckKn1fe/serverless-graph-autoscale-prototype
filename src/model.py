"""Improved graph-aware predictive autoscaling model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


class GraphAwarePredictiveScaler:
    """Lightweight graph-aware demand predictor.

    Instead of using PyTorch Geometric or another heavy framework, this prototype
    implements a compact graph-message-passing idea through engineered upstream
    demand and structural features, then trains a small scikit-learn ensemble.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = RandomForestRegressor(
            n_estimators=80,
            max_depth=12,
            min_samples_leaf=3,
            n_jobs=1,
            random_state=random_state,
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "GraphAwarePredictiveScaler":
        """Fit the graph-aware demand model."""
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict next-step invocations."""
        return np.maximum(0, self.model.predict(X))
