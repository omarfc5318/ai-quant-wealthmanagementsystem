"""
forecasting/linear.py — Linear regression forecaster (baseline model).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from forecasting.base_model import BaseForecaster


class LinearForecaster(BaseForecaster):
    """
    Ridge regression with feature standardisation.
    Ridge is preferred over OLS to reduce sensitivity to correlated features.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self._scaler = StandardScaler()
        self._model = Ridge(alpha=alpha)
        self._is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearForecaster":
        self._training_features = list(X.columns)
        X_scaled = self._scaler.fit_transform(X)
        self._model.fit(X_scaled, y)
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before calling predict().")
        X_aligned = self._align_X(X)
        X_scaled = self._scaler.transform(X_aligned)
        return self._model.predict(X_scaled)

    @property
    def coef_(self):
        return dict(zip(self._model.feature_names_in_ if hasattr(self._model, "feature_names_in_") else [], self._model.coef_))
