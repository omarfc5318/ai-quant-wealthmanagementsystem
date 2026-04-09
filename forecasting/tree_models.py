"""
forecasting/tree_models.py — Random Forest and XGBoost forecasters.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from forecasting.base_model import BaseForecaster


class RandomForestForecaster(BaseForecaster):
    """Random Forest regressor. No scaling needed for tree models."""

    def __init__(self, n_estimators: int = 200, max_depth: int = 5, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self._model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,
        )
        self._is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestForecaster":
        self._training_features = list(X.columns)
        self._feature_names = list(X.columns)
        self._model.fit(X, y)
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before calling predict().")
        return self._model.predict(self._align_X(X))

    @property
    def feature_importances_(self) -> dict:
        return dict(zip(self._feature_names, self._model.feature_importances_))


class XGBoostForecaster(BaseForecaster):
    """XGBoost regressor — typically strongest out-of-sample on tabular financial data."""

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 4,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.random_state = random_state
        self._model = XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            random_state=random_state,
            verbosity=0,
            n_jobs=-1,
        )
        self._is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "XGBoostForecaster":
        self._training_features = list(X.columns)
        self._feature_names = list(X.columns)
        self._model.fit(X, y, verbose=False)
        self._is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Model must be fitted before calling predict().")
        return self._model.predict(self._align_X(X))

    @property
    def feature_importances_(self) -> dict:
        return dict(zip(self._feature_names, self._model.feature_importances_))
