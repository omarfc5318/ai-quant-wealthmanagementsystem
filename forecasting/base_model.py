"""
forecasting/base_model.py — Abstract base class for all return forecasters.

Every model in this package must implement:
    fit(X, y)          — train on feature matrix X and target vector y
    predict(X)         — return predicted values
    score(X, y)        — return dict with MSE and MAE
"""

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


class BaseForecaster(ABC):

    # Set by fit() in each subclass to record training columns
    _training_features: list[str] | None = None

    def _align_X(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Align X to the feature set the model was trained on.

        If X is missing columns, they are filled with 0.
        If X has extra columns, they are dropped.
        If training features are unknown, X is returned unchanged.
        """
        if self._training_features is None:
            return X
        missing = [c for c in self._training_features if c not in X.columns]
        if missing:
            X = X.copy()
            for c in missing:
                X[c] = 0.0
        return X[self._training_features]

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> "BaseForecaster":
        """Train the model. Returns self for chaining."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted values as a 1-D numpy array."""

    def score(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Evaluate on (X, y) and return:
            { 'mse': float, 'mae': float }
        """
        preds = self.predict(X)
        return {
            "mse": float(mean_squared_error(y, preds)),
            "mae": float(mean_absolute_error(y, preds)),
        }

    @property
    def name(self) -> str:
        return self.__class__.__name__
