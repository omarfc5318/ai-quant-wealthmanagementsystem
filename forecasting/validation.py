"""
forecasting/validation.py — Walk-forward cross-validation with strict no-leakage guarantee.

Walk-forward CV (expanding window):
    Fold 1: train[0 : min_train_size],       test[min_train_size : min_train_size + step]
    Fold 2: train[0 : min_train_size+step],  test[min_train_size+step : min_train_size+2*step]
    ...
    Fold k: train[0 : split_k],              test[split_k : split_k + step]

No row from the test set ever appears in the training set.
"""

import copy

import numpy as np
import pandas as pd

from forecasting.base_model import BaseForecaster


def walk_forward_cv(
    model: BaseForecaster,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
    min_train_size: int = 252,
) -> dict:
    """
    Walk-forward (expanding-window) cross-validation.

    Args:
        model:          A BaseForecaster instance (will be deep-copied each fold).
        X:              Feature matrix, indexed by date (must be sorted).
        y:              Target series (next-period return), same index as X.
        n_splits:       Number of out-of-sample test folds.
        min_train_size: Minimum number of rows in the first training window (≥252 → 1 year).

    Returns:
        dict with keys:
            'folds'     — list of per-fold dicts: {fold, train_size, test_size, mse, mae}
            'mean_mse'  — average MSE across folds
            'mean_mae'  — average MAE across folds

    Raises:
        ValueError if dataset is too small for the requested splits.
        AssertionError if any leakage is detected.
    """
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    n = len(X)

    available = n - min_train_size
    if available < n_splits:
        raise ValueError(
            f"Not enough data for {n_splits} folds. "
            f"Need at least {min_train_size + n_splits} rows, got {n}."
        )

    step = available // n_splits
    fold_results = []

    for fold in range(n_splits):
        train_end = min_train_size + fold * step
        test_start = train_end
        test_end = test_start + step if fold < n_splits - 1 else n

        # ── No-leakage assertion ──────────────────────────────────────────────
        assert test_start > 0, "test_start must be > 0"
        assert train_end <= test_start, (
            f"Leakage detected on fold {fold}: "
            f"train_end={train_end} > test_start={test_start}"
        )
        assert test_start < test_end, f"Empty test set on fold {fold}"

        X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
        X_test,  y_test  = X.iloc[test_start:test_end], y.iloc[test_start:test_end]

        # Deep-copy so folds are independent
        fold_model = copy.deepcopy(model)
        fold_model.fit(X_train, y_train)
        metrics = fold_model.score(X_test, y_test)

        fold_results.append({
            "fold":       fold + 1,
            "train_size": train_end,
            "test_size":  test_end - test_start,
            "mse":        metrics["mse"],
            "mae":        metrics["mae"],
        })

    mean_mse = float(np.mean([f["mse"] for f in fold_results]))
    mean_mae = float(np.mean([f["mae"] for f in fold_results]))

    return {
        "folds":    fold_results,
        "mean_mse": mean_mse,
        "mean_mae": mean_mae,
    }
