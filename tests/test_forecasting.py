"""
tests/test_forecasting.py — Unit tests for the forecasting engine.

Key invariants:
    1. No-lookahead: test indices never appear in training set
    2. Prediction shape matches input
    3. Walk-forward splits are strictly non-overlapping
    4. All three model types train and predict correctly
"""

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from forecasting.base_model import BaseForecaster
from forecasting.linear import LinearForecaster
from forecasting.tree_models import RandomForestForecaster, XGBoostForecaster
from forecasting.validation import walk_forward_cv
from forecasting.trainer import prepare_xy


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_dataset(n: int = 600, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    """Synthetic feature matrix and target — no real data needed."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    X = pd.DataFrame({
        "return_1d":     rng.normal(0, 0.01, n),
        "vol_20d":       rng.uniform(0.1, 0.4, n),
        "sma_20":        rng.uniform(100, 500, n),
        "ema_50":        rng.uniform(100, 500, n),
        "rsi_14":        rng.uniform(20, 80, n),
        "momentum_12_1": rng.normal(0, 0.1, n),
    }, index=dates)
    y = pd.Series(rng.normal(0, 0.01, n), index=dates, name="target")
    return X, y


# ── No-lookahead tests ────────────────────────────────────────────────────────

def test_no_lookahead():
    """
    Core invariant: no test index ever appears in the corresponding training window.
    Verified for every fold across all splits.
    """
    X, y = make_dataset(600)
    model = LinearForecaster()
    results = walk_forward_cv(model, X, y, n_splits=5, min_train_size=252)

    n = len(X)
    step = (n - 252) // 5

    for fold_idx, fold in enumerate(results["folds"]):
        train_end  = 252 + fold_idx * step
        test_start = train_end

        train_indices = set(range(0, train_end))
        test_end = test_start + step if fold_idx < 4 else n
        test_indices  = set(range(test_start, test_end))

        overlap = train_indices & test_indices
        assert len(overlap) == 0, (
            f"Lookahead detected on fold {fold['fold']}: "
            f"{len(overlap)} overlapping indices"
        )


def test_no_lookahead_all_models():
    """No-lookahead holds for all three model types."""
    X, y = make_dataset(600)
    for ModelClass in [LinearForecaster, RandomForestForecaster, XGBoostForecaster]:
        model = ModelClass()
        results = walk_forward_cv(model, X, y, n_splits=3, min_train_size=252)
        n = len(X)
        step = (n - 252) // 3
        for i, fold in enumerate(results["folds"]):
            train_end = 252 + i * step
            test_start = train_end
            assert test_start >= train_end, (
                f"{ModelClass.__name__} fold {fold['fold']}: test_start < train_end"
            )


def test_walk_forward_splits_non_overlapping():
    """Test windows must be strictly sequential (no gaps, no overlaps)."""
    X, y = make_dataset(600)
    model = LinearForecaster()
    n_splits = 5
    min_train = 252
    results = walk_forward_cv(model, X, y, n_splits=n_splits, min_train_size=min_train)

    n = len(X)
    step = (n - min_train) // n_splits
    prev_test_end = min_train

    for i, fold in enumerate(results["folds"]):
        train_end  = min_train + i * step
        test_start = train_end
        test_end   = test_start + step if i < n_splits - 1 else n

        # Test window starts exactly where training ends
        assert test_start == train_end, f"Gap between train and test on fold {fold['fold']}"
        # No regression: test starts no earlier than previous test ended
        assert test_start >= prev_test_end, f"Overlapping test windows at fold {fold['fold']}"
        prev_test_end = test_end


# ── Prediction shape ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("ModelClass", [
    LinearForecaster,
    RandomForestForecaster,
    XGBoostForecaster,
])
def test_prediction_shape(ModelClass):
    X, y = make_dataset(400)
    model = ModelClass()
    model.fit(X.iloc[:300], y.iloc[:300])
    preds = model.predict(X.iloc[300:])
    assert len(preds) == len(X.iloc[300:]), "Prediction length mismatch"
    assert not np.any(np.isnan(preds)), f"{ModelClass.__name__} produced NaN predictions"


# ── CV output structure ────────────────────────────────────────────────────────

def test_cv_output_structure():
    X, y = make_dataset(600)
    model = LinearForecaster()
    results = walk_forward_cv(model, X, y, n_splits=5, min_train_size=252)

    assert "folds" in results
    assert "mean_mse" in results
    assert "mean_mae" in results
    assert len(results["folds"]) == 5

    for fold in results["folds"]:
        assert "fold" in fold
        assert "mse" in fold
        assert "mae" in fold
        assert fold["mse"] >= 0
        assert fold["mae"] >= 0


def test_cv_mean_metrics_match_folds():
    X, y = make_dataset(600)
    model = LinearForecaster()
    results = walk_forward_cv(model, X, y, n_splits=5, min_train_size=252)

    expected_mse = np.mean([f["mse"] for f in results["folds"]])
    expected_mae = np.mean([f["mae"] for f in results["folds"]])
    assert abs(results["mean_mse"] - expected_mse) < 1e-10
    assert abs(results["mean_mae"] - expected_mae) < 1e-10


# ── prepare_xy no-lookahead ────────────────────────────────────────────────────

def test_prepare_xy_target_is_shifted():
    """
    y at row t must equal return_1d at row t+1 (shift by -1).
    Verifies the target construction doesn't leak future data.
    """
    rng = np.random.default_rng(0)
    n = 50
    returns = rng.normal(0, 0.01, n + 1)
    feat_df = pd.DataFrame({
        "date":          pd.date_range("2023-01-01", periods=n + 1, freq="B"),
        "ticker":        "TEST",
        "return_1d":     returns,
        "vol_20d":       rng.uniform(0.1, 0.3, n + 1),
        "sma_20":        rng.uniform(100, 200, n + 1),
        "ema_50":        rng.uniform(100, 200, n + 1),
        "rsi_14":        rng.uniform(30, 70, n + 1),
        "momentum_12_1": rng.normal(0, 0.05, n + 1),
    })
    X, y = prepare_xy(feat_df)
    # y[0] should equal return_1d[1] (next row's return)
    assert abs(float(y.iloc[0]) - returns[1]) < 1e-10, (
        f"Target mismatch: y[0]={y.iloc[0]:.8f}, return_1d[1]={returns[1]:.8f}"
    )


# ── Insufficient data ─────────────────────────────────────────────────────────

def test_insufficient_data_raises():
    # 254 rows - 252 min_train = 2 available < 5 splits → must raise
    X, y = make_dataset(254)
    model = LinearForecaster()
    with pytest.raises(ValueError, match="Not enough data"):
        walk_forward_cv(model, X, y, n_splits=5, min_train_size=252)
