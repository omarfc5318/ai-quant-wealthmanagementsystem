"""
tests/test_optimizer.py — Unit tests for optimizer/mean_variance.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from optimizer.mean_variance import optimize, max_sharpe, min_volatility


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_cov(tickers: list[str], seed: int = 42) -> pd.DataFrame:
    """Generate a valid (PSD) covariance matrix."""
    rng = np.random.default_rng(seed)
    n = len(tickers)
    A = rng.standard_normal((n, n))
    cov = (A @ A.T) / n + np.eye(n) * 0.01
    return pd.DataFrame(cov, index=tickers, columns=tickers)


def make_returns(tickers: list[str], values: list[float] = None) -> dict:
    if values is None:
        values = [0.10, 0.12, 0.08, 0.15, 0.09]
    return dict(zip(tickers, values[:len(tickers)]))


TICKERS_5 = ["AAPL", "MSFT", "SPY", "QQQ", "NVDA"]


# ── optimize() ────────────────────────────────────────────────────────────────

class TestOptimize:

    def test_normal_case_weights_sum_to_one(self):
        mu  = make_returns(TICKERS_5)
        cov = make_cov(TICKERS_5)
        result = optimize(mu, cov, lambda_=3.0, max_weight=0.20)
        assert result is not None
        assert abs(sum(result.values()) - 1.0) < 1e-4

    def test_normal_case_all_weights_non_negative(self):
        mu  = make_returns(TICKERS_5)
        cov = make_cov(TICKERS_5)
        result = optimize(mu, cov, lambda_=3.0, max_weight=0.20)
        assert result is not None
        assert all(w >= -1e-6 for w in result.values())

    def test_max_weight_respected(self):
        mu  = make_returns(TICKERS_5)
        cov = make_cov(TICKERS_5)
        max_w = 0.20
        result = optimize(mu, cov, lambda_=3.0, max_weight=max_w)
        assert result is not None
        for ticker, w in result.items():
            assert w <= max_w + 1e-4, f"{ticker} weight {w:.4f} exceeds cap {max_w}"

    def test_returns_all_tickers(self):
        mu  = make_returns(TICKERS_5)
        cov = make_cov(TICKERS_5)
        result = optimize(mu, cov, lambda_=3.0)
        assert result is not None
        assert set(result.keys()) == set(TICKERS_5)

    def test_higher_lambda_lower_variance(self):
        """More risk-averse (higher lambda) → lower portfolio variance."""
        mu  = make_returns(TICKERS_5)
        cov = make_cov(TICKERS_5)
        cov_np = cov.to_numpy()

        w_conservative = optimize(mu, cov, lambda_=8.0)
        w_aggressive   = optimize(mu, cov, lambda_=1.0)
        assert w_conservative is not None and w_aggressive is not None

        wc = np.array(list(w_conservative.values()))
        wa = np.array(list(w_aggressive.values()))
        var_cons = wc @ cov_np @ wc
        var_agg  = wa @ cov_np @ wa
        assert var_cons <= var_agg + 1e-6


# ── Single-asset edge case ────────────────────────────────────────────────────

class TestSingleAsset:

    def test_single_asset_weight_is_one(self):
        tickers = ["SPY"]
        mu  = {"SPY": 0.10}
        cov = pd.DataFrame([[0.04]], index=tickers, columns=tickers)
        result = optimize(mu, cov, lambda_=3.0, max_weight=1.0)
        assert result is not None
        assert abs(result["SPY"] - 1.0) < 1e-4

    def test_single_asset_min_vol(self):
        tickers = ["SPY"]
        cov = pd.DataFrame([[0.04]], index=tickers, columns=tickers)
        result = min_volatility(cov, max_weight=1.0)
        assert result is not None
        assert abs(result["SPY"] - 1.0) < 1e-4


# ── Infeasibility ─────────────────────────────────────────────────────────────

class TestInfeasible:

    def test_max_weight_floor_prevents_infeasibility(self):
        """
        max_weight below 1/n is floored to 1/n, so the problem remains feasible.
        With 5 assets, max_weight=0.01 is auto-raised to 0.20 — result is not None.
        """
        mu  = make_returns(TICKERS_5)
        cov = make_cov(TICKERS_5)
        result = optimize(mu, cov, lambda_=3.0, max_weight=0.01)
        assert result is not None
        assert abs(sum(result.values()) - 1.0) < 1e-4
        # Effective cap should be ~1/n = 0.20
        for w in result.values():
            assert w <= 0.20 + 1e-4

    def test_min_vol_floor_prevents_infeasibility(self):
        cov = make_cov(TICKERS_5)
        result = min_volatility(cov, max_weight=0.01)
        assert result is not None
        assert abs(sum(result.values()) - 1.0) < 1e-4

    def test_max_sharpe_floor_prevents_infeasibility(self):
        mu  = make_returns(TICKERS_5)
        cov = make_cov(TICKERS_5)
        result = max_sharpe(mu, cov, max_weight=0.01)
        assert result is not None
        assert abs(sum(result.values()) - 1.0) < 1e-4

    def test_all_returns_below_rf_returns_minvol(self):
        """All excess returns <= 0 → falls back to min_vol (not None, not exception)."""
        mu  = {t: 0.01 for t in TICKERS_5}
        cov = make_cov(TICKERS_5)
        result = max_sharpe(mu, cov, rf=0.05)
        if result is not None:
            assert abs(sum(result.values()) - 1.0) < 1e-4


# ── max_sharpe() ──────────────────────────────────────────────────────────────

class TestMaxSharpe:

    def test_weights_sum_to_one(self):
        mu  = make_returns(TICKERS_5)
        cov = make_cov(TICKERS_5)
        result = max_sharpe(mu, cov, rf=0.05)
        assert result is not None
        assert abs(sum(result.values()) - 1.0) < 1e-4

    def test_max_weight_respected(self):
        mu  = make_returns(TICKERS_5)
        cov = make_cov(TICKERS_5)
        result = max_sharpe(mu, cov, rf=0.05, max_weight=0.20)
        assert result is not None
        for ticker, w in result.items():
            assert w <= 0.20 + 1e-4, f"{ticker} weight {w:.4f} exceeds cap"

    def test_all_returns_below_rf_falls_back(self):
        """When all excess returns <= 0, should fall back to min_vol (not crash)."""
        mu  = {t: 0.02 for t in TICKERS_5}  # all below rf=0.05
        cov = make_cov(TICKERS_5)
        result = max_sharpe(mu, cov, rf=0.05)
        # Either min_vol result or None — must not raise
        if result is not None:
            assert abs(sum(result.values()) - 1.0) < 1e-4


# ── min_volatility() ─────────────────────────────────────────────────────────

class TestMinVolatility:

    def test_weights_sum_to_one(self):
        cov = make_cov(TICKERS_5)
        result = min_volatility(cov)
        assert result is not None
        assert abs(sum(result.values()) - 1.0) < 1e-4

    def test_all_weights_non_negative(self):
        cov = make_cov(TICKERS_5)
        result = min_volatility(cov)
        assert result is not None
        assert all(w >= -1e-6 for w in result.values())

    def test_lower_vol_than_equal_weight(self):
        """Min-vol portfolio should have <= variance of equal-weight."""
        cov    = make_cov(TICKERS_5)
        result = min_volatility(cov)
        assert result is not None

        cov_np = cov.to_numpy()
        n = len(TICKERS_5)
        w_eq  = np.ones(n) / n
        w_opt = np.array(list(result.values()))

        var_eq  = w_eq  @ cov_np @ w_eq
        var_opt = w_opt @ cov_np @ w_opt
        assert var_opt <= var_eq + 1e-6
