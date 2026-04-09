"""
tests/conftest.py — Shared pytest fixtures for the full AQWMS test suite.

Fixtures:
    small_prices_df   — Wide (date × ticker) adj_close DataFrame, 500 rows, 3 tickers
    long_prices_df    — Long-format version of the same data
    sample_profile    — Moderate UserProfile instance
    sample_weights    — Dict of 3 equal weights
    sample_returns    — pd.Series of 500 daily returns
    sample_cov        — 3×3 PSD covariance DataFrame
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Price data ────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def tickers():
    return ["SPY", "AAPL", "MSFT"]


@pytest.fixture(scope="session")
def small_prices_df(tickers):
    """
    Wide DataFrame: date index × ticker columns of adj_close.
    Simulates 500 trading days with realistic GBM price paths.
    """
    rng   = np.random.default_rng(42)
    n     = 500
    dates = pd.bdate_range("2020-01-02", periods=n)

    prices = {}
    starts = {"SPY": 300.0, "AAPL": 130.0, "MSFT": 220.0}
    for t in tickers:
        log_rets = rng.normal(0.0003, 0.012, n)
        prices[t] = starts[t] * np.exp(np.cumsum(log_rets))

    return pd.DataFrame(prices, index=dates)


@pytest.fixture(scope="session")
def long_prices_df(small_prices_df, tickers):
    """Long-format prices DataFrame with columns [date, ticker, adj_close]."""
    frames = []
    for t in tickers:
        df = pd.DataFrame({
            "date":      small_prices_df.index,
            "ticker":    t,
            "adj_close": small_prices_df[t].values,
        })
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ── User profile ──────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def sample_profile():
    from profiler.risk import UserProfile
    return UserProfile(
        age=35,
        income=100_000,
        horizon=15,
        goal="balanced",
        risk_tolerance=5,
    )


# ── Weights and returns ───────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def sample_weights(tickers):
    n = len(tickers)
    return {t: 1.0 / n for t in tickers}


@pytest.fixture(scope="session")
def sample_returns(small_prices_df):
    """pd.Series of daily portfolio returns (equal-weight of all tickers)."""
    return small_prices_df.pct_change().dropna().mean(axis=1)


@pytest.fixture(scope="session")
def sample_cov(small_prices_df):
    """Annualised 3×3 covariance DataFrame."""
    return small_prices_df.pct_change().dropna().cov() * 252


# ── Weights schedule ──────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def weights_schedule(small_prices_df, sample_weights):
    """Monthly rebalancing schedule mapping first-of-month dates → equal weights."""
    from backtesting.rebalancer import CalendarRebalancer
    rb = CalendarRebalancer("monthly")
    dates = rb.get_dates(small_prices_df)
    return {d: sample_weights for d in dates}
