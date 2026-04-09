"""
risk/metrics.py — Portfolio risk metrics.

All return-based functions expect a pd.Series of daily returns (not prices).
Negative outputs (max_drawdown, VaR, CVaR) follow the convention of expressing
losses as negative numbers so they sort naturally (worse = more negative).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

TRADING_DAYS = 252


# ── Core metrics ──────────────────────────────────────────────────────────────

def annualized_volatility(returns: pd.Series) -> float:
    """
    Annualised standard deviation of daily returns.

    Args:
        returns: pd.Series of daily returns (e.g. log or pct).

    Returns:
        Annualised volatility as a positive float.
    """
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, rf: float = 0.05) -> float:
    """
    Annualised Sharpe ratio.

    Args:
        returns: pd.Series of daily returns.
        rf:      Annual risk-free rate (default 5%).

    Returns:
        Sharpe ratio (can be negative if strategy underperforms rf).
    """
    daily_rf    = rf / TRADING_DAYS
    excess      = returns - daily_rf
    annual_ret  = excess.mean() * TRADING_DAYS
    annual_vol  = returns.std() * np.sqrt(TRADING_DAYS)
    if annual_vol == 0:
        return 0.0
    return float(annual_ret / annual_vol)


def sortino_ratio(returns: pd.Series, rf: float = 0.05) -> float:
    """
    Annualised Sortino ratio (penalises only downside deviation).

    Args:
        returns: pd.Series of daily returns.
        rf:      Annual risk-free rate.

    Returns:
        Sortino ratio.
    """
    daily_rf     = rf / TRADING_DAYS
    excess       = returns - daily_rf
    downside     = excess[excess < 0]
    downside_vol = downside.std() * np.sqrt(TRADING_DAYS)
    annual_ret   = excess.mean() * TRADING_DAYS
    if downside_vol == 0:
        return 0.0
    return float(annual_ret / downside_vol)


def max_drawdown(portfolio_values: pd.Series) -> float:
    """
    Maximum peak-to-trough drawdown.

    Args:
        portfolio_values: pd.Series of portfolio NAV / cumulative value (not returns).

    Returns:
        Maximum drawdown as a negative float (e.g. -0.34 means -34%).
    """
    roll_max = portfolio_values.cummax()
    drawdown = (portfolio_values - roll_max) / roll_max
    return float(drawdown.min())


def cagr(portfolio_values: pd.Series) -> float:
    """
    Compound Annual Growth Rate.

    Args:
        portfolio_values: pd.Series of portfolio NAV indexed by date.

    Returns:
        CAGR as a float (e.g. 0.12 = 12% per year).
    """
    n_days  = len(portfolio_values)
    n_years = n_days / TRADING_DAYS
    if n_years == 0 or portfolio_values.iloc[0] == 0:
        return 0.0
    total_return = portfolio_values.iloc[-1] / portfolio_values.iloc[0]
    return float(total_return ** (1 / n_years) - 1)


def var_parametric(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Parametric Value-at-Risk (Gaussian assumption).

    Assumes returns are normally distributed. Faster than historical VaR
    but underestimates tail risk for fat-tailed distributions.

    Args:
        returns:    pd.Series of daily returns.
        confidence: Confidence level (default 0.95 → 5% tail).

    Returns:
        Daily VaR as a negative float (e.g. -0.02 = 2% loss at 95% confidence).
    """
    mu  = returns.mean()
    sig = returns.std()
    z   = stats.norm.ppf(1 - confidence)
    return float(mu + z * sig)


def var_historical(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Historical (empirical) Value-at-Risk.

    Args:
        returns:    pd.Series of daily returns.
        confidence: Confidence level.

    Returns:
        Daily VaR as a negative float.
    """
    return float(np.percentile(returns, (1 - confidence) * 100))


def cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """
    Conditional Value-at-Risk (Expected Shortfall).

    Average return in the worst (1 - confidence) fraction of days.

    Args:
        returns:    pd.Series of daily returns.
        confidence: Confidence level (default 0.95).

    Returns:
        CVaR as a negative float (always ≤ VaR).
    """
    threshold = var_historical(returns, confidence)
    tail      = returns[returns <= threshold]
    if tail.empty:
        return threshold
    return float(tail.mean())


def win_rate(returns: pd.Series) -> float:
    """Fraction of days with positive return."""
    return float((returns > 0).mean())


# ── Full report ───────────────────────────────────────────────────────────────

def full_risk_report(
    returns: pd.Series,
    portfolio_values: pd.Series | None = None,
    rf: float = 0.05,
) -> dict:
    """
    Compute all risk metrics in one call.

    Args:
        returns:          pd.Series of daily returns.
        portfolio_values: pd.Series of NAV (optional; derived from returns if None).
        rf:               Annual risk-free rate.

    Returns:
        dict of metric name → value.
    """
    if portfolio_values is None:
        portfolio_values = (1 + returns.fillna(0)).cumprod()

    return {
        # Short aliases (used by dashboard and gate checks)
        "volatility":   annualized_volatility(returns),
        "sharpe":       sharpe_ratio(returns, rf=rf),
        "sortino":      sortino_ratio(returns, rf=rf),
        "max_drawdown": max_drawdown(portfolio_values),
        "cagr":         cagr(portfolio_values),
        "var_95":       var_parametric(returns, confidence=0.95),
        "var_99":       var_parametric(returns, confidence=0.99),
        "var_95_hist":  var_historical(returns, confidence=0.95),
        "cvar_95":      cvar(returns, confidence=0.95),
        "cvar_99":      cvar(returns, confidence=0.99),
        "win_rate":     win_rate(returns),
        "n_days":       int(len(returns)),
    }
