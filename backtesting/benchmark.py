"""
backtesting/benchmark.py — SPY (or any ticker) buy-and-hold benchmark.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from risk.metrics import full_risk_report


@dataclass
class BenchmarkResult:
    ticker:           str
    portfolio_values: pd.Series
    daily_returns:    pd.Series
    metrics:          dict


def run_benchmark(
    prices_df: pd.DataFrame,
    ticker: str = "SPY",
    initial_capital: float = 100_000,
) -> dict:
    """
    Simulate a buy-and-hold strategy on a single benchmark ticker.

    Args:
        prices_df:       Wide (date × ticker) or long-format adj_close DataFrame.
        ticker:          Benchmark ticker symbol (default 'SPY').
        initial_capital: Starting capital in dollars.

    Returns:
        dict with:
            'portfolio_values': pd.Series of NAV indexed by date
            'daily_returns':    pd.Series of daily pct returns
            'metrics':          full_risk_report dict
            'ticker':           benchmark ticker
    """
    # Normalise to wide format
    if "ticker" in prices_df.columns and "adj_close" in prices_df.columns:
        df = prices_df.copy()
        if "date" in df.columns:
            df = df.set_index("date")
        wide = df.pivot(columns="ticker", values="adj_close")
    else:
        wide = prices_df.copy()

    wide.index = pd.to_datetime(wide.index)
    wide = wide.sort_index().ffill()

    if ticker not in wide.columns:
        raise ValueError(f"Ticker '{ticker}' not found in prices. Available: {list(wide.columns)}")

    prices = wide[ticker].dropna()

    # Buy shares on first day
    initial_price  = float(prices.iloc[0])
    shares         = initial_capital / initial_price
    portfolio_vals = prices * shares
    portfolio_vals.name = f"{ticker}_benchmark"

    daily_returns = portfolio_vals.pct_change().dropna()
    metrics       = full_risk_report(daily_returns, portfolio_vals)

    return BenchmarkResult(
        ticker=ticker,
        portfolio_values=portfolio_vals,
        daily_returns=daily_returns,
        metrics=metrics,
    )


def compare_to_benchmark(
    strategy_values: pd.Series,
    benchmark_values: pd.Series,
) -> dict:
    """
    Compare strategy NAV to benchmark NAV over a common date range.

    Returns:
        dict with alpha, beta, correlation, tracking_error, information_ratio.
    """
    common = strategy_values.index.intersection(benchmark_values.index)
    strat  = strategy_values.loc[common].pct_change().dropna()
    bench  = benchmark_values.loc[common].pct_change().dropna()

    common_ret = strat.index.intersection(bench.index)
    strat  = strat.loc[common_ret]
    bench  = bench.loc[common_ret]

    if len(strat) < 2:
        return {}

    import numpy as np
    cov_mat   = pd.DataFrame({"s": strat, "b": bench}).cov()
    beta      = float(cov_mat.loc["s", "b"] / cov_mat.loc["b", "b"]) if cov_mat.loc["b", "b"] != 0 else 0.0
    alpha_ann = float((strat.mean() - beta * bench.mean()) * 252)
    corr      = float(strat.corr(bench))
    tracking  = float((strat - bench).std() * np.sqrt(252))
    info_ratio = float((strat - bench).mean() / (strat - bench).std() * np.sqrt(252)) if (strat - bench).std() > 0 else 0.0

    return {
        "alpha_annualized":  round(alpha_ann,  4),
        "beta":              round(beta,        4),
        "correlation":       round(corr,        4),
        "tracking_error":    round(tracking,    4),
        "information_ratio": round(info_ratio,  4),
    }
