"""
data/loader.py — DB read helpers for prices and features.

Usage:
    from data.loader import load_prices, load_features
"""

import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).parent.parent))

from db.db import get_engine


def load_prices(
    tickers: list[str],
    start: str = None,
    end: str = None,
) -> pd.DataFrame:
    """
    Load adjusted close prices (and OHLCV) from the prices table.

    Returns a long-format DataFrame sorted by (ticker, date).
    Optionally pivoted to wide format (date x ticker) via .pivot().
    """
    engine = get_engine()

    conditions = ["ticker = ANY(:tickers)"]
    params: dict = {"tickers": tickers}

    if start:
        conditions.append("date >= :start")
        params["start"] = start
    if end:
        conditions.append("date <= :end")
        params["end"] = end

    where = " AND ".join(conditions)
    query = text(f"""
        SELECT ticker, date, open, high, low, close, volume, adj_close
        FROM prices
        WHERE {where}
        ORDER BY ticker, date
    """)

    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params=params, parse_dates=["date"])

    return df


def load_features(
    tickers: list[str],
    start: str = None,
    end: str = None,
) -> pd.DataFrame:
    """
    Load pre-computed features from the features table.

    Returns a long-format DataFrame sorted by (ticker, date).
    """
    engine = get_engine()

    conditions = ["ticker = ANY(:tickers)"]
    params: dict = {"tickers": tickers}

    if start:
        conditions.append("date >= :start")
        params["start"] = start
    if end:
        conditions.append("date <= :end")
        params["end"] = end

    where = " AND ".join(conditions)
    query = text(f"""
        SELECT ticker, date, return_1d, vol_20d, sma_20, ema_50, rsi_14, momentum_12_1
        FROM features
        WHERE {where}
        ORDER BY ticker, date
    """)

    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params=params, parse_dates=["date"])

    return df


def load_adj_close_matrix(
    tickers: list[str],
    start: str = None,
    end: str = None,
) -> pd.DataFrame:
    """
    Convenience: return a wide (date x ticker) DataFrame of adj_close prices.
    Useful for covariance matrix and return calculations.
    """
    df = load_prices(tickers, start, end)
    if df.empty:
        return pd.DataFrame()
    return df.pivot(index="date", columns="ticker", values="adj_close")
