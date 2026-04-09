"""
data/features.py — Compute technical features from price data and persist to DB.

Features computed per ticker:
    return_1d     — daily log return
    vol_20d       — 20-day rolling annualised volatility
    sma_20        — 20-day simple moving average of adj_close
    ema_50        — 50-day exponential moving average of adj_close
    rsi_14        — 14-day Relative Strength Index
    momentum_12_1 — 12-month minus 1-month momentum (skip-month)

CLI usage:
    python data/features.py --tickers SPY QQQ AAPL MSFT
    python data/features.py --all          # all tickers currently in prices table
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

sys.path.insert(0, str(Path(__file__).parent.parent))

from db.db import get_engine


# ── Feature computation ──────────────────────────────────────────────────────

def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_features(ticker: str, prices_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all features for a single ticker.

    Args:
        ticker:    Ticker symbol string.
        prices_df: DataFrame with at least columns [date, adj_close], sorted by date.

    Returns:
        DataFrame with columns:
            ticker, date, return_1d, vol_20d, sma_20, ema_50, rsi_14, momentum_12_1
    """
    df = prices_df.copy().sort_values("date").reset_index(drop=True)
    price = df["adj_close"].astype(float)

    log_ret = np.log(price / price.shift(1))

    feat = pd.DataFrame({
        "date":          df["date"].values,
        "return_1d":     log_ret.values,
        "vol_20d":       (log_ret.rolling(20).std() * np.sqrt(252)).values,
        "sma_20":        price.rolling(20).mean().values,
        "ema_50":        price.ewm(span=50, adjust=False).mean().values,
        "rsi_14":        _rsi(price, 14).values,
        "momentum_12_1": np.log(price.shift(21) / price.shift(252)).values,
    })
    feat.insert(0, "ticker", ticker)

    feat = feat.dropna(subset=["return_1d"])
    return feat.reset_index(drop=True)


# ── DB persistence ───────────────────────────────────────────────────────────

def save_features(features_df: pd.DataFrame) -> None:
    """Upsert a features DataFrame into the PostgreSQL features table."""
    if features_df.empty:
        print("  No features to save.")
        return

    engine = get_engine()
    upsert_sql = text("""
        INSERT INTO features
            (ticker, date, return_1d, vol_20d, sma_20, ema_50, rsi_14, momentum_12_1)
        VALUES
            (:ticker, :date, :return_1d, :vol_20d, :sma_20, :ema_50, :rsi_14, :momentum_12_1)
        ON CONFLICT (ticker, date) DO UPDATE SET
            return_1d     = EXCLUDED.return_1d,
            vol_20d       = EXCLUDED.vol_20d,
            sma_20        = EXCLUDED.sma_20,
            ema_50        = EXCLUDED.ema_50,
            rsi_14        = EXCLUDED.rsi_14,
            momentum_12_1 = EXCLUDED.momentum_12_1
    """)

    # Replace NaN with None for DB compatibility
    records = features_df.where(pd.notna(features_df), other=None).to_dict(orient="records")
    with engine.begin() as conn:
        conn.execute(upsert_sql, records)

    print(f"  Saved {len(records):,} feature rows for {features_df['ticker'].nunique()} ticker(s).")


# ── High-level pipeline ──────────────────────────────────────────────────────

def compute_and_save(tickers: list[str]) -> None:
    """Load prices from DB, compute features, and persist them."""
    engine = get_engine()

    for ticker in tickers:
        print(f"Computing features for {ticker}...")
        query = text(
            "SELECT date, adj_close FROM prices WHERE ticker = :t ORDER BY date"
        )
        with engine.connect() as conn:
            prices_df = pd.read_sql(query, conn, params={"t": ticker})

        if prices_df.empty:
            print(f"  No price data found for {ticker} — run fetch.py first.")
            continue

        feat_df = compute_features(ticker, prices_df)
        save_features(feat_df)


def _all_tickers() -> list[str]:
    engine = get_engine()
    with engine.connect() as conn:
        result = conn.execute(text("SELECT DISTINCT ticker FROM prices ORDER BY ticker"))
        return [row[0] for row in result]


# ── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(description="Compute and store technical features.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--tickers", nargs="+", help="Ticker symbols e.g. SPY QQQ AAPL")
    group.add_argument("--all", action="store_true", help="Process all tickers in prices table")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    tickers = _all_tickers() if args.all else [t.upper() for t in args.tickers]
    compute_and_save(tickers)
