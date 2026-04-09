"""
data/fetch.py — Fetch historical OHLCV data via yfinance and upsert to PostgreSQL.

CLI usage:
    python data/fetch.py --tickers SPY QQQ AAPL MSFT --start 2010-01-01
    python data/fetch.py --tickers SPY QQQ AAPL MSFT --start 2010-01-01 --end 2024-12-31
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf
from sqlalchemy import text

# Allow running as a script from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from db.db import get_engine


def fetch_prices(tickers: list[str], start: str, end: str = None) -> pd.DataFrame:
    """
    Download adjusted OHLCV data for a list of tickers from yfinance.

    Returns a long-format DataFrame with columns:
        ticker, date, open, high, low, close, volume, adj_close
    """
    if end is None:
        end = pd.Timestamp.today().strftime("%Y-%m-%d")

    print(f"Fetching {len(tickers)} ticker(s) from {start} to {end}...")
    raw = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        threads=True,
    )

    if raw.empty:
        print("Warning: yfinance returned no data.")
        return pd.DataFrame()

    # yfinance 0.2+ always returns MultiIndex columns (Price, Ticker)
    # Normalise to long format regardless of ticker count
    frames = []
    for ticker in tickers:
        try:
            t = raw.xs(ticker, axis=1, level=1).copy()
        except (KeyError, TypeError):
            # Fallback: single-level columns (older yfinance)
            t = raw.copy()
        t.columns = [c.lower().replace(" ", "_") for c in t.columns]
        # Normalise "adj close" → "adj_close"
        for alt in ["adj_close", "adj close", "adjclose"]:
            if alt in t.columns and alt != "adj_close":
                t = t.rename(columns={alt: "adj_close"})
        t["ticker"] = ticker
        t = t.reset_index().rename(columns={"date": "date", "Date": "date"})
        frames.append(t)

    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)

    # Normalise column names robustly
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    if "adj_close" not in df.columns:
        # yfinance sometimes labels it differently
        for alt in ["adj close", "adjclose"]:
            if alt in df.columns:
                df = df.rename(columns={alt: "adj_close"})
                break

    df["date"] = pd.to_datetime(df["date"]).dt.date
    df = df.dropna(subset=["adj_close"])
    df = df[["ticker", "date", "open", "high", "low", "close", "volume", "adj_close"]]
    print(f"  Downloaded {len(df):,} rows across {df['ticker'].nunique()} ticker(s).")
    return df


def upsert_prices(df: pd.DataFrame) -> None:
    """Upsert a prices DataFrame into the PostgreSQL prices table."""
    if df.empty:
        print("Nothing to upsert.")
        return

    engine = get_engine()
    upsert_sql = text("""
        INSERT INTO prices (ticker, date, open, high, low, close, volume, adj_close)
        VALUES (:ticker, :date, :open, :high, :low, :close, :volume, :adj_close)
        ON CONFLICT (ticker, date) DO UPDATE SET
            open      = EXCLUDED.open,
            high      = EXCLUDED.high,
            low       = EXCLUDED.low,
            close     = EXCLUDED.close,
            volume    = EXCLUDED.volume,
            adj_close = EXCLUDED.adj_close
    """)

    records = df.to_dict(orient="records")
    with engine.begin() as conn:
        conn.execute(upsert_sql, records)

    print(f"  Upserted {len(records):,} rows into prices table.")


def fetch_and_store(tickers: list[str], start: str, end: str = None) -> pd.DataFrame:
    """Fetch prices and persist to DB. Returns the DataFrame."""
    df = fetch_prices(tickers, start, end)
    upsert_prices(df)
    return df


# ── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(description="Fetch and store OHLCV price data.")
    parser.add_argument("--tickers", nargs="+", required=True, help="Ticker symbols e.g. SPY QQQ AAPL")
    parser.add_argument("--start",   required=True, help="Start date YYYY-MM-DD")
    parser.add_argument("--end",     default=None,  help="End date YYYY-MM-DD (default: today)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    fetch_and_store(
        tickers=[t.upper() for t in args.tickers],
        start=args.start,
        end=args.end,
    )
