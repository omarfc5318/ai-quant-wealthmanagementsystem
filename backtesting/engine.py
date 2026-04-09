"""
backtesting/engine.py — Event-driven portfolio backtesting engine.

Design:
    - Operates on a wide prices DataFrame (date index × ticker columns of adj_close).
    - weights_schedule maps each rebalance date → target weights dict.
    - Between rebalance dates, weights drift with price changes (no forced rebalance).
    - Transaction costs applied on each rebalance: cost = |trade value| * tx_cost_bps / 10000.
    - Output: BacktestResult with portfolio_values, trades_df, daily_returns, metrics.
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

from risk.metrics import full_risk_report

TX_COST_FACTOR = 1e-4  # 1 bps = 0.0001


@dataclass
class BacktestResult:
    portfolio_values: pd.Series          # NAV series indexed by date
    trades_df:        pd.DataFrame       # log of every trade executed
    daily_returns:    pd.Series          # daily portfolio return
    metrics:          dict               # full_risk_report output


class BacktestEngine:
    """
    Event-driven daily backtester.

    Args:
        prices_df:       Wide DataFrame (date index × ticker) of adj_close prices.
                         OR long-format with columns [date, ticker, adj_close].
        initial_capital: Starting NAV in dollars (default $100,000).
        tx_cost_bps:     Round-trip transaction cost in basis points per leg (default 10 bps).
    """

    def __init__(
        self,
        prices_df: pd.DataFrame,
        initial_capital: float = 100_000,
        tx_cost_bps: float = 10,
    ):
        self.initial_capital = initial_capital
        self.tx_cost_bps     = tx_cost_bps
        self._prices         = self._normalise(prices_df)

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _normalise(prices_df: pd.DataFrame) -> pd.DataFrame:
        """Convert long or wide format to wide (date × ticker) adj_close DataFrame."""
        if "ticker" in prices_df.columns and "adj_close" in prices_df.columns:
            df = prices_df.copy()
            if "date" in df.columns:
                df = df.set_index("date")
            wide = df.pivot(columns="ticker", values="adj_close")
        else:
            wide = prices_df.copy()

        wide.index = pd.to_datetime(wide.index)
        return wide.sort_index().ffill()

    def _apply_tx_cost(
        self,
        cash: float,
        current_holdings: dict,   # ticker → shares
        current_prices: pd.Series,
        target_weights: dict,
        portfolio_value: float,
    ) -> tuple[float, dict, list]:
        """
        Rebalance to target_weights and deduct transaction costs.

        Returns:
            (new_cash, new_holdings, trade_records)
        """
        tx_cost_rate = self.tx_cost_bps * TX_COST_FACTOR
        trade_records = []

        # Target dollar values
        for ticker, w in target_weights.items():
            if ticker not in current_prices.index or np.isnan(current_prices[ticker]):
                continue
            price        = float(current_prices[ticker])
            target_val   = portfolio_value * w
            target_shares = target_val / price

            current_shares = current_holdings.get(ticker, 0.0)
            delta_shares   = target_shares - current_shares
            trade_val      = abs(delta_shares * price)
            cost           = trade_val * tx_cost_rate

            cash -= delta_shares * price + cost
            current_holdings[ticker] = target_shares

            if abs(delta_shares) > 1e-6:
                trade_records.append({
                    "ticker":       ticker,
                    "delta_shares": delta_shares,
                    "price":        price,
                    "trade_value":  delta_shares * price,
                    "tx_cost":      cost,
                    "cost_bps":     self.tx_cost_bps,
                })

        # Sell any tickers no longer in target weights
        for ticker in list(current_holdings):
            if ticker not in target_weights and current_holdings[ticker] != 0:
                if ticker in current_prices.index and not np.isnan(current_prices[ticker]):
                    price = float(current_prices[ticker])
                    trade_val = abs(current_holdings[ticker] * price)
                    cost = trade_val * tx_cost_rate
                    cash += current_holdings[ticker] * price - cost
                    trade_records.append({
                        "ticker":       ticker,
                        "delta_shares": -current_holdings[ticker],
                        "price":        price,
                        "trade_value":  -current_holdings[ticker] * price,
                        "tx_cost":      cost,
                        "cost_bps":     self.tx_cost_bps,
                    })
                    del current_holdings[ticker]

        return cash, current_holdings, trade_records

    # ── Main backtest loop ────────────────────────────────────────────────────

    def run(self, weights_schedule: dict) -> BacktestResult:
        """
        Run the backtest.

        Args:
            weights_schedule: dict mapping date (str or datetime) → dict[ticker, weight].
                              Dates don't need to be trading days — the engine snaps to
                              the nearest available date on or after each schedule date.

        Returns:
            BacktestResult with portfolio_values, trades_df, daily_returns, metrics.
        """
        prices = self._prices

        # Normalise schedule keys to Timestamps
        schedule: dict[pd.Timestamp, dict] = {
            pd.Timestamp(d): w for d, w in weights_schedule.items()
        }
        rebalance_dates = sorted(schedule.keys())

        if not rebalance_dates:
            raise ValueError("weights_schedule is empty.")

        # Start from the first rebalance date or first available price date
        start_date   = min(rebalance_dates[0], prices.index[0])
        trading_days = prices.index[prices.index >= start_date]

        cash      = self.initial_capital
        holdings: dict[str, float] = {}   # ticker → shares
        nav_series:  list[float]   = []
        date_series: list          = []
        all_trades:  list[dict]    = []

        # Track which rebalance dates have been triggered
        triggered = set()

        for i, date in enumerate(trading_days):
            current_prices = prices.loc[date].dropna()

            # Record pre-trade NAV on the first day (= initial_capital)
            if i == 0:
                nav_series.append(self.initial_capital)
                date_series.append(date)

            # Check if today is (or is past) a scheduled rebalance date
            for rb_date in rebalance_dates:
                if rb_date <= date and rb_date not in triggered:
                    target_weights = schedule[rb_date]
                    port_val = cash + sum(
                        holdings.get(t, 0) * float(current_prices[t])
                        for t in holdings if t in current_prices.index
                    )
                    cash, holdings, trades = self._apply_tx_cost(
                        cash, holdings, current_prices, target_weights, port_val
                    )
                    for tr in trades:
                        tr["date"] = date
                    all_trades.extend(trades)
                    triggered.add(rb_date)

            # Mark-to-market NAV (skip day 0 which was already recorded above)
            if i == 0:
                continue
            holdings_value = sum(
                holdings.get(t, 0) * float(current_prices[t])
                for t in holdings if t in current_prices.index
            )
            nav = cash + holdings_value
            nav_series.append(nav)
            date_series.append(date)

        portfolio_values = pd.Series(nav_series, index=date_series, name="portfolio_value")
        daily_returns    = portfolio_values.pct_change().dropna()
        trades_df        = pd.DataFrame(all_trades) if all_trades else pd.DataFrame(
            columns=["date", "ticker", "delta_shares", "price", "trade_value", "tx_cost"]
        )
        metrics = full_risk_report(daily_returns, portfolio_values)

        return BacktestResult(
            portfolio_values=portfolio_values,
            trades_df=trades_df,
            daily_returns=daily_returns,
            metrics=metrics,
        )
