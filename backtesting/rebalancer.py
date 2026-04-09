"""
backtesting/rebalancer.py — Rebalancing trigger strategies.

Three rebalancer types:
    CalendarRebalancer   — fixed frequency (monthly / quarterly / weekly)
    ThresholdRebalancer  — drift-based, triggers when any weight drifts > threshold
    RegimeRebalancer     — triggers when HMM regime changes
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Calendar rebalancer ───────────────────────────────────────────────────────

class CalendarRebalancer:
    """
    Generate rebalance dates at a fixed calendar frequency.

    Args:
        frequency: 'monthly' (default), 'quarterly', or 'weekly'.
    """

    FREQ_MAP = {
        "weekly":    "W-FRI",
        "monthly":   "MS",      # month start
        "quarterly": "QS",      # quarter start
    }

    def __init__(self, frequency: str = "monthly"):
        if frequency not in self.FREQ_MAP:
            raise ValueError(f"frequency must be one of {list(self.FREQ_MAP)}")
        self.frequency = frequency

    def get_rebalance_dates(
        self,
        start: str | pd.Timestamp,
        end: str | pd.Timestamp,
        trading_days: pd.DatetimeIndex | None = None,
    ) -> list[pd.Timestamp]:
        """
        Return a list of rebalance dates between start and end.

        If trading_days is provided, each scheduled date is snapped forward to
        the nearest available trading day.

        Args:
            start:        Start of the backtest period.
            end:          End of the backtest period.
            trading_days: Optional index of valid trading days for snapping.

        Returns:
            Sorted list of pd.Timestamp rebalance dates.
        """
        freq  = self.FREQ_MAP[self.frequency]
        dates = pd.date_range(start=start, end=end, freq=freq)

        if trading_days is not None:
            snapped = []
            for d in dates:
                future = trading_days[trading_days >= d]
                if len(future) > 0:
                    snapped.append(future[0])
            dates = pd.DatetimeIndex(sorted(set(snapped)))

        return list(dates)

    def get_dates(self, prices_df: pd.DataFrame) -> list[pd.Timestamp]:
        """
        Convenience: infer start/end from prices_df and return rebalance dates.

        Args:
            prices_df: Wide or long-format price DataFrame with a date index
                       or 'date' column.

        Returns:
            Sorted list of rebalance dates snapped to available trading days.
        """
        if "date" in prices_df.columns:
            trading_days = pd.DatetimeIndex(sorted(prices_df["date"].unique()))
        else:
            prices_df = prices_df.copy()
            prices_df.index = pd.to_datetime(prices_df.index)
            trading_days = prices_df.index

        start = trading_days[0]
        end   = trading_days[-1]
        return self.get_rebalance_dates(start, end, trading_days=trading_days)


# ── Threshold rebalancer ──────────────────────────────────────────────────────

class ThresholdRebalancer:
    """
    Trigger rebalancing when any asset drifts more than drift_threshold from target.

    Args:
        drift_threshold: Maximum allowed absolute weight deviation (default 0.05 = 5%).
    """

    def __init__(self, drift_threshold: float = 0.05):
        self.drift_threshold = drift_threshold

    def check_drift(
        self,
        target_weights: dict,
        current_prices: pd.Series,
        holdings: dict,
        cash: float,
    ) -> bool:
        """
        Return True if any asset has drifted beyond the threshold.

        Args:
            target_weights:  dict[ticker → target weight].
            current_prices:  pd.Series of current prices.
            holdings:        dict[ticker → shares held].
            cash:            Current cash balance.

        Returns:
            True if rebalancing should be triggered.
        """
        holdings_value = {
            t: holdings.get(t, 0) * float(current_prices[t])
            for t in holdings if t in current_prices.index
        }
        total_nav = cash + sum(holdings_value.values())
        if total_nav <= 0:
            return False

        for ticker, target_w in target_weights.items():
            current_val = holdings_value.get(ticker, 0.0)
            current_w   = current_val / total_nav
            if abs(current_w - target_w) > self.drift_threshold:
                return True

        return False

    def get_rebalance_dates(
        self,
        prices_df: pd.DataFrame,
        target_weights: dict,
        initial_capital: float = 100_000,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> list[pd.Timestamp]:
        """
        Simulate portfolio drift and return dates where threshold was breached.

        Args:
            prices_df:       Wide (date × ticker) adj_close prices.
            target_weights:  Static target weights to drift from.
            initial_capital: Starting NAV.
            start / end:     Optional date range filter.

        Returns:
            List of dates when rebalancing should be triggered.
        """
        prices = prices_df.copy()
        prices.index = pd.to_datetime(prices.index)
        if start:
            prices = prices.loc[pd.Timestamp(start):]
        if end:
            prices = prices.loc[:pd.Timestamp(end)]

        # Initialise holdings at target weights on first day
        first_prices = prices.iloc[0].dropna()
        holdings: dict[str, float] = {}
        for t, w in target_weights.items():
            if t in first_prices.index:
                holdings[t] = (initial_capital * w) / float(first_prices[t])
        cash = initial_capital - sum(
            holdings.get(t, 0) * float(first_prices[t])
            for t in holdings if t in first_prices.index
        )

        rebalance_dates = []
        last_rebalance = prices.index[0]

        for date, row in prices.iterrows():
            if date == prices.index[0]:
                continue
            current_prices = row.dropna()
            if self.check_drift(target_weights, current_prices, holdings, cash):
                rebalance_dates.append(date)
                # Reset holdings to target weights
                nav = cash + sum(
                    holdings.get(t, 0) * float(current_prices[t])
                    for t in holdings if t in current_prices.index
                )
                for t, w in target_weights.items():
                    if t in current_prices.index:
                        holdings[t] = (nav * w) / float(current_prices[t])
                cash = 0.0
                last_rebalance = date

        return rebalance_dates


# ── Regime rebalancer ─────────────────────────────────────────────────────────

class RegimeRebalancer:
    """
    Trigger rebalancing whenever the detected HMM regime changes.

    Args:
        regime_detector: Function with signature detect_regime(model, returns_array) → str.
        hmm_model:       Fitted GaussianHMM instance.
        lookback:        Number of recent days of returns fed to detect_regime (default 60).
    """

    def __init__(self, regime_detector, hmm_model, lookback: int = 60):
        self.regime_detector = regime_detector
        self.hmm_model       = hmm_model
        self.lookback        = lookback

    def get_rebalance_dates(
        self,
        returns_series: pd.Series,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> list[pd.Timestamp]:
        """
        Scan returns_series and return dates where the regime changed.

        Args:
            returns_series: pd.Series of daily returns indexed by date.
            start / end:    Optional date range filter.

        Returns:
            List of dates (day after regime change) when rebalancing should trigger.
        """
        returns = returns_series.dropna().copy()
        returns.index = pd.to_datetime(returns.index)
        if start:
            returns = returns.loc[pd.Timestamp(start):]
        if end:
            returns = returns.loc[:pd.Timestamp(end)]

        rebalance_dates = []
        prev_regime     = None

        for i in range(self.lookback, len(returns)):
            window = returns.iloc[i - self.lookback: i].to_numpy()
            regime = self.regime_detector(self.hmm_model, window)
            if prev_regime is not None and regime != prev_regime:
                rebalance_dates.append(returns.index[i])
            prev_regime = regime

        return rebalance_dates
