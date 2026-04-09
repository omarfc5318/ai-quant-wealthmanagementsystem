"""
tests/test_backtest.py — Tests for backtesting/engine.py, rebalancer.py, benchmark.py.

Invariants verified:
  - portfolio_values.iloc[0] == initial_capital exactly
  - P&L math: NAV after buy-and-hold day matches price change
  - Tx cost deducted on each rebalance (not in free drift periods)
  - Benchmark comparison utilities
  - CalendarRebalancer and ThresholdRebalancer date generation
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from backtesting.engine import BacktestEngine, BacktestResult
from backtesting.benchmark import BenchmarkResult, compare_to_benchmark, run_benchmark
from backtesting.rebalancer import CalendarRebalancer, ThresholdRebalancer


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_prices(n=60, tickers=("SPY", "AAPL"), seed=0):
    rng   = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n)
    data  = {t: 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n))) for t in tickers}
    return pd.DataFrame(data, index=dates)


# ── BacktestEngine — NAV initialisation ───────────────────────────────────────

class TestNAVInitialisation:

    def test_first_nav_equals_initial_capital(self, small_prices_df, weights_schedule):
        engine = BacktestEngine(small_prices_df, initial_capital=100_000)
        result = engine.run(weights_schedule)
        assert result.portfolio_values.iloc[0] == pytest.approx(100_000, abs=1e-6), (
            f"Expected 100000, got {result.portfolio_values.iloc[0]}"
        )

    def test_custom_initial_capital(self, small_prices_df, sample_weights):
        cap = 250_000
        rb  = CalendarRebalancer("monthly")
        ws  = {d: sample_weights for d in rb.get_dates(small_prices_df)}
        engine = BacktestEngine(small_prices_df, initial_capital=cap)
        result = engine.run(ws)
        assert result.portfolio_values.iloc[0] == pytest.approx(cap, abs=1e-6)

    def test_nav_always_positive(self, small_prices_df, weights_schedule):
        engine = BacktestEngine(small_prices_df)
        result = engine.run(weights_schedule)
        assert result.portfolio_values.iloc[-1] > 0

    def test_nav_length_matches_trading_days(self, small_prices_df, weights_schedule):
        engine = BacktestEngine(small_prices_df)
        result = engine.run(weights_schedule)
        assert len(result.portfolio_values) == len(small_prices_df)


# ── BacktestEngine — daily returns ────────────────────────────────────────────

class TestDailyReturns:

    def test_daily_returns_length(self, small_prices_df, weights_schedule):
        engine = BacktestEngine(small_prices_df)
        result = engine.run(weights_schedule)
        assert len(result.daily_returns) == len(result.portfolio_values) - 1

    def test_daily_returns_no_nan(self, small_prices_df, weights_schedule):
        engine = BacktestEngine(small_prices_df)
        result = engine.run(weights_schedule)
        assert not result.daily_returns.isna().any()

    def test_daily_returns_sum_to_total(self, small_prices_df, weights_schedule):
        """Compound daily returns must reproduce the total NAV change."""
        engine = BacktestEngine(small_prices_df)
        result = engine.run(weights_schedule)
        compounded = float((1 + result.daily_returns).prod())
        nav_ratio  = float(result.portfolio_values.iloc[-1] / result.portfolio_values.iloc[0])
        assert compounded == pytest.approx(nav_ratio, rel=1e-4)


# ── BacktestEngine — transaction costs ───────────────────────────────────────

class TestTransactionCosts:

    def test_tx_cost_deducted(self, small_prices_df, weights_schedule):
        """10 bps tx cost should leave final NAV below zero-cost version."""
        engine_free = BacktestEngine(small_prices_df, tx_cost_bps=0)
        engine_cost = BacktestEngine(small_prices_df, tx_cost_bps=10)
        r_free = engine_free.run(weights_schedule)
        r_cost = engine_cost.run(weights_schedule)
        assert r_free.portfolio_values.iloc[-1] >= r_cost.portfolio_values.iloc[-1]

    def test_trades_df_has_cost_bps(self, small_prices_df, weights_schedule):
        engine = BacktestEngine(small_prices_df, tx_cost_bps=10)
        result = engine.run(weights_schedule)
        if not result.trades_df.empty:
            assert "cost_bps" in result.trades_df.columns
            assert result.trades_df["cost_bps"].max() <= 10

    def test_trades_df_has_required_columns(self, small_prices_df, weights_schedule):
        engine = BacktestEngine(small_prices_df)
        result = engine.run(weights_schedule)
        if not result.trades_df.empty:
            for col in ["date", "ticker", "delta_shares", "price", "trade_value", "tx_cost"]:
                assert col in result.trades_df.columns, f"Missing column: {col}"

    def test_zero_tx_cost_no_leakage(self):
        """With zero tx cost, single-asset buy-and-hold NAV matches price return."""
        prices = pd.DataFrame(
            {"SPY": [100.0, 110.0, 121.0, 133.1]},
            index=pd.bdate_range("2021-01-04", periods=4),
        )
        capital = 10_000
        engine  = BacktestEngine(prices, initial_capital=capital, tx_cost_bps=0)
        result  = engine.run({"2021-01-04": {"SPY": 1.0}})

        # shares = 10000 / 100 = 100; final NAV = 100 * 133.1 = 13310
        expected_final = capital * (133.1 / 100.0)
        assert result.portfolio_values.iloc[-1] == pytest.approx(expected_final, rel=1e-4)

    def test_pnl_math_two_assets_no_tx(self):
        """Equal-weight two-asset portfolio: verify NAV math exactly."""
        prices = pd.DataFrame(
            {"A": [100.0, 110.0], "B": [200.0, 180.0]},
            index=pd.bdate_range("2021-01-04", periods=2),
        )
        capital = 20_000
        weights = {"A": 0.5, "B": 0.5}
        engine  = BacktestEngine(prices, initial_capital=capital, tx_cost_bps=0)
        result  = engine.run({"2021-01-04": weights})

        # A: 10000/100 = 100 shares → 100*110 = 11000
        # B: 10000/200 =  50 shares →  50*180 =  9000  → total = 20000
        assert result.portfolio_values.iloc[0] == pytest.approx(20_000, abs=1e-6)
        assert result.portfolio_values.iloc[1] == pytest.approx(20_000, rel=1e-4)


# ── BacktestEngine — BacktestResult completeness ──────────────────────────────

class TestBacktestResult:

    def test_result_is_backtest_result(self, small_prices_df, weights_schedule):
        engine = BacktestEngine(small_prices_df)
        result = engine.run(weights_schedule)
        assert isinstance(result, BacktestResult)

    def test_metrics_dict_has_required_keys(self, small_prices_df, weights_schedule):
        engine = BacktestEngine(small_prices_df)
        result = engine.run(weights_schedule)
        for key in ["sharpe", "cagr", "max_drawdown", "volatility", "var_95", "cvar_95"]:
            assert key in result.metrics, f"Missing metric key: {key}"

    def test_empty_schedule_raises(self, small_prices_df):
        engine = BacktestEngine(small_prices_df)
        with pytest.raises(ValueError, match="empty"):
            engine.run({})


# ── run_benchmark ─────────────────────────────────────────────────────────────

class TestBenchmark:

    def test_returns_benchmark_result(self, small_prices_df):
        result = run_benchmark(small_prices_df, ticker="SPY")
        assert isinstance(result, BenchmarkResult)

    def test_benchmark_portfolio_values_attribute(self, small_prices_df):
        result = run_benchmark(small_prices_df, ticker="SPY")
        assert hasattr(result, "portfolio_values")
        assert isinstance(result.portfolio_values, pd.Series)

    def test_benchmark_first_value_equals_capital(self, small_prices_df):
        capital = 100_000
        result  = run_benchmark(small_prices_df, ticker="SPY", initial_capital=capital)
        expected = capital  # shares * price on day 0 = capital exactly
        assert result.portfolio_values.iloc[0] == pytest.approx(expected, rel=1e-6)

    def test_benchmark_long_format_input(self, long_prices_df):
        result = run_benchmark(long_prices_df, ticker="SPY")
        assert isinstance(result, BenchmarkResult)
        assert result.portfolio_values.iloc[0] > 0

    def test_benchmark_missing_ticker_raises(self, small_prices_df):
        with pytest.raises(ValueError, match="not found"):
            run_benchmark(small_prices_df, ticker="NONEXISTENT")

    def test_benchmark_metrics_present(self, small_prices_df):
        result = run_benchmark(small_prices_df, ticker="SPY")
        for key in ["sharpe", "cagr", "max_drawdown", "volatility"]:
            assert key in result.metrics


# ── compare_to_benchmark ──────────────────────────────────────────────────────

class TestCompareToBenchmark:

    def test_returns_expected_keys(self, small_prices_df, weights_schedule):
        engine = BacktestEngine(small_prices_df)
        result = engine.run(weights_schedule)
        bench  = run_benchmark(small_prices_df, ticker="SPY")
        cmp    = compare_to_benchmark(result.portfolio_values, bench.portfolio_values)
        for key in ["alpha_annualized", "beta", "correlation", "tracking_error", "information_ratio"]:
            assert key in cmp, f"Missing key: {key}"

    def test_correlation_in_bounds(self, small_prices_df, weights_schedule):
        engine = BacktestEngine(small_prices_df)
        result = engine.run(weights_schedule)
        bench  = run_benchmark(small_prices_df, ticker="SPY")
        cmp    = compare_to_benchmark(result.portfolio_values, bench.portfolio_values)
        assert -1.0 <= cmp["correlation"] <= 1.0

    def test_same_series_beta_is_one(self, small_prices_df):
        spy = run_benchmark(small_prices_df, ticker="SPY")
        cmp = compare_to_benchmark(spy.portfolio_values, spy.portfolio_values)
        assert cmp["beta"] == pytest.approx(1.0, abs=1e-4)
        assert cmp["correlation"] == pytest.approx(1.0, abs=1e-4)
        assert cmp["tracking_error"] == pytest.approx(0.0, abs=1e-4)


# ── CalendarRebalancer ────────────────────────────────────────────────────────

class TestCalendarRebalancer:

    def test_monthly_dates_sorted(self, small_prices_df):
        rb    = CalendarRebalancer("monthly")
        dates = rb.get_dates(small_prices_df)
        assert dates == sorted(dates)

    def test_monthly_dates_within_range(self, small_prices_df):
        rb    = CalendarRebalancer("monthly")
        dates = rb.get_dates(small_prices_df)
        assert all(small_prices_df.index[0] <= d <= small_prices_df.index[-1] for d in dates)

    def test_monthly_produces_reasonable_count(self, small_prices_df):
        rb    = CalendarRebalancer("monthly")
        dates = rb.get_dates(small_prices_df)
        # 500 business days ≈ 23–24 months
        assert 20 <= len(dates) <= 28

    def test_quarterly_fewer_than_monthly(self, small_prices_df):
        monthly   = CalendarRebalancer("monthly").get_dates(small_prices_df)
        quarterly = CalendarRebalancer("quarterly").get_dates(small_prices_df)
        assert len(quarterly) < len(monthly)

    def test_weekly_more_than_monthly(self, small_prices_df):
        monthly = CalendarRebalancer("monthly").get_dates(small_prices_df)
        weekly  = CalendarRebalancer("weekly").get_dates(small_prices_df)
        assert len(weekly) > len(monthly)

    def test_invalid_frequency_raises(self):
        with pytest.raises(ValueError):
            CalendarRebalancer("daily")

    def test_get_dates_snaps_to_trading_days(self, small_prices_df):
        rb    = CalendarRebalancer("monthly")
        dates = rb.get_dates(small_prices_df)
        trading_set = set(small_prices_df.index)
        for d in dates:
            assert d in trading_set, f"Rebalance date {d} not a trading day"


# ── ThresholdRebalancer ───────────────────────────────────────────────────────

class TestThresholdRebalancer:

    def test_dates_are_sorted(self, small_prices_df, sample_weights):
        rb    = ThresholdRebalancer(drift_threshold=0.05)
        dates = rb.get_rebalance_dates(small_prices_df, sample_weights)
        assert dates == sorted(dates)

    def test_tight_threshold_triggers_more_often(self, small_prices_df, sample_weights):
        rb_tight = ThresholdRebalancer(drift_threshold=0.01)
        rb_loose = ThresholdRebalancer(drift_threshold=0.20)
        tight = rb_tight.get_rebalance_dates(small_prices_df, sample_weights)
        loose = rb_loose.get_rebalance_dates(small_prices_df, sample_weights)
        assert len(tight) >= len(loose)

    def test_check_drift_returns_bool(self, small_prices_df, sample_weights):
        rb     = ThresholdRebalancer(drift_threshold=0.05)
        prices = small_prices_df.iloc[0]
        result = rb.check_drift(
            target_weights=sample_weights,
            current_prices=prices,
            holdings={},
            cash=100_000,
        )
        assert isinstance(result, bool)
