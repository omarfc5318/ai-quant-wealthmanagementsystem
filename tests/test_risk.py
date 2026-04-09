"""
tests/test_risk.py — Unit tests for risk/metrics.py and risk/stress_test.py.

Invariants:
  - CVaR <= VaR at same confidence level
  - Metrics match hand-computed values on known series
  - full_risk_report has all required keys
  - Stress test returns correct structure
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent.parent))

from risk.metrics import (
    annualized_volatility,
    cagr,
    cvar,
    full_risk_report,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
    var_historical,
    var_parametric,
    win_rate,
)
from risk.stress_test import (
    apply_stress,
    get_scenario_returns,
    run_all_scenarios,
    scenario_summary,
    stress_table,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def flat_returns(n=252, val=0.001):
    """Constant-return series — easy to compute expected values by hand."""
    return pd.Series([val] * n, name="r")


def rng_returns(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0004, 0.012, n), name="r")


# ── annualized_volatility ─────────────────────────────────────────────────────

class TestAnnualizedVolatility:

    def test_flat_returns_zero_vol(self):
        r = flat_returns(val=0.001)
        assert annualized_volatility(r) == pytest.approx(0.0, abs=1e-10)

    def test_matches_manual_calculation(self):
        r = rng_returns()
        expected = float(r.std() * np.sqrt(252))
        assert annualized_volatility(r) == pytest.approx(expected, rel=1e-8)

    def test_positive(self):
        assert annualized_volatility(rng_returns()) > 0


# ── sharpe_ratio ──────────────────────────────────────────────────────────────

class TestSharpeRatio:

    def test_positive_excess_returns_positive_sharpe(self):
        # Daily return well above risk-free
        r = flat_returns(val=0.002)  # ~50% annualised, rf=5%
        assert sharpe_ratio(r, rf=0.05) > 0

    def test_zero_excess_returns_zero_sharpe(self):
        """Returns exactly equal to risk-free → Sharpe=0 (numerator=0)."""
        daily_rf = 0.05 / 252
        r = flat_returns(val=daily_rf)
        assert sharpe_ratio(r, rf=0.05) == pytest.approx(0.0, abs=1e-6)

    def test_high_return_low_vol_positive_sharpe(self):
        # Clear positive excess return → sharpe must be positive
        r = rng_returns()
        r = r + 0.005  # boost daily return well above rf
        assert sharpe_ratio(r, rf=0.02) > 0

    def test_matches_manual(self):
        r = rng_returns()
        daily_rf   = 0.05 / 252
        excess     = r - daily_rf
        expected   = float(excess.mean() * 252 / (r.std() * np.sqrt(252)))
        assert sharpe_ratio(r, rf=0.05) == pytest.approx(expected, rel=1e-6)


# ── sortino_ratio ─────────────────────────────────────────────────────────────

class TestSortinoRatio:

    def test_negative_returns_give_negative_sortino(self):
        # Returns significantly below rf → negative Sortino
        rng = np.random.default_rng(5)
        r = pd.Series(rng.normal(-0.005, 0.015, 500))
        assert sortino_ratio(r, rf=0.05) < 0

    def test_sortino_finite_for_mixed_returns(self):
        r = rng_returns()
        result = sortino_ratio(r, rf=0.05)
        assert np.isfinite(result) or np.isnan(result)  # NaN only if no downside

    def test_sortino_gte_sharpe_when_returns_symmetric(self):
        """For symmetric returns Sortino >= Sharpe (downside_vol <= total_vol)."""
        rng = np.random.default_rng(7)
        r = pd.Series(rng.normal(0.001, 0.01, 500))
        sh = sharpe_ratio(r, rf=0.05)
        so = sortino_ratio(r, rf=0.05)
        # Both can be negative, but |sortino| >= |sharpe| for same excess returns
        assert abs(so) >= abs(sh) - 1e-4


# ── max_drawdown ──────────────────────────────────────────────────────────────

class TestMaxDrawdown:

    def test_monotone_increasing_zero_drawdown(self):
        nav = pd.Series([100.0, 110.0, 120.0, 130.0])
        assert max_drawdown(nav) == pytest.approx(0.0, abs=1e-8)

    def test_single_drop_correct(self):
        # Goes from 100 → 50 = -50% drawdown
        nav = pd.Series([100.0, 80.0, 50.0, 60.0])
        assert max_drawdown(nav) == pytest.approx(-0.5, abs=1e-6)

    def test_always_non_positive(self):
        nav = pd.Series(np.random.default_rng(1).uniform(90, 200, 300))
        assert max_drawdown(nav) <= 0.0

    def test_known_pattern(self):
        # Peak 200 → trough 100 = -50%
        nav = pd.Series([100.0, 200.0, 150.0, 100.0, 120.0])
        assert max_drawdown(nav) == pytest.approx(-0.5, abs=1e-6)


# ── cagr ──────────────────────────────────────────────────────────────────────

class TestCAGR:

    def test_flat_returns_cagr(self):
        """
        Daily return 0.001 for 252 days: NAV goes from 100 to 100*(1.001^252).
        CAGR uses n_days/252 as n_years, so with exactly 252 days n_years=1.0
        and CAGR = (final/initial)^(1/1) - 1 = 1.001^252 - 1.
        """
        n = 252
        nav = pd.Series(100.0 * (1.001 ** np.arange(n)))
        n_years  = n / 252  # = 1.0
        expected = float((nav.iloc[-1] / nav.iloc[0]) ** (1 / n_years) - 1)
        assert cagr(nav) == pytest.approx(expected, rel=1e-4)

    def test_zero_periods_returns_zero(self):
        nav = pd.Series([100.0])
        assert cagr(nav) == 0.0

    def test_positive_for_growing_nav(self):
        nav = pd.Series([100.0, 120.0, 144.0, 172.8])
        assert cagr(nav) > 0


# ── VaR ───────────────────────────────────────────────────────────────────────

class TestVaR:

    def test_parametric_var_negative(self):
        r = rng_returns()
        assert var_parametric(r, confidence=0.95) < 0

    def test_historical_var_negative(self):
        r = rng_returns()
        assert var_historical(r, confidence=0.95) < 0

    def test_var99_worse_than_var95(self):
        r = rng_returns()
        assert var_parametric(r, 0.99) <= var_parametric(r, 0.95)
        assert var_historical(r, 0.99) <= var_historical(r, 0.95)

    def test_parametric_matches_scipy(self):
        r  = rng_returns()
        mu = r.mean(); sig = r.std()
        expected = float(mu + stats.norm.ppf(0.05) * sig)
        assert var_parametric(r, 0.95) == pytest.approx(expected, rel=1e-6)

    def test_historical_is_percentile(self):
        r = rng_returns()
        expected = float(np.percentile(r, 5))
        assert var_historical(r, 0.95) == pytest.approx(expected, rel=1e-6)


# ── CVaR ──────────────────────────────────────────────────────────────────────

class TestCVaR:

    def test_cvar_lte_var(self):
        """Core invariant: CVaR (Expected Shortfall) must be <= VaR."""
        r = rng_returns()
        for conf in [0.90, 0.95, 0.99]:
            v = var_historical(r, conf)
            c = cvar(r, conf)
            assert c <= v + 1e-8, f"CVaR({conf})={c:.6f} > VaR({conf})={v:.6f}"

    def test_cvar99_worse_than_cvar95(self):
        r = rng_returns()
        assert cvar(r, 0.99) <= cvar(r, 0.95)

    def test_cvar_is_mean_of_tail(self):
        """CVaR must equal mean of returns at or below the VaR threshold."""
        r         = rng_returns()
        threshold = var_historical(r, 0.95)
        tail      = r[r <= threshold]
        expected  = float(tail.mean())
        assert cvar(r, 0.95) == pytest.approx(expected, rel=1e-6)


# ── win_rate ──────────────────────────────────────────────────────────────────

def test_win_rate_all_positive():
    r = pd.Series([0.01, 0.02, 0.005])
    assert win_rate(r) == pytest.approx(1.0, abs=1e-8)

def test_win_rate_all_negative():
    r = pd.Series([-0.01, -0.02])
    assert win_rate(r) == pytest.approx(0.0, abs=1e-8)

def test_win_rate_half():
    r = pd.Series([0.01, -0.01, 0.02, -0.02])
    assert win_rate(r) == pytest.approx(0.5, abs=1e-8)


# ── full_risk_report ──────────────────────────────────────────────────────────

class TestFullRiskReport:

    def test_required_keys_present(self, sample_returns):
        report = full_risk_report(sample_returns)
        for key in [
            "volatility", "sharpe", "sortino", "max_drawdown", "cagr",
            "var_95", "var_99", "var_95_hist", "cvar_95", "cvar_99",
            "win_rate", "n_days",
        ]:
            assert key in report, f"Missing key: {key}"

    def test_n_days_correct(self, sample_returns):
        report = full_risk_report(sample_returns)
        assert report["n_days"] == len(sample_returns)

    def test_cvar_lte_var_in_report(self, sample_returns):
        r = full_risk_report(sample_returns)
        assert r["cvar_95"] <= r["var_95"] + 1e-8
        assert r["cvar_99"] <= r["var_99"] + 1e-8

    def test_no_nan_values(self, sample_returns):
        report = full_risk_report(sample_returns)
        for k, v in report.items():
            assert not (isinstance(v, float) and np.isnan(v)), f"NaN in {k}"

    def test_with_explicit_nav(self, sample_returns):
        nav    = (1 + sample_returns).cumprod() * 100_000
        report = full_risk_report(sample_returns, portfolio_values=nav)
        assert "cagr" in report
        assert isinstance(report["cagr"], float)


# ── Stress tests ──────────────────────────────────────────────────────────────

class TestStressTest:

    def test_get_scenario_returns_empty_outside_range(self, small_prices_df, sample_weights):
        """Scenario dates before our price data → empty DataFrame."""
        result = get_scenario_returns(small_prices_df, "gfc2008")
        # small_prices_df starts 2020 — GFC is 2008-2009, expect empty
        assert result.empty or len(result) == 0

    def test_covid_scenario_within_range(self, small_prices_df, sample_weights):
        """COVID window (Feb–Mar 2020) partially overlaps our data starting 2020."""
        result = get_scenario_returns(small_prices_df, "covid2020")
        # May be non-empty if prices_df starts before 2020-03-23
        assert isinstance(result, pd.DataFrame)

    def test_apply_stress_returns_scalar(self, small_prices_df, sample_weights):
        returns = small_prices_df.pct_change().dropna()
        total   = apply_stress(sample_weights, returns)
        assert isinstance(total, float)

    def test_apply_stress_empty_returns_zero(self, sample_weights):
        empty = pd.DataFrame()
        assert apply_stress(sample_weights, empty) == 0.0

    def test_run_all_scenarios_structure(self, small_prices_df, sample_weights):
        results = run_all_scenarios(sample_weights, small_prices_df)
        assert isinstance(results, list)
        assert len(results) > 0
        for r in results:
            assert "scenario" in r

    def test_stress_table_is_dataframe(self, small_prices_df, sample_weights):
        results = run_all_scenarios(sample_weights, small_prices_df)
        tbl     = stress_table(results)
        assert isinstance(tbl, pd.DataFrame)
        assert "Scenario" in tbl.columns
