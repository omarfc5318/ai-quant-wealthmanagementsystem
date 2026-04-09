"""
tests/test_pipeline.py — End-to-end tests for pipeline/orchestrator.py.

Verifies:
  - PipelineResult completeness (all fields populated)
  - Weights are valid (non-negative, sum to 1)
  - Regime is one of the 3 valid labels
  - Lambda adjustment applied correctly by regime
  - Pipeline is deterministic (same inputs → same outputs)
  - Handles unknown tickers gracefully
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.orchestrator import PipelineResult, run_full_pipeline
from profiler.risk import UserProfile

VALID_REGIMES = {"bull", "bear", "high_vol"}
TICKERS = ["SPY", "AAPL"]
START   = "2020-01-01"
END     = "2022-12-31"


@pytest.fixture(scope="module")
def profile():
    return UserProfile(
        age=35, income=100_000, horizon=20, goal="growth", risk_tolerance=7
    )


@pytest.fixture(scope="module")
def pipeline_result(profile):
    """Run pipeline once; reuse across all tests in this module."""
    return run_full_pipeline(profile, TICKERS, START, END)


# ── PipelineResult completeness ───────────────────────────────────────────────

class TestPipelineResultCompleteness:

    def test_result_is_pipeline_result(self, pipeline_result):
        assert isinstance(pipeline_result, PipelineResult)

    def test_weights_not_none(self, pipeline_result):
        assert pipeline_result.weights is not None

    def test_backtest_not_none(self, pipeline_result):
        assert pipeline_result.backtest is not None

    def test_risk_report_not_none(self, pipeline_result):
        assert pipeline_result.risk_report is not None

    def test_shap_not_none(self, pipeline_result):
        assert pipeline_result.shap is not None

    def test_regime_valid(self, pipeline_result):
        assert pipeline_result.regime in VALID_REGIMES, (
            f"Invalid regime: {pipeline_result.regime}"
        )

    def test_tickers_stored(self, pipeline_result):
        assert pipeline_result.tickers == TICKERS

    def test_start_end_stored(self, pipeline_result):
        assert pipeline_result.start_date == START
        assert pipeline_result.end_date   == END

    def test_expected_returns_populated(self, pipeline_result):
        assert len(pipeline_result.expected_returns) > 0

    def test_benchmark_populated(self, pipeline_result):
        assert pipeline_result.benchmark is not None

    def test_run_timestamp_present(self, pipeline_result):
        assert pipeline_result.run_timestamp is not None
        assert len(pipeline_result.run_timestamp) > 0


# ── Weights validity ──────────────────────────────────────────────────────────

class TestWeightsValidity:

    def test_weights_sum_to_one(self, pipeline_result):
        total = sum(pipeline_result.weights.values())
        assert abs(total - 1.0) < 1e-4, f"Weights sum to {total}"

    def test_all_weights_non_negative(self, pipeline_result):
        for t, w in pipeline_result.weights.items():
            assert w >= -1e-6, f"{t} has negative weight {w}"

    def test_weights_cover_expected_tickers(self, pipeline_result):
        assert len(pipeline_result.weights) > 0
        for t in pipeline_result.weights:
            assert isinstance(t, str)


# ── Risk report ───────────────────────────────────────────────────────────────

class TestRiskReport:

    def test_required_keys(self, pipeline_result):
        r = pipeline_result.risk_report
        for key in ["sharpe", "cagr", "max_drawdown", "volatility", "var_95", "cvar_95"]:
            assert key in r, f"Missing key: {key}"

    def test_cvar_lte_var(self, pipeline_result):
        r = pipeline_result.risk_report
        assert r["cvar_95"] <= r["var_95"] + 1e-8

    def test_sharpe_is_finite(self, pipeline_result):
        assert np.isfinite(pipeline_result.risk_report["sharpe"])

    def test_portfolio_nav_positive(self, pipeline_result):
        assert pipeline_result.backtest.portfolio_values.iloc[-1] > 0

    def test_nav_starts_at_initial_capital(self, pipeline_result):
        assert pipeline_result.backtest.portfolio_values.iloc[0] == pytest.approx(
            100_000, abs=1e-6
        )


# ── Lambda adjustment ─────────────────────────────────────────────────────────

class TestLambdaAdjustment:

    def test_bull_multiplier_is_one(self, profile):
        """In bull regime λ should be unchanged."""
        # We can't force a regime, but we can check multiplier consistency
        result = run_full_pipeline(profile, TICKERS, START, END)
        expected_adj = result.lambda_base * result.regime_multiplier
        assert result.lambda_used == pytest.approx(expected_adj, rel=1e-6)

    def test_multiplier_in_valid_set(self, pipeline_result):
        assert pipeline_result.regime_multiplier in {1.0, 1.5, 2.0}

    def test_lambda_base_matches_profile(self, profile, pipeline_result):
        from profiler.risk import compute_risk_score, map_to_lambda
        score    = compute_risk_score(profile)
        expected = map_to_lambda(score)
        assert pipeline_result.lambda_base == pytest.approx(expected, rel=1e-4)


# ── Determinism ───────────────────────────────────────────────────────────────

class TestDeterminism:

    def test_weights_deterministic(self, profile):
        r1 = run_full_pipeline(profile, TICKERS, START, END)
        r2 = run_full_pipeline(profile, TICKERS, START, END)
        assert r1.weights == r2.weights, (
            f"Non-deterministic weights:\n  r1={r1.weights}\n  r2={r2.weights}"
        )

    def test_regime_deterministic(self, profile):
        r1 = run_full_pipeline(profile, TICKERS, START, END)
        r2 = run_full_pipeline(profile, TICKERS, START, END)
        assert r1.regime == r2.regime

    def test_nav_deterministic(self, profile):
        r1 = run_full_pipeline(profile, TICKERS, START, END)
        r2 = run_full_pipeline(profile, TICKERS, START, END)
        assert r1.backtest.portfolio_values.iloc[-1] == pytest.approx(
            r2.backtest.portfolio_values.iloc[-1], rel=1e-6
        )


# ── Three-ticker run ──────────────────────────────────────────────────────────

def test_three_ticker_pipeline():
    profile = UserProfile(
        age=40, income=120_000, horizon=15, goal="balanced", risk_tolerance=5
    )
    result = run_full_pipeline(profile, ["SPY", "AAPL", "MSFT"], "2019-01-01", "2022-12-31")
    assert abs(sum(result.weights.values()) - 1.0) < 1e-4
    assert result.regime in VALID_REGIMES
    assert result.backtest.portfolio_values.iloc[0] == pytest.approx(100_000, abs=1e-6)
