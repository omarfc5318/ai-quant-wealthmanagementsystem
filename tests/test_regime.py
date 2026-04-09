"""
tests/test_regime.py — Unit tests for regime/hmm_detector.py.

Invariants:
  - HMM produces exactly 3 labeled states (bull, bear, high_vol)
  - No single state dominates (>90%) a long history
  - detect_regime returns one of the 3 valid labels
  - Model can be serialised and re-loaded
  - _to_obs_array handles np.ndarray, pd.Series, pd.DataFrame
"""

import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from regime.hmm_detector import (
    detect_regime,
    fit_hmm,
    get_regime_history,
    label_states_by_statistics,
    regime_summary,
)

VALID_REGIMES = {"bull", "bear", "high_vol"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_returns(n=800, seed=42):
    """Return series with three distinct volatility regimes."""
    rng = np.random.default_rng(seed)
    parts = [
        rng.normal(0.0008, 0.007, n // 3),   # bull
        rng.normal(-0.001, 0.020, n // 3),    # bear
        rng.normal(0.0000, 0.030, n - 2 * (n // 3)),  # high-vol
    ]
    returns = np.concatenate(parts)
    return pd.Series(returns, index=pd.bdate_range("2010-01-04", periods=n))


@pytest.fixture(scope="module")
def fitted_model():
    returns = make_returns()
    return fit_hmm(returns, n_components=3)


# ── fit_hmm ───────────────────────────────────────────────────────────────────

class TestFitHMM:

    def test_returns_gaussian_hmm(self, fitted_model):
        from hmmlearn.hmm import GaussianHMM
        assert isinstance(fitted_model, GaussianHMM)

    def test_n_components(self, fitted_model):
        assert fitted_model.n_components == 3

    def test_accepts_series_input(self):
        r = make_returns(300)
        model = fit_hmm(r, n_components=3)
        assert model is not None

    def test_accepts_numpy_input(self):
        r = make_returns(300).to_numpy()
        model = fit_hmm(r, n_components=3)
        assert model is not None

    def test_accepts_dataframe_input(self):
        r = pd.DataFrame({"r": make_returns(300).values})
        model = fit_hmm(r, n_components=3)
        assert model is not None


# ── label_states_by_statistics ────────────────────────────────────────────────

class TestLabelStates:

    def test_returns_three_labels(self, fitted_model):
        returns = make_returns()
        labels  = label_states_by_statistics(fitted_model, returns)
        assert set(labels.values()) == VALID_REGIMES

    def test_all_states_assigned(self, fitted_model):
        returns = make_returns()
        labels  = label_states_by_statistics(fitted_model, returns)
        assert len(labels) == 3

    def test_each_regime_appears_once(self, fitted_model):
        returns = make_returns()
        labels  = label_states_by_statistics(fitted_model, returns)
        for regime in VALID_REGIMES:
            count = list(labels.values()).count(regime)
            assert count == 1, f"Regime '{regime}' appears {count} times"


# ── detect_regime ─────────────────────────────────────────────────────────────

class TestDetectRegime:

    def test_returns_valid_label(self, fitted_model):
        recent = make_returns(n=100).to_numpy()[-60:]
        regime = detect_regime(fitted_model, recent)
        assert regime in VALID_REGIMES

    def test_accepts_series(self, fitted_model):
        recent = make_returns(n=100).iloc[-60:]
        regime = detect_regime(fitted_model, recent)
        assert regime in VALID_REGIMES

    def test_accepts_numpy_array(self, fitted_model):
        recent = make_returns(n=100).to_numpy()[-60:]
        regime = detect_regime(fitted_model, recent)
        assert regime in VALID_REGIMES

    def test_detect_does_not_crash_on_realistic_data(self):
        """fit + detect on realistic mixed-regime returns must not raise."""
        returns = make_returns(600)
        model   = fit_hmm(returns, n_components=3)
        recent  = returns.to_numpy()[-60:]
        regime  = detect_regime(model, recent)
        assert regime in VALID_REGIMES


# ── get_regime_history ────────────────────────────────────────────────────────

class TestGetRegimeHistory:

    def test_returns_series(self, fitted_model):
        returns = make_returns()
        history = get_regime_history(fitted_model, returns)
        assert isinstance(history, pd.Series)

    def test_index_matches_input(self, fitted_model):
        returns = make_returns()
        history = get_regime_history(fitted_model, returns)
        assert len(history) == len(returns)

    def test_all_values_valid(self, fitted_model):
        returns = make_returns()
        history = get_regime_history(fitted_model, returns)
        assert set(history.unique()).issubset(VALID_REGIMES)

    def test_no_dominant_state(self, fitted_model):
        """No single regime should occupy more than 90% of a 800-day history."""
        returns = make_returns(800)
        history = get_regime_history(fitted_model, returns)
        counts  = history.value_counts(normalize=True)
        for regime, frac in counts.items():
            assert frac < 0.90, f"Regime '{regime}' dominates at {frac:.1%}"


# ── regime_summary ────────────────────────────────────────────────────────────

class TestRegimeSummary:

    def test_returns_dataframe(self, fitted_model):
        returns = make_returns()
        history = get_regime_history(fitted_model, returns)
        df      = regime_summary(history)
        assert isinstance(df, pd.DataFrame)

    def test_has_required_columns(self, fitted_model):
        returns = make_returns()
        history = get_regime_history(fitted_model, returns)
        df      = regime_summary(history)
        # actual columns: "days" (count) and "pct" (0-100)
        for col in ["days", "pct"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_pct_sums_to_100(self, fitted_model):
        returns = make_returns()
        history = get_regime_history(fitted_model, returns)
        df      = regime_summary(history)
        # pct is 0–100 scale, rounding to 1 dp may not be exactly 100
        assert df["pct"].sum() == pytest.approx(100.0, abs=0.5)


# ── Model persistence ─────────────────────────────────────────────────────────

class TestModelPersistence:

    def test_save_and_reload(self, fitted_model):
        """Model survives joblib round-trip and still produces valid labels."""
        returns = make_returns()
        recent  = returns.to_numpy()[-60:]

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
            path = f.name

        joblib.dump(fitted_model, path)
        reloaded = joblib.load(path)

        regime = detect_regime(reloaded, recent)
        assert regime in VALID_REGIMES

        Path(path).unlink()

    def test_reloaded_model_same_prediction(self, fitted_model):
        """Reloaded model must predict the same regime as original."""
        returns = make_returns()
        recent  = returns.to_numpy()[-60:]

        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as f:
            path = f.name

        joblib.dump(fitted_model, path)
        reloaded = joblib.load(path)

        orig     = detect_regime(fitted_model, recent)
        reloaded_pred = detect_regime(reloaded,     recent)
        assert orig == reloaded_pred

        Path(path).unlink()
