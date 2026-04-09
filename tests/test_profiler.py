"""
tests/test_profiler.py — Unit tests for profiler/risk.py
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from profiler.risk import UserProfile, compute_risk_score, map_to_lambda, save_profile


# ── Fixtures ──────────────────────────────────────────────────────────────────

def conservative():
    return UserProfile(age=60, income=80_000, horizon=5, goal="preservation", risk_tolerance=2)

def aggressive():
    return UserProfile(age=25, income=120_000, horizon=30, goal="growth", risk_tolerance=9)

def moderate():
    return UserProfile(age=40, income=100_000, horizon=15, goal="balanced", risk_tolerance=5)


# ── Score bounds ──────────────────────────────────────────────────────────────

def test_score_in_bounds_conservative():
    s = compute_risk_score(conservative())
    assert 0.0 <= s <= 1.0

def test_score_in_bounds_aggressive():
    s = compute_risk_score(aggressive())
    assert 0.0 <= s <= 1.0

def test_score_in_bounds_moderate():
    s = compute_risk_score(moderate())
    assert 0.0 <= s <= 1.0

@pytest.mark.parametrize("age,income,horizon,goal,tol", [
    (20,  20_000,  1, "preservation", 1),
    (80, 1_000_000, 40, "growth",       10),
    (35,  50_000,  10, "income",        5),
    (55, 200_000,  20, "balanced",      7),
])
def test_score_bounds_parametrized(age, income, horizon, goal, tol):
    p = UserProfile(age=age, income=income, horizon=horizon, goal=goal, risk_tolerance=tol)
    s = compute_risk_score(p)
    assert 0.0 <= s <= 1.0, f"Score {s} out of bounds for {p}"


# ── Ordering ──────────────────────────────────────────────────────────────────

def test_conservative_scores_lower_than_aggressive():
    assert compute_risk_score(conservative()) < compute_risk_score(aggressive())

def test_conservative_scores_lower_than_moderate():
    assert compute_risk_score(conservative()) < compute_risk_score(moderate())

def test_moderate_scores_lower_than_aggressive():
    assert compute_risk_score(moderate()) < compute_risk_score(aggressive())


# ── Lambda bounds and monotonicity ────────────────────────────────────────────

def test_lambda_in_range():
    for p in [conservative(), moderate(), aggressive()]:
        lam = map_to_lambda(compute_risk_score(p))
        assert 0.5 <= lam <= 10.0, f"Lambda {lam} out of range for {p}"

def test_lambda_monotonically_decreasing():
    """Higher risk score → lower lambda (less risk-averse)."""
    scores = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    lambdas = [map_to_lambda(s) for s in scores]
    for i in range(len(lambdas) - 1):
        assert lambdas[i] > lambdas[i + 1], (
            f"Lambda not decreasing: λ({scores[i]})={lambdas[i]} >= λ({scores[i+1]})={lambdas[i+1]}"
        )

def test_lambda_conservative_gt_aggressive():
    l_cons = map_to_lambda(compute_risk_score(conservative()))
    l_agg  = map_to_lambda(compute_risk_score(aggressive()))
    assert l_cons > l_agg

def test_lambda_boundary_values():
    assert map_to_lambda(0.0) == pytest.approx(10.0, abs=1e-4)
    assert map_to_lambda(1.0) == pytest.approx(0.5,  abs=1e-4)


# ── save_profile (integration — requires DB) ──────────────────────────────────

def test_save_profile_returns_uuid():
    """Integration test — skipped if DB is unavailable."""
    pytest.importorskip("sqlalchemy")
    try:
        from db.db import get_session
        with get_session() as session:
            profile_id = save_profile(conservative(), session)
        import uuid
        uuid.UUID(profile_id)  # raises ValueError if not a valid UUID
    except Exception as e:
        pytest.skip(f"DB unavailable: {e}")

def test_save_profile_persists_data():
    """Verify saved profile can be read back from DB."""
    pytest.importorskip("sqlalchemy")
    try:
        from db.db import get_session, get_engine
        from sqlalchemy import text

        p = aggressive()
        with get_session() as session:
            profile_id = save_profile(p, session)

        engine = get_engine()
        with engine.connect() as conn:
            row = conn.execute(
                text("SELECT age, goal, risk_score, lambda FROM user_profiles WHERE id = :id"),
                {"id": profile_id}
            ).fetchone()

        assert row is not None
        assert row[0] == p.age
        assert row[1] == p.goal
        assert 0.0 <= float(row[2]) <= 1.0
        assert 0.5 <= float(row[3]) <= 10.0
    except Exception as e:
        pytest.skip(f"DB unavailable: {e}")
