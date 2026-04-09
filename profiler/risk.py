"""
profiler/risk.py — User risk profiling: score computation, lambda mapping, DB persistence.

Risk score formula (weighted sum, normalised to [0, 1]):
    - risk_tolerance (self-rated 1–10)  : weight 0.35
    - investment horizon (years)        : weight 0.25  (longer → more risk capacity)
    - age (inverted, younger → riskier) : weight 0.20
    - income                            : weight 0.10
    - goal                              : weight 0.10

Lambda mapping (MVO risk-aversion):
    Higher risk score → more risk-tolerant → lower lambda.
    Range: lambda ∈ [0.5, 10.0]
    Formula: lambda = 10.0 - (risk_score * 9.5)
"""

import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).parent.parent))


# ── Data model ────────────────────────────────────────────────────────────────

GOAL_SCORES = {
    "preservation": 0.0,
    "income":       0.33,
    "balanced":     0.66,
    "growth":       1.0,
}

Goal = Literal["preservation", "income", "balanced", "growth"]


@dataclass
class UserProfile:
    age:            int    # years
    income:         float  # annual, USD
    horizon:        int    # investment horizon in years
    goal:           Goal
    risk_tolerance: int    # self-rated 1–10


# ── Scoring ───────────────────────────────────────────────────────────────────

def _norm_age(age: int) -> float:
    """Younger → higher score. Clamp to [20, 80]."""
    age = max(20, min(80, age))
    return 1.0 - (age - 20) / 60.0


def _norm_horizon(horizon: int) -> float:
    """Longer horizon → higher score. Clamp to [1, 40]."""
    horizon = max(1, min(40, horizon))
    return (horizon - 1) / 39.0


def _norm_income(income: float) -> float:
    """Higher income → slightly higher score. Log-scale, clamp to [$20k, $1M]."""
    import math
    income = max(20_000, min(1_000_000, income))
    return (math.log(income) - math.log(20_000)) / (math.log(1_000_000) - math.log(20_000))


def _norm_tolerance(risk_tolerance: int) -> float:
    """Self-rated 1–10 → [0, 1]."""
    return (max(1, min(10, risk_tolerance)) - 1) / 9.0


def _norm_goal(goal: str) -> float:
    return GOAL_SCORES.get(goal.lower(), 0.5)


def compute_risk_score(profile: UserProfile) -> float:
    """
    Compute a scalar risk score in [0, 1].
    0 = maximally conservative, 1 = maximally aggressive.
    """
    score = (
        0.35 * _norm_tolerance(profile.risk_tolerance) +
        0.25 * _norm_horizon(profile.horizon) +
        0.20 * _norm_age(profile.age) +
        0.10 * _norm_income(profile.income) +
        0.10 * _norm_goal(profile.goal)
    )
    return round(float(score), 6)


def map_to_lambda(risk_score: float) -> float:
    """
    Map risk score [0, 1] to MVO lambda [10.0, 0.5].
    Higher risk score → more risk-tolerant → lower lambda (less penalty on variance).
    """
    risk_score = max(0.0, min(1.0, risk_score))
    lam = 10.0 - (risk_score * 9.5)
    return round(float(lam), 4)


# ── DB persistence ────────────────────────────────────────────────────────────

def save_profile(profile: UserProfile, db_session) -> str:
    """
    Persist a UserProfile to the user_profiles table.

    Args:
        profile:    UserProfile dataclass instance.
        db_session: SQLAlchemy session (from get_session() context manager).

    Returns:
        profile_id as a UUID string.
    """
    from sqlalchemy import text

    risk_score = compute_risk_score(profile)
    lam = map_to_lambda(risk_score)
    profile_id = str(uuid.uuid4())

    db_session.execute(text("""
        INSERT INTO user_profiles
            (id, age, income, horizon, goal, risk_tolerance, risk_score, lambda)
        VALUES
            (:id, :age, :income, :horizon, :goal, :risk_tolerance, :risk_score, :lambda)
    """), {
        "id":             profile_id,
        "age":            profile.age,
        "income":         profile.income,
        "horizon":        profile.horizon,
        "goal":           profile.goal,
        "risk_tolerance": profile.risk_tolerance,
        "risk_score":     risk_score,
        "lambda":         lam,
    })

    return profile_id
