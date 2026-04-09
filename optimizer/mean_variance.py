"""
optimizer/mean_variance.py — Mean-variance portfolio optimisation via cvxpy.

Three solvers:
    optimize()        — MVO: maximise w'μ - (λ/2) w'Σw
    max_sharpe()      — Maximise Sharpe ratio (Markowitz transform)
    min_volatility()  — Minimise portfolio variance

All functions return a dict[ticker → weight] or None if infeasible.
"""

import logging
import warnings

import cvxpy as cp
import numpy as np
import pandas as pd

from optimizer.constraints import standard_constraints

logger = logging.getLogger(__name__)


def _to_arrays(
    expected_returns: dict | None,
    cov_matrix: pd.DataFrame,
) -> tuple[np.ndarray | None, np.ndarray, list[str]]:
    """Extract tickers, μ vector, and Σ matrix as numpy arrays."""
    tickers = list(cov_matrix.columns)
    sigma = cov_matrix.loc[tickers, tickers].to_numpy(dtype=float)
    mu = None
    if expected_returns is not None:
        mu = np.array([expected_returns[t] for t in tickers], dtype=float)
    return mu, sigma, tickers


def _solve(problem: cp.Problem, weights: cp.Variable, tickers: list[str], label: str) -> dict | None:
    """Solve a cvxpy problem and return a weights dict, or None on failure."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            problem.solve(solver=cp.CLARABEL, verbose=False)
    except cp.SolverError as e:
        logger.warning("%s — solver error: %s", label, e)
        return None

    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        logger.warning("%s — infeasible or unbounded (status: %s)", label, problem.status)
        return None

    w = np.array(weights.value, dtype=float)
    w = np.clip(w, 0, None)
    w /= w.sum()  # re-normalise after clipping for numerical stability
    return dict(zip(tickers, w.tolist()))


# ── MVO ───────────────────────────────────────────────────────────────────────

def optimize(
    expected_returns: dict,
    cov_matrix: pd.DataFrame,
    lambda_: float,
    max_weight: float = 0.20,
) -> dict | None:
    """
    Mean-variance optimisation.

    Maximises:  w'μ - (λ/2) w'Σw
    Subject to: sum(w) = 1, w >= 0, w <= max_weight

    Args:
        expected_returns: dict mapping ticker → annualised expected return.
        cov_matrix:       Square DataFrame (tickers × tickers) of return covariances.
        lambda_:          Risk-aversion parameter (from user profile). Higher = more conservative.
        max_weight:       Per-asset weight cap (default 0.20 = 20%).

    Returns:
        dict[ticker, weight] or None if infeasible.
    """
    mu, sigma, tickers = _to_arrays(expected_returns, cov_matrix)
    n = len(tickers)
    w = cp.Variable(n)

    portfolio_return   = mu @ w
    portfolio_variance = cp.quad_form(w, sigma)
    objective = cp.Maximize(portfolio_return - (lambda_ / 2) * portfolio_variance)
    constraints = standard_constraints(w, n, max_weight)

    return _solve(cp.Problem(objective, constraints), w, tickers, "MVO")


# ── Max Sharpe ────────────────────────────────────────────────────────────────

def max_sharpe(
    expected_returns: dict,
    cov_matrix: pd.DataFrame,
    rf: float = 0.05,
    max_weight: float = 0.20,
) -> dict | None:
    """
    Maximise the Sharpe ratio using the Markowitz variable substitution.

    Transforms the fractional program into a convex QP:
        let y = w / (w'(μ - rf))  →  minimise y'Σy
        subject to: (μ - rf)'y = 1, y >= 0

    Then recovers w = y / sum(y) and applies max_weight cap.

    Args:
        expected_returns: dict mapping ticker → annualised expected return.
        cov_matrix:       Square DataFrame of covariances.
        rf:               Risk-free rate (default 5%).
        max_weight:       Per-asset weight cap enforced post-normalisation.

    Returns:
        dict[ticker, weight] or None if infeasible.
    """
    mu, sigma, tickers = _to_arrays(expected_returns, cov_matrix)
    n = len(tickers)
    excess = mu - rf

    if np.all(excess <= 0):
        logger.warning("max_sharpe — all expected returns <= rf; falling back to min_volatility.")
        return min_volatility(cov_matrix, max_weight)

    # Markowitz transform: y = w / κ where κ = (μ - rf)'w
    # w_i <= max_weight  ⟺  y_i <= max_weight * sum(y)  (linear in y)
    effective_max = max(max_weight, 1.0 / n)
    y = cp.Variable(n)
    objective = cp.Minimize(cp.quad_form(y, sigma))
    constraints = [
        excess @ y == 1,
        y >= 0,
        y <= effective_max * cp.sum(y),   # enforces per-asset cap after normalisation
    ]

    problem = cp.Problem(objective, constraints)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            problem.solve(solver=cp.CLARABEL, verbose=False)
    except cp.SolverError as e:
        logger.warning("max_sharpe — solver error: %s", e)
        return None

    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        logger.warning("max_sharpe — infeasible (status: %s)", problem.status)
        return None

    y_val = np.array(y.value, dtype=float)
    y_val = np.clip(y_val, 0, None)
    if y_val.sum() == 0:
        return None
    w = y_val / y_val.sum()
    return dict(zip(tickers, w.tolist()))


# ── Min Volatility ────────────────────────────────────────────────────────────

def min_volatility(
    cov_matrix: pd.DataFrame,
    max_weight: float = 0.20,
) -> dict | None:
    """
    Minimum variance portfolio.

    Minimises:  w'Σw
    Subject to: sum(w) = 1, w >= 0, w <= max_weight

    Args:
        cov_matrix: Square DataFrame of covariances.
        max_weight: Per-asset weight cap (default 0.20).

    Returns:
        dict[ticker, weight] or None if infeasible.
    """
    _, sigma, tickers = _to_arrays(None, cov_matrix)
    n = len(tickers)
    w = cp.Variable(n)

    objective   = cp.Minimize(cp.quad_form(w, sigma))
    constraints = standard_constraints(w, n, max_weight)

    return _solve(cp.Problem(objective, constraints), w, tickers, "MinVol")
