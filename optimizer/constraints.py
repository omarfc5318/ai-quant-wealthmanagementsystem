"""
optimizer/constraints.py — Shared constraint builders for cvxpy optimisation problems.
"""

import cvxpy as cp
import numpy as np


def standard_constraints(weights: cp.Variable, n: int, max_weight: float = 0.20) -> list:
    """
    Return the base constraint list used by all optimisers:
      - weights sum to 1  (fully invested)
      - long-only         (no short positions)
      - per-asset cap     (concentration limit)

    max_weight is floored to 1/n to guarantee feasibility regardless of universe size.
    """
    effective_max = max(max_weight, 1.0 / n)
    return [
        cp.sum(weights) == 1,
        weights >= 0,
        weights <= effective_max,
    ]
