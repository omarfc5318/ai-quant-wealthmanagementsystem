"""
explainability/shap_explainer.py — SHAP-based explanations for forecasts and portfolios.

Functions:
    explain_forecast(model, X_sample)
        → (shap_values: np.ndarray, feature_names: list)
    explain_portfolio(weights, expected_returns, cov_matrix)
        → dict with return_contribution and risk_contribution per asset
    get_top_features(shap_values, feature_names, n=10)
        → list of (feature, mean_abs_shap) sorted descending
    shap_bar_chart(shap_values, feature_names, title)
        → matplotlib Figure
"""

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).parent.parent))

from forecasting.base_model import BaseForecaster
from forecasting.linear import LinearForecaster
from forecasting.tree_models import RandomForestForecaster, XGBoostForecaster


# ── Forecast explainability ───────────────────────────────────────────────────

def _get_training_feature_names(model: BaseForecaster) -> list[str] | None:
    """Return the feature names the model was trained on, or None if unknown."""
    if isinstance(model, LinearForecaster):
        if hasattr(model._scaler, "feature_names_in_"):
            return list(model._scaler.feature_names_in_)
    if isinstance(model, (RandomForestForecaster, XGBoostForecaster)):
        if hasattr(model, "_feature_names"):
            return list(model._feature_names)
    return None


def _align_to_training_features(
    model: BaseForecaster,
    X: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Ensure X has exactly the features the model was trained on.

    If X is missing columns that the model expects, fill them with the
    training mean (from the scaler for linear) or 0 (for tree models).
    Returns the padded DataFrame and the list of requested column names
    (for slicing SHAP output back to the caller's columns).
    """
    requested_cols = list(X.columns)
    training_cols  = _get_training_feature_names(model)

    if training_cols is None or set(training_cols) == set(requested_cols):
        return X, requested_cols

    # Build a full DataFrame with training columns; fill missing with training means
    X_full = X.copy()
    if isinstance(model, LinearForecaster) and hasattr(model._scaler, "mean_"):
        means = dict(zip(training_cols, model._scaler.mean_))
    else:
        means = {}

    for col in training_cols:
        if col not in X_full.columns:
            X_full[col] = means.get(col, 0.0)

    # Reorder to match training order
    X_full = X_full[training_cols]
    return X_full, requested_cols


def _get_explainer(model: BaseForecaster, X_background: pd.DataFrame) -> shap.Explainer:
    """
    Select the appropriate SHAP explainer based on model type.

    Tree models  → TreeExplainer  (exact, fast)
    Linear model → LinearExplainer (exact, fast)
    Fallback     → KernelExplainer (model-agnostic, slow — sample background)
    """
    if isinstance(model, (RandomForestForecaster, XGBoostForecaster)):
        return shap.TreeExplainer(model._model)

    if isinstance(model, LinearForecaster):
        X_aligned, _ = _align_to_training_features(model, X_background)
        X_scaled = model._scaler.transform(X_aligned)
        training_cols = _get_training_feature_names(model) or list(X_aligned.columns)
        X_scaled_df = pd.DataFrame(X_scaled, columns=training_cols)
        return shap.LinearExplainer(model._model, X_scaled_df)

    # Generic fallback — subsample background to keep it tractable
    background = shap.sample(X_background, min(100, len(X_background)))
    return shap.KernelExplainer(model.predict, background)


def explain_forecast(
    model: BaseForecaster,
    X_sample: pd.DataFrame,
    X_background: pd.DataFrame | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Compute SHAP values for return forecasts.

    Handles column subsets gracefully: if X_sample has fewer features than
    the model was trained on, missing columns are filled with training means
    and the returned SHAP values are sliced back to X_sample's columns.

    Args:
        model:        A fitted BaseForecaster instance.
        X_sample:     DataFrame of rows to explain.
        X_background: Optional background dataset. If None, X_sample is used.

    Returns:
        (shap_values, feature_names)
            shap_values:   np.ndarray of shape (n_samples, len(X_sample.columns))
            feature_names: list matching X_sample.columns
    """
    if X_background is None:
        X_background = X_sample

    requested_cols = list(X_sample.columns)
    X_full, _ = _align_to_training_features(model, X_sample)
    training_cols = list(X_full.columns)

    explainer = _get_explainer(model, X_background)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if isinstance(model, LinearForecaster):
            X_scaled = model._scaler.transform(X_full)
            X_input  = pd.DataFrame(X_scaled, columns=training_cols)
        else:
            X_input = X_full

        sv = explainer.shap_values(X_input)

    if isinstance(sv, list):
        sv = sv[0]
    sv = np.array(sv)

    # Slice back to only the columns the caller requested
    if set(requested_cols) != set(training_cols):
        col_idx = [training_cols.index(c) for c in requested_cols if c in training_cols]
        sv = sv[:, col_idx]
        returned_names = [training_cols[i] for i in col_idx]
    else:
        returned_names = requested_cols

    return sv, returned_names


# ── Portfolio attribution ─────────────────────────────────────────────────────

def explain_portfolio(
    weights: dict,
    expected_returns: dict,
    cov_matrix: pd.DataFrame,
) -> dict:
    """
    Decompose portfolio into return and risk contributions per asset.

    Return contribution:
        rc_i = w_i * μ_i  (normalised so contributions sum to 1, signed)
    Risk contribution (marginal risk contribution):
        mrc_i = w_i * (Σw)_i / (w'Σw)  (always sums to 1 by construction)

    Args:
        weights:          dict[ticker → weight], weights should sum to 1.
        expected_returns: dict[ticker → annualised expected return].
        cov_matrix:       pd.DataFrame of asset covariances (tickers × tickers).

    Returns:
        {
          'return_contribution': dict[ticker → fraction],
          'risk_contribution':   dict[ticker → fraction],
          'portfolio_return':    float,
          'portfolio_volatility': float,
        }
    """
    tickers = list(weights.keys())
    w  = np.array([weights[t]          for t in tickers])
    mu = np.array([expected_returns[t] for t in tickers])
    sigma = cov_matrix.loc[tickers, tickers].to_numpy(dtype=float)

    # ── Return contribution ───────────────────────────────────────────────────
    raw_rc  = w * mu
    total_r = raw_rc.sum()
    # Normalise: each share of total return (keep sign, sum to 1)
    if abs(total_r) > 1e-10:
        rc_norm = raw_rc / total_r
    else:
        rc_norm = np.ones(len(tickers)) / len(tickers)

    # ── Risk contribution (marginal) ──────────────────────────────────────────
    portfolio_var = float(w @ sigma @ w)
    portfolio_vol = float(np.sqrt(max(portfolio_var, 0)))
    marginal_risk = sigma @ w                        # ∂(σ²)/∂w_i = 2(Σw)_i, drop the 2
    risk_contrib  = w * marginal_risk                # component risk contribution
    total_risk    = risk_contrib.sum()
    if abs(total_risk) > 1e-10:
        rc_risk_norm = risk_contrib / total_risk
    else:
        rc_risk_norm = np.ones(len(tickers)) / len(tickers)

    return {
        "return_contribution":  dict(zip(tickers, rc_norm.tolist())),
        "risk_contribution":    dict(zip(tickers, rc_risk_norm.tolist())),
        "portfolio_return":     float(total_r),
        "portfolio_volatility": portfolio_vol,
    }


# ── Feature ranking ───────────────────────────────────────────────────────────

def get_top_features(
    shap_values: np.ndarray,
    feature_names: list[str],
    n: int = 10,
) -> list[tuple[str, float]]:
    """
    Rank features by mean absolute SHAP value.

    Args:
        shap_values:   np.ndarray of shape (n_samples, n_features).
        feature_names: List of feature names.
        n:             Number of top features to return.

    Returns:
        List of (feature_name, mean_abs_shap) tuples, sorted descending.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    ranked = sorted(zip(feature_names, mean_abs.tolist()), key=lambda x: x[1], reverse=True)
    return ranked[:n]


# ── Visualisation ─────────────────────────────────────────────────────────────

def shap_bar_chart(
    shap_values: np.ndarray,
    feature_names: list[str],
    title: str = "Feature Importance (SHAP)",
    n: int = 10,
) -> plt.Figure:
    """
    Horizontal bar chart of top-n features by mean absolute SHAP value.

    Args:
        shap_values:   np.ndarray of shape (n_samples, n_features).
        feature_names: List of feature column names.
        title:         Figure title.
        n:             Number of features to display.

    Returns:
        matplotlib Figure.
    """
    top = get_top_features(shap_values, feature_names, n=n)
    features, values = zip(*top) if top else ([], [])

    fig, ax = plt.subplots(figsize=(8, max(3, len(features) * 0.5)))
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#111118")

    y_pos = np.arange(len(features))
    bars  = ax.barh(y_pos, values, color="#c8a96e", alpha=0.85, height=0.6)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(features, color="#e8e6e0", fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Mean |SHAP value|", color="#6b6b7a", fontsize=9)
    ax.set_title(title, color="#e8e6e0", fontsize=12, pad=10)
    ax.tick_params(axis="x", colors="#6b6b7a")

    for spine in ax.spines.values():
        spine.set_edgecolor("#1e1e2e")

    fig.tight_layout()
    return fig


def portfolio_attribution_chart(
    attribution: dict,
    title: str = "Portfolio Attribution",
) -> plt.Figure:
    """
    Side-by-side bar chart of return and risk contribution per asset.

    Args:
        attribution: Output of explain_portfolio().
        title:       Figure title.

    Returns:
        matplotlib Figure.
    """
    rc   = attribution["return_contribution"]
    risk = attribution["risk_contribution"]
    tickers = list(rc.keys())

    x    = np.arange(len(tickers))
    w    = 0.35
    fig, ax = plt.subplots(figsize=(max(6, len(tickers) * 1.2), 5))
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#111118")

    ax.bar(x - w/2, [rc[t]   for t in tickers], w, label="Return contrib",  color="#4ade80", alpha=0.8)
    ax.bar(x + w/2, [risk[t] for t in tickers], w, label="Risk contrib",    color="#f87171", alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(tickers, color="#e8e6e0", fontsize=10)
    ax.set_ylabel("Fraction of total", color="#6b6b7a", fontsize=9)
    ax.set_title(title, color="#e8e6e0", fontsize=12, pad=10)
    ax.tick_params(axis="y", colors="#6b6b7a")
    ax.axhline(0, color="#1e1e2e", linewidth=0.8)
    ax.legend(facecolor="#1e1e2e", edgecolor="#c8a96e", labelcolor="#e8e6e0", fontsize=9)

    for spine in ax.spines.values():
        spine.set_edgecolor("#1e1e2e")

    fig.tight_layout()
    return fig
