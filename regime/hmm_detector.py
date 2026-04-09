"""
regime/hmm_detector.py — Market regime detection via Gaussian Hidden Markov Model.

States are labelled post-hoc by their statistics:
    bull     — highest mean return
    bear     — lowest mean return
    high_vol — highest return variance (may overlap with bull/bear; resolved by exclusion)

CLI usage:
    python regime/hmm_detector.py --ticker SPY
    python regime/hmm_detector.py --ticker SPY --n-components 3 --start 2018-01-01
"""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; switch to "TkAgg" if you want a window
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

sys.path.insert(0, str(Path(__file__).parent.parent))

REGIME_COLORS = {"bull": "#4ade80", "bear": "#f87171", "high_vol": "#facc15"}
VALID_LABELS = {"bull", "bear", "high_vol"}


# ── Internal helper ───────────────────────────────────────────────────────────

def _to_obs_array(returns_input) -> tuple[np.ndarray, pd.Index | None]:
    """
    Normalise any of the accepted input types to a (n, 1) numpy array + optional index.

    Accepted inputs:
        - np.ndarray  (1-D or 2-D with shape (n,1))
        - pd.Series   (values used; index preserved)
        - pd.DataFrame with a 'return_1d' column
    """
    if isinstance(returns_input, np.ndarray):
        arr = returns_input.ravel()
        mask = ~np.isnan(arr)
        return arr[mask].reshape(-1, 1), None

    if isinstance(returns_input, pd.Series):
        clean = returns_input.dropna()
        return clean.to_numpy().reshape(-1, 1), clean.index

    if isinstance(returns_input, pd.DataFrame):
        col = "return_1d" if "return_1d" in returns_input.columns else returns_input.columns[0]
        if "date" in returns_input.columns:
            returns_input = returns_input.set_index("date")
        clean = returns_input[col].dropna()
        return clean.to_numpy().reshape(-1, 1), clean.index

    raise TypeError(f"Unsupported returns type: {type(returns_input)}")


# ── Core HMM functions ────────────────────────────────────────────────────────

def fit_hmm(returns_input, n_components: int = 3) -> GaussianHMM:
    """
    Fit a Gaussian HMM on daily returns.

    Args:
        returns_input: Any of: np.ndarray (1-D or (n,1)), pd.Series,
                       or pd.DataFrame with a 'return_1d' column.
        n_components:  Number of hidden states (default 3).

    Returns:
        Fitted GaussianHMM instance.
    """
    obs, _ = _to_obs_array(returns_input)

    model = GaussianHMM(
        n_components=n_components,
        covariance_type="full",
        n_iter=200,
        random_state=42,
        tol=1e-4,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(obs)

    return model


def label_states_by_statistics(
    model: GaussianHMM,
    returns_input,
) -> dict[int, str]:
    """
    Assign a human-readable label to each HMM state based on empirical statistics.

    Labelling rules (applied in order, each state used at most once):
        1. Highest mean return  → 'bull'
        2. Lowest mean return   → 'bear'
        3. Remaining state(s)   → 'high_vol'

    Args:
        model:          Fitted GaussianHMM.
        returns_input:  np.ndarray, pd.Series, or pd.DataFrame (same flexibility as fit_hmm).

    Returns:
        dict mapping state index (int) → label (str).
    """
    obs, _ = _to_obs_array(returns_input)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        states = model.predict(obs)

    n = model.n_components
    state_means: dict[int, float] = {}
    for s in range(n):
        mask = states == s
        vals = obs[mask, 0]
        state_means[s] = float(vals.mean()) if mask.any() else 0.0

    labels: dict[int, str] = {}
    remaining = set(range(n))

    bull_state = max(remaining, key=lambda s: state_means[s])
    labels[bull_state] = "bull"
    remaining.remove(bull_state)

    bear_state = min(remaining, key=lambda s: state_means[s])
    labels[bear_state] = "bear"
    remaining.remove(bear_state)

    for s in remaining:
        labels[s] = "high_vol"

    return labels


def detect_regime(model: GaussianHMM, recent_returns) -> str:
    """
    Predict the current market regime from recent return observations.

    Args:
        model:          Fitted GaussianHMM.
        recent_returns: np.ndarray, pd.Series, or pd.DataFrame of recent returns.

    Returns:
        str: 'bull', 'bear', or 'high_vol'.
    """
    obs, _ = _to_obs_array(recent_returns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        states = model.predict(obs)

    current_state = int(states[-1])
    state_labels = label_states_by_statistics(model, recent_returns)
    return state_labels[current_state]


def get_regime_history(
    model: GaussianHMM,
    returns_input,
) -> pd.Series:
    """
    Return a Series of regime labels for every date in the input.

    Args:
        model:          Fitted GaussianHMM.
        returns_input:  np.ndarray, pd.Series (date-indexed), or pd.DataFrame.

    Returns:
        pd.Series of strings ('bull'|'bear'|'high_vol') indexed by date (if available).
    """
    obs, index = _to_obs_array(returns_input)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        states = model.predict(obs)

    state_labels = label_states_by_statistics(model, returns_input)
    regime_labels = pd.Series(
        [state_labels[s] for s in states],
        index=index if index is not None else range(len(states)),
        name="regime",
    )
    return regime_labels


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_regime_history(
    returns_df: pd.DataFrame,
    regime_series: pd.Series,
    title: str = "Market Regime History",
) -> plt.Figure:
    """
    Plot cumulative returns shaded by detected regime.

    Args:
        returns_df:    DataFrame with 'return_1d' column and date index.
        regime_series: pd.Series of regime labels (from get_regime_history).
        title:         Figure title.

    Returns:
        matplotlib Figure.
    """
    # Accept DataFrame, Series, or numpy array for returns
    if isinstance(returns_df, pd.Series):
        ret_series = returns_df.dropna()
    elif isinstance(returns_df, pd.DataFrame):
        df = returns_df.copy()
        if "date" in df.columns:
            df = df.set_index("date")
        df = df.sort_index()
        col = "return_1d" if "return_1d" in df.columns else df.columns[0]
        ret_series = df[col].fillna(0)
    else:
        ret_series = pd.Series(returns_df.ravel())

    cum_returns = (1 + ret_series.fillna(0)).cumprod()
    common_idx  = cum_returns.index.intersection(regime_series.index)
    cum_returns  = cum_returns.loc[common_idx]
    regime_aligned = regime_series.reindex(common_idx)

    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#111118")

    # Shade regime periods
    prev_label = None
    start_date = None
    for date, label in regime_aligned.items():
        if label != prev_label:
            if prev_label is not None:
                ax.axvspan(start_date, date,
                           alpha=0.25,
                           color=REGIME_COLORS.get(prev_label, "#888"),
                           label=f"_{prev_label}")
            start_date = date
            prev_label = label
    if prev_label is not None:
        ax.axvspan(start_date, cum_returns.index[-1],
                   alpha=0.25,
                   color=REGIME_COLORS.get(prev_label, "#888"))

    # Cumulative return line
    ax.plot(cum_returns.index, cum_returns.values, color="#c8a96e", linewidth=1.2, zorder=3)

    # Legend patches
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=REGIME_COLORS["bull"],     alpha=0.5, label="Bull"),
        Patch(facecolor=REGIME_COLORS["bear"],     alpha=0.5, label="Bear"),
        Patch(facecolor=REGIME_COLORS["high_vol"], alpha=0.5, label="High Vol"),
    ]
    ax.legend(handles=legend_elements, loc="upper left",
              facecolor="#1e1e2e", edgecolor="#c8a96e", labelcolor="#e8e6e0", fontsize=9)

    ax.set_title(title, color="#e8e6e0", fontsize=13, pad=10)
    ax.set_xlabel("Date", color="#6b6b7a", fontsize=9)
    ax.set_ylabel("Cumulative Return", color="#6b6b7a", fontsize=9)
    ax.tick_params(colors="#6b6b7a")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    fig.autofmt_xdate()

    for spine in ax.spines.values():
        spine.set_edgecolor("#1e1e2e")

    fig.tight_layout()
    return fig


# ── Regime distribution summary ───────────────────────────────────────────────

def regime_summary(regime_series: pd.Series) -> pd.DataFrame:
    """Return a DataFrame with count and % of days in each regime."""
    counts = regime_series.value_counts()
    pct    = (counts / counts.sum() * 100).round(1)
    return pd.DataFrame({"days": counts, "pct": pct})


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args():
    parser = argparse.ArgumentParser(description="Fit HMM and detect market regimes.")
    parser.add_argument("--ticker",       required=True,          help="Ticker symbol e.g. SPY")
    parser.add_argument("--n-components", type=int, default=3,    help="Number of HMM states (default 3)")
    parser.add_argument("--start",        default="2015-01-01",   help="Start date YYYY-MM-DD")
    parser.add_argument("--end",          default=None,           help="End date YYYY-MM-DD")
    parser.add_argument("--save-plot",    default=None,           help="Path to save the figure (e.g. regime.png)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    from data.loader import load_features
    ticker = args.ticker.upper()

    print(f"Loading features for {ticker}...")
    feat_df = load_features([ticker], start=args.start, end=args.end)
    if feat_df.empty:
        print(f"No data for {ticker}. Run data/features.py first.")
        sys.exit(1)

    print(f"Fitting {args.n_components}-state HMM on {len(feat_df)} observations...")
    model = fit_hmm(feat_df, n_components=args.n_components)
    print(f"  Log-likelihood: {model.score(feat_df['return_1d'].dropna().to_numpy().reshape(-1,1)):.2f}")

    state_labels = label_states_by_statistics(model, feat_df)
    print(f"  State labels: {state_labels}")

    regime_hist = get_regime_history(model, feat_df)
    current_regime = detect_regime(model, feat_df["return_1d"].dropna().to_numpy()[-60:])

    print(f"\nCurrent regime (last 60 days): {current_regime.upper()}")
    print("\nRegime distribution:")
    print(regime_summary(regime_hist).to_string())

    if args.save_plot:
        fig = plot_regime_history(feat_df.set_index("date") if "date" in feat_df.columns else feat_df,
                                  regime_hist, title=f"{ticker} — Regime History")
        fig.savefig(args.save_plot, dpi=150, bbox_inches="tight", facecolor="#0a0a0f")
        print(f"\nPlot saved → {args.save_plot}")
    else:
        fig = plot_regime_history(feat_df.set_index("date") if "date" in feat_df.columns else feat_df,
                                  regime_hist, title=f"{ticker} — Regime History")
        out = Path("regime_history.png")
        fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="#0a0a0f")
        print(f"\nPlot saved → {out}")
