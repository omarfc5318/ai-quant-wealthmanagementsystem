"""
risk/stress_test.py — Historical scenario stress testing and custom shock analysis.

Scenarios:
    gfc2008   — Global Financial Crisis: 2008-09-01 to 2009-03-31
    covid2020 — COVID crash: 2020-02-19 to 2020-03-23
    dotcom    — Dot-com bust: 2000-03-01 to 2002-10-09
    custom    — User-defined date range or instantaneous ± shock %

Usage:
    from risk.stress_test import get_scenario_returns, apply_stress, run_all_scenarios
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

# ── Scenario definitions ──────────────────────────────────────────────────────

SCENARIOS: dict[str, dict] = {
    "gfc2008": {
        "label": "Global Financial Crisis",
        "start": "2008-09-01",
        "end":   "2009-03-31",
    },
    "covid2020": {
        "label": "COVID-19 Crash",
        "start": "2020-02-19",
        "end":   "2020-03-23",
    },
    "dotcom": {
        "label": "Dot-com Bust",
        "start": "2000-03-01",
        "end":   "2002-10-09",
    },
}


# ── Core functions ────────────────────────────────────────────────────────────

def get_scenario_returns(
    prices_df: pd.DataFrame,
    scenario: str,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    """
    Slice price data to a historical stress scenario and compute daily returns.

    Args:
        prices_df: Wide DataFrame (date index × ticker columns) of adj_close prices.
                   OR long-format DataFrame with columns [date, ticker, adj_close].
        scenario:  One of 'gfc2008', 'covid2020', 'dotcom', 'custom'.
        start:     Required when scenario='custom'; YYYY-MM-DD string.
        end:       Required when scenario='custom'; YYYY-MM-DD string.

    Returns:
        Wide DataFrame (date × ticker) of daily pct returns for the scenario window.
        Empty DataFrame if the scenario dates are outside the available data range.
    """
    # Normalise to wide format (date index × ticker columns)
    if isinstance(prices_df.index, pd.DatetimeIndex) or (
        not isinstance(prices_df.index, pd.RangeIndex) and "ticker" not in prices_df.columns
    ):
        wide = prices_df.copy()
    elif "ticker" in prices_df.columns and "adj_close" in prices_df.columns:
        # Long format → pivot
        df = prices_df.copy()
        if "date" in df.columns:
            df = df.set_index("date")
        wide = df.pivot(columns="ticker", values="adj_close")
    else:
        wide = prices_df.copy()

    wide.index = pd.to_datetime(wide.index)
    wide = wide.sort_index()

    if scenario == "custom":
        if start is None or end is None:
            raise ValueError("scenario='custom' requires both start= and end= dates.")
        s, e = pd.Timestamp(start), pd.Timestamp(end)
    elif scenario in SCENARIOS:
        s = pd.Timestamp(SCENARIOS[scenario]["start"])
        e = pd.Timestamp(SCENARIOS[scenario]["end"])
    else:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose from: {list(SCENARIOS)} + 'custom'")

    window = wide.loc[s:e]
    if window.empty:
        return pd.DataFrame()

    returns = window.pct_change().dropna(how="all")
    return returns


def apply_stress(
    weights: dict,
    scenario_returns: pd.DataFrame,
) -> float:
    """
    Apply portfolio weights to scenario returns and return the total portfolio return.

    Args:
        weights:          dict[ticker → weight], should sum to 1.
        scenario_returns: Wide DataFrame (date × ticker) of daily returns.

    Returns:
        Scalar total portfolio return over the scenario period (e.g. -0.34 = -34%).
        Returns 0.0 if no data is available.
    """
    if scenario_returns.empty:
        return 0.0

    # Align tickers — only use assets present in both weights and scenario
    common = [t for t in weights if t in scenario_returns.columns]
    if not common:
        return 0.0

    w = np.array([weights[t] for t in common])
    w = w / w.sum()  # re-normalise in case of partial coverage

    daily_port = scenario_returns[common].fillna(0) @ w
    total_return = float((1 + daily_port).prod() - 1)
    return total_return


def apply_stress_series(
    weights: dict,
    scenario_returns: pd.DataFrame,
) -> pd.Series:
    """
    Same as apply_stress but returns the full daily return Series.
    Used internally by scenario_summary and for chart generation.
    """
    if scenario_returns.empty:
        return pd.Series(dtype=float)

    common = [t for t in weights if t in scenario_returns.columns]
    if not common:
        return pd.Series(dtype=float)

    w = np.array([weights[t] for t in common])
    w = w / w.sum()
    return scenario_returns[common].fillna(0) @ w


def scenario_summary(
    weights: dict,
    prices_df: pd.DataFrame,
    scenario: str,
    start: str | None = None,
    end: str | None = None,
) -> dict:
    """
    Full summary for a single scenario: total return, max drawdown, worst day.

    Args:
        weights:   dict[ticker → weight].
        prices_df: Price data (wide or long format).
        scenario:  Scenario key or 'custom'.
        start/end: Required if scenario='custom'.

    Returns:
        dict with scenario metadata and performance stats.
    """
    scen_returns = get_scenario_returns(prices_df, scenario, start=start, end=end)
    port_returns = apply_stress_series(weights, scen_returns)

    if port_returns.empty:
        label = SCENARIOS.get(scenario, {}).get("label", scenario)
        return {
            "scenario":     scenario,
            "label":        label,
            "start":        start or SCENARIOS.get(scenario, {}).get("start"),
            "end":          end   or SCENARIOS.get(scenario, {}).get("end"),
            "n_days":       0,
            "total_return": None,
            "max_drawdown": None,
            "worst_day":    None,
            "note":         "No data available for this scenario window",
        }

    cumulative  = (1 + port_returns).cumprod()
    total_ret   = float(cumulative.iloc[-1] - 1)
    roll_max    = cumulative.cummax()
    drawdown    = (cumulative - roll_max) / roll_max
    max_dd      = float(drawdown.min())
    worst_day   = float(port_returns.min())
    label       = SCENARIOS.get(scenario, {}).get("label", "Custom")

    return {
        "scenario":     scenario,
        "label":        label,
        "start":        str(port_returns.index[0].date()),
        "end":          str(port_returns.index[-1].date()),
        "n_days":       len(port_returns),
        "total_return": round(total_ret,  4),
        "max_drawdown": round(max_dd,     4),
        "worst_day":    round(worst_day,  4),
    }


def custom_shock(
    weights: dict,
    shock_pct: float,
) -> dict:
    """
    Apply an instantaneous percentage shock to the whole portfolio.

    Args:
        weights:   dict[ticker → weight].
        shock_pct: Shock magnitude as a fraction (e.g. -0.20 = −20%).

    Returns:
        dict with portfolio_shock (weighted average shock).
    """
    port_shock = sum(weights[t] * shock_pct for t in weights)
    return {
        "scenario":        "custom_shock",
        "shock_pct":       shock_pct,
        "portfolio_shock": round(port_shock, 6),
        "note":            f"Instantaneous {shock_pct:+.1%} shock applied uniformly",
    }


def run_all_scenarios(
    weights: dict,
    prices_df: pd.DataFrame,
    extra_shocks: list[float] | None = None,
) -> list[dict]:
    """
    Run all named scenarios + optional custom shocks and return a summary table.

    Args:
        weights:      dict[ticker → weight].
        prices_df:    Price data.
        extra_shocks: Optional list of shock magnitudes (e.g. [-0.20, -0.40]).

    Returns:
        List of scenario summary dicts.
    """
    results = []
    for scenario in SCENARIOS:
        results.append(scenario_summary(weights, prices_df, scenario))

    for shock in (extra_shocks or [-0.20, 0.20, -0.40, 0.40]):
        results.append(custom_shock(weights, shock))

    return results


def stress_table(results: list[dict]) -> pd.DataFrame:
    """Convert run_all_scenarios output to a readable DataFrame."""
    rows = []
    for r in results:
        rows.append({
            "Scenario":      r.get("label", r.get("scenario")),
            "Period":        f"{r.get('start','')} → {r.get('end','')}",
            "Days":          r.get("n_days", "—"),
            "Total Return":  f"{r['total_return']:+.1%}" if r.get("total_return") is not None else r.get("portfolio_shock", "—"),
            "Max Drawdown":  f"{r['max_drawdown']:+.1%}" if r.get("max_drawdown") is not None else "—",
            "Worst Day":     f"{r['worst_day']:+.2%}"    if r.get("worst_day")    is not None else "—",
        })
    return pd.DataFrame(rows)
