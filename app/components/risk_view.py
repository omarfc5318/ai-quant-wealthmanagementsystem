"""
app/components/risk_view.py — Risk metrics dashboard.

Features:
  - st.metric cards for Sharpe, VaR, MaxDD, Volatility, CVaR, Sortino
  - Drawdown chart
  - Stress test results table
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


@st.cache_data(show_spinner="Running stress tests…")
def _run_stress(weights_items: tuple, prices_tickers: tuple, start: str, end: str):
    """Cached stress test. weights_items = tuple of (ticker, weight) pairs."""
    from data.loader import load_adj_close_matrix
    from risk.stress_test import run_all_scenarios, stress_table

    weights = dict(weights_items)
    tickers = list(prices_tickers)
    prices  = load_adj_close_matrix(tickers, start=start, end=end)
    results = run_all_scenarios(weights, prices)
    return stress_table(results)


def _drawdown_chart(portfolio_values: pd.Series) -> go.Figure:
    roll_max = portfolio_values.cummax()
    drawdown = (portfolio_values - roll_max) / roll_max * 100

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=drawdown.index,
        y=drawdown.values,
        fill="tozeroy",
        fillcolor="rgba(229,57,53,0.25)",
        line=dict(color="#E53935", width=1.5),
        name="Drawdown",
        hovertemplate="%{x|%Y-%m-%d}<br>Drawdown: %{y:.2f}%<extra></extra>",
    ))
    fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=0.8)
    fig.update_layout(
        title="Portfolio Drawdown",
        xaxis_title="Date",
        yaxis_title="Drawdown (%)",
        height=320,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    return fig


def render() -> None:
    st.header("🛡️ Risk Analysis")

    from pipeline.orchestrator import PipelineResult
    result: PipelineResult = st.session_state["pipeline_result"]
    r = result.risk_report

    # ── Metric cards ──────────────────────────────────────────────────────────
    st.subheader("Risk Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Sharpe Ratio", f"{r['sharpe']:.3f}",
        help="Annualised excess return per unit of volatility (rf=5%)",
    )
    m2.metric(
        "Sortino Ratio", f"{r['sortino']:.3f}",
        help="Like Sharpe but penalises only downside deviation",
    )
    m3.metric(
        "Max Drawdown", f"{r['max_drawdown']:.2%}",
        help="Worst peak-to-trough loss over the backtest period",
    )
    m4.metric(
        "Ann. Volatility", f"{r['volatility']:.2%}",
        help="Annualised standard deviation of daily returns",
    )

    st.divider()
    v1, v2, v3, v4 = st.columns(4)
    v1.metric(
        "VaR 95% (param.)", f"{r['var_95']:.2%}",
        help="Parametric daily VaR at 95% confidence (Gaussian)",
    )
    v2.metric(
        "VaR 99% (param.)", f"{r['var_99']:.2%}",
        help="Parametric daily VaR at 99% confidence",
    )
    v3.metric(
        "CVaR 95%", f"{r['cvar_95']:.2%}",
        help="Expected Shortfall: average loss on worst 5% of days",
    )
    v4.metric(
        "CVaR 99%", f"{r['cvar_99']:.2%}",
        help="Expected Shortfall at 99% confidence",
    )

    # ── Drawdown chart ────────────────────────────────────────────────────────
    st.divider()
    st.plotly_chart(
        _drawdown_chart(result.backtest.portfolio_values),
        use_container_width=True,
    )

    # ── Stress tests ──────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Stress Test Scenarios")

    start = st.session_state.get("start_date", "2018-01-01")
    end   = st.session_state.get("end_date",   "2023-12-31")
    tickers = tuple(st.session_state.get("tickers", result.tickers))

    weights_items = tuple(sorted(result.weights.items()))

    try:
        stress_df = _run_stress(weights_items, tickers, start, end)
        # Colour helpers via styling
        def _highlight(val):
            if isinstance(val, str) and val.startswith("-"):
                return "color: #E53935"
            if isinstance(val, str) and val.startswith("+"):
                return "color: #2E7D32"
            return ""

        st.dataframe(
            stress_df.style.applymap(_highlight, subset=["Total Return", "Max Drawdown", "Worst Day"]),
            use_container_width=True,
            hide_index=True,
        )
    except Exception as exc:
        st.warning(f"Stress test unavailable: {exc}")

    # ── Return distribution ───────────────────────────────────────────────────
    st.divider()
    with st.expander("📊 Return Distribution"):
        import plotly.express as px
        daily = result.backtest.daily_returns * 100
        fig = px.histogram(
            daily,
            nbins=80,
            labels={"value": "Daily Return (%)"},
            title="Daily Return Distribution",
            color_discrete_sequence=["#1976D2"],
        )
        var95 = r["var_95"] * 100
        fig.add_vline(
            x=var95, line_dash="dash", line_color="#E53935",
            annotation_text=f"VaR 95% ({var95:.2f}%)",
            annotation_position="top right",
        )
        fig.update_layout(height=340, margin=dict(l=40, r=20, t=50, b=40))
        st.plotly_chart(fig, use_container_width=True)
