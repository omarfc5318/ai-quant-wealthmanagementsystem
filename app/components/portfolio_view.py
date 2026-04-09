"""
app/components/portfolio_view.py — Portfolio construction and weight display.

Features:
  - Ticker/date range config + pipeline trigger
  - Plotly pie chart of portfolio weights
  - Sortable asset weight table with return contribution column
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from pipeline.orchestrator import PipelineResult, run_full_pipeline


@st.cache_data(show_spinner="Running pipeline…")
def _run_pipeline(
    age, income, horizon, goal, risk_tolerance,
    tickers, start_date, end_date, model_type,
):
    """Cached pipeline call — keyed on all user-facing inputs."""
    from profiler.risk import UserProfile
    profile = UserProfile(
        age=age, income=income, horizon=horizon,
        goal=goal, risk_tolerance=risk_tolerance,
    )
    return run_full_pipeline(
        profile, list(tickers), start_date, end_date, model_type=model_type
    )


def _pie_chart(weights: dict) -> go.Figure:
    labels  = list(weights.keys())
    values  = [round(v * 100, 2) for v in weights.values()]
    fig = px.pie(
        names=labels,
        values=values,
        hole=0.45,
        color_discrete_sequence=px.colors.qualitative.Plotly,
    )
    fig.update_traces(
        textposition="outside",
        textinfo="percent+label",
        hovertemplate="<b>%{label}</b><br>Weight: %{value:.2f}%<extra></extra>",
    )
    fig.update_layout(
        title="Portfolio Allocation",
        showlegend=True,
        margin=dict(l=20, r=20, t=50, b=20),
        height=380,
    )
    return fig


def _weights_table(weights: dict, expected_returns: dict) -> pd.DataFrame:
    rows = []
    total_er = sum(weights.get(t, 0) * expected_returns.get(t, 0) for t in weights)
    for ticker, w in sorted(weights.items(), key=lambda x: -x[1]):
        er   = expected_returns.get(ticker, 0.0)
        ret_contrib = (w * er / total_er) if total_er != 0 else 0.0
        rows.append({
            "Ticker":             ticker,
            "Weight (%)":         round(w * 100, 2),
            "Exp. Return (ann.)": f"{er:+.2%}",
            "Return Contrib. (%)": round(ret_contrib * 100, 2),
        })
    return pd.DataFrame(rows)


def render() -> None:
    st.header("🥧 Portfolio Construction")

    profile = st.session_state["profile"]

    # ── Config panel ──────────────────────────────────────────────────────────
    with st.expander("⚙️ Pipeline Configuration", expanded="pipeline_result" not in st.session_state):
        col1, col2, col3 = st.columns([2, 1, 1])

        with col1:
            tickers_raw = st.text_input(
                "Tickers (comma-separated)",
                value="SPY, AAPL, MSFT",
                help="e.g. SPY, AAPL, MSFT, GOOGL",
            )
        with col2:
            start_date = st.date_input("Start Date", value=pd.Timestamp("2018-01-01"))
            end_date   = st.date_input("End Date",   value=pd.Timestamp("2023-12-31"))
        with col3:
            model_type = st.selectbox(
                "Forecast Model",
                options=["xgboost", "random_forest", "linear"],
            )

        run_btn = st.button("🚀 Run Pipeline", type="primary", use_container_width=True)

    tickers = tuple(t.strip().upper() for t in tickers_raw.split(",") if t.strip())

    if run_btn:
        with st.spinner("Building your portfolio…"):
            result = _run_pipeline(
                profile.age, profile.income, profile.horizon,
                profile.goal, profile.risk_tolerance,
                tickers, str(start_date), str(end_date), model_type,
            )
        st.session_state["pipeline_result"] = result
        st.session_state["tickers"]         = tickers
        st.session_state["start_date"]      = str(start_date)
        st.session_state["end_date"]        = str(end_date)
        st.rerun()

    if "pipeline_result" not in st.session_state:
        st.info("Configure tickers and dates above, then click **Run Pipeline**.")
        return

    result: PipelineResult = st.session_state["pipeline_result"]

    # ── Regime badge ──────────────────────────────────────────────────────────
    regime_colors = {"bull": "🟢", "bear": "🔴", "high_vol": "🟠"}
    badge = regime_colors.get(result.regime, "⚪")
    st.markdown(
        f"**Market Regime:** {badge} `{result.regime.upper()}`  "
        f"· λ base **{result.lambda_base:.2f}** → adjusted **{result.lambda_used:.2f}** "
        f"(×{result.regime_multiplier:.1f})"
    )

    st.divider()

    # ── Charts + table ────────────────────────────────────────────────────────
    col_pie, col_tbl = st.columns([1, 1])

    with col_pie:
        st.plotly_chart(_pie_chart(result.weights), use_container_width=True)

    with col_tbl:
        st.subheader("Asset Weights")
        df = _weights_table(result.weights, result.expected_returns)
        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Weight (%)":          st.column_config.NumberColumn(format="%.2f%%"),
                "Return Contrib. (%)": st.column_config.NumberColumn(format="%.2f%%"),
            },
        )

        total_w = sum(result.weights.values())
        st.caption(f"Weights sum: {total_w:.6f}")

    # ── Quick metrics ─────────────────────────────────────────────────────────
    st.divider()
    r = result.risk_report
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("CAGR",         f"{r['cagr']:.2%}")
    m2.metric("Sharpe",       f"{r['sharpe']:.3f}")
    m3.metric("Max Drawdown", f"{r['max_drawdown']:.2%}")
    m4.metric("Volatility",   f"{r['volatility']:.2%}")
