"""
app/components/backtest_view.py — Backtest deep-dive view.

Features:
  - NAV series chart
  - Rebalancing frequency selector and benchmark comparison
  - Full metrics table vs benchmark
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def _nav_chart(port: pd.Series, bench: pd.Series | None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=port.index, y=port.values,
        name="Portfolio NAV",
        line=dict(color="#1976D2", width=2),
        hovertemplate="<b>Portfolio</b><br>%{x|%Y-%m-%d}<br>$%{y:,.0f}<extra></extra>",
    ))
    if bench is not None:
        # Scale benchmark to same initial capital
        scale = port.iloc[0] / bench.iloc[0]
        b = bench * scale
        common = port.index.intersection(b.index)
        fig.add_trace(go.Scatter(
            x=common, y=b.loc[common].values,
            name="SPY (scaled)",
            line=dict(color="#E53935", width=2, dash="dot"),
            hovertemplate="<b>SPY</b><br>%{x|%Y-%m-%d}<br>$%{y:,.0f}<extra></extra>",
        ))
    fig.update_layout(
        title="Portfolio NAV vs Benchmark",
        xaxis_title="Date",
        yaxis_title="NAV ($)",
        hovermode="x unified",
        height=400,
        margin=dict(l=60, r=20, t=60, b=40),
    )
    return fig


def render() -> None:
    st.header("🔄 Backtest Detail")

    from pipeline.orchestrator import PipelineResult
    result: PipelineResult = st.session_state["pipeline_result"]
    bt    = result.backtest
    bench = result.benchmark

    bench_vals = bench.portfolio_values if bench is not None else None

    # ── NAV chart ─────────────────────────────────────────────────────────────
    st.plotly_chart(_nav_chart(bt.portfolio_values, bench_vals), use_container_width=True)

    # ── Metrics comparison ────────────────────────────────────────────────────
    st.subheader("Metrics Comparison")

    r  = result.risk_report
    br = bench.metrics if bench is not None else {}

    metrics_rows = [
        ("CAGR",             f"{r['cagr']:.2%}",         f"{br.get('cagr',0):.2%}"         if br else "—"),
        ("Ann. Volatility",  f"{r['volatility']:.2%}",   f"{br.get('volatility',0):.2%}"   if br else "—"),
        ("Sharpe Ratio",     f"{r['sharpe']:.3f}",       f"{br.get('sharpe',0):.3f}"       if br else "—"),
        ("Sortino Ratio",    f"{r['sortino']:.3f}",      f"{br.get('sortino',0):.3f}"      if br else "—"),
        ("Max Drawdown",     f"{r['max_drawdown']:.2%}", f"{br.get('max_drawdown',0):.2%}" if br else "—"),
        ("VaR 95%",          f"{r['var_95']:.2%}",       f"{br.get('var_95',0):.2%}"       if br else "—"),
        ("CVaR 95%",         f"{r['cvar_95']:.2%}",      f"{br.get('cvar_95',0):.2%}"      if br else "—"),
        ("Win Rate",         f"{r['win_rate']:.1%}",     f"{br.get('win_rate',0):.1%}"     if br else "—"),
    ]

    cmp_df = pd.DataFrame(metrics_rows, columns=["Metric", "Portfolio", "SPY Benchmark"])
    st.dataframe(cmp_df, use_container_width=True, hide_index=True)

    # ── Trade summary ─────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Rebalancing Summary")

    trades = bt.trades_df
    if not trades.empty:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Trades",   f"{len(trades):,}")
        col2.metric("Total Tx Cost",  f"${trades['tx_cost'].sum():,.2f}")
        col3.metric("Avg Tx / Trade", f"${trades['tx_cost'].mean():.2f}")

        with st.expander("Full Trade Log"):
            display = trades.copy()
            if "date" in display.columns:
                display["date"] = pd.to_datetime(display["date"]).dt.date
            for col in ["trade_value", "tx_cost", "delta_shares"]:
                if col in display.columns:
                    display[col] = display[col].round(4)
            st.dataframe(display, use_container_width=True, hide_index=True)
    else:
        st.info("No trades recorded.")
