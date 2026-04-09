"""
app/components/performance_view.py — Portfolio performance charts.

Features:
  - Plotly line chart: portfolio vs SPY cumulative returns (rebased to 100)
  - Annual returns bar chart with benchmark overlay
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


def _cumulative_chart(
    port_values: pd.Series,
    bench_values: pd.Series | None = None,
) -> go.Figure:
    """Line chart: both series rebased to 100 at start."""
    fig = go.Figure()

    port_rebased = port_values / port_values.iloc[0] * 100
    fig.add_trace(go.Scatter(
        x=port_rebased.index,
        y=port_rebased.values,
        name="Portfolio",
        line=dict(color="#1976D2", width=2),
        hovertemplate="<b>Portfolio</b><br>%{x|%Y-%m-%d}<br>Value: %{y:.1f}<extra></extra>",
    ))

    if bench_values is not None and not bench_values.empty:
        common = port_values.index.intersection(bench_values.index)
        b = bench_values.loc[common]
        b_rebased = b / b.iloc[0] * 100
        fig.add_trace(go.Scatter(
            x=b_rebased.index,
            y=b_rebased.values,
            name="SPY Benchmark",
            line=dict(color="#E53935", width=2, dash="dot"),
            hovertemplate="<b>SPY</b><br>%{x|%Y-%m-%d}<br>Value: %{y:.1f}<extra></extra>",
        ))

    fig.update_layout(
        title="Cumulative Performance (Rebased to 100)",
        xaxis_title="Date",
        yaxis_title="Portfolio Value (rebased)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=420,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def _annual_returns_chart(
    port_values: pd.Series,
    bench_values: pd.Series | None = None,
) -> go.Figure:
    """Grouped bar chart of annual returns."""
    def _annual(series: pd.Series) -> pd.Series:
        r = series.pct_change().dropna()
        r.index = pd.to_datetime(r.index)
        return r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1)

    port_ann  = _annual(port_values)
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=port_ann.index.astype(str),
        y=port_ann.values * 100,
        name="Portfolio",
        marker_color=[("#1976D2" if v >= 0 else "#E53935") for v in port_ann.values],
        hovertemplate="<b>Portfolio %{x}</b><br>Return: %{y:.2f}%<extra></extra>",
    ))

    if bench_values is not None and not bench_values.empty:
        bench_ann = _annual(bench_values)
        common_years = port_ann.index.intersection(bench_ann.index)
        fig.add_trace(go.Bar(
            x=[str(y) for y in common_years],
            y=bench_ann.loc[common_years].values * 100,
            name="SPY Benchmark",
            marker_color="rgba(229,57,53,0.35)",
            hovertemplate="<b>SPY %{x}</b><br>Return: %{y:.2f}%<extra></extra>",
        ))

    fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=1)
    fig.update_layout(
        title="Annual Returns",
        xaxis_title="Year",
        yaxis_title="Return (%)",
        barmode="group",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=360,
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def render() -> None:
    st.header("📈 Performance")

    from pipeline.orchestrator import PipelineResult
    result: PipelineResult = st.session_state["pipeline_result"]
    bench = result.benchmark

    bench_values = bench.portfolio_values if bench is not None else None

    # ── Summary metrics ───────────────────────────────────────────────────────
    r = result.risk_report
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("CAGR",          f"{r['cagr']:.2%}")
    m2.metric("Total Return",
              f"{(result.backtest.portfolio_values.iloc[-1] / 100_000 - 1):.2%}")
    m3.metric("Sharpe Ratio",  f"{r['sharpe']:.3f}")
    m4.metric("Win Rate",      f"{r['win_rate']:.1%}")
    m5.metric("# Trading Days", f"{r['n_days']:,}")

    if bench is not None:
        bench_r = result.benchmark.metrics
        st.divider()
        st.caption("**vs SPY Benchmark**")
        b1, b2, b3 = st.columns(3)
        bench_total = (bench_values.iloc[-1] / bench_values.iloc[0] - 1)
        port_total  = (result.backtest.portfolio_values.iloc[-1] / 100_000 - 1)
        b1.metric("SPY Total Return",  f"{bench_total:.2%}",
                  delta=f"{port_total - bench_total:+.2%} vs Portfolio")
        b2.metric("SPY CAGR",          f"{bench_r['cagr']:.2%}")
        b3.metric("SPY Sharpe",        f"{bench_r['sharpe']:.3f}")

    st.divider()

    # ── Cumulative returns chart ───────────────────────────────────────────────
    st.plotly_chart(
        _cumulative_chart(result.backtest.portfolio_values, bench_values),
        use_container_width=True,
    )

    # ── Annual returns chart ──────────────────────────────────────────────────
    st.plotly_chart(
        _annual_returns_chart(result.backtest.portfolio_values, bench_values),
        use_container_width=True,
    )

    # ── Trades table ──────────────────────────────────────────────────────────
    if not result.backtest.trades_df.empty:
        with st.expander("📋 Trade Log"):
            trades = result.backtest.trades_df.copy()
            if "date" in trades.columns:
                trades["date"] = pd.to_datetime(trades["date"]).dt.date
            for col in ["trade_value", "tx_cost"]:
                if col in trades.columns:
                    trades[col] = trades[col].round(2)
            st.dataframe(trades, use_container_width=True, hide_index=True)
            st.caption(f"{len(trades)} trades · "
                       f"Total tx cost: ${trades['tx_cost'].sum():,.2f}")
