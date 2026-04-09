"""
app/components/explainability_view.py — Model explainability and regime display.

Features:
  - Regime badge with colour coding (green=bull, red=bear, orange=high_vol)
  - SHAP bar chart (Plotly) per ticker
  - Return vs risk contribution table from explain_portfolio()
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


# ── Regime badge ──────────────────────────────────────────────────────────────

REGIME_STYLE = {
    "bull":     {"icon": "🟢", "color": "#2E7D32", "bg": "#E8F5E9", "label": "Bull Market"},
    "bear":     {"icon": "🔴", "color": "#B71C1C", "bg": "#FFEBEE", "label": "Bear Market"},
    "high_vol": {"icon": "🟠", "color": "#E65100", "bg": "#FFF3E0", "label": "High Volatility"},
}


def _regime_badge(regime: str) -> None:
    style = REGIME_STYLE.get(regime, {"icon": "⚪", "color": "#555", "bg": "#f5f5f5", "label": regime.title()})
    st.markdown(
        f"""
        <div style="
            display:inline-block;
            background:{style['bg']};
            border:2px solid {style['color']};
            border-radius:8px;
            padding:12px 24px;
            margin-bottom:12px;
        ">
            <span style="font-size:1.6rem;">{style['icon']}</span>
            <span style="color:{style['color']}; font-size:1.2rem; font-weight:700; margin-left:8px;">
                {style['label']}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ── SHAP bar chart ────────────────────────────────────────────────────────────

def _shap_bar_chart(shap_df: pd.DataFrame, ticker: str) -> go.Figure:
    """
    Horizontal bar chart of mean |SHAP| values across features.
    shap_df: DataFrame with feature columns, rows = observations.
    """
    mean_abs = shap_df.abs().mean().sort_values()
    colors   = ["#E53935" if v < 0 else "#1976D2" for v in shap_df.mean().loc[mean_abs.index]]

    fig = go.Figure(go.Bar(
        x=mean_abs.values,
        y=mean_abs.index,
        orientation="h",
        marker_color=colors,
        hovertemplate="<b>%{y}</b><br>Mean |SHAP|: %{x:.5f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Feature Importance — {ticker} (mean |SHAP|)",
        xaxis_title="Mean |SHAP value|",
        yaxis_title="Feature",
        height=320,
        margin=dict(l=120, r=20, t=50, b=40),
    )
    return fig


# ── Portfolio attribution ─────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def _portfolio_attribution(weights_items: tuple, expected_returns_items: tuple, cov_items: tuple):
    """
    Cached explain_portfolio call.
    All args are tuples so they're hashable for st.cache_data.
    """
    import numpy as np
    from explainability.shap_explainer import explain_portfolio

    weights  = dict(weights_items)
    exp_rets = dict(expected_returns_items)

    # Rebuild covariance DataFrame from flattened tuple: (tickers, flat_values)
    tickers, flat = cov_items
    n   = len(tickers)
    mat = np.array(flat).reshape(n, n)
    cov = pd.DataFrame(mat, index=list(tickers), columns=list(tickers))

    return explain_portfolio(weights, exp_rets, cov)


def render() -> None:
    st.header("🔍 Explainability")

    from pipeline.orchestrator import PipelineResult
    result: PipelineResult = st.session_state["pipeline_result"]

    # ── Regime section ────────────────────────────────────────────────────────
    st.subheader("Market Regime")
    _regime_badge(result.regime)

    style = REGIME_STYLE.get(result.regime, {})
    col1, col2, col3 = st.columns(3)
    col1.metric("Detected Regime", style.get("label", result.regime))
    col2.metric("λ Base", f"{result.lambda_base:.2f}")
    col3.metric("λ After Adjustment",
                f"{result.lambda_used:.2f}",
                delta=f"×{result.regime_multiplier:.1f}",
                delta_color="inverse")

    regime_desc = {
        "bull":     "Equities trending up; model confidence is high. Standard risk aversion applied.",
        "bear":     "Downtrend detected; risk aversion increased by 50% to reduce portfolio variance.",
        "high_vol": "High volatility regime detected; risk aversion doubled to dampen drawdown risk.",
    }
    st.caption(regime_desc.get(result.regime, ""))

    # ── SHAP section ──────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Model Feature Importance (SHAP)")

    if not result.shap:
        st.info("No SHAP results available. The pipeline may have insufficient data.")
    else:
        ticker_tabs = st.tabs(list(result.shap.keys()))
        for tab, (ticker, shap_df) in zip(ticker_tabs, result.shap.items()):
            with tab:
                if shap_df is None or shap_df.empty:
                    st.info(f"No SHAP data for {ticker}.")
                    continue

                col_chart, col_table = st.columns([3, 2])

                with col_chart:
                    st.plotly_chart(
                        _shap_bar_chart(shap_df, ticker),
                        use_container_width=True,
                    )

                with col_table:
                    st.markdown(f"**Top Features — {ticker}**")
                    mean_shap = shap_df.mean()
                    abs_shap  = shap_df.abs().mean()
                    feature_df = pd.DataFrame({
                        "Feature":     abs_shap.sort_values(ascending=False).index,
                        "Mean SHAP":   mean_shap.loc[abs_shap.sort_values(ascending=False).index].round(6).values,
                        "Mean |SHAP|": abs_shap.sort_values(ascending=False).round(6).values,
                    })
                    st.dataframe(feature_df, use_container_width=True, hide_index=True)

    # ── Portfolio attribution ─────────────────────────────────────────────────
    st.divider()
    st.subheader("Portfolio Attribution")

    try:
        from data.loader import load_adj_close_matrix
        import numpy as np

        tickers = result.tickers
        start   = st.session_state.get("start_date", result.start_date)
        end     = st.session_state.get("end_date",   result.end_date)
        prices  = load_adj_close_matrix(tickers, start=start, end=end)
        rets    = prices.pct_change().dropna()

        available = [t for t in result.weights if t in rets.columns]
        cov_df    = rets[available].cov() * 252

        weights_items  = tuple(sorted(result.weights.items()))
        er_items       = tuple(sorted(result.expected_returns.items()))
        cov_tickers    = tuple(cov_df.index.tolist())
        cov_flat       = tuple(cov_df.values.flatten().tolist())

        attribution = _portfolio_attribution(weights_items, er_items, (cov_tickers, cov_flat))

        attr_rows = []
        for ticker in available:
            attr_rows.append({
                "Ticker":              ticker,
                "Weight (%)":          round(result.weights.get(ticker, 0) * 100, 2),
                "Return Contrib. (%)": round(attribution["return_contribution"].get(ticker, 0) * 100, 2),
                "Risk Contrib. (%)":   round(attribution["risk_contribution"].get(ticker, 0) * 100, 2),
            })

        attr_df = pd.DataFrame(attr_rows)
        st.dataframe(attr_df, use_container_width=True, hide_index=True,
                     column_config={
                         "Weight (%)":          st.column_config.NumberColumn(format="%.2f%%"),
                         "Return Contrib. (%)": st.column_config.NumberColumn(format="%.2f%%"),
                         "Risk Contrib. (%)":   st.column_config.NumberColumn(format="%.2f%%"),
                     })

        # Stacked bar: return vs risk contribution
        import plotly.express as px
        melted = attr_df.melt(
            id_vars="Ticker",
            value_vars=["Return Contrib. (%)", "Risk Contrib. (%)"],
            var_name="Type",
            value_name="Contribution (%)",
        )
        fig = px.bar(
            melted,
            x="Ticker",
            y="Contribution (%)",
            color="Type",
            barmode="group",
            title="Return vs Risk Contribution by Asset",
            color_discrete_map={
                "Return Contrib. (%)": "#1976D2",
                "Risk Contrib. (%)":   "#E53935",
            },
        )
        fig.update_layout(height=340, margin=dict(l=40, r=20, t=50, b=40))
        st.plotly_chart(fig, use_container_width=True)

    except Exception as exc:
        st.warning(f"Attribution unavailable: {exc}")
