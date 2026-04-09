"""
app/streamlit_app.py — AQWMS Streamlit entry point.

Run with:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent))

st.set_page_config(
    page_title="AQWMS — AI Quant Wealth Manager",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar navigation ────────────────────────────────────────────────────────

PAGES = {
    "Onboarding":     "📋",
    "Portfolio":      "🥧",
    "Performance":    "📈",
    "Risk":           "🛡️",
    "Explainability": "🔍",
    "Backtest":       "🔄",
}

with st.sidebar:
    st.title("AQWMS")
    st.caption("AI Quant Wealth Management System")
    st.divider()

    page = st.radio(
        "Navigation",
        list(PAGES.keys()),
        format_func=lambda p: f"{PAGES[p]}  {p}",
        label_visibility="collapsed",
    )

    st.divider()

    # Show active profile summary
    if "profile" in st.session_state:
        prof = st.session_state["profile"]
        st.caption("**Active Profile**")
        st.caption(f"Age {prof.age} · {prof.goal.title()} · RT {prof.risk_tolerance}/10")
        if "risk_score" in st.session_state:
            st.caption(f"Risk score: {st.session_state['risk_score']:.3f}")

    # Pipeline status indicator
    if "pipeline_result" in st.session_state:
        st.success("Pipeline ready", icon="✅")
    else:
        st.info("Run pipeline on Portfolio page", icon="ℹ️")

# ── Page routing ──────────────────────────────────────────────────────────────

if page == "Onboarding":
    from app.components.onboarding import render
    render()

elif page == "Portfolio":
    from app.components.portfolio_view import render
    if "profile" not in st.session_state:
        st.warning("Complete Onboarding first to set your risk profile.")
    else:
        render()

elif page == "Performance":
    from app.components.performance_view import render
    if "pipeline_result" not in st.session_state:
        st.warning("Run the pipeline on the Portfolio page first.")
    else:
        render()

elif page == "Risk":
    from app.components.risk_view import render
    if "pipeline_result" not in st.session_state:
        st.warning("Run the pipeline on the Portfolio page first.")
    else:
        render()

elif page == "Explainability":
    from app.components.explainability_view import render
    if "pipeline_result" not in st.session_state:
        st.warning("Run the pipeline on the Portfolio page first.")
    else:
        render()

elif page == "Backtest":
    from app.components.backtest_view import render
    if "pipeline_result" not in st.session_state:
        st.warning("Run the pipeline on the Portfolio page first.")
    else:
        render()
