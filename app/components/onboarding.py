"""
app/components/onboarding.py — User profile onboarding form.

Renders a form for UserProfile fields, computes and displays risk score
as an st.metric + gauge, and stores profile in st.session_state['profile'].
"""

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from profiler.risk import UserProfile, compute_risk_score, map_to_lambda


def _gauge(score: float) -> go.Figure:
    """Plotly gauge chart for risk score [0, 1]."""
    pct = score * 100
    if pct < 33:
        color = "#2196F3"
        label = "Conservative"
    elif pct < 66:
        color = "#FF9800"
        label = "Moderate"
    else:
        color = "#F44336"
        label = "Aggressive"

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=pct,
        number={"suffix": "", "valueformat": ".1f", "font": {"size": 32}},
        title={"text": f"<b>{label}</b>", "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar":  {"color": color, "thickness": 0.25},
            "steps": [
                {"range": [0,  33], "color": "#E3F2FD"},
                {"range": [33, 66], "color": "#FFF3E0"},
                {"range": [66, 100], "color": "#FFEBEE"},
            ],
            "threshold": {
                "line":  {"color": "#212121", "width": 3},
                "thickness": 0.75,
                "value": pct,
            },
        },
    ))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10))
    return fig


def render() -> None:
    st.header("📋 Investor Onboarding")
    st.caption("Tell us about yourself so we can personalise your portfolio.")

    with st.form("profile_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.slider("Age", min_value=18, max_value=80, value=35)
            income = st.number_input(
                "Annual Income (USD)",
                min_value=20_000,
                max_value=1_000_000,
                value=100_000,
                step=5_000,
                format="%d",
            )
            horizon = st.slider(
                "Investment Horizon (years)", min_value=1, max_value=40, value=10
            )

        with col2:
            goal = st.selectbox(
                "Investment Goal",
                options=["preservation", "income", "balanced", "growth"],
                index=3,
                format_func=lambda g: g.title(),
            )
            risk_tolerance = st.slider(
                "Self-Rated Risk Tolerance (1 = very low, 10 = very high)",
                min_value=1,
                max_value=10,
                value=6,
            )

        submitted = st.form_submit_button(
            "Save Profile", type="primary", use_container_width=True
        )

    if submitted:
        profile = UserProfile(
            age=age,
            income=float(income),
            horizon=horizon,
            goal=goal,
            risk_tolerance=risk_tolerance,
        )
        score = compute_risk_score(profile)
        lam   = map_to_lambda(score)

        st.session_state["profile"]    = profile
        st.session_state["risk_score"] = score
        st.session_state["lambda"]     = lam
        # Invalidate cached pipeline result when profile changes
        st.session_state.pop("pipeline_result", None)
        st.success("Profile saved! Head to **Portfolio** to build your portfolio.")

    # ── Display ───────────────────────────────────────────────────────────────
    if "profile" not in st.session_state:
        st.info("Fill out the form above and click **Save Profile** to get started.")
        return

    profile = st.session_state["profile"]
    score   = st.session_state["risk_score"]
    lam     = st.session_state["lambda"]

    st.divider()
    st.subheader("Your Risk Profile")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Risk Score",         f"{score:.3f}", help="0 = most conservative · 1 = most aggressive")
    m2.metric("Risk Aversion (λ)",  f"{lam:.2f}",  help="Higher λ = more conservative MVO optimisation")
    m3.metric("Horizon",            f"{profile.horizon}y")
    m4.metric("Risk Tolerance",     f"{profile.risk_tolerance}/10")

    col_gauge, col_summary = st.columns([1, 1])

    with col_gauge:
        st.plotly_chart(_gauge(score), use_container_width=True)

    with col_summary:
        st.markdown("**Profile Summary**")
        rows = {
            "Age":            profile.age,
            "Annual Income":  f"${profile.income:,.0f}",
            "Horizon":        f"{profile.horizon} years",
            "Goal":           profile.goal.title(),
            "Risk Tolerance": f"{profile.risk_tolerance}/10",
            "Risk Score":     f"{score:.4f}",
            "Lambda (λ)":     f"{lam:.4f}",
        }
        for k, v in rows.items():
            st.markdown(f"- **{k}:** {v}")

        st.caption(
            "Risk score is a weighted composite of age, income, horizon, goal, "
            "and self-rated tolerance. Lambda controls portfolio variance penalty "
            "in the MVO optimizer."
        )
