from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            --bg: #0b1220;
            --panel: #121c2f;
            --text: #ecf2ff;
            --muted: #8ea3c7;
            --accent: #2dd4bf;
            --danger: #ff6b6b;
        }
        .stApp { background: radial-gradient(circle at top left, #16213b 0%, #0b1220 50%, #090f1a 100%); color: var(--text); }
        div[data-testid="stMetricValue"] { color: var(--text); }
        .pm-card {
            background: linear-gradient(145deg, rgba(18,28,47,0.95), rgba(10,17,30,0.95));
            border: 1px solid rgba(45,212,191,0.2);
            border-radius: 14px;
            padding: 14px;
        }
        .pm-insight {
            border-left: 4px solid var(--accent);
            background: rgba(45,212,191,0.08);
            padding: 10px 12px;
            border-radius: 8px;
            margin-bottom: 8px;
            color: var(--text);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_cards(kpis: dict) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Income", f"${kpis['total_income']:,.2f}")
    c2.metric("Expense", f"${kpis['total_expense']:,.2f}")
    c3.metric("Net Savings", f"${kpis['net_savings']:,.2f}")
    c4.metric("Savings Rate", f"{kpis['savings_rate']:.1f}%")


def render_category_pie(category_df: pd.DataFrame) -> None:
    safe_df = category_df.copy()
    if safe_df.empty or "expense" not in safe_df.columns or "category" not in safe_df.columns:
        st.info("No categorized expense data available yet.")
        return

    safe_df["expense"] = pd.to_numeric(safe_df["expense"], errors="coerce").fillna(0.0)
    safe_df["category"] = safe_df["category"].fillna("Uncategorized").astype(str)
    safe_df = safe_df[safe_df["expense"] > 0]

    if safe_df.empty or float(safe_df["expense"].sum()) <= 0:
        st.info("No expense distribution to chart yet. Upload more transactions or labels.")
        return

    fig, ax = plt.subplots(figsize=(5, 4), facecolor="#0b1220")
    ax.pie(
        safe_df["expense"],
        labels=safe_df["category"],
        autopct="%1.1f%%",
        textprops={"color": "white", "fontsize": 8},
    )
    ax.set_title("Expense by Category", color="white")
    st.pyplot(fig)
    plt.close(fig)


def render_trend_line(trend_df: pd.DataFrame, x_col: str, title: str) -> None:
    if trend_df.empty:
        st.info("Not enough data to render trend.")
        return

    fig, ax = plt.subplots(figsize=(7, 4), facecolor="#0b1220")
    ax.plot(trend_df[x_col], trend_df["expense"], marker="o", color="#2dd4bf", label="Expense")
    ax.plot(trend_df[x_col], trend_df["income"], marker="o", color="#60a5fa", label="Income")
    ax.set_title(title, color="white")
    ax.set_ylabel("Amount", color="white")
    ax.tick_params(colors="white", labelrotation=45)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)


def render_insights(insights: list[str]) -> None:
    st.subheader("AI Financial Intelligence")
    for item in insights:
        st.markdown(f"<div class='pm-insight'>{item}</div>", unsafe_allow_html=True)
