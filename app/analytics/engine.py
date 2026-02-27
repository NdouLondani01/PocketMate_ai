from __future__ import annotations

import numpy as np
import pandas as pd
from app.analytics.anomaly_pipeline import EnsembleAnomalyDetector
from app.utils.taxonomy import canonicalize_category


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def compute_financial_report(transactions: pd.DataFrame) -> dict:
    if transactions.empty:
        return {
            "kpis": {
                "total_income": 0.0,
                "total_expense": 0.0,
                "net_savings": 0.0,
                "income_expense_ratio": 0.0,
                "savings_rate": 0.0,
            },
            "monthly": pd.DataFrame(),
            "daily": pd.DataFrame(),
            "category_expense": pd.DataFrame(),
            "anomalies": pd.DataFrame(),
            "anomaly_meta": {"adaptive_percentile": 0.0, "threshold": 0.0},
            "growth": {"latest_month_growth_pct": 0.0},
        }

    df = transactions.copy()
    df["txn_date"] = pd.to_datetime(df["txn_date"], errors="coerce")
    df = df.dropna(subset=["txn_date"]).sort_values("txn_date")

    df["month"] = df["txn_date"].dt.to_period("M").astype(str)
    df["income"] = np.where(df["amount"] > 0, df["amount"], 0.0)
    df["expense"] = np.where(df["amount"] < 0, -df["amount"], 0.0)
    df["category"] = df["category"].apply(canonicalize_category)

    total_income = float(df["income"].sum())
    total_expense = float(df["expense"].sum())
    net_savings = total_income - total_expense

    monthly = (
        df.groupby("month", as_index=False)
        .agg(income=("income", "sum"), expense=("expense", "sum"))
        .sort_values("month")
    )
    monthly["net"] = monthly["income"] - monthly["expense"]

    df["day"] = df["txn_date"].dt.date
    daily = (
        df.groupby("day", as_index=False)
        .agg(income=("income", "sum"), expense=("expense", "sum"))
        .sort_values("day")
    )
    daily["day"] = pd.to_datetime(daily["day"]).dt.strftime("%Y-%m-%d")

    category_expense = (
        df[df["expense"] > 0]
        .groupby("category", as_index=False)
        .agg(expense=("expense", "sum"))
        .sort_values("expense", ascending=False)
    )
    if category_expense.empty:
        category_expense = pd.DataFrame({"category": ["Uncategorized"], "expense": [0.0]})

    anomaly_result = detect_anomalies(df)
    anomalies = anomaly_result["anomalies"]

    growth_pct = 0.0
    if len(monthly) >= 2:
        last = float(monthly.iloc[-1]["expense"])
        prev = float(monthly.iloc[-2]["expense"])
        growth_pct = _safe_ratio(last - prev, prev) * 100 if prev else 0.0

    return {
        "kpis": {
            "total_income": total_income,
            "total_expense": total_expense,
            "net_savings": net_savings,
            "income_expense_ratio": _safe_ratio(total_income, total_expense),
            "savings_rate": _safe_ratio(net_savings, total_income) * 100,
        },
        "monthly": monthly,
        "daily": daily,
        "category_expense": category_expense,
        "anomalies": anomalies,
        "anomaly_meta": {
            "adaptive_percentile": anomaly_result["adaptive_percentile"],
            "threshold": anomaly_result["threshold"],
        },
        "growth": {"latest_month_growth_pct": growth_pct},
    }


def detect_anomalies(df: pd.DataFrame) -> dict:
    detector = EnsembleAnomalyDetector(random_state=42)
    result = detector.detect(df)
    return {
        "anomalies": result.anomalies,
        "adaptive_percentile": float(result.percentile),
        "threshold": float(result.threshold),
    }
