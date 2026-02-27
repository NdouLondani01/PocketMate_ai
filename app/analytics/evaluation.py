from __future__ import annotations

from typing import Any

import pandas as pd


def evaluate_anomaly_signals(transactions: pd.DataFrame, anomalies: pd.DataFrame) -> dict[str, Any]:
    total_txns = int(len(transactions))
    total_expense = int((transactions["amount"] < 0).sum()) if not transactions.empty else 0
    anomaly_count = int(len(anomalies))

    anomaly_rate_all = (anomaly_count / total_txns * 100) if total_txns else 0.0
    anomaly_rate_expense = (anomaly_count / total_expense * 100) if total_expense else 0.0

    high_risk_count = 0
    avg_score = 0.0
    top_anomaly_categories: dict[str, int] = {}
    if not anomalies.empty:
        if "risk_level" in anomalies.columns:
            high_risk_count = int((anomalies["risk_level"] == "High").sum())
        if "anomaly_score" in anomalies.columns:
            avg_score = float(anomalies["anomaly_score"].mean())
        if "category" in anomalies.columns:
            top_anomaly_categories = anomalies["category"].value_counts().head(5).to_dict()

    return {
        "total_transactions": total_txns,
        "total_expense_transactions": total_expense,
        "anomaly_count": anomaly_count,
        "anomaly_rate_all_pct": anomaly_rate_all,
        "anomaly_rate_expense_pct": anomaly_rate_expense,
        "high_risk_count": high_risk_count,
        "avg_anomaly_score": avg_score,
        "top_anomaly_categories": top_anomaly_categories,
    }


def evaluate_data_quality(transactions: pd.DataFrame) -> dict[str, Any]:
    if transactions.empty:
        return {
            "missing_category_pct": 0.0,
            "uncategorized_pct": 0.0,
            "avg_prediction_confidence": 0.0,
        }

    missing_category_pct = float(transactions["category"].isna().mean() * 100)
    uncategorized_pct = float((transactions["category"].fillna("") == "Uncategorized").mean() * 100)

    confidence_col = pd.to_numeric(transactions.get("confidence"), errors="coerce")
    avg_confidence = float(confidence_col.dropna().mean()) if not confidence_col.dropna().empty else 0.0

    return {
        "missing_category_pct": missing_category_pct,
        "uncategorized_pct": uncategorized_pct,
        "avg_prediction_confidence": avg_confidence,
    }
