from __future__ import annotations


def generate_insights(report: dict) -> list[str]:
    kpis = report["kpis"]
    growth = report["growth"]
    anomalies = report["anomalies"]

    insights: list[str] = []

    savings_rate = kpis["savings_rate"]
    if savings_rate >= 20:
        insights.append(
            f"Strong cash discipline: your savings rate is {savings_rate:.1f}%, above the typical 20% target."
        )
    elif savings_rate > 0:
        insights.append(
            f"You are saving {savings_rate:.1f}% of income. A +5% improvement would materially accelerate your safety buffer."
        )
    else:
        insights.append(
            "Spending currently exceeds income. Immediate budget compression is recommended to protect cash runway."
        )

    ratio = kpis["income_expense_ratio"]
    if ratio < 1.0:
        insights.append("Income-to-expense ratio is below 1.0; this burn profile is not sustainable.")
    elif ratio < 1.2:
        insights.append("Income-to-expense ratio is positive but tight. Keep fixed costs stable next month.")
    else:
        insights.append("Income-to-expense ratio is healthy, giving room for planned investing goals.")

    growth_pct = growth["latest_month_growth_pct"]
    if growth_pct > 10:
        insights.append(
            f"Alert: monthly spend grew {growth_pct:.1f}%. Investigate subscription creep and discretionary purchases."
        )
    elif growth_pct < -10:
        insights.append(f"Efficiency win: monthly spend dropped {abs(growth_pct):.1f}% versus prior month.")

    if not anomalies.empty:
        top = anomalies.iloc[0]
        insights.append(
            f"Anomaly detected: unusually large transaction '{top['description'][:55]}' worth ${abs(top['amount']):,.2f}."
        )

    if not insights:
        insights.append("No critical signals detected. Continue monitoring weekly for trend shifts.")

    return insights
