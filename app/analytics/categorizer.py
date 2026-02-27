from __future__ import annotations

import re

import pandas as pd
from app.utils.taxonomy import canonicalize_category

# Lightweight deterministic fallback taxonomy for common retail/banking descriptors.
RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(kfc|restaurant|cafe|coffee|mcdonald|burger)\b", re.I), "Food & Groceries"),
    (re.compile(r"\b(checkers|woolworths|pick n pay|grocery|supermarket)\b", re.I), "Food & Groceries"),
    (re.compile(r"\b(netflix|spotify|dstv|subscription|entertainment)\b", re.I), "Entertainment"),
    (re.compile(r"\b(uber|bolt|transport|taxi|fuel|petrol)\b", re.I), "Transport"),
    (re.compile(r"\b(mtn|vodacom|airtime|internet|mobile)\b", re.I), "Telecom"),
    (re.compile(r"\b(electricity|water|utility|bill)\b", re.I), "Utilities"),
    (re.compile(r"\b(gym|fitness)\b", re.I), "Health"),
    (re.compile(r"\b(dis-chem|clicks|pharmacy|medical)\b", re.I), "Healthcare"),
    (re.compile(r"\b(takealot|amazon|mr price|shop|retail)\b", re.I), "Shopping"),
    (re.compile(r"\b(salary|payroll|payment received|refund|income)\b", re.I), "Income"),
]


def rule_based_category(description: str, amount: float) -> tuple[str, float]:
    text = str(description or "").lower()

    for pattern, label in RULES:
        if pattern.search(text):
            return canonicalize_category(label), 0.72

    if amount > 0:
        return canonicalize_category("Income"), 0.6

    return canonicalize_category("Uncategorized"), 0.0


def apply_hybrid_categories(
    transactions_df: pd.DataFrame,
    ml_categories: list[str],
    ml_confidences: list[float],
    min_ml_confidence: float = 0.55,
) -> tuple[list[str], list[float]]:
    final_categories: list[str] = []
    final_confidences: list[float] = []

    for pos, (_, row) in enumerate(transactions_df.iterrows()):
        ml_category = ml_categories[pos]
        ml_conf = float(ml_confidences[pos])

        # If ML is weak/unavailable, fallback to rules for practical MVP accuracy.
        if ml_category == "Uncategorized" or ml_conf < min_ml_confidence:
            cat, conf = rule_based_category(str(row.get("description", "")), float(row.get("amount", 0.0)))
            final_categories.append(cat)
            final_confidences.append(max(conf, ml_conf))
        else:
            final_categories.append(canonicalize_category(ml_category))
            final_confidences.append(ml_conf)

    return final_categories, final_confidences
