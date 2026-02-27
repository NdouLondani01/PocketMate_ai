from __future__ import annotations


CANONICAL_CATEGORY_MAP = {
    "food": "Food & Groceries",
    "groceries": "Food & Groceries",
    "food & groceries": "Food & Groceries",
    "food and groceries": "Food & Groceries",
    "dining": "Food & Groceries",
    "restaurant": "Food & Groceries",
    "entertainment": "Entertainment",
    "streaming": "Entertainment",
    "transport": "Transport",
    "travel": "Transport",
    "telecom": "Telecom",
    "mobile": "Telecom",
    "utilities": "Utilities",
    "bills": "Utilities",
    "health": "Healthcare",
    "healthcare": "Healthcare",
    "medical": "Healthcare",
    "shopping": "Shopping",
    "retail": "Shopping",
    "income": "Income",
    "salary": "Income",
    "refund": "Income",
    "uncategorized": "Uncategorized",
}


def canonicalize_category(label: str | None) -> str:
    text = str(label or "").strip()
    if not text:
        return "Uncategorized"

    normalized = text.lower()
    return CANONICAL_CATEGORY_MAP.get(normalized, text.title())
