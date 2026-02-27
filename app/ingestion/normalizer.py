from __future__ import annotations

import re
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

CURRENCY_CLEAN_RE = re.compile(r"[^0-9\-().,]")
CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def parse_money(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None

    text = str(value).strip()
    if not text:
        return None

    negative = text.startswith("(") and text.endswith(")")
    cleaned = CURRENCY_CLEAN_RE.sub("", text).replace(",", "")
    cleaned = cleaned.replace("(", "").replace(")", "")

    if not cleaned:
        return None

    try:
        amount = float(cleaned)
    except ValueError:
        return None

    return -amount if negative else amount


def normalize_date(value: Any) -> str | None:
    parsed = pd.to_datetime(value, errors="coerce", dayfirst=False)
    if pd.isna(parsed):
        return None
    return parsed.date().isoformat()


def sanitize_description(value: Any) -> str:
    text = CONTROL_CHAR_RE.sub(" ", str(value or "")).strip()
    text = re.sub(r"\s+", " ", text)
    return text[:180]


def sanitize_transactions(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for row in records:
        txn_date = normalize_date(row.get("txn_date"))
        description = sanitize_description(row.get("description"))
        amount = parse_money(row.get("amount"))
        balance = parse_money(row.get("balance"))

        if not txn_date or not description or amount is None:
            continue

        cleaned.append(
            {
                "txn_date": txn_date,
                "description": description,
                "amount": round(float(amount), 2),
                "balance": round(float(balance), 2) if balance is not None else None,
                "source_file": row.get("source_file"),
                "source_type": row.get("source_type"),
                "ingested_at": datetime.utcnow().isoformat(),
            }
        )

    return cleaned
