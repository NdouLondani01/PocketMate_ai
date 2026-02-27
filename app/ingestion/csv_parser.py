from __future__ import annotations

import io
from typing import Any

import pandas as pd

from app.ingestion.normalizer import parse_money

DATE_ALIASES = {"date", "transaction date", "posted date", "value date"}
DESCRIPTION_ALIASES = {"description", "details", "merchant", "narration", "transaction"}
AMOUNT_ALIASES = {"amount", "transaction amount", "value", "amt"}
DEBIT_ALIASES = {"debit", "withdrawal", "money out"}
CREDIT_ALIASES = {"credit", "deposit", "money in"}
BALANCE_ALIASES = {"balance", "running balance", "available balance"}


def _clean_columns(columns: list[str]) -> dict[str, str]:
    return {c: str(c).strip().lower() for c in columns}


def _find_column(cleaned_map: dict[str, str], aliases: set[str]) -> str | None:
    for original, cleaned in cleaned_map.items():
        if cleaned in aliases:
            return original
    return None


def parse_csv_transactions(file_bytes: bytes) -> list[dict[str, Any]]:
    # Assumption: statements are row-based tabular data with one transaction per row.
    csv_df = pd.read_csv(io.BytesIO(file_bytes), dtype=str)
    if csv_df.empty:
        return []

    cleaned_map = _clean_columns(list(csv_df.columns))

    date_col = _find_column(cleaned_map, DATE_ALIASES)
    desc_col = _find_column(cleaned_map, DESCRIPTION_ALIASES)
    amount_col = _find_column(cleaned_map, AMOUNT_ALIASES)
    debit_col = _find_column(cleaned_map, DEBIT_ALIASES)
    credit_col = _find_column(cleaned_map, CREDIT_ALIASES)
    balance_col = _find_column(cleaned_map, BALANCE_ALIASES)

    if not date_col or not desc_col:
        raise ValueError("CSV missing required date/description columns.")

    records: list[dict[str, Any]] = []
    for _, row in csv_df.iterrows():
        amount: float | None = None
        if amount_col:
            amount = parse_money(row.get(amount_col))
        else:
            debit = parse_money(row.get(debit_col)) if debit_col else None
            credit = parse_money(row.get(credit_col)) if credit_col else None
            if debit is not None or credit is not None:
                amount = (credit or 0.0) - (debit or 0.0)

        records.append(
            {
                "txn_date": row.get(date_col),
                "description": row.get(desc_col),
                "amount": amount,
                "balance": row.get(balance_col) if balance_col else None,
            }
        )

    return records
