from __future__ import annotations

import io
import re
from typing import Any

import pdfplumber

from app.ingestion.normalizer import parse_money

DATE_RE = re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b")


def _clean_header(value: Any) -> str:
    return str(value or "").strip().lower()


def _extract_with_header(table: list[list[Any]]) -> list[dict[str, Any]]:
    if not table:
        return []

    headers = [_clean_header(cell) for cell in table[0]]
    header_set = set(headers)
    required = {"date", "description"}
    if not required.issubset(header_set):
        return []

    date_idx = headers.index("date")
    desc_idx = headers.index("description")
    debit_idx = headers.index("debit") if "debit" in header_set else None
    credit_idx = headers.index("credit") if "credit" in header_set else None
    amount_idx = headers.index("amount") if "amount" in header_set else None
    balance_idx = headers.index("balance") if "balance" in header_set else None

    records: list[dict[str, Any]] = []
    for row in table[1:]:
        if not row or len(row) <= max(date_idx, desc_idx):
            continue

        txn_date = row[date_idx]
        description = row[desc_idx]
        if not txn_date or not description:
            continue

        amount: float | None = None
        if amount_idx is not None and amount_idx < len(row):
            amount = parse_money(row[amount_idx])
        else:
            debit = parse_money(row[debit_idx]) if debit_idx is not None and debit_idx < len(row) else None
            credit = (
                parse_money(row[credit_idx]) if credit_idx is not None and credit_idx < len(row) else None
            )
            if debit is not None or credit is not None:
                amount = (credit or 0.0) - (debit or 0.0)

        balance = parse_money(row[balance_idx]) if balance_idx is not None and balance_idx < len(row) else None
        records.append(
            {
                "txn_date": txn_date,
                "description": description,
                "amount": amount,
                "balance": balance,
            }
        )

    return records


def _extract_from_table_row(row: list[Any]) -> dict[str, Any] | None:
    cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
    if len(cells) < 3:
        return None

    date_val = next((c for c in cells if DATE_RE.search(c)), None)
    if not date_val:
        return None

    # Assumption: the right-most numeric-like fields are amount and optional balance.
    numeric_candidates = [parse_money(c) for c in cells]
    numeric_clean = [n for n in numeric_candidates if n is not None]
    if not numeric_clean:
        return None

    amount = numeric_clean[-2] if len(numeric_clean) >= 2 else numeric_clean[-1]
    balance = numeric_clean[-1] if len(numeric_clean) >= 2 else None

    description_parts = [c for c in cells if c != date_val and parse_money(c) is None]
    description = " ".join(description_parts).strip()

    return {
        "txn_date": date_val,
        "description": description,
        "amount": amount,
        "balance": balance,
    }


def _extract_from_line(line: str) -> dict[str, Any] | None:
    date_match = DATE_RE.search(line)
    if not date_match:
        return None

    date_val = date_match.group(0)
    parts = line.split()
    numeric = [parse_money(p) for p in parts]
    numeric_clean = [n for n in numeric if n is not None]
    if not numeric_clean:
        return None

    amount = numeric_clean[-2] if len(numeric_clean) >= 2 else numeric_clean[-1]
    balance = numeric_clean[-1] if len(numeric_clean) >= 2 else None

    description = line.replace(date_val, "", 1)
    return {
        "txn_date": date_val,
        "description": description,
        "amount": amount,
        "balance": balance,
    }


def parse_pdf_transactions(file_bytes: bytes) -> list[dict[str, Any]]:
    # Assumption: each statement row/line contains one date and at least one numeric amount token.
    records: list[dict[str, Any]] = []
    with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables() or []
            for table in tables:
                header_records = _extract_with_header(table)
                if header_records:
                    records.extend(header_records)
                    continue

                for row in table:
                    parsed = _extract_from_table_row(row)
                    if parsed:
                        records.append(parsed)

            if not tables:
                text = page.extract_text() or ""
                for line in text.splitlines():
                    parsed = _extract_from_line(line)
                    if parsed:
                        records.append(parsed)

    return records
