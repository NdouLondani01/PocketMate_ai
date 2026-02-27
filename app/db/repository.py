from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from app.db.sqlite import SQLiteManager
from app.utils.taxonomy import canonicalize_category


class TransactionRepository:
    def __init__(self, manager: SQLiteManager):
        self.manager = manager

    def insert_transactions(self, transactions: list[dict[str, Any]]) -> int:
        if not transactions:
            return 0

        with self.manager.connect() as conn:
            conn.executemany(
                """
                INSERT INTO transactions (
                    txn_date, description, amount, balance,
                    source_file, source_type
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        row["txn_date"],
                        row["description"],
                        row["amount"],
                        row.get("balance"),
                        row.get("source_file"),
                        row.get("source_type"),
                    )
                    for row in transactions
                ],
            )
            return len(transactions)

    def fetch_transactions_df(self) -> pd.DataFrame:
        query = """
        SELECT id, txn_date, description, amount, balance, source_file,
               source_type, category, confidence, created_at
        FROM transactions
        ORDER BY txn_date ASC, id ASC
        """
        with self.manager.connect() as conn:
            return pd.read_sql_query(query, conn)

    def fetch_uncategorized_df(self) -> pd.DataFrame:
        query = """
        SELECT id, txn_date, description, amount, balance
        FROM transactions
        WHERE category IS NULL
        ORDER BY txn_date ASC, id ASC
        """
        with self.manager.connect() as conn:
            return pd.read_sql_query(query, conn)

    def fetch_needs_classification_df(self, min_confidence: float = 0.55) -> pd.DataFrame:
        query = """
        SELECT id, txn_date, description, amount, balance, category, confidence
        FROM transactions
        WHERE category IS NULL
           OR category = 'Uncategorized'
           OR confidence IS NULL
           OR confidence < ?
        ORDER BY txn_date ASC, id ASC
        """
        with self.manager.connect() as conn:
            return pd.read_sql_query(query, conn, params=[min_confidence])

    def update_predictions(
        self,
        transaction_ids: list[int],
        categories: list[str],
        confidences: list[float],
    ) -> None:
        if not transaction_ids:
            return

        payload = [
            (canonicalize_category(category), confidence, txn_id)
            for category, confidence, txn_id in zip(categories, confidences, transaction_ids)
        ]
        with self.manager.connect() as conn:
            conn.executemany(
                """
                UPDATE transactions
                SET category = ?, confidence = ?
                WHERE id = ?
                """,
                payload,
            )

    def insert_labeled_data(self, labeled_df: pd.DataFrame) -> int:
        required = {"description", "amount", "label"}
        if not required.issubset(set(labeled_df.columns)):
            raise ValueError("Labeled CSV must include description, amount, and label columns.")

        now = datetime.utcnow().isoformat()
        records = [
            (
                str(row["description"]).strip(),
                float(row["amount"]),
                canonicalize_category(str(row["label"]).strip()),
                now,
            )
            for _, row in labeled_df.iterrows()
            if str(row["description"]).strip() and str(row["label"]).strip()
        ]

        with self.manager.connect() as conn:
            conn.executemany(
                """
                INSERT INTO labeled_transactions (description, amount, label, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                records,
            )

        return len(records)

    def fetch_labeled_df(self) -> pd.DataFrame:
        query = """
        SELECT id, description, amount, label, updated_at
        FROM labeled_transactions
        ORDER BY updated_at ASC, id ASC
        """
        with self.manager.connect() as conn:
            return pd.read_sql_query(query, conn)

    def apply_label_corrections(self, corrections_df: pd.DataFrame) -> int:
        required = {"transaction_id", "label"}
        if not required.issubset(set(corrections_df.columns)):
            raise ValueError("Correction CSV must include transaction_id and label columns.")

        payload = []
        for _, row in corrections_df.iterrows():
            try:
                txn_id = int(row["transaction_id"])
            except (TypeError, ValueError):
                continue
            label = canonicalize_category(str(row["label"]).strip())
            if not label:
                continue
            payload.append((label, 1.0, txn_id))

        if not payload:
            return 0

        now = datetime.utcnow().isoformat()
        updated_count = 0
        with self.manager.connect() as conn:
            for label, confidence, txn_id in payload:
                cursor = conn.execute(
                    """
                    UPDATE transactions
                    SET category = ?, confidence = ?
                    WHERE id = ?
                    """,
                    (label, confidence, txn_id),
                )
                if cursor.rowcount and cursor.rowcount > 0:
                    updated_count += 1

            labeled_payload = []
            for label, _confidence, txn_id in payload:
                row = conn.execute(
                    "SELECT description, amount FROM transactions WHERE id = ?",
                    (txn_id,),
                ).fetchone()
                if row:
                    labeled_payload.append((row["description"], float(row["amount"]), label, now))

            if labeled_payload:
                conn.executemany(
                    """
                    INSERT INTO labeled_transactions (description, amount, label, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    labeled_payload,
                )

        return updated_count

    def normalize_existing_categories(self) -> int:
        query = """
        SELECT id, category
        FROM transactions
        WHERE category IS NOT NULL
        """
        changed = 0
        with self.manager.connect() as conn:
            rows = conn.execute(query).fetchall()
            updates = []
            for row in rows:
                existing = row["category"]
                normalized = canonicalize_category(existing)
                if normalized != existing:
                    updates.append((normalized, int(row["id"])))
            if updates:
                conn.executemany(
                    """
                    UPDATE transactions
                    SET category = ?
                    WHERE id = ?
                    """,
                    updates,
                )
                changed = len(updates)
        return changed
