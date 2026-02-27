from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer


def _fmt_money(value: float) -> str:
    return f"${value:,.2f}"


@dataclass
class RetrievedChunk:
    text: str
    score: float
    source: str


def _direct_answer(query: str, report: dict, transactions: pd.DataFrame) -> str:
    q = (query or "").strip().lower()
    if not q:
        return "Ask about savings rate, top spending category, anomalies, budget, or biggest expense."

    kpis = report["kpis"]
    category_df = report["category_expense"]
    anomalies = report["anomalies"]

    if re.search(r"\b(saving|savings rate)\b", q):
        return (
            f"Your savings rate is {kpis['savings_rate']:.1f}% "
            f"with net savings of {_fmt_money(kpis['net_savings'])}."
        )

    if re.search(r"\b(income|earn)\b", q):
        return f"Total income in the loaded period is {_fmt_money(kpis['total_income'])}."

    if re.search(r"\b(expense|spend|spent)\b", q):
        return f"Total expenses in the loaded period are {_fmt_money(kpis['total_expense'])}."

    if re.search(r"\b(top category|biggest category|most spending|most spend)\b", q):
        if category_df.empty or float(category_df["expense"].sum()) <= 0:
            return "No categorized expenses yet. Upload labels or more transactions for a category breakdown."
        top = category_df.iloc[0]
        return f"Top spending category is {top['category']} at {_fmt_money(float(top['expense']))}."

    if re.search(r"\b(biggest expense|largest expense|largest transaction)\b", q):
        expenses = transactions[transactions["amount"] < 0].copy()
        if expenses.empty:
            return "No expense transactions found in current data."
        top = expenses.loc[expenses["amount"].idxmin()]
        return (
            f"Largest expense was '{top['description']}' on {top['txn_date']} "
            f"for {_fmt_money(abs(float(top['amount'])))}."
        )

    if re.search(r"\b(anomal|outlier|suspicious)\b", q):
        if anomalies.empty:
            return "No strong anomalies detected with the current threshold."
        top = anomalies.iloc[0]
        return (
            f"Top anomaly is '{top['description']}' on {top['txn_date']} "
            f"for {_fmt_money(abs(float(top['amount'])))}."
        )

    if re.search(r"\b(budget|advice|improve|reduce)\b", q):
        ratio = kpis["income_expense_ratio"]
        if ratio < 1.0:
            return (
                "You are spending above income. Prioritize cutting discretionary categories "
                "by 10-15% this month and freeze new subscriptions."
            )
        if ratio < 1.2:
            return (
                "Your margin is thin. Keep fixed costs stable and set a weekly discretionary cap "
                "to improve savings rate."
            )
        return "Cashflow is healthy. Consider automatic transfers to savings/investment right after income dates."

    return (
        "I can answer: savings rate, total income/expense, top spending category, biggest expense, "
        "anomalies, and budget advice."
    )


class FinanceRAGRetriever:
    def __init__(self, report: dict, transactions: pd.DataFrame, insights: list[str] | None = None):
        self.report = report
        self.transactions = transactions.copy()
        self.insights = insights or []
        self.corpus: list[str] = []
        self.sources: list[str] = []
        self.vectorizer: TfidfVectorizer | None = None
        self.embedding_model: TruncatedSVD | None = None
        self.normalizer: Normalizer | None = None
        self.sparse_matrix = None
        self.dense_matrix = None
        self._build_corpus()

    def _add(self, text: str, source: str) -> None:
        content = str(text).strip()
        if content:
            self.corpus.append(content)
            self.sources.append(source)

    def _build_corpus(self) -> None:
        kpis = self.report.get("kpis", {})
        self._add(
            f"Total income {kpis.get('total_income', 0.0):.2f}, total expense {kpis.get('total_expense', 0.0):.2f}, "
            f"net savings {kpis.get('net_savings', 0.0):.2f}, savings rate {kpis.get('savings_rate', 0.0):.2f}%.",
            "kpi",
        )

        for i, text in enumerate(self.insights[:8], start=1):
            self._add(f"Insight {i}: {text}", "insight")

        category_df = self.report.get("category_expense", pd.DataFrame())
        if not category_df.empty and {"category", "expense"}.issubset(set(category_df.columns)):
            for _, row in category_df.head(20).iterrows():
                self._add(
                    f"Category {row['category']} expense {float(row['expense']):.2f}.",
                    "category_expense",
                )

        monthly_df = self.report.get("monthly", pd.DataFrame())
        if not monthly_df.empty and {"month", "income", "expense"}.issubset(set(monthly_df.columns)):
            for _, row in monthly_df.tail(12).iterrows():
                self._add(
                    f"Month {row['month']}: income {float(row['income']):.2f}, expense {float(row['expense']):.2f}.",
                    "monthly_trend",
                )

        anomaly_df = self.report.get("anomalies", pd.DataFrame())
        if not anomaly_df.empty and {"description", "amount"}.issubset(set(anomaly_df.columns)):
            for _, row in anomaly_df.head(12).iterrows():
                explanation = str(row.get("explanation", "")).strip()
                self._add(
                    f"Anomaly: {row['description']} amount {float(abs(row['amount'])):.2f}. {explanation}",
                    "anomaly",
                )

        if not self.transactions.empty:
            tx_cols = set(self.transactions.columns)
            needed = {"txn_date", "description", "amount", "category"}
            if needed.issubset(tx_cols):
                recent = self.transactions.sort_values("txn_date", ascending=False).head(250)
                for _, row in recent.iterrows():
                    self._add(
                        f"Transaction on {row['txn_date']}: {row['description']} amount {float(row['amount']):.2f} "
                        f"category {row['category']}.",
                        "transaction",
                    )

        if self.corpus:
            self._fit_embeddings()

    def _fit_embeddings(self) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        tfidf = self.vectorizer.fit_transform(self.corpus)
        self.sparse_matrix = tfidf

        # Dense local embeddings (LSA): lightweight, CPU-friendly, no external APIs.
        n_features = int(tfidf.shape[1])
        n_samples = int(tfidf.shape[0])
        n_components = min(96, max(2, n_features - 1), max(2, n_samples - 1))
        if n_components < 2:
            self.dense_matrix = None
            return

        self.embedding_model = TruncatedSVD(n_components=n_components, random_state=42)
        dense = self.embedding_model.fit_transform(tfidf)
        self.normalizer = Normalizer(copy=False)
        self.dense_matrix = self.normalizer.fit_transform(dense)

    def _rule_score(self, query: str, doc_text: str, source: str) -> float:
        q = query.lower()
        text = doc_text.lower()
        score = 0.0

        if any(k in q for k in ["anomaly", "outlier", "suspicious", "risk"]):
            if source == "anomaly":
                score += 0.9
        if any(k in q for k in ["trend", "month", "growth"]):
            if source == "monthly_trend":
                score += 0.75
        if any(k in q for k in ["category", "groceries", "food", "transport", "shopping"]):
            if source == "category_expense":
                score += 0.75
        if any(k in q for k in ["saving", "income", "expense", "ratio", "cashflow"]):
            if source == "kpi":
                score += 0.7
        if any(k in q for k in ["insight", "advice", "improve", "reduce", "budget"]):
            if source == "insight":
                score += 0.55
        if any(k in q for k in ["transaction", "merchant", "when", "what did i buy"]):
            if source == "transaction":
                score += 0.55

        # Exact token overlap boost.
        q_tokens = set(re.findall(r"[a-z0-9]+", q))
        d_tokens = set(re.findall(r"[a-z0-9]+", text))
        overlap = len(q_tokens & d_tokens)
        if overlap:
            score += min(0.45, overlap * 0.06)
        return score

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        if arr.size == 0:
            return arr
        lo = float(np.nanmin(arr))
        hi = float(np.nanmax(arr))
        if hi - lo <= 1e-9:
            return np.zeros_like(arr, dtype=float)
        return (arr - lo) / (hi - lo)

    def retrieve(self, query: str, top_k: int = 5, min_score: float = 0.07) -> list[RetrievedChunk]:
        if not query or not self.corpus or self.vectorizer is None or self.sparse_matrix is None:
            return []

        q_tfidf = self.vectorizer.transform([query])
        keyword_scores = (q_tfidf @ self.sparse_matrix.T).toarray().flatten()
        if self.embedding_model is not None and self.normalizer is not None and self.dense_matrix is not None:
            q_vec = self.embedding_model.transform(q_tfidf)
            q_vec = self.normalizer.transform(q_vec)
            dense_scores = np.dot(self.dense_matrix, q_vec.T).flatten()
        else:
            dense_scores = np.zeros_like(keyword_scores)

        rule_scores = np.array(
            [self._rule_score(query=query, doc_text=text, source=source) for text, source in zip(self.corpus, self.sources)],
            dtype=float,
        )

        keyword_norm = self._normalize(keyword_scores)
        dense_norm = self._normalize(dense_scores)
        rule_norm = self._normalize(rule_scores)

        # Fusion: semantic + lexical + explicit rule boosting.
        fused = (0.50 * dense_norm) + (0.35 * keyword_norm) + (0.15 * rule_norm)
        if fused.size == 0:
            return []

        top_idx = fused.argsort()[::-1][:top_k]
        results: list[RetrievedChunk] = []
        for idx in top_idx:
            score = float(fused[idx])
            if score < min_score:
                continue
            results.append(RetrievedChunk(text=self.corpus[idx], score=score, source=self.sources[idx]))
        return results


def answer_financial_query(query: str, report: dict, transactions: pd.DataFrame, insights: list[str] | None = None) -> str:
    base_answer = _direct_answer(query, report, transactions)

    retriever = FinanceRAGRetriever(report=report, transactions=transactions, insights=insights)
    chunks = retriever.retrieve(query=query, top_k=4, min_score=0.07)
    if not chunks:
        return base_answer

    context_lines = [f"- [{chunk.source}] {chunk.text}" for chunk in chunks[:3]]
    context_block = "\n".join(context_lines)

    if base_answer.startswith("I can answer:"):
        base_answer = (
            "Based on your current data, I found relevant signals below. "
            "Ask a more specific follow-up (for example: 'top category this month' or 'largest anomaly')."
        )

    # Retrieval-augmented response: deterministic answer + supporting grounded context.
    return f"{base_answer}\n\nGrounded context:\n{context_block}"
