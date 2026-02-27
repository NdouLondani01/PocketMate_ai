from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import MIN_LABELS_FOR_TRAINING, MODEL_META_PATH, MODEL_PATH
from app.db.repository import TransactionRepository


@dataclass
class RetrainResult:
    retrained: bool
    message: str


class TransactionClassifier:
    def __init__(self, repository: TransactionRepository):
        self.repository = repository
        self.pipeline: Pipeline | None = None
        self._load_model()

    def _build_pipeline(self) -> Pipeline:
        features = ColumnTransformer(
            transformers=[
                ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=1), "description"),
                ("num", StandardScaler(with_mean=False), ["amount", "abs_amount", "is_credit"]),
            ]
        )

        model = LogisticRegression(max_iter=1200, class_weight="balanced")
        return Pipeline(steps=[("features", features), ("model", model)])

    def _prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        prepared = df.copy()
        prepared["description"] = prepared["description"].astype(str).str.lower()
        prepared["amount"] = prepared["amount"].astype(float)
        prepared["abs_amount"] = prepared["amount"].abs()
        prepared["is_credit"] = (prepared["amount"] > 0).astype(int)
        return prepared[["description", "amount", "abs_amount", "is_credit"]]

    def _load_model(self) -> None:
        if MODEL_PATH.exists():
            self.pipeline = joblib.load(MODEL_PATH)

    def _save_model(self, sample_count: int, latest_label_update: str) -> None:
        if self.pipeline is None:
            return
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, MODEL_PATH)
        MODEL_META_PATH.write_text(
            json.dumps(
                {
                    "trained_at": datetime.utcnow().isoformat(),
                    "sample_count": sample_count,
                    "latest_label_update": latest_label_update,
                },
                indent=2,
            )
        )

    def _read_meta(self) -> dict:
        if not MODEL_META_PATH.exists():
            return {}
        return json.loads(MODEL_META_PATH.read_text())

    def maybe_retrain(self, force: bool = False) -> RetrainResult:
        labeled = self.repository.fetch_labeled_df()
        if len(labeled) < MIN_LABELS_FOR_TRAINING:
            return RetrainResult(False, f"Need at least {MIN_LABELS_FOR_TRAINING} labeled rows to train.")

        meta = self._read_meta()
        latest_update = str(labeled["updated_at"].max()) if not labeled.empty else ""
        should_retrain = force

        if not force:
            should_retrain = (
                not MODEL_PATH.exists()
                or int(meta.get("sample_count", 0)) != len(labeled)
                or meta.get("latest_label_update") != latest_update
            )

        if not should_retrain:
            return RetrainResult(False, "Model is up-to-date.")

        x = self._prepare_features(labeled)
        y = labeled["label"].astype(str)

        self.pipeline = self._build_pipeline()
        self.pipeline.fit(x, y)
        self._save_model(sample_count=len(labeled), latest_label_update=latest_update)

        return RetrainResult(True, f"Model trained on {len(labeled)} labeled transactions.")

    def predict(self, transactions_df: pd.DataFrame) -> tuple[list[str], list[float]]:
        if self.pipeline is None or transactions_df.empty:
            return ["Uncategorized"] * len(transactions_df), [0.0] * len(transactions_df)

        x = self._prepare_features(transactions_df)
        probs = self.pipeline.predict_proba(x)
        classes = self.pipeline.named_steps["model"].classes_

        top_idx = probs.argmax(axis=1)
        categories = [str(classes[idx]) for idx in top_idx]
        confidence = [float(probs[i, idx]) for i, idx in enumerate(top_idx)]
        return categories, confidence
