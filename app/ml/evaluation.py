from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _build_pipeline() -> Pipeline:
    features = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=1), "description"),
            ("num", StandardScaler(with_mean=False), ["amount", "abs_amount", "is_credit"]),
        ]
    )
    model = LogisticRegression(max_iter=1200, class_weight="balanced")
    return Pipeline(steps=[("features", features), ("model", model)])


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    prepared = df.copy()
    prepared["description"] = prepared["description"].astype(str).str.lower()
    prepared["amount"] = prepared["amount"].astype(float)
    prepared["abs_amount"] = prepared["amount"].abs()
    prepared["is_credit"] = (prepared["amount"] > 0).astype(int)
    return prepared[["description", "amount", "abs_amount", "is_credit"]]


def evaluate_classifier(labeled_df: pd.DataFrame) -> dict[str, Any]:
    required = {"description", "amount", "label"}
    if labeled_df.empty or not required.issubset(set(labeled_df.columns)):
        return {"ready": False, "message": "No valid labeled dataset available yet."}

    clean = labeled_df.dropna(subset=["description", "amount", "label"]).copy()
    clean["label"] = clean["label"].astype(str).str.strip()
    clean = clean[clean["label"] != ""]
    if len(clean) < 20:
        return {"ready": False, "message": "Need at least 20 labeled rows for evaluation."}

    label_counts = clean["label"].value_counts()
    valid_labels = label_counts[label_counts >= 2].index
    clean = clean[clean["label"].isin(valid_labels)].copy()
    if len(clean["label"].unique()) < 2:
        return {"ready": False, "message": "Need at least 2 classes with 2+ samples each."}

    x = _prepare_features(clean)
    y = clean["label"].astype(str)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )

    pipe = _build_pipeline()
    pipe.fit(x_train, y_train)
    y_pred = pipe.predict(x_test)

    metrics: dict[str, Any] = {
        "ready": True,
        "n_samples": int(len(clean)),
        "n_classes": int(y.nunique()),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "class_distribution": y.value_counts().to_dict(),
    }

    min_class_count = int(y.value_counts().min())
    if min_class_count >= 2:
        folds = min(5, min_class_count)
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        cv_scores = cross_val_score(pipe, x, y, cv=cv, scoring="f1_macro")
        metrics["cv_f1_macro_mean"] = float(np.mean(cv_scores))
        metrics["cv_f1_macro_std"] = float(np.std(cv_scores))
    else:
        metrics["cv_f1_macro_mean"] = None
        metrics["cv_f1_macro_std"] = None

    return metrics
