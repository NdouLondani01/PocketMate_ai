from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def _norm_merchant(description: str) -> str:
    text = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in str(description or ""))
    parts = [p for p in text.split() if p]
    if not parts:
        return "unknown"
    return " ".join(parts[:2])


def _rolling_mad(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=5).apply(
        lambda x: float(np.median(np.abs(x - np.median(x)))),
        raw=True,
    )


def _minmax(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return values
    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    if vmax - vmin <= 1e-9:
        return np.zeros_like(values, dtype=float)
    return (values - vmin) / (vmax - vmin)


@dataclass
class AnomalyResult:
    anomalies: pd.DataFrame
    features: pd.DataFrame
    threshold: float
    percentile: float


class BehavioralFeatureEngineer:
    def build(self, transactions: pd.DataFrame) -> pd.DataFrame:
        df = transactions.copy()
        df["txn_date"] = pd.to_datetime(df["txn_date"], errors="coerce")
        df = df.dropna(subset=["txn_date"]).sort_values("txn_date").reset_index(drop=True)
        if df.empty:
            return df

        df["merchant"] = df["description"].apply(_norm_merchant)
        df["abs_amount"] = df["amount"].abs().astype(float)
        df["expense_amount"] = np.where(df["amount"] < 0, df["abs_amount"], 0.0)

        # Historical means are shifted to avoid leakage from current transaction.
        df["user_hist_mean"] = df["abs_amount"].expanding().mean().shift(1)
        df["category_hist_mean"] = (
            df.groupby("category")["abs_amount"].expanding().mean().shift(1).reset_index(level=0, drop=True)
        )
        df["merchant_hist_mean"] = (
            df.groupby("merchant")["abs_amount"].expanding().mean().shift(1).reset_index(level=0, drop=True)
        )

        global_mean = float(df["abs_amount"].mean()) if len(df) else 1.0
        df["user_hist_mean"] = df["user_hist_mean"].fillna(global_mean)
        df["category_hist_mean"] = df["category_hist_mean"].fillna(df["user_hist_mean"])
        df["merchant_hist_mean"] = df["merchant_hist_mean"].fillna(df["user_hist_mean"])

        df["amt_vs_user_mean"] = _safe_div_series(df["abs_amount"], df["user_hist_mean"])
        df["amt_vs_category_mean"] = _safe_div_series(df["abs_amount"], df["category_hist_mean"])
        df["amt_vs_merchant_mean"] = _safe_div_series(df["abs_amount"], df["merchant_hist_mean"])

        self._temporal_window_features(df)

        df["hour"] = df["txn_date"].dt.hour.astype(float)
        df["dow"] = df["txn_date"].dt.dayofweek.astype(float)
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
        df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7.0)
        df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7.0)

        df["roll_mean_20"] = df["abs_amount"].rolling(20, min_periods=5).mean().shift(1)
        df["roll_std_20"] = df["abs_amount"].rolling(20, min_periods=5).std().shift(1)
        df["roll_median_20"] = df["abs_amount"].rolling(20, min_periods=5).median().shift(1)
        df["roll_mad_20"] = _rolling_mad(df["abs_amount"], window=20).shift(1)
        df["spending_volatility_30"] = (
            df["expense_amount"].rolling(30, min_periods=8).std().shift(1)
            / (df["expense_amount"].rolling(30, min_periods=8).mean().shift(1) + 1e-6)
        )

        df["hour_mean_30"] = df["hour"].rolling(30, min_periods=8).mean().shift(1)
        df["hour_std_30"] = df["hour"].rolling(30, min_periods=8).std().shift(1).replace(0, np.nan)
        df["timing_shift_z"] = (df["hour"] - df["hour_mean_30"]).abs() / (df["hour_std_30"] + 1e-6)
        df["merchant_diversity_drift"] = (
            df["merchant_diversity_7d"] - df["merchant_diversity_7d"].rolling(30, min_periods=8).mean().shift(1)
        ).abs()
        df["freq_24h_drift"] = (
            df["txns_last_24h"] - df["txns_last_24h"].rolling(30, min_periods=8).mean().shift(1)
        ).abs()

        feature_cols = [
            "abs_amount",
            "amt_vs_user_mean",
            "amt_vs_category_mean",
            "amt_vs_merchant_mean",
            "time_since_last_hours",
            "txns_last_1h",
            "txns_last_24h",
            "txns_last_7d",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "spending_volatility_30",
            "roll_mean_20",
            "roll_std_20",
            "roll_median_20",
            "roll_mad_20",
            "category_drift_7d_30d",
            "new_merchant_flag",
            "merchant_diversity_7d",
            "timing_shift_z",
            "merchant_diversity_drift",
            "freq_24h_drift",
            "burst_score",
            "regime_shift_score",
        ]

        for col in feature_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

        return df

    def _temporal_window_features(self, df: pd.DataFrame) -> None:
        times_1h: deque[pd.Timestamp] = deque()
        times_24h: deque[pd.Timestamp] = deque()
        times_7d: deque[pd.Timestamp] = deque()

        spend_7d: deque[tuple[pd.Timestamp, str, float]] = deque()
        spend_30d: deque[tuple[pd.Timestamp, str, float]] = deque()

        cat_spend_7d: Counter[str] = Counter()
        cat_spend_30d: Counter[str] = Counter()
        total_spend_7d = 0.0
        total_spend_30d = 0.0

        merchant_7d: deque[tuple[pd.Timestamp, str]] = deque()
        merchant_count_7d: Counter[str] = Counter()

        last_ts: pd.Timestamp | None = None
        txns_last_1h: list[float] = []
        txns_last_24h: list[float] = []
        txns_last_7d: list[float] = []
        since_last: list[float] = []
        cat_drift: list[float] = []
        new_merchant: list[float] = []
        diversity_7d: list[float] = []
        burst_score: list[float] = []
        regime_shift: list[float] = []

        seen_merchants: set[str] = set()
        recent_abs: deque[float] = deque(maxlen=20)
        recent_hours: deque[float] = deque(maxlen=30)
        recent_categories: deque[str] = deque(maxlen=30)

        for _, row in df.iterrows():
            ts = row["txn_date"]
            category = str(row.get("category", "Uncategorized"))
            merchant = str(row.get("merchant", "unknown"))
            expense = float(row.get("expense_amount", 0.0))
            abs_amount = float(row.get("abs_amount", 0.0))

            while times_1h and (ts - times_1h[0]).total_seconds() > 3600:
                times_1h.popleft()
            while times_24h and (ts - times_24h[0]).total_seconds() > 86400:
                times_24h.popleft()
            while times_7d and (ts - times_7d[0]).total_seconds() > 86400 * 7:
                times_7d.popleft()

            while spend_7d and (ts - spend_7d[0][0]).total_seconds() > 86400 * 7:
                _old_ts, old_cat, old_amt = spend_7d.popleft()
                cat_spend_7d[old_cat] -= old_amt
                total_spend_7d -= old_amt
                if cat_spend_7d[old_cat] <= 0:
                    del cat_spend_7d[old_cat]
            while spend_30d and (ts - spend_30d[0][0]).total_seconds() > 86400 * 30:
                _old_ts, old_cat, old_amt = spend_30d.popleft()
                cat_spend_30d[old_cat] -= old_amt
                total_spend_30d -= old_amt
                if cat_spend_30d[old_cat] <= 0:
                    del cat_spend_30d[old_cat]

            while merchant_7d and (ts - merchant_7d[0][0]).total_seconds() > 86400 * 7:
                _old_ts, old_merchant = merchant_7d.popleft()
                merchant_count_7d[old_merchant] -= 1
                if merchant_count_7d[old_merchant] <= 0:
                    del merchant_count_7d[old_merchant]

            txns_last_1h.append(float(len(times_1h)))
            txns_last_24h.append(float(len(times_24h)))
            txns_last_7d.append(float(len(times_7d)))
            since_last.append(float((ts - last_ts).total_seconds() / 3600.0) if last_ts is not None else 24.0)

            share_7d = _safe_div(float(cat_spend_7d.get(category, 0.0)), total_spend_7d)
            share_30d = _safe_div(float(cat_spend_30d.get(category, 0.0)), total_spend_30d)
            cat_drift.append(abs(share_7d - share_30d))

            new_merchant.append(1.0 if merchant not in seen_merchants else 0.0)
            diversity_7d.append(float(len(merchant_count_7d)))

            med_24h = float(np.median(txns_last_24h[-20:])) if txns_last_24h else 0.0
            burst_score.append(_safe_div(float(len(times_1h)), max(1.0, med_24h)))

            mean_amt = float(np.mean(recent_abs)) if recent_abs else abs_amount
            std_amt = float(np.std(recent_abs)) if recent_abs else 0.0
            amount_shift = abs(abs_amount - mean_amt) / (std_amt + 1e-6)

            curr_hour = float(ts.hour)
            mean_hour = float(np.mean(recent_hours)) if recent_hours else curr_hour
            std_hour = float(np.std(recent_hours)) if recent_hours else 0.0
            hour_shift = abs(curr_hour - mean_hour) / (std_hour + 1e-6)

            dominant_category = Counter(recent_categories).most_common(1)[0][0] if recent_categories else category
            category_shift = 1.0 if category != dominant_category else 0.0
            regime_shift.append(0.45 * amount_shift + 0.35 * hour_shift + 0.20 * category_shift)

            times_1h.append(ts)
            times_24h.append(ts)
            times_7d.append(ts)

            spend_7d.append((ts, category, expense))
            spend_30d.append((ts, category, expense))
            cat_spend_7d[category] += expense
            cat_spend_30d[category] += expense
            total_spend_7d += expense
            total_spend_30d += expense

            merchant_7d.append((ts, merchant))
            merchant_count_7d[merchant] += 1
            seen_merchants.add(merchant)

            recent_abs.append(abs_amount)
            recent_hours.append(curr_hour)
            recent_categories.append(category)
            last_ts = ts

        df["txns_last_1h"] = txns_last_1h
        df["txns_last_24h"] = txns_last_24h
        df["txns_last_7d"] = txns_last_7d
        df["time_since_last_hours"] = since_last
        df["category_drift_7d_30d"] = cat_drift
        df["new_merchant_flag"] = new_merchant
        df["merchant_diversity_7d"] = diversity_7d
        df["burst_score"] = burst_score
        df["regime_shift_score"] = regime_shift


def _safe_div_series(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / (b.replace(0, np.nan) + 1e-6)


class EnsembleAnomalyDetector:
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.feature_engineer = BehavioralFeatureEngineer()
        self.scaler = RobustScaler()

    def detect(self, transactions: pd.DataFrame) -> AnomalyResult:
        enriched = self.feature_engineer.build(transactions)
        if enriched.empty:
            return AnomalyResult(
                anomalies=pd.DataFrame(
                    columns=[
                        "txn_date",
                        "description",
                        "amount",
                        "category",
                        "merchant",
                        "anomaly_score",
                        "risk_level",
                        "model_votes",
                        "explanation",
                    ]
                ),
                features=enriched,
                threshold=0.0,
                percentile=0.0,
            )

        expense_df = enriched[enriched["expense_amount"] > 0].copy()
        if len(expense_df) < 12:
            return AnomalyResult(
                anomalies=pd.DataFrame(
                    columns=[
                        "txn_date",
                        "description",
                        "amount",
                        "category",
                        "merchant",
                        "anomaly_score",
                        "risk_level",
                        "model_votes",
                        "explanation",
                    ]
                ),
                features=enriched,
                threshold=1.0,
                percentile=99.0,
            )

        feature_cols = [
            "abs_amount",
            "amt_vs_user_mean",
            "amt_vs_category_mean",
            "amt_vs_merchant_mean",
            "time_since_last_hours",
            "txns_last_1h",
            "txns_last_24h",
            "txns_last_7d",
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "spending_volatility_30",
            "roll_mean_20",
            "roll_std_20",
            "roll_median_20",
            "roll_mad_20",
            "category_drift_7d_30d",
            "new_merchant_flag",
            "merchant_diversity_7d",
            "timing_shift_z",
            "merchant_diversity_drift",
            "freq_24h_drift",
            "burst_score",
            "regime_shift_score",
        ]

        X = expense_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=float)
        Xs = self.scaler.fit_transform(X)

        scores: dict[str, np.ndarray] = {}
        votes: dict[str, np.ndarray] = {}

        if len(expense_df) >= 25:
            if_model = IsolationForest(
                n_estimators=140,
                contamination="auto",
                random_state=self.random_state,
            )
            if_model.fit(Xs)
            raw_if = -if_model.decision_function(Xs)
            scores["iforest"] = _minmax(raw_if)
            votes["iforest"] = (if_model.predict(Xs) == -1).astype(int)

        if len(expense_df) >= 20:
            lof_model = LocalOutlierFactor(n_neighbors=min(35, max(10, len(expense_df) // 8)), contamination="auto")
            lof_pred = lof_model.fit_predict(Xs)
            raw_lof = -lof_model.negative_outlier_factor_
            scores["lof"] = _minmax(raw_lof)
            votes["lof"] = (lof_pred == -1).astype(int)

        if len(expense_df) >= 250:
            ae = MLPRegressor(
                hidden_layer_sizes=(max(6, Xs.shape[1] // 2),),
                activation="tanh",
                solver="adam",
                alpha=1e-4,
                learning_rate_init=0.002,
                max_iter=120,
                random_state=self.random_state,
            )
            ae.fit(Xs, Xs)
            recon = ae.predict(Xs)
            rec_err = np.mean((Xs - recon) ** 2, axis=1)
            scores["autoencoder"] = _minmax(rec_err)
            votes["autoencoder"] = (rec_err >= np.percentile(rec_err, 97.5)).astype(int)

        # Sequence intelligence channel (regime + burst + pattern drift).
        seq_score = _minmax(
            0.45 * expense_df["regime_shift_score"].to_numpy()
            + 0.35 * expense_df["burst_score"].to_numpy()
            + 0.20 * expense_df["category_drift_7d_30d"].to_numpy()
        )
        scores["sequence"] = seq_score
        votes["sequence"] = (seq_score >= np.percentile(seq_score, 97.5)).astype(int)

        model_names = list(scores.keys())
        if not model_names:
            return AnomalyResult(
                anomalies=pd.DataFrame(),
                features=enriched,
                threshold=1.0,
                percentile=99.0,
            )

        weight_map = {
            "iforest": 0.35,
            "lof": 0.30,
            "autoencoder": 0.20,
            "sequence": 0.15,
        }
        weights = np.array([weight_map.get(name, 0.0) for name in model_names], dtype=float)
        weights = weights / weights.sum()
        matrix = np.vstack([scores[name] for name in model_names]).T
        ensemble_score = (matrix * weights).sum(axis=1)

        vote_matrix = np.vstack([votes[name] for name in model_names]).T
        model_votes = vote_matrix.sum(axis=1)

        # Personalized adaptive threshold: percentile shifts with user volatility profile.
        volatility = float(expense_df["spending_volatility_30"].replace([np.inf, -np.inf], np.nan).mean())
        volatility = max(0.0, min(2.0, volatility if np.isfinite(volatility) else 0.0))
        base_percentile = 97.0
        adaptive_percentile = min(99.5, base_percentile + (volatility * 1.2))
        threshold = float(np.percentile(ensemble_score, adaptive_percentile))

        min_votes = 2 if len(expense_df) >= 80 else 1
        flagged_mask = (ensemble_score >= threshold) & (model_votes >= min_votes)

        flagged = expense_df.loc[flagged_mask].copy()
        if flagged.empty:
            return AnomalyResult(
                anomalies=pd.DataFrame(
                    columns=[
                        "txn_date",
                        "description",
                        "amount",
                        "category",
                        "merchant",
                        "anomaly_score",
                        "risk_level",
                        "model_votes",
                        "explanation",
                    ]
                ),
                features=enriched,
                threshold=threshold,
                percentile=adaptive_percentile,
            )

        flagged["anomaly_score"] = ensemble_score[flagged_mask]
        flagged["model_votes"] = model_votes[flagged_mask]
        flagged["risk_level"] = np.where(flagged["anomaly_score"] > max(0.92, threshold + 0.04), "High", "Medium")
        flagged["explanation"] = [
            self._explain_row(row, expense_df, threshold) for _, row in flagged.iterrows()
        ]

        out_cols = [
            "txn_date",
            "description",
            "amount",
            "category",
            "merchant",
            "anomaly_score",
            "risk_level",
            "model_votes",
            "explanation",
        ]
        anomalies = flagged[out_cols].sort_values("anomaly_score", ascending=False)
        return AnomalyResult(anomalies=anomalies, features=enriched, threshold=threshold, percentile=adaptive_percentile)

    def _explain_row(self, row: pd.Series, baseline_df: pd.DataFrame, threshold: float) -> str:
        ratio_cat = float(row.get("amt_vs_category_mean", 0.0))
        ratio_user = float(row.get("amt_vs_user_mean", 0.0))
        ratio_merch = float(row.get("amt_vs_merchant_mean", 0.0))
        off_hour = float(row.get("timing_shift_z", 0.0))
        burst = float(row.get("burst_score", 0.0))
        new_merchant = int(row.get("new_merchant_flag", 0))
        cat_drift = float(row.get("category_drift_7d_30d", 0.0))

        reasons: list[str] = []
        if ratio_cat >= 2.0:
            reasons.append(f"{ratio_cat:.1f}x above your normal spend in this category")
        if ratio_user >= 2.0:
            reasons.append(f"{ratio_user:.1f}x above your typical transaction size")
        if ratio_merch >= 2.0:
            reasons.append(f"{ratio_merch:.1f}x above your usual spend at this merchant")
        if off_hour >= 2.5:
            reasons.append("outside your usual spending hours")
        if burst >= 2.0:
            reasons.append("part of an unusual short-term spending burst")
        if cat_drift >= 0.2:
            reasons.append("in a category currently drifting from your baseline budget mix")
        if new_merchant == 1:
            reasons.append("at a new merchant")

        if not reasons:
            reasons.append("the ensemble model identified this as behaviorally distant from your normal pattern")

        score = float(row.get("anomaly_score", threshold))
        return f"Risk signal ({score:.2f}): " + "; ".join(reasons[:3]) + "."
