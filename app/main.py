from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is importable when launched via `streamlit run app/main.py`.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.analytics.engine import compute_financial_report
from app.analytics.categorizer import apply_hybrid_categories
from app.analytics.chatbot import answer_financial_query
from app.analytics.evaluation import evaluate_anomaly_signals, evaluate_data_quality
from app.analytics.insights import generate_insights
from app.config import DB_PATH, ensure_directories
from app.db.repository import TransactionRepository
from app.db.sqlite import SQLiteManager
from app.ingestion.service import IngestionService
from app.ml.classifier import TransactionClassifier
from app.ml.evaluation import evaluate_classifier
from app.ui.dashboard import apply_theme, render_category_pie, render_insights, render_kpi_cards, render_trend_line
from app.utils.taxonomy import CANONICAL_CATEGORY_MAP


st.set_page_config(page_title="PocketMate", page_icon="PM", layout="wide")
apply_theme()

ensure_directories()
manager = SQLiteManager(DB_PATH)
manager.init_db()
repo = TransactionRepository(manager)
ingestion = IngestionService(repo)
classifier = TransactionClassifier(repo)
repo.normalize_existing_categories()

st.title("PocketMate")
st.caption("AI-powered personal finance intelligence for startup-scale execution.")

with st.sidebar:
    st.header("Data Ingestion")
    statement_file = st.file_uploader("Upload bank statement (CSV or PDF)", type=["csv", "pdf"])
    if st.button("Ingest Statement", use_container_width=True):
        if statement_file is None:
            st.error("Upload a file first.")
        else:
            try:
                count = ingestion.ingest(statement_file.name, statement_file.getvalue())
                st.success(f"Ingested {count} transactions.")
            except Exception as exc:
                st.error(str(exc))

# Auto-retrain check if new labels arrived since last model training.
auto_result = classifier.maybe_retrain(force=False)
if auto_result.retrained:
    st.info(auto_result.message)

to_classify_df = repo.fetch_needs_classification_df(min_confidence=0.55)
if not to_classify_df.empty:
    ml_cats, ml_confs = classifier.predict(to_classify_df)
    cats, confs = apply_hybrid_categories(to_classify_df, ml_cats, ml_confs)
    repo.update_predictions(to_classify_df["id"].astype(int).tolist(), cats, confs)

transactions = repo.fetch_transactions_df()
if transactions.empty:
    st.warning("No transactions yet. Upload a statement to begin.")
    st.stop()

uncategorized_count = int((transactions["category"].fillna("Uncategorized") == "Uncategorized").sum())
uncategorized_pct = (uncategorized_count / len(transactions)) * 100 if len(transactions) else 0.0
if uncategorized_pct > 25:
    st.warning(
        f"{uncategorized_pct:.1f}% of transactions are still Uncategorized. "
        "Use the 'Category Corrections' tab to relabel transactions and improve model quality."
    )

report = compute_financial_report(transactions)
insights = generate_insights(report)

tab_dashboard, tab_corrections, tab_copilot, tab_eval = st.tabs(
    ["Dashboard", "Category Corrections", "PocketMate Copilot", "Model Evaluation"]
)

with tab_dashboard:
    render_kpi_cards(report["kpis"])

    left, right = st.columns([1, 1])
    with left:
        st.markdown("### Category Mix")
        render_category_pie(report["category_expense"])
    with right:
        st.markdown("### Trend")
        if len(report["monthly"]) <= 2 and not report["daily"].empty:
            render_trend_line(report["daily"], x_col="day", title="Daily Trend")
        else:
            render_trend_line(report["monthly"], x_col="month", title="Monthly Trend")

    render_insights(insights)

    st.subheader("Transactions")
    view_cols = ["id", "txn_date", "description", "amount", "balance", "category", "confidence"]
    st.dataframe(transactions[view_cols].sort_values("txn_date", ascending=False), use_container_width=True)

    if not report["anomalies"].empty:
        st.subheader("Detected Anomalies")
        anomaly_cols = [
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
        st.dataframe(report["anomalies"][anomaly_cols], use_container_width=True)

with tab_corrections:
    st.markdown("### Correct Category Labels")
    st.caption("Provide a transaction ID and the correct category. This updates data and retrains the model.")

    available_categories = sorted(set(CANONICAL_CATEGORY_MAP.values()))
    if "Uncategorized" not in available_categories:
        available_categories.append("Uncategorized")

    with st.form("category_correction_form", clear_on_submit=True):
        txn_id = st.number_input("Transaction ID", min_value=1, step=1)
        category = st.selectbox("Correct Category", options=available_categories)
        submitted = st.form_submit_button("Apply Correction + Retrain")

        if submitted:
            correction_df = pd.DataFrame([{"transaction_id": int(txn_id), "label": category}])
            corrected = repo.apply_label_corrections(correction_df)
            if corrected == 0:
                st.error("No transaction was updated. Check that the transaction ID exists.")
            else:
                result = classifier.maybe_retrain(force=True)
                st.success(f"Applied correction for transaction {int(txn_id)}. {result.message}")
                st.rerun()

with tab_copilot:
    st.caption("Ask questions about your spending, savings, anomalies, or budget.")
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_query = st.chat_input("Example: What's my biggest expense and how can I improve savings?")
    if user_query:
        st.session_state.chat_history.append({"role": "user", "content": user_query})
        response = answer_financial_query(user_query, report, transactions, insights=insights)
        st.session_state.chat_history.append({"role": "assistant", "content": response})
        st.rerun()

with tab_eval:
    st.markdown("### Evaluation Metrics")
    anomaly_eval = evaluate_anomaly_signals(transactions, report["anomalies"])
    data_quality_eval = evaluate_data_quality(transactions)
    classifier_eval = evaluate_classifier(repo.fetch_labeled_df())

    st.markdown("#### Classification Performance")
    if classifier_eval.get("ready"):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{classifier_eval['accuracy']:.3f}")
        c2.metric("F1 Macro", f"{classifier_eval['f1_macro']:.3f}")
        c3.metric("Precision Macro", f"{classifier_eval['precision_macro']:.3f}")
        c4.metric("Recall Macro", f"{classifier_eval['recall_macro']:.3f}")

        st.caption(
            f"Samples: {classifier_eval['n_samples']} | Classes: {classifier_eval['n_classes']} | "
            f"CV F1 Macro: {classifier_eval.get('cv_f1_macro_mean'):.3f} +/- "
            f"{classifier_eval.get('cv_f1_macro_std'):.3f}"
            if classifier_eval.get("cv_f1_macro_mean") is not None
            else f"Samples: {classifier_eval['n_samples']} | Classes: {classifier_eval['n_classes']}"
        )
        st.write("Class distribution:")
        st.json(classifier_eval["class_distribution"])
    else:
        st.info(classifier_eval.get("message", "Classifier evaluation unavailable."))

    st.markdown("#### Anomaly Signal Health")
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Anomaly Count", anomaly_eval["anomaly_count"])
    a2.metric("Anomaly Rate (All)", f"{anomaly_eval['anomaly_rate_all_pct']:.2f}%")
    a3.metric("Anomaly Rate (Expense)", f"{anomaly_eval['anomaly_rate_expense_pct']:.2f}%")
    a4.metric("High Risk Signals", anomaly_eval["high_risk_count"])
    st.caption(f"Average anomaly score: {anomaly_eval['avg_anomaly_score']:.3f}")
    if anomaly_eval["top_anomaly_categories"]:
        st.write("Top anomaly categories:")
        st.json(anomaly_eval["top_anomaly_categories"])

    st.markdown("#### Data Quality")
    d1, d2, d3 = st.columns(3)
    d1.metric("Missing Category", f"{data_quality_eval['missing_category_pct']:.2f}%")
    d2.metric("Uncategorized", f"{data_quality_eval['uncategorized_pct']:.2f}%")
    d3.metric("Avg Prediction Confidence", f"{data_quality_eval['avg_prediction_confidence']:.3f}")
