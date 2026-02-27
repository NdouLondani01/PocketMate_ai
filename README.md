# PocketMate - Fintech AI MVP

PocketMate is a local-first fintech AI MVP for bank statement ingestion, transaction intelligence, and investor-demo ready analytics.

## 1. Planning Section (Phase 1)

### System Objectives
- Ingest personal bank statements from CSV/PDF into a normalized transaction store.
- Classify transactions with lightweight ML using only laptop-friendly compute.
- Generate financial KPIs, anomaly detection, and trend signals.
- Deliver a modern dashboard that feels like a fintech product, not a notebook.
- Keep architecture modular to support SaaS evolution.

### High-Level Architecture (Text Diagram)

```text
[User / Streamlit UI]
        |
        v
[Ingestion Service] ---> [CSV Parser]
        |                [PDF Parser]
        |                [Normalizer + Validator]
        v
[SQLite Repository Layer] <----> [ML Classifier Service]
        |                             |
        |                             v
        |                      [joblib model artifacts]
        v
[Analytics Engine] ---> [Anomaly Detection + Trend Analysis]
        |
        v
[Insight Generator]
        |
        v
[Dashboard Rendering]
```

### Technology Choices and Justification
- `Streamlit`: fastest path to investor-demo UI with low frontend overhead.
- `SQLite`: local ACID storage with zero infra cost, easy migration path to PostgreSQL.
- `pandas`: robust parsing and aggregation across inconsistent bank statement formats.
- `pdfplumber`: no paid OCR/API; effective for text/table PDFs.
- `scikit-learn` (`TfidfVectorizer` + `LogisticRegression`): CPU-friendly NLP baseline with interpretable outputs.
- `joblib`: simple model artifact persistence for local retraining lifecycle.

Given constraints (no GPU, no paid APIs), this stack gives strong iteration speed and clean migration paths to cloud infra.

### Core Risks
- Data security: statements contain sensitive personal financial data.
- Parsing inconsistencies: each bank exports different field names/layouts.
- ML limitations: sparse labeled data causes weak category confidence.
- False anomaly alerts: purely statistical outlier methods can trigger noise.
- Single-user local architecture constraints when moving to SaaS.

### Mitigations
- Keep data local by default and isolate all artifacts under `data/`.
- Validate file signatures and sanitize all parsed values before persistence.
- Use schema normalization and alias-based column mapping for parser resilience.
- Expose prediction confidence and fallback to `Uncategorized` instead of hard forcing.
- Support retraining with user-labeled data to improve domain adaptation.
- Design service modules so DB/API/auth layers can be swapped with minimal rewrite.

## 2. Architecture Explanation

The system is split into service modules:
- `ingestion`: file detection, CSV/PDF parsing, and normalization.
- `db`: database initialization and repository methods.
- `ml`: classifier training, persistence, auto-retraining, prediction confidence.
- `analytics`: KPIs, trend metrics, anomaly detection.
- `ui`: dashboard style and chart rendering.

This separation keeps data contracts explicit and supports horizontal evolution into API-driven microservices later.

## 3. Full Folder Structure

```text
FinanceAI/
  app/
    __init__.py
    config.py
    main.py
    analytics/
      __init__.py
      engine.py
      insights.py
    db/
      __init__.py
      sqlite.py
      repository.py
    ingestion/
      __init__.py
      file_detector.py
      csv_parser.py
      pdf_parser.py
      normalizer.py
      service.py
    ml/
      __init__.py
      classifier.py
    ui/
      __init__.py
      dashboard.py
    utils/
      __init__.py
  data/
    raw/
    processed/
    model/
  scripts/
    bootstrap_labels.py
  requirements.txt
  README.md
```

## 4. Full Code

All implementation is in the files listed above.

Key design notes in code:
- Parser assumptions are documented in `csv_parser.py` and `pdf_parser.py` comments.
- Feature engineering and lightweight-model constraints are encoded in `ml/classifier.py`.
- Anomaly methodology (`z-score` + optional `IsolationForest`) is implemented in `analytics/engine.py`.

## 5. Installation Steps

1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 6. Run Steps

1. Start the app:
   ```bash
   streamlit run app/main.py
   ```
2. Upload bank statement (`.csv` or `.pdf`) from sidebar.
3. Optionally generate starter labels:
   ```bash
   python scripts/bootstrap_labels.py
   ```
4. Upload `data/sample_labels.csv` in sidebar and retrain the model.

## 7. Upgrade Roadmap (Phase 6)

### Scale Path
- PostgreSQL: replace SQLite connection manager with SQLAlchemy/PostgreSQL adapter.
- Cloud deployment: containerize app and deploy to Render/Fly.io/AWS ECS.
- Docker: package Streamlit app with mounted persistent volume for data/model.
- Authentication: add OAuth + session identity, then row-level user isolation.
- Multi-user SaaS: move ingestion/ML/analytics behind FastAPI services and queue jobs.

### Monetization Models
- Freemium (basic dashboard free, advanced insights paid).
- Subscription tiers (individual, family, SMB finance ops).
- B2B white-label analytics API for fintech partners.
- Premium compliance/audit exports as add-on.

### Regulatory Considerations
- Financial data privacy: data minimization, encryption at rest/in transit.
- Consent and transparency: explicit data processing disclosures.
- Data retention/deletion controls for user rights.
- If expanding into advice/payments: assess SEC/FINRA/state and KYC/AML boundaries.

## 8. Self-Critique (Phase 7)

### MVP Weaknesses
- PDF parsing still heuristic-heavy for highly irregular scanned layouts.
- No user auth means this build is single-user local by design.
- Model quality depends heavily on user-provided labeled data volume.

### Performance Improvements
- Batch ingest pipeline with multiprocessing for large statement archives.
- Add parser caching and transaction deduplication hash keys.
- Incremental model updates instead of full retrain cycle.

### Architecture Improvements
- Introduce service API boundary (FastAPI) and async job queue.
- Add migration framework (Alembic) before PostgreSQL transition.
- Add observability (structured logs, metrics, ingest error dashboards).

### AI Improvements
- Hybrid classifier: rules + ML + merchant normalization dictionary.
- Calibrate confidence scores (Platt/isotonic) for trust scoring.
- Upgrade path to small transformer (DistilBERT) with cloud training pipeline.

### Product Improvements
- Budget goals, scenario simulation, and bill subscription detection.
- Auto-generated weekly summaries and proactive cashflow alerts.
- Multi-account linking support and collaborative household workspace.
