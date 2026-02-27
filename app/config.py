from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODEL_DIR = DATA_DIR / "model"

DB_PATH = DATA_DIR / "pocketmate.db"
MODEL_PATH = MODEL_DIR / "transaction_classifier.joblib"
MODEL_META_PATH = MODEL_DIR / "transaction_classifier.meta.json"

MAX_UPLOAD_SIZE_MB = 15
MIN_LABELS_FOR_TRAINING = 20


def ensure_directories() -> None:
    for path in (DATA_DIR, RAW_DIR, PROCESSED_DIR, MODEL_DIR):
        path.mkdir(parents=True, exist_ok=True)
