from __future__ import annotations

from app.config import MAX_UPLOAD_SIZE_MB
from app.db.repository import TransactionRepository
from app.ingestion.csv_parser import parse_csv_transactions
from app.ingestion.file_detector import detect_file_type
from app.ingestion.normalizer import sanitize_transactions
from app.ingestion.pdf_parser import parse_pdf_transactions


class IngestionService:
    def __init__(self, repository: TransactionRepository):
        self.repository = repository

    def ingest(self, file_name: str, file_bytes: bytes) -> int:
        if not file_bytes:
            raise ValueError("Uploaded file is empty.")

        size_mb = len(file_bytes) / (1024 * 1024)
        if size_mb > MAX_UPLOAD_SIZE_MB:
            raise ValueError(f"File exceeds {MAX_UPLOAD_SIZE_MB}MB limit.")

        detected = detect_file_type(file_name=file_name, file_bytes=file_bytes)

        if detected.file_type == "csv":
            raw_records = parse_csv_transactions(file_bytes)
        elif detected.file_type == "pdf":
            raw_records = parse_pdf_transactions(file_bytes)
        else:
            raise ValueError("Unsupported file type.")

        for row in raw_records:
            row["source_file"] = file_name
            row["source_type"] = detected.file_type

        clean_records = sanitize_transactions(raw_records)
        if not clean_records:
            raise ValueError("No valid transactions extracted from statement.")

        return self.repository.insert_transactions(clean_records)
