from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class DetectedFile:
    file_type: str
    file_name: str


def detect_file_type(file_name: str, file_bytes: bytes) -> DetectedFile:
    suffix = Path(file_name).suffix.lower().strip(".")

    # Do not trust extension alone; validate magic bytes first for safer detection.
    if file_bytes.startswith(b"%PDF"):
        return DetectedFile(file_type="pdf", file_name=file_name)

    if suffix == "pdf":
        raise ValueError("File extension indicates PDF, but file signature is invalid.")

    if suffix in {"csv", "txt"}:
        return DetectedFile(file_type="csv", file_name=file_name)

    # Fallback: attempt light CSV sniffing by looking for delimiters in first bytes.
    sample = file_bytes[:2048].decode("utf-8", errors="ignore")
    if "," in sample or ";" in sample or "\t" in sample:
        return DetectedFile(file_type="csv", file_name=file_name)

    raise ValueError("Unsupported file type. Upload a valid CSV or PDF bank statement.")
