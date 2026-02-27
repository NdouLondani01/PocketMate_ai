from __future__ import annotations

import pandas as pd

SAMPLE_LABELS = [
    {"description": "Payroll deposit", "amount": 3500.0, "label": "Income"},
    {"description": "Starbucks coffee", "amount": -8.5, "label": "Food"},
    {"description": "Uber trip", "amount": -21.3, "label": "Transport"},
    {"description": "Amazon marketplace", "amount": -52.7, "label": "Shopping"},
    {"description": "Electric utility", "amount": -88.1, "label": "Bills"},
]


def main() -> None:
    df = pd.DataFrame(SAMPLE_LABELS)
    df.to_csv("data/sample_labels.csv", index=False)
    print("Created data/sample_labels.csv")


if __name__ == "__main__":
    main()
