"""Load and check the 10kGNAD CSV files, one `label;'article text'` per line."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import pandas as pd

# Fixed order, so label ids mean the same thing in every model and every report.
LABELS: tuple[str, ...] = (
    "Etat",
    "Inland",
    "International",
    "Kultur",
    "Panorama",
    "Sport",
    "Web",
    "Wirtschaft",
    "Wissenschaft",
)
LABEL_TO_ID: dict[str, int] = {label: i for i, label in enumerate(LABELS)}

DEFAULT_DATA_DIR = Path("data/raw")


class DataFormatError(ValueError):
    """Raised when a file does not look like a 10kGNAD split."""


def load_split(path: str | Path) -> pd.DataFrame:
    """Read one split into a DataFrame with columns `label`, `label_id`, `text`."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m gnad.download` to fetch the dataset."
        )

    # Long articles can exceed the csv module's default field size limit.
    csv.field_size_limit(10_000_000)

    labels: list[str] = []
    texts: list[str] = []
    with path.open(encoding="utf-8", newline="") as handle:
        # The text itself contains semicolons and double quotes, so the dialect must be exact.
        reader = csv.reader(handle, delimiter=";", quotechar="'")
        for line_number, row in enumerate(reader, start=1):
            if len(row) != 2:
                raise DataFormatError(
                    f"{path}:{line_number}: expected 2 fields, got {len(row)}"
                )
            label, text = row
            if label not in LABEL_TO_ID:
                raise DataFormatError(f"{path}:{line_number}: unknown label {label!r}")
            if not text.strip():
                raise DataFormatError(f"{path}:{line_number}: empty text")
            labels.append(label)
            texts.append(text)

    frame = pd.DataFrame({"label": labels, "text": texts})
    frame["label_id"] = frame["label"].map(LABEL_TO_ID).astype("int64")
    return frame[["label", "label_id", "text"]]


def load_dataset(data_dir: str | Path = DEFAULT_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the official (train, test) split."""
    data_dir = Path(data_dir)
    return load_split(data_dir / "train.csv"), load_split(data_dir / "test.csv")


def sha256_of(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Summary used in reports: sizes, class balance, length, train/test overlap."""
    train_texts = set(train["text"])
    words = train["text"].str.split().str.len()
    return {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_class_counts": {
            label: int((train["label"] == label).sum()) for label in LABELS
        },
        "test_class_counts": {
            label: int((test["label"] == label).sum()) for label in LABELS
        },
        "train_words_median": float(words.median()),
        "train_words_p95": float(words.quantile(0.95)),
        "duplicate_texts_in_train": int(train["text"].duplicated().sum()),
        # An article that appears in both splits would inflate the test score.
        "test_texts_also_in_train": int(test["text"].isin(train_texts).sum()),
    }
