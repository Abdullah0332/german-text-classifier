"""Classify German text with the trained baseline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib

from gnad.data import LABELS


def classify(pipeline, texts: list[str], top_k: int = 3) -> list[list[tuple[str, float]]]:
    """For each text, the top_k (section, probability) pairs, most likely first."""
    if not texts or any(not text.strip() for text in texts):
        raise ValueError("every input text must be non-empty")
    results = []
    for row in pipeline.predict_proba(texts):
        ranked = sorted(zip(pipeline.classes_, row), key=lambda pair: pair[1], reverse=True)
        results.append([(LABELS[class_id], float(p)) for class_id, p in ranked[:top_k]])
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify German text with the baseline.")
    parser.add_argument("text", nargs="?", help="text to classify; read from stdin if omitted")
    parser.add_argument("--model-path", type=Path, default=Path("models/baseline.joblib"))
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args(argv)

    if not args.model_path.exists():
        print(f"{args.model_path} not found. Run `python -m gnad.baseline` first.", file=sys.stderr)
        return 1

    text = args.text if args.text is not None else sys.stdin.read()
    # Only load model files you trained yourself: joblib files can run code on load.
    pipeline = joblib.load(args.model_path)
    for label, probability in classify(pipeline, [text], top_k=args.top_k)[0]:
        print(f"{label:<14} {probability:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
