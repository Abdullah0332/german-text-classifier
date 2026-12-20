"""Build reports/results.md from the metrics files that exist."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

MODELS = {
    "baseline": "TF-IDF + logistic regression",
    "transformer": "Fine-tuned transformer",
}


def load_reports(reports_dir: Path) -> dict[str, dict]:
    found = {}
    for key in MODELS:
        path = reports_dir / key / "metrics.json"
        if path.exists():
            found[key] = json.loads(path.read_text(encoding="utf-8"))
    return found


def render(reports: dict[str, dict]) -> str:
    if not reports:
        raise ValueError("no metrics.json found; run a model first")

    lines = ["# Results on the 10kGNAD test split", ""]
    lines += ["| Model | Accuracy | Macro F1 |", "|---|---|---|"]
    majority = next(
        (r["majority_class_test"] for r in reports.values() if "majority_class_test" in r), None
    )
    if majority:
        lines.append(
            f"| Majority class | {majority['accuracy']:.4f} | {majority['macro_f1']:.4f} |"
        )
    for key, report in reports.items():
        name = MODELS[key]
        if key == "transformer":
            name = f"{name} ({report['model']})"
        test = report["test"]
        lines.append(f"| {name} | {test['accuracy']:.4f} | {test['macro_f1']:.4f} |")

    for key, report in reports.items():
        lines += ["", f"## {MODELS[key]}: per class", ""]
        lines += ["| Section | Precision | Recall | F1 | Test articles |", "|---|---|---|---|---|"]
        for label, scores in report["test"]["per_class"].items():
            lines.append(
                f"| {label} | {scores['precision']:.3f} | {scores['recall']:.3f} "
                f"| {scores['f1']:.3f} | {scores['support']} |"
            )

    missing = [MODELS[key] for key in MODELS if key not in reports]
    if missing:
        lines += ["", "Not run, so not in the table: " + ", ".join(missing) + "."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write reports/results.md.")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    text = render(load_reports(args.reports_dir))
    target = args.reports_dir / "results.md"
    target.write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
