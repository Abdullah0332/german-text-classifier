"""TF-IDF + logistic regression baseline, selected by CV on train and scored once on test."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from gnad.data import DEFAULT_DATA_DIR, LABELS, describe, load_dataset, sha256_of
from gnad.metrics import evaluate, plot_confusion_matrix

SEED = 42

PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "clf__C": [1.0, 10.0, 100.0],
}


def build_pipeline(C: float = 10.0, ngram_range: tuple[int, int] = (1, 2)) -> Pipeline:
    """Word-level TF-IDF followed by multinomial logistic regression."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=ngram_range,
                    min_df=2,  # drop terms seen in a single article (mostly typos and names)
                    max_df=0.9,  # drop terms in over 90% of articles; stands in for a stop-word list
                    sublinear_tf=True,  # 1 + log(tf): long articles should not dominate
                ),
            ),
            ("clf", LogisticRegression(C=C, max_iter=1000, random_state=SEED)),
        ]
    )


def search(train: pd.DataFrame, n_splits: int = 5, n_jobs: int = -1) -> GridSearchCV:
    """Grid search over PARAM_GRID, scored by macro F1 on stratified folds."""
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    grid = GridSearchCV(
        build_pipeline(),
        PARAM_GRID,
        scoring="f1_macro",
        cv=folds,
        n_jobs=n_jobs,
        refit=True,
    )
    grid.fit(train["text"], train["label_id"])
    return grid


def cv_table(grid: GridSearchCV) -> list[dict]:
    """One row per grid point: parameters, mean and std of the fold scores."""
    results = grid.cv_results_
    rows = [
        {
            "ngram_range": list(params["tfidf__ngram_range"]),
            "C": params["clf__C"],
            "mean_macro_f1": float(mean),
            "std_macro_f1": float(std),
        }
        for params, mean, std in zip(
            results["params"], results["mean_test_score"], results["std_test_score"]
        )
    ]
    return sorted(rows, key=lambda row: row["mean_macro_f1"], reverse=True)


def top_terms(pipeline: Pipeline, n: int = 10) -> dict[str, list[str]]:
    """The n terms with the largest positive coefficient for each class."""
    terms = pipeline.named_steps["tfidf"].get_feature_names_out()
    coefficients = pipeline.named_steps["clf"].coef_
    return {
        LABELS[class_id]: [terms[i] for i in np.argsort(row)[::-1][:n]]
        for class_id, row in zip(pipeline.named_steps["clf"].classes_, coefficients)
    }


def majority_class_score(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Score of always predicting the most frequent training class."""
    dummy = DummyClassifier(strategy="most_frequent").fit(train["text"], train["label_id"])
    result = evaluate(test["label_id"], dummy.predict(test["text"]), LABELS)
    return {"accuracy": result["accuracy"], "macro_f1": result["macro_f1"]}


def run(data_dir: Path, report_dir: Path, model_path: Path, n_jobs: int = -1) -> dict:
    train, test = load_dataset(data_dir)

    started = time.perf_counter()
    grid = search(train, n_jobs=n_jobs)
    search_seconds = time.perf_counter() - started

    pipeline = grid.best_estimator_
    test_result = evaluate(test["label_id"], pipeline.predict(test["text"]), LABELS)

    report = {
        "model": "tfidf_logreg",
        "dataset": {
            "name": "10kGNAD",
            "train_sha256": sha256_of(data_dir / "train.csv"),
            "test_sha256": sha256_of(data_dir / "test.csv"),
            **describe(train, test),
        },
        "selection": {
            "method": "5-fold stratified CV on the training split, macro F1",
            "best_params": {
                "ngram_range": list(grid.best_params_["tfidf__ngram_range"]),
                "C": grid.best_params_["clf__C"],
            },
            "grid": cv_table(grid),
            "search_seconds": round(search_seconds, 1),
        },
        "vocabulary_size": len(pipeline.named_steps["tfidf"].vocabulary_),
        "majority_class_test": majority_class_score(train, test),
        "test": test_result,
        "top_terms": top_terms(pipeline),
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "seed": SEED,
        },
    }

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    plot_confusion_matrix(
        test_result,
        report_dir / "confusion_matrix.png",
        title="TF-IDF + logistic regression, 10kGNAD test split",
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the TF-IDF baseline.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--report-dir", type=Path, default=Path("reports/baseline"))
    parser.add_argument("--model-path", type=Path, default=Path("models/baseline.joblib"))
    parser.add_argument("--n-jobs", type=int, default=-1, help="parallel CV workers")
    args = parser.parse_args(argv)

    report = run(args.data_dir, args.report_dir, args.model_path, n_jobs=args.n_jobs)
    best = report["selection"]["best_params"]
    print(f"best params: ngram_range={tuple(best['ngram_range'])} C={best['C']}")
    print(f"majority class  accuracy={report['majority_class_test']['accuracy']:.4f}")
    print(
        f"test            accuracy={report['test']['accuracy']:.4f} "
        f"macro_f1={report['test']['macro_f1']:.4f}"
    )
    print(f"wrote {args.report_dir / 'metrics.json'} and {args.model_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
