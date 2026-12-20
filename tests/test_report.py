import json

import pytest

from gnad.metrics import evaluate
from gnad.report import load_reports, render

LABELS = ("a", "b")


def write_metrics(reports_dir, key, payload):
    target = reports_dir / key
    target.mkdir(parents=True)
    (target / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")


def test_only_models_that_were_run_appear(tmp_path):
    write_metrics(
        tmp_path,
        "baseline",
        {
            "test": evaluate([0, 1, 1, 0], [0, 1, 0, 0], LABELS),
            "majority_class_test": {"accuracy": 0.5, "macro_f1": 0.3333},
        },
    )

    text = render(load_reports(tmp_path))

    assert "| TF-IDF + logistic regression | 0.7500 |" in text
    assert "| Majority class | 0.5000 | 0.3333 |" in text
    assert "| Fine-tuned transformer" not in text
    assert "Not run, so not in the table: Fine-tuned transformer." in text


def test_transformer_row_appears_once_its_metrics_exist(tmp_path):
    result = evaluate([0, 1], [0, 1], LABELS)
    write_metrics(tmp_path, "baseline", {"test": result})
    write_metrics(tmp_path, "transformer", {"model": "some-model", "test": result})

    text = render(load_reports(tmp_path))

    assert "| Fine-tuned transformer (some-model) | 1.0000 | 1.0000 |" in text
    assert "Not run" not in text


def test_render_without_any_metrics_fails(tmp_path):
    with pytest.raises(ValueError, match="no metrics.json"):
        render(load_reports(tmp_path))
