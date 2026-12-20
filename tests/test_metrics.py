import numpy as np
import pytest

from gnad.metrics import evaluate, logits_to_predictions, plot_confusion_matrix

LABELS = ("a", "b", "c")


def test_evaluate_on_hand_computed_example():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]

    result = evaluate(y_true, y_pred, LABELS)

    assert result["accuracy"] == pytest.approx(4 / 6)
    assert result["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 1]]
    # a: P=1/2 R=1/2 F1=0.5; b: P=2/3 R=1 F1=0.8; c: P=1 R=1/2 F1=2/3
    assert result["per_class"]["b"]["f1"] == pytest.approx(0.8)
    assert result["per_class"]["c"]["support"] == 2
    assert result["macro_f1"] == pytest.approx((0.5 + 0.8 + 2 / 3) / 3)


def test_class_that_never_occurs_scores_zero_and_stays_in_the_matrix():
    result = evaluate([0, 0, 1], [0, 0, 1], LABELS)
    assert result["per_class"]["c"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    assert len(result["confusion_matrix"]) == 3
    assert result["macro_f1"] == pytest.approx(2 / 3)


def test_evaluate_rejects_length_mismatch():
    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate([0, 1], [0], LABELS)


def test_logits_to_predictions_takes_argmax_per_row():
    logits = np.array([[0.1, 2.0, -1.0], [3.0, 0.0, 0.5]])
    assert logits_to_predictions(logits).tolist() == [1, 0]


def test_logits_to_predictions_rejects_flat_input():
    with pytest.raises(ValueError, match="2-D"):
        logits_to_predictions(np.array([0.1, 0.9]))


def test_plot_confusion_matrix_writes_a_png(tmp_path):
    result = evaluate([0, 1, 2, 2], [0, 1, 2, 0], LABELS)
    target = tmp_path / "nested" / "cm.png"
    plot_confusion_matrix(result, target, title="test")
    assert target.read_bytes().startswith(b"\x89PNG")
