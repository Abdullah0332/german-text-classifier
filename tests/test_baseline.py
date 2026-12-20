"""Baseline tests on the synthetic corpus from conftest.py."""

import json

import joblib
import pytest

from gnad import baseline
from gnad.data import LABELS
from gnad.predict import classify
from tests.conftest import write_gnad_csv

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


@pytest.fixture(scope="module")
def fitted(synthetic_train):
    return baseline.build_pipeline().fit(synthetic_train["text"], synthetic_train["label_id"])


def test_pipeline_learns_the_synthetic_sections(fitted, synthetic_test):
    # The synthetic vocabularies are disjoint, so anything below 1.0 means a wiring error.
    assert fitted.score(synthetic_test["text"], synthetic_test["label_id"]) == 1.0


def test_top_terms_come_from_each_sections_vocabulary(fitted):
    from tests.conftest import VOCABULARY

    terms = baseline.top_terms(fitted, n=3)

    assert set(terms) == set(LABELS)
    for label, words in terms.items():
        expected = {word.lower() for word in VOCABULARY[label]}
        # Bigrams are allowed; every top term must contain a word of its section.
        assert all(expected & set(term.split()) for term in words), (label, words)


def test_majority_class_score_matches_class_share(synthetic_train, synthetic_test):
    score = baseline.majority_class_score(synthetic_train, synthetic_test)
    assert score["accuracy"] == pytest.approx(1 / 9)


def test_classify_returns_ranked_probabilities(fitted):
    (ranked,) = classify(fitted, ["Der Trainer lobt den Spieler nach dem Tor im Stadion"], top_k=3)
    assert ranked[0][0] == "Sport"
    assert len(ranked) == 3
    assert ranked[0][1] >= ranked[1][1] >= ranked[2][1]


def test_classify_rejects_empty_text(fitted):
    with pytest.raises(ValueError, match="non-empty"):
        classify(fitted, ["  "])


def test_run_writes_report_plot_and_model(tmp_path, synthetic_train, synthetic_test, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    for name, frame in [("train.csv", synthetic_train), ("test.csv", synthetic_test)]:
        write_gnad_csv(data_dir / name, list(zip(frame["label"], frame["text"])))
    # One grid point keeps the end-to-end test fast.
    monkeypatch.setattr(
        baseline, "PARAM_GRID", {"tfidf__ngram_range": [(1, 1)], "clf__C": [10.0]}
    )

    report = baseline.run(
        data_dir, tmp_path / "reports", tmp_path / "models" / "baseline.joblib", n_jobs=1
    )

    saved = json.loads((tmp_path / "reports" / "metrics.json").read_text(encoding="utf-8"))
    assert saved["test"]["accuracy"] == report["test"]["accuracy"] == 1.0
    assert saved["selection"]["best_params"] == {"ngram_range": [1, 1], "C": 10.0}
    assert saved["dataset"]["n_train"] == 180
    assert (tmp_path / "reports" / "confusion_matrix.png").exists()

    reloaded = joblib.load(tmp_path / "models" / "baseline.joblib")
    assert reloaded.predict(["Forscher Studie Labor"]).tolist() == [LABELS.index("Wissenschaft")]
