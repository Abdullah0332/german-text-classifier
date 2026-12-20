import pandas as pd
import pytest

from gnad.data import (
    LABEL_TO_ID,
    LABELS,
    DataFormatError,
    describe,
    load_dataset,
    load_split,
    sha256_of,
)
from tests.conftest import write_gnad_csv


def test_labels_are_the_nine_sections_in_stable_order():
    assert len(LABELS) == 9
    assert list(LABELS) == sorted(LABELS)
    assert LABEL_TO_ID["Etat"] == 0 and LABEL_TO_ID["Wissenschaft"] == 8


def test_load_split_keeps_semicolons_quotes_and_umlauts(tmp_path):
    text = 'Die Gewerkschaft sagt: "Mehr Lohn"; die Bank lehnt ab. Größe zählt.'
    path = tmp_path / "train.csv"
    write_gnad_csv(path, [("Wirtschaft", text), ("Sport", "Rapid gewinnt 2:1")])

    frame = load_split(path)

    assert list(frame.columns) == ["label", "label_id", "text"]
    assert frame.loc[0, "text"] == text
    assert frame["label_id"].tolist() == [LABEL_TO_ID["Wirtschaft"], LABEL_TO_ID["Sport"]]


def test_load_split_handles_apostrophes_inside_text(tmp_path):
    path = tmp_path / "train.csv"
    write_gnad_csv(path, [("Web", "Apple's neues Gerät")])
    assert load_split(path).loc[0, "text"] == "Apple's neues Gerät"


def test_load_split_rejects_unknown_label(tmp_path):
    path = tmp_path / "train.csv"
    write_gnad_csv(path, [("Politik", "Text")])
    with pytest.raises(DataFormatError, match="unknown label"):
        load_split(path)


def test_load_split_rejects_wrong_field_count(tmp_path):
    path = tmp_path / "train.csv"
    path.write_text("Sport;'a';'b'\n", encoding="utf-8")
    with pytest.raises(DataFormatError, match="expected 2 fields"):
        load_split(path)


def test_load_split_rejects_empty_text(tmp_path):
    path = tmp_path / "train.csv"
    write_gnad_csv(path, [("Sport", "   ")])
    with pytest.raises(DataFormatError, match="empty text"):
        load_split(path)


def test_missing_file_points_to_download_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="gnad.download"):
        load_split(tmp_path / "train.csv")


def test_load_dataset_reads_both_splits(tmp_path):
    write_gnad_csv(tmp_path / "train.csv", [("Sport", "a b"), ("Web", "c d")])
    write_gnad_csv(tmp_path / "test.csv", [("Sport", "e f")])
    train, test = load_dataset(tmp_path)
    assert (len(train), len(test)) == (2, 1)


def test_describe_counts_classes_and_overlap(synthetic_train, synthetic_test):
    leaked = synthetic_train.iloc[[0]]
    test = pd.concat([synthetic_test, leaked], ignore_index=True)

    summary = describe(synthetic_train, test)

    assert summary["n_train"] == 180
    assert summary["train_class_counts"]["Kultur"] == 20
    assert summary["test_texts_also_in_train"] >= 1
    assert summary["train_words_median"] == 16


def test_sha256_of_known_content(tmp_path):
    path = tmp_path / "file.txt"
    path.write_bytes(b"abc")
    assert sha256_of(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
