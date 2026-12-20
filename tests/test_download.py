import pytest

from gnad import download


def test_existing_file_with_wrong_checksum_is_rejected(tmp_path):
    # No network: both files exist, so download() only verifies them.
    (tmp_path / "train.csv").write_text("Sport;'x'\n", encoding="utf-8")
    (tmp_path / "test.csv").write_text("Sport;'y'\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="SHA-256"):
        download.download(tmp_path)


def test_existing_files_with_matching_checksum_pass(tmp_path, monkeypatch, capsys):
    (tmp_path / "train.csv").write_bytes(b"abc")
    (tmp_path / "test.csv").write_bytes(b"abc")
    digest = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    monkeypatch.setattr(download, "EXPECTED_SHA256", {"train.csv": digest, "test.csv": digest})

    download.download(tmp_path)

    assert capsys.readouterr().out.count(" ok ") == 2
