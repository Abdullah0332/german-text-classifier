"""Shared fixtures: a small synthetic corpus, so the tests never touch the real dataset."""

from __future__ import annotations

import random

import pandas as pd
import pytest

from gnad.data import LABEL_TO_ID, LABELS

VOCABULARY = {
    "Etat": ["Zeitung", "Redaktion", "Sender", "Quote", "Journalist", "ORF"],
    "Inland": ["Nationalrat", "Koalition", "Landeshauptmann", "Ministerrat", "Wahl", "Partei"],
    "International": ["Präsident", "Regierung", "Vereinte", "Konflikt", "Botschaft", "Gipfel"],
    "Kultur": ["Theater", "Roman", "Ausstellung", "Regisseur", "Oper", "Festival"],
    "Panorama": ["Polizei", "Unfall", "Gericht", "Flüchtlinge", "Wetter", "Feuerwehr"],
    "Sport": ["Tor", "Trainer", "Liga", "Spieler", "Meister", "Stadion"],
    "Web": ["Smartphone", "App", "Software", "Konzern", "Update", "Nutzer"],
    "Wirtschaft": ["Bank", "Aktie", "Umsatz", "Gewerkschaft", "Konjunktur", "Zinsen"],
    "Wissenschaft": ["Forscher", "Studie", "Universität", "Planet", "Fossil", "Labor"],
}
FILLER = ["der", "die", "das", "und", "in", "mit", "für", "am", "Wien", "heute"]


def make_corpus(per_class: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for label in LABELS:
        for _ in range(per_class):
            words = rng.choices(VOCABULARY[label], k=8) + rng.choices(FILLER, k=8)
            rng.shuffle(words)
            rows.append({"label": label, "label_id": LABEL_TO_ID[label], "text": " ".join(words)})
    return pd.DataFrame(rows)


@pytest.fixture(scope="session")
def synthetic_train() -> pd.DataFrame:
    return make_corpus(per_class=20, seed=1)


@pytest.fixture(scope="session")
def synthetic_test() -> pd.DataFrame:
    return make_corpus(per_class=5, seed=2)


def write_gnad_csv(path, rows: list[tuple[str, str]]) -> None:
    """Write (label, text) pairs in the 10kGNAD dialect: `label;'text'`."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        for label, text in rows:
            escaped = text.replace("'", "''")
            handle.write(f"{label};'{escaped}'\n")
