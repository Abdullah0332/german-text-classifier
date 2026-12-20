"""Tests for the parts of the fine-tune that do not need torch."""

import importlib.util

import pytest

from gnad.transformer import TrainConfig, pick_device, run, schedule_steps, split_train_validation


def test_split_is_stratified_disjoint_and_reproducible(synthetic_train):
    fit, val = split_train_validation(synthetic_train, val_fraction=0.2, seed=7)
    again_fit, again_val = split_train_validation(synthetic_train, val_fraction=0.2, seed=7)

    assert len(fit) + len(val) == len(synthetic_train)
    assert val["label"].value_counts().tolist() == [4] * 9
    assert val["text"].tolist() == again_val["text"].tolist()
    assert fit["text"].tolist() == again_fit["text"].tolist()


def test_schedule_steps_rounds_the_last_batch_up():
    # 100 examples at batch size 16 is 7 batches per epoch.
    assert schedule_steps(100, batch_size=16, epochs=3, warmup_ratio=0.1) == (21, 2)
    assert schedule_steps(32, batch_size=16, epochs=1, warmup_ratio=0.0) == (2, 0)


@pytest.mark.parametrize(
    "overrides",
    [{"max_length": 513}, {"max_length": 0}, {"val_fraction": 1.0}, {"warmup_ratio": 1.0}, {"epochs": 0}],
)
def test_config_rejects_invalid_values(overrides):
    with pytest.raises(ValueError):
        TrainConfig(**overrides)


class FakeTorch:
    """Stands in for the two attributes pick_device reads."""

    def __init__(self, cuda: bool, mps: bool):
        self.cuda = type("cuda", (), {"is_available": staticmethod(lambda: cuda)})
        mps_backend = type("mps", (), {"is_available": staticmethod(lambda: mps)})
        self.backends = type("backends", (), {"mps": mps_backend})


@pytest.mark.parametrize(
    "cuda, mps, expected",
    [(True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")],
)
def test_pick_device_prefers_cuda_then_mps(cuda, mps, expected):
    assert pick_device(FakeTorch(cuda, mps)) == expected


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None,
    reason="torch and transformers are installed",
)
def test_run_without_torch_explains_what_to_install(tmp_path):
    with pytest.raises(SystemExit, match="requirements-train.txt"):
        run(TrainConfig(), tmp_path, tmp_path / "reports", tmp_path / "model")
