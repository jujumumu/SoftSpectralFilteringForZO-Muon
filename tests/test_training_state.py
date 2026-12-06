import copy
import random

import numpy as np
import pytest
import torch

from cs182_project.training_state import (
    DeterministicSampler,
    atomic_torch_save,
    better_validation,
    capture_rng_state,
    file_sha256,
    load_checkpoint,
    restore_rng_state,
)


def test_sampler_epochs_keep_partial_batch_and_resume_exactly():
    ids = [f"id-{index}" for index in range(1000)]
    uninterrupted = DeterministicSampler(ids, 16, 6)
    first = [uninterrupted.next_batch() for _ in range(62)]
    assert len({index for batch in first for index in batch}) == 992
    checkpoint_before_partial = uninterrupted.state_dict()
    resumed = DeterministicSampler(ids, 16, 6)
    resumed.load_state_dict(checkpoint_before_partial)
    remainder = uninterrupted.next_batch()
    assert len(remainder) == 8
    assert remainder == resumed.next_batch()
    assert set(sum(first, []) + remainder) == set(range(1000))
    assert uninterrupted.epoch == 0 and uninterrupted.cursor == 1000
    after_partial = uninterrupted.state_dict()
    resumed.load_state_dict(after_partial)
    for _ in range(130):
        assert uninterrupted.next_batch() == resumed.next_batch()
        assert uninterrupted.state_dict() == resumed.state_dict()
    assert uninterrupted.epoch == 3


def test_sampling_is_independent_of_global_rng_and_returns_detached_state():
    a = DeterministicSampler([str(index) for index in range(19)], 4, 7)
    b = DeterministicSampler([str(index) for index in range(19)], 4, 7)
    state = a.state_dict()
    state["order"].reverse()
    for _ in range(12):
        random.seed(3983)
        random.random()
        torch.randn(10)
        assert a.next_batch() == b.next_batch()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("version", 2), ("seed", 8), ("size", 20), ("ids_sha256", "other"),
        ("batch_size", 3), ("epoch", -1), ("cursor", 1), ("cursor", 20),
        ("order", list(range(18)) + [0]), ("rng_state", ("bad",)),
    ],
)
def test_sampler_rejects_incompatible_or_malformed_state_without_mutation(key, value):
    sampler = DeterministicSampler([str(index) for index in range(19)], 4, 7)
    sampler.next_batch()
    before = sampler.state_dict()
    altered = copy.deepcopy(before)
    altered[key] = value
    with pytest.raises(ValueError):
        sampler.load_state_dict(altered)
    assert sampler.state_dict() == before


def test_sampler_rejects_different_ordered_ids():
    a = DeterministicSampler(["one", "two"], 1, 7)
    b = DeterministicSampler(["two", "one"], 1, 7)
    with pytest.raises(ValueError, match="ids_sha256"):
        b.load_state_dict(a.state_dict())


def test_atomic_roundtrip_and_failed_serialization_preserves_last_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "state.pt"
    payload = {"weights": torch.tensor([3.0]), "update": 50}
    atomic_torch_save(path, payload)
    before = file_sha256(path)
    restored = load_checkpoint(path)
    assert torch.equal(restored["weights"], payload["weights"])
    assert restored["update"] == 50

    def interrupted_save(payload, stream):
        stream.write(b"partial checkpoint bytes")
        raise OSError("simulated interruption")

    monkeypatch.setattr(torch, "save", interrupted_save)
    with pytest.raises(OSError, match="simulated interruption"):
        atomic_torch_save(path, {"update": 51})
    assert file_sha256(path) == before
    assert load_checkpoint(path)["update"] == 50
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.pt"]


def test_atomic_failed_replace_preserves_last_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "state.pt"
    atomic_torch_save(path, {"update": 50})
    before = file_sha256(path)

    def failed_replace(source, destination):
        raise OSError("simulated rename failure")

    monkeypatch.setattr("cs182_project.training_state.os.replace", failed_replace)
    with pytest.raises(OSError, match="rename failure"):
        atomic_torch_save(path, {"update": 51})
    assert file_sha256(path) == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.pt"]


def test_global_rng_roundtrip():
    original = capture_rng_state(torch.device("cpu"))
    try:
        random.seed(91)
        np.random.seed(92)
        torch.manual_seed(93)
        state = capture_rng_state(torch.device("cpu"))
        expected = (random.random(), np.random.random(3), torch.randn(4))
        restore_rng_state(state, torch.device("cpu"))
        actual = (random.random(), np.random.random(3), torch.randn(4))
        assert expected[0] == actual[0]
        assert np.array_equal(expected[1], actual[1])
        assert torch.equal(expected[2], actual[2])
        with pytest.raises(ValueError, match="device mismatch"):
            restore_rng_state(state, torch.device("mps"))
    finally:
        restore_rng_state(original)


def test_validation_ranking_retains_earlier_exact_tie():
    earlier = {"accuracy": 0.8, "loss": 0.5, "update": 0}
    assert better_validation(earlier, None)
    assert better_validation({"accuracy": 0.81, "loss": 2}, earlier)
    assert better_validation({"accuracy": 0.8, "loss": 0.49}, earlier)
    assert not better_validation({**earlier, "update": 100}, earlier)
    assert not better_validation({"accuracy": 0.79, "loss": 0.1}, earlier)
    with pytest.raises(ValueError, match="finite"):
        better_validation({"accuracy": 0.8, "loss": float("nan")}, earlier)
