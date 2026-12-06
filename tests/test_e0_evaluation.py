"""Synthetic shared-scorer evaluation integrity and restart checks; no OPT."""

import json
from types import SimpleNamespace

import pytest
import torch

import cs182_project.e0_evaluation as evaluation
from cs182_project.core import Example, digest, load_config
from cs182_project.tokenization import TokenizedCandidate


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.calls = 0
        self.fail = False
        self.eval()

    def forward(self, input_ids, **kwargs):
        self.calls += 1
        if self.fail:
            self.fail = False
            raise RuntimeError("synthetic failed model body")
        logits = torch.zeros(*input_ids.shape, 5)
        logits[:, :, 2] = self.weight
        return SimpleNamespace(logits=logits)


@pytest.fixture
def setup(monkeypatch):
    import cs182_project.tokenization as tokenization

    def encode(example, tokenizer, max_length):
        return [
            TokenizedCandidate((0, 4, 2 + i), (False, False, True), example.source_id, i, 3, 0)
            for i in range(2)
        ]

    monkeypatch.setattr(tokenization, "encode_example", encode)
    examples = [Example(str(i), "sst2", {"sentence": "fixture"}, i % 2) for i in range(33)]
    return TinyModel(), examples, load_config(), {"checkpoint_sha256": "fixture-only"}


def run(setup, output, **kwargs):
    model, examples, config, identity = setup
    return evaluation.evaluate_resumable(
        model, None, examples, config, torch.device("cpu"), output, identity, **kwargs
    )


def test_shared_scorer_partial_batch_noop_and_membership(tmp_path, setup):
    result = run(setup, tmp_path)
    assert result["examples"] == 33
    assert result["accuracy"] == 17 / 33
    assert result["actual_model_calls"] == result["committed_batches"] == 3
    assert setup[0].calls == 3
    assert run(setup, tmp_path) == result
    assert setup[0].calls == 3
    assert not setup[0]._forward_pre_hooks
    _, examples, config, identity = setup
    assert evaluation.verify_evaluation(tmp_path, examples, config, identity) == result
    with pytest.raises(ValueError, match="incompatibility"):
        evaluation.verify_evaluation(tmp_path, examples[::-1], config, identity)
    with pytest.raises(ValueError, match="incompatibility"):
        evaluation.verify_evaluation(tmp_path, examples, config, {"checkpoint_sha256": "other"})


def test_thousand_synthetic_held_out_examples_have_63_calls_and_final_eight(tmp_path, setup):
    model, _, config, identity = setup
    examples = [Example(f"fixture-{i}", "sst2", {"sentence": "synthetic"}, i % 2)
                for i in range(1000)]
    summary = run((model, examples, config, identity), tmp_path)
    assert summary["examples"] == 1000
    assert summary["actual_model_calls"] == model.calls == 63
    final = json.loads((tmp_path / "batches/000062.json").read_text())
    assert len(final["records"]) == 8


def test_graceful_batch_resume_preserves_rows_and_costs(tmp_path, setup):
    from cs182_project.trainer import TrainingInterrupted

    stop = {"value": False}

    def progress(row):
        if row["batches_done"] == 1:
            stop["value"] = True

    with pytest.raises(TrainingInterrupted):
        run(setup, tmp_path, should_stop=lambda: stop["value"], progress=progress)
    assert setup[0].calls == 1
    assert not (tmp_path / "summary.json").exists()
    result = run(setup, tmp_path)
    assert setup[0].calls == result["actual_model_calls"] == 3
    assert result["examples"] == 33


def test_failed_call_and_uncommitted_batch_are_charged(tmp_path, setup, monkeypatch):
    setup[0].fail = True
    with pytest.raises(RuntimeError, match="synthetic failed"):
        run(setup, tmp_path)
    assert setup[0].calls == 1
    assert not setup[0]._forward_pre_hooks
    original = evaluation._atomic_json
    crash = {"armed": True}

    def fail_commit(path, payload):
        if path.parent.name == "batches" and crash["armed"]:
            crash["armed"] = False
            raise OSError("synthetic crash before batch commit")
        return original(path, payload)

    monkeypatch.setattr(evaluation, "_atomic_json", fail_commit)
    with pytest.raises(OSError, match="synthetic crash"):
        run(setup, tmp_path)
    assert setup[0].calls == 2
    result = run(setup, tmp_path)
    assert setup[0].calls == result["actual_model_calls"] == 5
    assert result["uncommitted_or_replayed_calls"] == 2
    assert result["committed_batches"] == 3


def test_fully_committed_summary_crash_reconstruction_zero_calls(tmp_path, setup, monkeypatch):
    original = evaluation._atomic_json

    def fail_summary(path, payload):
        if path.name == "summary.json":
            raise OSError("synthetic summary crash")
        original(path, payload)

    monkeypatch.setattr(evaluation, "_atomic_json", fail_summary)
    with pytest.raises(OSError, match="summary crash"):
        run(setup, tmp_path)
    assert setup[0].calls == 3
    monkeypatch.setattr(evaluation, "_atomic_json", original)
    assert run(setup, tmp_path)["actual_model_calls"] == 3
    assert setup[0].calls == 3


@pytest.mark.parametrize("damage", ["missing", "records", "summary", "call"])
def test_corruption_refused_before_model_calls(tmp_path, setup, damage):
    run(setup, tmp_path)
    if damage == "missing":
        (tmp_path / "batches/000001.json").unlink()
    elif damage == "records":
        path = tmp_path / "batches/000001.json"
        payload = json.loads(path.read_text())
        payload["records"][0]["source_id"] = "0"
        path.write_text(json.dumps(payload))
    elif damage == "summary":
        path = tmp_path / "summary.json"
        payload = json.loads(path.read_text())
        payload["accuracy"] = 1.0
        payload.pop("payload_sha256")
        evaluation._atomic_json(path, {**payload, "payload_sha256": digest(payload)})
    else:
        (tmp_path / "calls/00000002.json").unlink()
    with pytest.raises(ValueError):
        run(setup, tmp_path)
    assert setup[0].calls == 3


def test_atomic_failure_retains_last_committed_file(tmp_path, monkeypatch):
    import cs182_project.e0_storage as storage

    path = tmp_path / "state.json"
    evaluation._atomic_json(path, {"value": "old"})

    def fail_replace(*args):
        raise OSError("synthetic replace failure")

    monkeypatch.setattr(storage.os, "replace", fail_replace)
    with pytest.raises(OSError):
        evaluation._atomic_json(path, {"value": "new"})
    assert json.loads(path.read_text()) == {"value": "old"}
    assert list(tmp_path.iterdir()) == [path]
