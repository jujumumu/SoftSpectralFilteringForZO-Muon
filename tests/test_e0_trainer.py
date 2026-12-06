"""E0 opt-in safety tests use tiny hooked models, never pretrained weights."""

from dataclasses import replace

import pytest
import torch
from test_trainer import events, make_trainer
from test_zomuon_trainer import assert_exact
from test_zomuon_trainer import make_trainer as make_zomuon_trainer

from cs182_project.trainer import TrainingInterrupted
from cs182_project.training_state import load_checkpoint


def configure(trainer, *, stop=None, callback=None, interval=4):
    trainer.rolling_checkpoints = True
    trainer.should_stop = stop or (lambda: False)
    trainer.event_callback = callback
    trainer.settings = replace(
        trainer.settings, checkpoint_interval_updates=1,
        validation_interval_forwards=interval,
    )


def test_stop_before_initial_validation_saves_safe_state_without_calls(tmp_path):
    trainer, model = make_trainer(tmp_path, "initial")
    configure(trainer, stop=lambda: True)
    summary = trainer.run()
    assert summary["status"] == "interrupted"
    assert model.calls == 0
    assert not model._forward_pre_hooks
    assert load_checkpoint(trainer.output / "latest.pt")["counters"]["training_forwards"] == 0
    assert not (trainer.output / "final.pt").exists()
    assert not events(trainer, "complete")


@pytest.mark.parametrize("method", ["mezo", "zomuon"])
def test_graceful_stop_finishes_probe_and_resume_exactly_matches_full(tmp_path, method):
    factory = make_trainer if method == "mezo" else make_zomuon_trainer
    budget, stop_update = (12, 2) if method == "mezo" else (35, 3)
    complete, complete_model = factory(tmp_path, "complete", budget=budget)
    configure(complete, interval=1000)
    complete.run(initialize_validation=False, final_validation=False)
    partial, partial_model = factory(tmp_path, "partial", budget=budget)
    stop = False

    def callback(event):
        nonlocal stop
        # First probe of chosen update: stop must wait for its remaining calls.
        if event["kind"] == "model_call" and event["category"] == "training":
            if partial.counters["successful_updates"] == stop_update - 1:
                stop = True

    configure(partial, stop=lambda: stop, callback=callback, interval=1000)
    summary = partial.run(initialize_validation=False, final_validation=False)
    assert summary["status"] == "interrupted"
    assert summary["counters"]["successful_updates"] == stop_update
    assert summary["retained_training_forwards"] == partial_model.calls
    assert summary["discarded_training_forwards"] == 0
    assert not partial.estimator.poisoned
    resumed, resumed_model = factory(tmp_path, "resumed", budget=budget)
    configure(resumed, interval=1000)
    resumed.resume(partial.output / "latest.pt")
    result = resumed.run(initialize_validation=False, final_validation=False)
    assert result["status"] == "complete"
    assert torch.equal(complete_model.weight, resumed_model.weight)
    assert resumed._training_state() == complete._training_state()
    assert resumed.counters == complete.counters
    assert_exact(complete.estimator.state_dict(), resumed.estimator.state_dict())


def test_interrupted_validation_finishes_same_boundary_before_next_update(tmp_path):
    trainer, _ = make_trainer(tmp_path, "interrupted", budget=8)
    stop = False
    original = trainer.validation

    def validate():
        nonlocal stop
        if trainer.counters["training_forwards"] == 4:
            stop = True
            raise TrainingInterrupted()
        return original()

    trainer.validation = validate
    configure(trainer, stop=lambda: stop)
    result = trainer.run()
    assert result["status"] == "interrupted"
    assert [row["training_forwards"] for row in trainer.history] == [0]
    resumed, _ = make_trainer(tmp_path, "resumed", budget=8)
    configure(resumed)
    resumed.resume(trainer.output / "latest.pt")
    result = resumed.run()
    assert result["status"] == "complete"
    assert [row["training_forwards"] for row in resumed.history] == [0, 4, 8]
    records = events(resumed, "validation") + events(resumed, "step")
    assert len(records) == 4
    ledger = events(resumed, "validation")
    assert ledger[0]["update"] == 2


def test_checkpoint_rotation_callback_precedes_latest_replace_and_retention(tmp_path):
    trainer, _ = make_trainer(tmp_path, "rolling", budget=16)
    trainer.settings = replace(trainer.settings, checkpoint_updates=(3,))
    rotations = []
    best_refs = []

    def callback(event):
        if event["kind"] == "checkpoint":
            if event.get("rotation"):
                previous = load_checkpoint(trainer.output / "previous.pt")
                latest = load_checkpoint(trainer.output / "latest.pt")
                assert previous["counters"] == latest["counters"]
                rotations.append(previous["counters"]["training_forwards"])
            else:
                from pathlib import Path

                payload = load_checkpoint(Path(event["path"]))
                if payload["best_checkpoint"]:
                    best_refs.append(payload["best_checkpoint"])

    configure(trainer, callback=callback, interval=2)
    trainer.run()
    assert rotations
    assert (trainer.output / "update_000003.pt").exists()
    assert not (trainer.output / "update_000002.pt").exists()
    assert len(list(trainer.output.glob("*.pt"))) <= 11
    for path in trainer.output.glob("*.pt"):
        payload = load_checkpoint(path)
        if payload["best_checkpoint"]:
            from pathlib import Path

            assert Path(payload["best_checkpoint"]).exists()
    assert trainer.timings["save_seconds"] >= 0
    assert events(trainer, "checkpoint")[-1]["elapsed_seconds"] >= 0


def test_stop_on_last_checkpoint_never_emits_complete(tmp_path):
    trainer, _ = make_trainer(tmp_path, "finish", budget=4)
    stop = False

    def callback(event):
        nonlocal stop
        if event["kind"] == "checkpoint" and event["path"].endswith("final.pt"):
            stop = True

    configure(trainer, stop=lambda: stop, callback=callback)
    result = trainer.run()
    assert result["status"] == "interrupted"
    assert not events(trainer, "complete")
    assert events(trainer, "interrupted")


def test_automatic_recovery_charges_discarded_completed_parent_tail(tmp_path):
    parent, _ = make_trainer(tmp_path, "completed", budget=8)
    configure(parent, interval=1000)
    parent.run(initialize_validation=False, final_validation=False)
    # Simulate corruption of latest completion state and verified initial fallback.
    checkpoint = parent.output / "previous.pt"
    saved = load_checkpoint(checkpoint)
    assert saved["counters"]["training_forwards"] == 8
    # Use an older mandatory state to make successful discarded work visible.
    parent2, _ = make_trainer(tmp_path, "completed2", budget=8)
    configure(parent2, interval=4)
    parent2.run()
    fallback = parent2.output / "initial.pt"
    recovered, model = make_trainer(tmp_path, "recovered", budget=8)
    configure(recovered, interval=4)
    recovered.resume(fallback, charge_completed_tail=True)
    assert recovered.counters["training_forwards"] == 8
    result = recovered.run(initialize_validation=False, final_validation=False)
    assert result["local_model_calls"]["training"] == 0
    assert model.calls == 1  # Complete the owed safe-boundary validation only.
    assert result["discarded_training_forwards"] == 8
    assert result["unused_training_budget"] == 0


def test_required_state_survives_stop_during_boundary_validation(tmp_path):
    trainer, _ = make_trainer(tmp_path, "diagnostic", budget=8)
    trainer.settings = replace(trainer.settings, checkpoint_updates=(2,))
    original = trainer.validation

    def validate():
        if trainer.counters["training_forwards"] == 4:
            raise TrainingInterrupted()
        return original()

    trainer.validation = validate
    configure(trainer)
    result = trainer.run()
    assert result["status"] == "interrupted"
    required = load_checkpoint(trainer.output / "update_000002.pt")
    assert required["counters"]["training_forwards"] == 4
    assert required["counters"]["successful_updates"] == 2
