"""Cheap integrated loop checks using actual hooked scalar-model invocations."""

import json
import random

import numpy as np
import pytest
import torch

from cs182_project.mezo import MeZO, ProbeFailure
from cs182_project.trainer import Trainer, TrainingSettings
from cs182_project.training_state import capture_rng_state, load_checkpoint


class Quadratic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([0.4, -0.2]))
        self.calls = 0
        self.fail_on_call = None

    def forward(self, indices):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise ArithmeticError("injected real forward failure")
        center = torch.tensor([sum(indices) / (len(indices) + 1), 0.3])
        return ((self.weight - center) ** 2).sum()


def make_trainer(tmp_path, name, *, budget=16, validate=None, compatibility=None):
    model = Quadratic().eval()
    optimizer = MeZO(model, epsilon=0.001, learning_rate=0.02)
    settings = TrainingSettings(
        seed=6, batch_examples=2, training_forward_budget=budget,
        validation_interval_forwards=1000, checkpoint_interval_updates=3,
    )

    def default_validation():
        return {"accuracy": 0.5, "loss": float(model([0, 1]))}

    trainer = Trainer(
        model, optimizer, [f"sample-{index}" for index in range(5)], model,
        validate(model) if validate is not None else default_validation,
        settings, compatibility or {"config": "frozen", "source": "frozen"},
        tmp_path / name, torch.device("cpu"),
    )
    return trainer, model


def events(trainer, kind):
    return [row for row in map(json.loads, trainer.ledger_path.read_text().splitlines())
            if row["kind"] == kind]


def test_resume_matches_uninterrupted_through_partial_epoch_boundary(tmp_path):
    full, full_model = make_trainer(tmp_path, "full")
    full.run(initialize_validation=False, final_validation=False)
    partial, _ = make_trainer(tmp_path, "partial")
    partial.run(initialize_validation=False, final_validation=False, stop_after_updates=3)
    boundary = load_checkpoint(partial.output / "final.pt")
    assert boundary["training_state"]["sampler"]["cursor"] == 5
    assert boundary["training_state"]["sampler"]["epoch"] == 0
    resumed, resumed_model = make_trainer(tmp_path, "resumed")
    resumed.resume(partial.output / "final.pt")
    summary = resumed.run(initialize_validation=False, final_validation=False)
    full_steps, resumed_steps = events(full, "step"), events(resumed, "step")
    for expected, actual in zip(full_steps[3:], resumed_steps, strict=True):
        for key in (
            "batch_ids", "batch_size", "seed", "update", "training_forwards",
            "loss_plus", "loss_minus", "directional_derivative",
        ):
            assert expected[key] == actual[key]
    assert [step["batch_size"] for step in full_steps] == [2, 2, 1, 2, 2, 1, 2, 2]
    assert resumed.counters == full.counters
    assert resumed._training_state() == full._training_state()
    assert torch.equal(full_model.weight, resumed_model.weight)
    assert full_model.calls == 16
    assert resumed_model.calls == summary["local_model_calls"]["training"] == 10
    assert summary["lineage"]["recovery_failed_calls"] == 0
    assert summary["counters"]["training_forwards"] == 16


def test_validation_preserves_global_sampling_and_perturbation_randomness(tmp_path):
    def noisy_validation(model):
        def validate():
            random.random()
            np.random.random(7)
            torch.randn(9)
            return {"accuracy": 0.5, "loss": float(model([0]))}
        return validate

    baseline, baseline_model = make_trainer(tmp_path, "baseline")
    with_eval, evaluated_model = make_trainer(tmp_path, "with_eval", validate=noisy_validation)
    rng = capture_rng_state(torch.device("cpu"))
    sampler = with_eval._training_state()
    with_eval.validate()
    assert sampler == with_eval._training_state()
    after = capture_rng_state(torch.device("cpu"))
    assert rng["python"] == after["python"]
    assert np.array_equal(rng["numpy"][1], after["numpy"][1])
    assert rng["numpy"][2:] == after["numpy"][2:]
    assert torch.equal(rng["torch_cpu"], after["torch_cpu"])
    baseline.run(initialize_validation=False, final_validation=False)
    with_eval.run(initialize_validation=False, final_validation=False)
    assert [row["seed"] for row in events(baseline, "step")] == [
        row["seed"] for row in events(with_eval, "step")
    ]
    assert [row["batch_ids"] for row in events(baseline, "step")] == [
        row["batch_ids"] for row in events(with_eval, "step")
    ]
    assert torch.equal(baseline_model.weight, evaluated_model.weight)
    assert with_eval.counters["validation_forwards"] == 1
    assert with_eval.counters["training_forwards"] == 16


@pytest.mark.parametrize(("budget", "updates", "calls"), [(1, 0, 0), (5, 2, 4), (6, 3, 6)])
def test_budget_never_starts_half_a_central_estimate(tmp_path, budget, updates, calls):
    trainer, model = make_trainer(tmp_path, "budget", budget=budget)
    summary = trainer.run(initialize_validation=False, final_validation=False)
    assert summary["counters"]["training_forwards"] == model.calls == calls
    assert summary["counters"]["successful_updates"] == updates
    assert summary["unused_training_budget"] == budget - calls
    assert len(events(trainer, "attempt")) == updates


@pytest.mark.parametrize("failed_call", [1, 2])
def test_failed_probe_calls_are_durable_and_recovery_remains_charged(tmp_path, failed_call):
    failed, model = make_trainer(tmp_path, "failed", budget=7)
    original = model.weight.detach().clone()
    model.fail_on_call = failed_call
    with pytest.raises(ProbeFailure, match="forward failure"):
        failed.run(initialize_validation=False, final_validation=False)
    assert failed.counters["training_forwards"] == model.calls == failed_call
    assert failed.counters["failed_attempts"] == 1
    assert failed.counters["successful_updates"] == 0
    assert failed.estimator.poisoned
    with pytest.raises(RuntimeError, match="checkpoint"):
        failed.save("unsafe.pt")
    checkpoint = load_checkpoint(failed.output / "latest.pt")
    assert checkpoint["counters"]["training_forwards"] == 0
    assert torch.equal(checkpoint["model"]["weight"], original)
    call_events = events(failed, "model_call")
    assert len(call_events) == failed_call
    assert events(failed, "failure")[0]["counters"]["training_forwards"] == failed_call
    resumed, recovered_model = make_trainer(tmp_path, "recovered", budget=7)
    resumed.resume(failed.output / "latest.pt")
    assert torch.equal(recovered_model.weight, original)
    assert resumed.counters["training_forwards"] == failed_call
    assert resumed.counters["failed_attempts"] == 1
    summary = resumed.run(initialize_validation=False, final_validation=False)
    assert summary["counters"]["training_forwards"] == failed_call + recovered_model.calls
    assert summary["counters"]["training_forwards"] <= 7
    assert summary["lineage"]["recovery_failed_calls"] == failed_call
    assert summary["counters"]["successful_updates"] == (7 - failed_call) // 2
    assert events(failed, "attempt")[0]["seed"] == events(resumed, "attempt")[0]["seed"]


@pytest.mark.parametrize("changed", ["config", "source"])
def test_resume_rejects_changed_compatibility(tmp_path, changed):
    source, _ = make_trainer(tmp_path, "source")
    source.run(initialize_validation=False, final_validation=False, stop_after_updates=1)
    metadata = {"config": "frozen", "source": "frozen"}
    metadata[changed] = "changed"
    target, _ = make_trainer(tmp_path, "target", compatibility=metadata)
    with pytest.raises(ValueError, match="incompatibility"):
        target.resume(source.output / "final.pt")
    target._hook.remove()


def test_resume_rejects_changed_parameter_order(tmp_path):
    from cs182_project.training_state import atomic_torch_save

    source, _ = make_trainer(tmp_path, "source")
    source.run(initialize_validation=False, final_validation=False, stop_after_updates=1)
    payload = load_checkpoint(source.output / "final.pt")
    payload["estimator"]["parameter_order"][0]["name"] = "other_name"
    altered = tmp_path / "changed.pt"
    atomic_torch_save(altered, payload)
    target, _ = make_trainer(tmp_path, "target")
    with pytest.raises(ValueError, match="parameter order"):
        target.resume(altered)
    target._hook.remove()


def test_final_trained_weights_retained_when_pretrained_initial_state_is_best(tmp_path):
    def decreasing_validation(model):
        evaluations = 0

        def validate():
            nonlocal evaluations
            evaluations += 1
            value = float(model([0]))
            return {"accuracy": 0.8 if evaluations == 1 else 0.7, "loss": value}
        return validate

    trainer, model = make_trainer(tmp_path, "trained", budget=4, validate=decreasing_validation)
    initial = model.weight.detach().clone()
    trainer.run()
    best = load_checkpoint(trainer.output / "best.pt")
    final = load_checkpoint(trainer.output / "final.pt")
    latest = load_checkpoint(trainer.output / "latest.pt")
    assert best["counters"]["successful_updates"] == best["best"]["update"] == 0
    assert torch.equal(best["model"]["weight"], initial)
    assert final["counters"]["successful_updates"] == 2
    assert torch.equal(final["model"]["weight"], model.weight)
    assert torch.equal(final["model"]["weight"], latest["model"]["weight"])
    assert not torch.equal(initial, final["model"]["weight"])
    assert trainer.counters["validation_forwards"] == 2
    assert trainer.counters["training_forwards"] == 4
    assert model.calls == 6


def test_unterminated_crash_ledger_tail_ignored_and_recorded(tmp_path):
    source, _ = make_trainer(tmp_path, "source")
    source.run(initialize_validation=False, final_validation=False, stop_after_updates=1)
    fragment = '{"sequence":999,"kind":"model_call"'
    with source.ledger_path.open("a") as stream:
        stream.write(fragment)
    target, _ = make_trainer(tmp_path, "target")
    try:
        target.resume(source.output / "final.pt")
        assert target.lineage["ignored_unterminated_ledger_fragment"] == fragment
        assert target.counters == source.counters
    finally:
        target._hook.remove()


def test_malformed_complete_ledger_line_rejected_before_model_mutation(tmp_path):
    source, _ = make_trainer(tmp_path, "source")
    source.run(initialize_validation=False, final_validation=False, stop_after_updates=1)
    with source.ledger_path.open("a") as stream:
        stream.write('{"broken complete JSON"\n')
    target, model = make_trainer(tmp_path, "target")
    with torch.no_grad():
        model.weight.add_(9)
    before = model.weight.detach().clone()
    try:
        with pytest.raises(ValueError):
            target.resume(source.output / "final.pt")
        assert torch.equal(before, model.weight)
        assert target.counters["training_forwards"] == 0
    finally:
        target._hook.remove()


def test_failed_parent_charges_completed_discarded_updates_since_checkpoint(tmp_path):
    from dataclasses import replace

    source, model = make_trainer(tmp_path, "source", budget=10)
    source.settings = replace(source.settings, checkpoint_interval_updates=50)
    model.fail_on_call = 5  # Two completed updates, then the third positive probe fails.
    with pytest.raises(ProbeFailure):
        source.run(initialize_validation=False, final_validation=False)
    assert source.counters["successful_updates"] == 2
    assert source.counters["training_forwards"] == 5
    checkpoint = load_checkpoint(source.output / "latest.pt")
    assert checkpoint["counters"]["successful_updates"] == 0
    target, recovered_model = make_trainer(tmp_path, "target", budget=10)
    target.settings = replace(target.settings, checkpoint_interval_updates=50)
    target.resume(source.output / "latest.pt")
    assert target.counters["training_forwards"] == 5
    assert target.counters["successful_updates"] == 0
    summary = target.run(initialize_validation=False, final_validation=False)
    assert summary["lineage"]["recovery_failed_calls"] == 5
    assert summary["counters"]["successful_updates"] == 2
    assert summary["counters"]["failed_attempts"] == 1
    assert recovered_model.calls == 4
    assert summary["counters"]["training_forwards"] == 9
    assert summary["unused_training_budget"] == 1


def test_validation_parameter_mutation_poisoned_and_not_checkpointed(tmp_path):
    def mutating_validation(model):
        def validate():
            model.weight.add_(1)
            return {"accuracy": 0.5, "loss": float(model([0]))}
        return validate

    trainer, model = make_trainer(tmp_path, "mutating", validate=mutating_validation)
    original = model.weight.detach().clone()
    with pytest.raises(RuntimeError, match="mutated model parameters/buffers"):
        trainer.run()
    assert not trainer.safe
    assert not model._forward_pre_hooks
    with pytest.raises(RuntimeError, match="Cannot checkpoint"):
        trainer.save("unsafe.pt")
    assert torch.equal(load_checkpoint(trainer.output / "latest.pt")["model"]["weight"], original)
    failure = events(trainer, "failure")[0]
    assert not failure["safe_boundary"]
    assert failure["counters"]["validation_forwards"] == 1


def test_initial_validation_failure_cleans_hook_and_preserves_failure_call_ledger(tmp_path):
    trainer, model = make_trainer(tmp_path, "initial_failure")
    model.fail_on_call = 1
    with pytest.raises(ArithmeticError, match="injected real forward failure"):
        trainer.run()
    assert not model._forward_pre_hooks
    assert trainer.counters["validation_forwards"] == 1
    assert trainer.counters["training_forwards"] == 0
    assert len(events(trainer, "failure")) == 1
    assert events(trainer, "failure")[0]["counters"]["validation_forwards"] == 1
    assert load_checkpoint(trainer.output / "latest.pt")["counters"]["validation_forwards"] == 0
    target, _ = make_trainer(tmp_path, "recovered")
    try:
        target.resume(trainer.output / "latest.pt")
        assert target.counters["validation_forwards"] == 1
    finally:
        target._hook.remove()


def test_interval_validation_at_end_is_not_duplicated(tmp_path):
    from dataclasses import replace

    trainer, model = make_trainer(tmp_path, "scheduled", budget=4)
    trainer.settings = replace(trainer.settings, validation_interval_forwards=4)
    summary = trainer.run()
    assert [row["training_forwards"] for row in summary["history"]] == [0, 4]
    assert summary["counters"]["validation_forwards"] == 2
    assert summary["counters"]["training_forwards"] == 4
    assert model.calls == 6


@pytest.mark.parametrize("damage", ["missing", "prefix_mismatch"])
def test_parent_ledger_missing_or_changed_prefix_refused_before_loading_model(tmp_path, damage):
    source, _ = make_trainer(tmp_path, "source")
    source.run(initialize_validation=False, final_validation=False, stop_after_updates=1)
    if damage == "missing":
        source.ledger_path.unlink()
        expected_error = "Parent ledger required"
    else:
        rows = [json.loads(line) for line in source.ledger_path.read_text().splitlines()]
        rows[0]["path"] = "tampered-checkpoint-path"
        source.ledger_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        expected_error = "checkpoint prefix mismatch"
    target, model = make_trainer(tmp_path, "target")
    with torch.no_grad():
        model.weight.sub_(4)
    before = model.weight.detach().clone()
    before_training = target._training_state()
    try:
        with pytest.raises(ValueError, match=expected_error):
            target.resume(source.output / "final.pt")
        assert torch.equal(model.weight, before)
        assert target._training_state() == before_training
        assert target.counters["training_forwards"] == 0
    finally:
        target._hook.remove()
