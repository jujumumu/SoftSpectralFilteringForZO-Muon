"""Integrated five-call, cached-basis and recovery checks with actual model hooks."""

import json
import random

import numpy as np
import pytest
import torch

from cs182_project.mezo import MeZO, ProbeFailure
from cs182_project.trainer import Trainer, TrainingSettings
from cs182_project.training_state import atomic_torch_save, capture_rng_state, load_checkpoint
from cs182_project.zomuon import ZOMuon


class JointQuadratic(torch.nn.Module):
    """Both branches contribute to each actual objective invocation."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[0.2, -0.1], [0.05, 0.3]]))
        self.bias = torch.nn.Parameter(torch.tensor([0.03, -0.02]))
        self.calls = 0
        self.fail_on_call = None
        self.batches = []

    def forward(self, indices):
        self.calls += 1
        self.batches.append(tuple(indices))
        if self.calls == self.fail_on_call:
            raise ArithmeticError("injected real joint forward failure")
        center = sum(indices) / (1 + len(indices)) * 0.01
        return ((self.weight - center) ** 2).sum() + self.bias.square().sum()


def make_trainer(tmp_path, name, *, budget=35, refresh=3, checkpoint_updates=(),
                 validation_factory=None, mezo=False):
    model = JointQuadratic().eval()
    estimator = (
        MeZO(model) if mezo else ZOMuon(
            model, rank=1, refresh_interval=refresh, basis_seed=90210, basis_device="cpu"
        )
    )
    settings = TrainingSettings(
        seed=7, batch_examples=2, training_forward_budget=budget,
        validation_interval_forwards=1000, checkpoint_interval_updates=1000,
        checkpoint_updates=checkpoint_updates,
    )

    def default_validation():
        return {"accuracy": 0.5, "loss": float(model([0, 1]))}

    validation = (
        validation_factory(model, estimator) if validation_factory else default_validation
    )
    trainer = Trainer(
        model, estimator, [f"row-{i}" for i in range(5)], model, validation, settings,
        {"data": "frozen-toy", "source": "frozen-toy"}, tmp_path / name, torch.device("cpu"),
    )
    return trainer, model


def events(trainer, kind):
    return [row for row in map(json.loads, trainer.ledger_path.read_text().splitlines())
            if row["kind"] == kind]


def assert_exact(left, right):
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and left.shape == right.shape
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_exact(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            assert_exact(a, b)
    else:
        assert left == right


@pytest.mark.parametrize(("budget", "updates"), [(1, 0), (4, 0), (5, 1), (9, 1), (10, 2)])
def test_actual_calls_and_budget_never_start_partial_estimates(tmp_path, budget, updates):
    trainer, model = make_trainer(tmp_path, "budget", budget=budget)
    summary = trainer.run(initialize_validation=False, final_validation=False)
    assert model.calls == summary["local_model_calls"]["training"] == 5 * updates
    assert trainer.counters["successful_updates"] == updates
    assert trainer.counters["training_forwards"] == 5 * updates
    assert summary["unused_training_budget"] == budget - 5 * updates
    assert len(events(trainer, "attempt")) == updates
    assert len(events(trainer, "model_call")) == 5 * updates
    for offset in range(0, len(model.batches), 5):
        assert len(set(model.batches[offset:offset + 5])) == 1
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("failed_call", range(1, 6))
def test_failed_center_and_each_probe_are_durably_charged(tmp_path, failed_call):
    failed, model = make_trainer(tmp_path, "failed", budget=12)
    original = {name: p.detach().clone() for name, p in model.named_parameters()}
    model.fail_on_call = failed_call
    with pytest.raises(ProbeFailure, match="forward failure"):
        failed.run(initialize_validation=False, final_validation=False)
    assert model.calls == failed.counters["training_forwards"] == failed_call
    assert failed.counters["successful_updates"] == 0
    assert failed.counters["failed_attempts"] == 1
    assert failed.estimator.poisoned
    assert len(events(failed, "model_call")) == failed_call
    assert events(failed, "failure")[0]["counters"]["training_forwards"] == failed_call
    with pytest.raises(RuntimeError, match="checkpoint|Checkpoint"):
        failed.save("unsafe.pt")
    assert_exact(load_checkpoint(failed.output / "latest.pt")["model"], original)

    resumed, restored = make_trainer(tmp_path, "recovered", budget=12)
    resumed.resume(failed.output / "latest.pt")
    assert_exact(restored.state_dict(), original)
    summary = resumed.run(initialize_validation=False, final_validation=False)
    new_calls = 5 * ((12 - failed_call) // 5)
    assert restored.calls == summary["local_model_calls"]["training"] == new_calls
    assert summary["counters"]["training_forwards"] == failed_call + new_calls
    assert summary["counters"]["successful_updates"] == new_calls // 5
    assert summary["lineage"]["recovery_failed_calls"] == failed_call
    assert events(failed, "attempt")[0]["seed"] == events(resumed, "attempt")[0]["seed"]


@pytest.mark.parametrize("boundary", [3, 4])
def test_resume_cached_bases_on_both_sides_of_refresh_and_partial_epoch(tmp_path, boundary):
    full, full_model = make_trainer(
        tmp_path, "full", checkpoint_updates=(3, 4), budget=35
    )
    full.run(initialize_validation=False, final_validation=False)
    checkpoint = full.output / f"update_{boundary:06d}.pt"
    saved = load_checkpoint(checkpoint)
    if boundary == 3:
        assert saved["training_state"]["sampler"]["cursor"] == 5
        assert saved["training_state"]["sampler"]["epoch"] == 0
    resumed, resumed_model = make_trainer(
        tmp_path, "resumed", checkpoint_updates=(3, 4), budget=35
    )
    resumed.resume(checkpoint)
    before_bases = {name: p.clone() for name, p in resumed.estimator.bases.items()}
    assert_exact(before_bases, saved["estimator"]["bases"])
    summary = resumed.run(initialize_validation=False, final_validation=False)
    assert_exact(full_model.state_dict(), resumed_model.state_dict())
    assert_exact(full.estimator.state_dict(), resumed.estimator.state_dict())
    assert_exact(full._training_state(), resumed._training_state())
    assert resumed.counters == full.counters
    assert summary["local_model_calls"]["training"] == 5 * (7 - boundary)
    assert summary["lineage"]["recovery_failed_calls"] == 0
    full_steps, continuation_steps = events(full, "step"), events(resumed, "step")
    keys = (
        "seed", "batch_ids", "batch_size", "update", "training_forwards", "loss_center",
        "probe_losses", "directional_coefficients", "direction_seeds", "basis_generation",
        "basis_hash", "basis_refreshed",
    )
    for a, b in zip(full_steps[boundary:], continuation_steps, strict=True):
        for key in keys:
            assert_exact(a[key], b[key])
    assert [step["batch_size"] for step in full_steps] == [2, 2, 1, 2, 2, 1, 2]
    assert [step["update"] for step in full_steps if step["basis_refreshed"]] == [1, 4, 7]


def test_real_hundred_update_refresh_boundary_and_terminal_resume(tmp_path):
    trainer, _ = make_trainer(
        tmp_path, "main", budget=505, refresh=100, checkpoint_updates=(99, 100, 101)
    )
    trainer.run(initialize_validation=False, final_validation=False)
    steps = events(trainer, "step")
    assert [step["update"] for step in steps if step["basis_refreshed"]] == [1, 101]
    assert {step["basis_hash"] for step in steps[:100]} == {steps[0]["basis_hash"]}
    assert steps[100]["basis_hash"] != steps[99]["basis_hash"]
    before = load_checkpoint(trainer.output / "update_000100.pt")
    after = load_checkpoint(trainer.output / "update_000101.pt")
    assert before["estimator"]["basis_generation"] == 1
    assert after["estimator"]["basis_generation"] == 2
    for boundary in (100, 101):
        resumed, _ = make_trainer(
            tmp_path, f"resume-{boundary}", budget=505, refresh=100,
            checkpoint_updates=(99, 100, 101),
        )
        resumed.resume(trainer.output / f"update_{boundary:06d}.pt")
        summary = resumed.run(initialize_validation=False, final_validation=False)
        assert_exact(resumed.model.state_dict(), trainer.model.state_dict())
        assert_exact(resumed.estimator.state_dict(), trainer.estimator.state_dict())
        assert summary["local_model_calls"]["training"] == 5 * (101 - boundary)
        assert summary["counters"]["training_forwards"] == 505


def test_validation_preserves_all_training_rng_bases_and_parameters(tmp_path):
    def noisy_validation(model, estimator):
        def validate():
            random.random()
            np.random.random(4)
            torch.randn(9)
            return {"accuracy": 0.5, "loss": float(model([0]))}
        return validate

    baseline, _ = make_trainer(tmp_path, "baseline", budget=35)
    evaluated, _ = make_trainer(
        tmp_path, "evaluated", budget=35, validation_factory=noisy_validation
    )
    rng_before = capture_rng_state(torch.device("cpu"))
    baseline.run(initialize_validation=False, final_validation=False)
    evaluated.run()
    assert_exact(evaluated.model.state_dict(), baseline.model.state_dict())
    assert_exact(evaluated.estimator.state_dict(), baseline.estimator.state_dict())
    assert_exact(evaluated._training_state(), baseline._training_state())
    assert_exact(capture_rng_state(torch.device("cpu")), rng_before)
    assert evaluated.local_calls == {"training": 35, "validation": 2, "diagnostic": 0}
    assert baseline.local_calls == {"training": 35, "validation": 0, "diagnostic": 0}


def test_validation_basis_mutation_makes_boundary_unsafe(tmp_path):
    def mutating_validation(model, estimator):
        def validate():
            next(iter(estimator.bases.values())).add_(0.2)
            return {"accuracy": 0.5, "loss": float(model([0]))}
        return validate

    trainer, _ = make_trainer(
        tmp_path, "mutated", budget=5, validation_factory=mutating_validation
    )
    with pytest.raises(RuntimeError, match="estimator|basis|optimizer"):
        trainer.run(initialize_validation=False, final_validation=True)
    assert not trainer.safe
    assert trainer.counters["training_forwards"] == 5
    assert trainer.counters["validation_forwards"] == 1
    with pytest.raises(RuntimeError, match="checkpoint|Checkpoint"):
        trainer.save("unsafe.pt")
    assert not (trainer.output / "final.pt").exists()


def test_other_optimizer_checkpoint_is_refused_before_weight_mutation(tmp_path):
    source, _ = make_trainer(tmp_path, "source", budget=10, mezo=True)
    source.run(initialize_validation=False, final_validation=False)
    target, model = make_trainer(tmp_path, "target", budget=10)
    with torch.no_grad():
        model.weight.add_(4)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    try:
        with pytest.raises(ValueError, match="settings|algorithm|optimizer|configuration|schema"):
            target.resume(source.output / "final.pt")
        assert_exact(model.state_dict(), before)
        assert target.counters["training_forwards"] == 0
    finally:
        target._hook.remove()


def test_same_generation_update_counter_mismatch_rejected_before_any_load(tmp_path):
    source, _ = make_trainer(tmp_path, "source", budget=10, refresh=100)
    source.run(initialize_validation=False, final_validation=False)
    altered = load_checkpoint(source.output / "final.pt")
    # Both counts are valid inside generation one; only the trainer/estimator
    # consistency check can detect the changed refresh position here.
    altered["estimator"]["completed_updates"] = 1
    path = tmp_path / "counter_mismatch.pt"
    atomic_torch_save(path, altered)
    target, model = make_trainer(tmp_path, "target", budget=10, refresh=100)
    with torch.no_grad():
        model.weight.add_(4)
    before = {
        "model": {n: p.detach().clone() for n, p in model.named_parameters()},
        "estimator": target.estimator.state_dict(),
        "training": target._training_state(),
        "rng": capture_rng_state(torch.device("cpu")),
    }
    try:
        with pytest.raises(ValueError, match="completed-update counters differ"):
            target.resume(path)
        assert target.safe
        assert target.counters["successful_updates"] == 0
        assert_exact(model.state_dict(), before["model"])
        assert_exact(target.estimator.state_dict(), before["estimator"])
        assert_exact(target._training_state(), before["training"])
        assert_exact(capture_rng_state(torch.device("cpu")), before["rng"])
    finally:
        target._hook.remove()


@pytest.mark.parametrize("load_stage", ["sampler", "model", "rng"])
def test_partial_resume_load_requires_explicit_recovery(tmp_path, monkeypatch, load_stage):
    import cs182_project.trainer as trainer_module

    source, _ = make_trainer(tmp_path, "source", budget=15)
    source.run(initialize_validation=False, final_validation=False, stop_after_updates=1)
    checkpoint = source.output / "final.pt"
    saved = load_checkpoint(checkpoint)
    target, model = make_trainer(tmp_path, "target", budget=15)
    with torch.no_grad():
        model.weight.add_(4)

    with monkeypatch.context() as patch:
        if load_stage == "sampler":
            original = target.sampler.load_state_dict

            def fail_after_sampler_load(state):
                original(state)
                target.sampler.next_batch()
                raise ArithmeticError("injected partial sampler load")

            patch.setattr(target.sampler, "load_state_dict", fail_after_sampler_load)
        elif load_stage == "model":
            original = model.load_state_dict

            def fail_after_model_load(state, **kwargs):
                original(state, **kwargs)
                with torch.no_grad():
                    model.weight.add_(9)
                raise ArithmeticError("injected partial model load")

            patch.setattr(model, "load_state_dict", fail_after_model_load)
        else:
            original = trainer_module.restore_rng_state

            def fail_after_rng_load(state, device):
                original(state, device)
                torch.randn(3)
                raise ArithmeticError("injected partial rng load")

            patch.setattr(trainer_module, "restore_rng_state", fail_after_rng_load)

        with pytest.raises(ArithmeticError, match=f"partial {load_stage} load"):
            target.resume(checkpoint)
        assert not target.safe
        with pytest.raises(RuntimeError, match="Cannot checkpoint"):
            target.save("unsafe.pt")
        with pytest.raises(RuntimeError, match="unsafe; explicitly recover"):
            target.run(initialize_validation=False, final_validation=False)
        assert not (target.output / "unsafe.pt").exists()
        assert not (target.output / "latest.pt").exists()

    # The same trainer may recover only by explicitly loading the entire valid
    # checkpoint, including weights and all state partially changed above.
    target.resume(checkpoint)
    assert target.safe
    assert_exact(model.state_dict(), saved["model"])
    assert_exact(target.estimator.state_dict(), saved["estimator"])
    assert_exact(target._training_state(), saved["training_state"])
    assert_exact(capture_rng_state(torch.device("cpu")), saved["rng"])
    target.save("recovered.pt")
    summary = target.run(
        initialize_validation=False, final_validation=False, stop_after_updates=1
    )
    assert summary["local_model_calls"]["training"] == 0
    assert_exact(model.state_dict(), saved["model"])


@pytest.mark.parametrize("mutated_stream", ["sampler", "perturbation"])
def test_validation_rng_mutation_followed_by_exception_still_marks_unsafe(
    tmp_path, mutated_stream,
):
    trainer, model = make_trainer(tmp_path, "mutated_rng", budget=5)

    def mutate_then_raise():
        if mutated_stream == "sampler":
            trainer.sampler.next_batch()
        else:
            trainer.perturbation_rng.random()
        model([0])
        raise ArithmeticError("validation failed after changing a training stream")

    trainer.validation = mutate_then_raise
    with pytest.raises(RuntimeError, match="Validation altered training randomness"):
        trainer.run(initialize_validation=False, final_validation=True)
    assert not trainer.safe
    assert trainer.counters["training_forwards"] == 5
    assert trainer.counters["validation_forwards"] == 1
    assert events(trainer, "failure")[0]["safe_boundary"] is False
    with pytest.raises(RuntimeError, match="Cannot checkpoint"):
        trainer.save("unsafe.pt")
    with pytest.raises(RuntimeError, match="unsafe; explicitly recover"):
        trainer.run(initialize_validation=False, final_validation=False)
    assert not (trainer.output / "final.pt").exists()
