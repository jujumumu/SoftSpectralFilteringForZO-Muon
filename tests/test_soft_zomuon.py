"""Paired estimator and integrated recovery evidence; only tiny models."""

import copy
import json

import pytest
import torch

from cs182_project.mezo import ProbeFailure
from cs182_project.soft_zomuon import SoftZOMuon
from cs182_project.trainer import Trainer, TrainingSettings
from cs182_project.training_state import capture_rng_state, load_checkpoint
from cs182_project.zomuon import ZOMuon


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([[.2, -.1], [.1, .3], [-.2, .1]]))
        self.bias = torch.nn.Parameter(torch.tensor([.1, -.2]))
        self.tied = self.weight
        self.calls = 0
        self.batches = []

    def forward(self, indices):
        self.calls += 1
        self.batches.append(tuple(indices))
        return (self.weight - sum(indices) * .001).square().sum() + self.bias.square().sum()


class CapturingBaseline(ZOMuon):
    def _matrix_filter(self, name, h):
        self.h = h.clone()
        return super()._matrix_filter(name, h)


class CapturingSoft(SoftZOMuon):
    def _matrix_filter(self, name, h):
        self.h = h.clone()
        return super()._matrix_filter(name, h)


def assert_tree(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_tree(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            assert_tree(x, y)
    else:
        assert a == b


def test_paired_probes_h_vector_rng_and_independent_direction_reconstruction():
    models = [Tiny(), Tiny()]
    opts = [CapturingBaseline(models[0], rank=2, basis_seed=91),
            CapturingSoft(models[1], rank=2, basis_seed=91)]
    before = torch.get_rng_state().clone()
    rows = [opt.step(lambda: model([1, 2]), seed=17)
            for model, opt in zip(models, opts, strict=True)]
    for key in ("loss_center", "probe_losses", "directional_coefficients", "basis_hash",
                "direction_seeds", "attempted_probes"):
        assert rows[0][key] == rows[1][key]
    assert torch.equal(opts[0].h, opts[1].h)
    independent = torch.zeros(2, 2)
    for i, coefficient in enumerate(rows[0]["directional_coefficients"]):
        generator = torch.Generator().manual_seed(17 + i)
        independent.add_(torch.randn(2, 2, generator=generator) * coefficient)
    independent.div_(4)
    assert torch.equal(independent, opts[1].h)
    assert torch.equal(models[0].bias, models[1].bias)
    assert not torch.equal(models[0].weight, models[1].weight)
    assert [m.calls for m in models] == [5, 5]
    assert torch.equal(before, torch.get_rng_state())
    assert len(opts[1].parameter_order) == 2
    assert all(p.grad is None for model in models for p in model.parameters())


def test_paired_101_updates_hold_and_refresh_same_bases_vectors_rng():
    models = [Tiny(), Tiny()]
    opts = [CapturingBaseline(models[0], rank=2, matrix_learning_rate=0),
            CapturingSoft(models[1], rank=2, matrix_learning_rate=0)]
    refreshed = []
    for step in range(101):
        rows = [opt.step(lambda: model([step % 3]), seed=step)
                for model, opt in zip(models, opts, strict=True)]
        for key in ("loss_center", "probe_losses", "directional_coefficients", "basis_hash"):
            assert rows[0][key] == rows[1][key]
        assert torch.equal(opts[0].h, opts[1].h)
        assert_tree(models[0].state_dict(), models[1].state_dict())
        assert_tree(opts[0].bases, opts[1].bases)
        assert_tree(opts[0].state_dict()["basis_rng"], opts[1].state_dict()["basis_rng"])
        if rows[1]["basis_refreshed"]:
            refreshed.append(step + 1)
    assert refreshed == [1, 101]
    assert [m.calls for m in models] == [505, 505]


def make_trainer(tmp_path, name, *, budget=550, c=1, should_stop=None, callback=None):
    model = Tiny().eval()
    opt = SoftZOMuon(model, rank=2, c=c)
    settings = TrainingSettings(8, 2, budget, 1000, 40, (95, 100, 110))
    trainer = Trainer(model, opt, [f"row{i}" for i in range(5)], model,
                      lambda: {"loss": float(model([0])), "accuracy": .5}, settings,
                      {"fixture": "tiny"}, tmp_path / name, torch.device("cpu"),
                      should_stop=should_stop, event_callback=callback, rolling_checkpoints=True)
    return trainer


def test_integrated_95_to_110_resume_all_params_cache_sampler_streams_exact(tmp_path):
    full = make_trainer(tmp_path, "full")
    full.run()
    saved = load_checkpoint(full.output / "update_000095.pt")
    assert saved["estimator"]["filter"]["c"] == 1
    assert saved["estimator"]["basis_generation"] == 1
    resumed = make_trainer(tmp_path, "resumed")
    resumed.resume(full.output / "update_000095.pt")
    summary = resumed.run(initialize_validation=False, final_validation=False)
    assert_tree(full.model.state_dict(), resumed.model.state_dict())
    assert_tree(full.estimator.state_dict(), resumed.estimator.state_dict())
    assert_tree(full._training_state(), resumed._training_state())
    assert resumed.estimator.basis_generation == 2
    assert summary["local_model_calls"] == {"training": 75, "validation": 0, "diagnostic": 0}
    steps = [json.loads(line) for line in full.ledger_path.read_text().splitlines()
             if json.loads(line)["kind"] == "step"]
    assert [r["update"] for r in steps if r["basis_refreshed"]] == [1, 101]
    assert [r["batch_size"] for r in steps[:3]] == [2, 2, 1]
    assert full.counters["training_forwards"] == 550
    assert full.local_calls["validation"] == 2


@pytest.mark.parametrize("change", ["c", "formula", "solver", "q"])
def test_incompatible_identity_rejected_before_loading_weights(tmp_path, change):
    full = make_trainer(tmp_path, "full", budget=5)
    full.run(initialize_validation=False, final_validation=False)
    target = make_trainer(tmp_path, "target", budget=5, c=4 if change == "c" else 1)
    state = load_checkpoint(full.output / "final.pt")["estimator"]
    if change == "formula":
        state["filter"]["rho"]["version"] = "different"
    elif change == "solver":
        state["filter"]["solver"]["max_iterations"] = 51
    elif change == "q":
        state["q"] = 2
    before = copy.deepcopy(target.estimator.state_dict())
    with pytest.raises(ValueError, match="configuration"):
        target.estimator.load_state_dict(state)
    assert_tree(before, target.estimator.state_dict())
    target._hook.remove()


@pytest.mark.parametrize(("budget", "updates"), [(1, 0), (4, 0), (9, 1), (10, 2)])
def test_five_actual_call_gate_no_partial_estimate(tmp_path, budget, updates):
    trainer = make_trainer(tmp_path, "budget", budget=budget)
    result = trainer.run(initialize_validation=False, final_validation=False)
    assert trainer.model.calls == result["local_model_calls"]["training"] == 5 * updates
    assert trainer.counters["successful_updates"] == updates


def test_first_stop_at_safe_boundary_and_resume(tmp_path):
    stop = False

    def callback(row):
        nonlocal stop
        if row["kind"] == "model_call" and row["category"] == "training":
            stop = True

    trainer = make_trainer(tmp_path, "stopped", budget=10,
                           callback=callback, should_stop=lambda: stop)
    result = trainer.run(initialize_validation=False, final_validation=False)
    assert result["status"] == "interrupted"
    assert trainer.model.calls == 5
    saved = load_checkpoint(trainer.output / "latest.pt")
    assert saved["counters"]["successful_updates"] == 1
    resumed = make_trainer(tmp_path, "resumed", budget=10)
    resumed.resume(trainer.output / "latest.pt")
    resumed.run(initialize_validation=False, final_validation=False)
    assert resumed.model.calls == 5


def test_solver_failure_poisoned_after_exactly_five_calls(tmp_path, monkeypatch):
    import cs182_project.soft_zomuon as module

    trainer = make_trainer(tmp_path, "failure", budget=10)

    def fail(*args, **kwargs):
        raise FloatingPointError("solver cannot certify output")

    monkeypatch.setattr(module, "soft_filter", fail)
    with pytest.raises(ProbeFailure, match="cannot certify"):
        trainer.run(initialize_validation=False, final_validation=False)
    assert trainer.model.calls == trainer.counters["training_forwards"] == 5
    assert trainer.estimator.poisoned
    with pytest.raises(RuntimeError):
        trainer.save("unsafe.pt")
    assert load_checkpoint(trainer.output / "latest.pt")["counters"]["successful_updates"] == 0


def test_validation_cannot_change_params_state_or_global_rng(tmp_path):
    trainer = make_trainer(tmp_path, "validation", budget=5)
    trainer.run(initialize_validation=False, final_validation=False)
    before = copy.deepcopy(trainer.estimator.state_dict())
    before_model = copy.deepcopy(trainer.model.state_dict())
    before_rng = capture_rng_state(torch.device("cpu"))
    # run() removed call hook; only use validate with accounting reinstalled.
    trainer._hook = trainer.model.register_forward_pre_hook(trainer._count_call)
    original = trainer.validation

    def random_validation():
        torch.randn(7)
        return original()

    trainer.validation = random_validation
    trainer.validate()
    trainer._hook.remove()
    assert_tree(before, trainer.estimator.state_dict())
    assert_tree(before_model, trainer.model.state_dict())
    assert torch.equal(before_rng["torch_cpu"], torch.get_rng_state())


def test_q1_c_rejected_without_model_calls():
    model = Tiny()
    for kwargs in ({"q": 1}, {"c": .5}, {"c": True}):
        with pytest.raises(ValueError):
            SoftZOMuon(model, rank=2, **kwargs)
    assert model.calls == 0
