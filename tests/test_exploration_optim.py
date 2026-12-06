"""Tiny fixtures only: inherited bits, extra replay, transactional EMA and resume."""

import copy
from contextlib import contextmanager

import pytest
import torch

from cs182_project.exploration_optim import ExplorationZOMuon
from cs182_project.exploration_policy import CANDIDATES, Candidate
from cs182_project.mezo import ProbeFailure
from cs182_project.soft_zomuon import SoftZOMuon
from cs182_project.trainer import estimator_fingerprint


class Tiny(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        # Vector between matrices catches accidentally skipped replay draws.
        self.a = torch.nn.Parameter(torch.tensor([[.2, -.1], [.1, .3], [-.2, .1]], device=device))
        self.b = torch.nn.Parameter(torch.tensor([.1, -.2], device=device))
        self.c = torch.nn.Parameter(torch.tensor([[.1, .2], [.4, -.2]], device=device))
        self.calls = 0

    def forward(self):
        self.calls += 1
        return self.a.square().sum() + self.b.square().sum() + (self.c * 2).square().sum()


def candidate(family="variance", coefficient=4., rate=.03):
    key = (f"energy_alpha{coefficient:g}" if family == "energy" else
           f"ema_c{coefficient:g}" if family == "ema" else
           f"rate_c{coefficient:g}_eta{rate:g}" if family == "rate_control" else
           f"variance_c{coefficient:g}")
    return Candidate(key, family, coefficient, rate)


class Capture(ExplorationZOMuon):
    def _matrix_filter(self, name, h):
        if not hasattr(self, "seen"):
            self.seen = {}
        result = super()._matrix_filter(name, h)
        self.seen[name] = (h.clone(), copy.deepcopy(self._rows[-1]), result.clone())
        return result


class CaptureSoft(SoftZOMuon):
    def _matrix_filter(self, name, h):
        if not hasattr(self, "seen"):
            self.seen = {}
        result = super()._matrix_filter(name, h)
        self.seen[name] = (h.clone(), copy.deepcopy(self._filter_rows[-1]), result.clone())
        return result


@pytest.mark.parametrize("c", [.25, 1., 4.])
def test_accepted_variance_bits_weights_refresh_rng(c):
    models = [Tiny(), Tiny()]
    opts = [CaptureSoft(models[0], c=c, rank=2, matrix_learning_rate=.03, refresh_interval=2),
            Capture(models[1], candidate=candidate(coefficient=c), rank=2, refresh_interval=2)]
    rng = torch.get_rng_state().clone()
    for step in range(4):
        rows = [opt.step(model, seed=91 + step) for model, opt in zip(models, opts, strict=True)]
        for key in ("loss_center", "probe_losses", "directional_coefficients", "basis_hash",
                    "direction_seeds", "attempted_probes"):
            assert rows[0][key] == rows[1][key]
        for name in opts[0].seen:
            h0, s0, o0 = opts[0].seen[name]
            h1, s1, o1 = opts[1].seen[name]
            assert torch.equal(h0, h1) and torch.equal(o0, o1)
            for key in ("S", "tau_squared", "rho", "h_norm"):
                assert s0[key] == s1[key]
        for p0, p1 in zip(models[0].parameters(), models[1].parameters(), strict=True):
            assert torch.equal(p0, p1)
        assert torch.equal(opts[0].state_dict()["basis_rng"], opts[1].state_dict()["basis_rng"])
    assert models[0].calls == models[1].calls == 20
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("coefficient", [8., 16., 32., 64., 128.])
def test_extended_variance_formula(coefficient):
    model = Tiny()
    opt = Capture(model, candidate=candidate(coefficient=coefficient), rank=2)
    opt.step(model, seed=13)
    for h, row, _ in opt.seen.values():
        r, n = h.shape
        assert row["tau_squared"] == row["S"] / (4 * 3 * r * n)
        assert row["rho"] == pytest.approx(coefficient * row["v"], rel=1e-15)


class CountReplay(Capture):
    streams = 0

    @contextmanager
    def noise_stream(self, seed):
        self.streams += 1
        with super().noise_stream(seed) as noise:
            yield noise


def test_energy_has_four_fewer_replays_identical_h_probes_and_ordinary():
    models = [Tiny(), Tiny()]
    opts = [CountReplay(models[0], candidate=candidate(), rank=2),
            CountReplay(models[1], candidate=candidate("energy", 16.), rank=2)]
    before = torch.get_rng_state().clone()
    rows = [o.step(m, seed=47) for o, m in zip(opts, models, strict=True)]
    assert opts[0].streams - opts[1].streams == 4
    for key in ("loss_center", "probe_losses", "directional_coefficients", "attempted_probes"):
        assert rows[0][key] == rows[1][key]
    for name in opts[0].seen:
        assert torch.equal(opts[0].seen[name][0], opts[1].seen[name][0])
        h, row, _ = opts[1].seen[name]
        assert row["rho"] == 16 * row["h_energy"] / min(h.shape)
        assert all(row[key] is None for key in ("S", "tau_squared", "v", "ema"))
    assert rows[1]["exploration_filter"]["replay_seconds"] == 0
    assert rows[1]["exploration_filter"]["S_sum"] is None
    assert torch.equal(models[0].b, models[1].b)
    assert models[0].calls == models[1].calls == 5
    assert torch.equal(before, torch.get_rng_state())


def test_energy_zero_has_exact_zero_output_and_null_ratio():
    model = Tiny()
    opt = Capture(model, candidate=candidate("energy", 4.), rank=2)
    opt.step(lambda: model() * 0, seed=1)
    for _, row, output in opt.seen.values():
        assert row["e"] == row["rho"] == 0
        assert row["rho_over_e"] is None
        assert row["rho_over_e_reason"] == "zero_signal_energy"
        assert torch.count_nonzero(output) == 0


def test_ema_first_second_independent_layers_refresh_and_exact_state_resume():
    full_model, resumed_model = Tiny(), Tiny()
    config = dict(candidate=candidate("ema", 4.), rank=2, refresh_interval=2)
    full = Capture(full_model, **config)
    full.step(full_model, seed=1)
    first = full.ema.copy()
    assert first == {name: rows[1]["v"] for name, rows in full.seen.items()}
    assert first["a"] != first["c"]
    saved = copy.deepcopy(full.state_dict())
    resumed_model.load_state_dict(full_model.state_dict())
    resumed = Capture(resumed_model, **config)
    resumed.load_state_dict(saved)
    for seed in (2, 3, 4):
        prior = full.ema.copy()
        full.step(full_model, seed=seed)
        resumed.step(resumed_model, seed=seed)
        assert full.ema == {n: .9 * prior[n] + .1 * row[1]["v"]
                            for n, row in full.seen.items()}
        assert estimator_fingerprint(full.state_dict()) == estimator_fingerprint(
            resumed.state_dict())
        for p0, p1 in zip(full_model.parameters(), resumed_model.parameters(), strict=True):
            assert torch.equal(p0, p1)
    assert full.basis_generation == 2


def test_ema_solver_failure_does_not_half_commit_and_forbids_reuse(monkeypatch):
    import cs182_project.exploration_optim as module

    model = Tiny()
    opt = Capture(model, candidate=candidate("ema", 4.), rank=2)
    opt.step(model, seed=1)
    before = opt.ema.copy()
    original, calls = module.soft_filter, 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise FloatingPointError("fixture solver failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "soft_filter", fail_second)
    with pytest.raises(ProbeFailure, match="fixture solver failure"):
        opt.step(model, seed=2)
    assert opt.ema == before
    assert opt._pending_ema == {}
    assert opt.poisoned
    with pytest.raises(RuntimeError, match="unsafe|poisoned"):
        opt.state_dict()
    with pytest.raises(RuntimeError, match="unsafe|poisoned"):
        opt.step(model, seed=3)


@pytest.mark.parametrize("corruption", ["name", "negative", "nan", "bool", "missing", "extra"])
def test_ema_corruption_rejected_before_commit(corruption):
    model = Tiny()
    opt = Capture(model, candidate=candidate("ema", 4.), rank=2)
    opt.step(model, seed=1)
    state = opt.state_dict()
    before = estimator_fingerprint(state)
    ema = state["exploration_state"]["ema"]
    if corruption == "name":
        ema["foreign"] = ema.pop("a")
    elif corruption in ("negative", "nan", "bool"):
        ema["a"] = {"negative": -1., "nan": float("nan"), "bool": True}[corruption]
    elif corruption == "missing":
        del state["exploration_state"]
    else:
        state["exploration_state"]["unknown"] = 1
    with pytest.raises(ValueError):
        opt.load_state_dict(state)
    assert estimator_fingerprint(opt.state_dict()) == before


def test_legacy_policy_unchanged_and_foreign_identity_rejected():
    from cs182_project.soft_math import RHO_SETTINGS

    assert RHO_SETTINGS["allowed_c"] == [.25, 1., 4.]
    with pytest.raises(ValueError):
        SoftZOMuon(Tiny(), c=8, rank=2)
    model = Tiny()
    opt = ExplorationZOMuon(model, candidate=candidate(), rank=2)
    with pytest.raises(ValueError):
        ExplorationZOMuon(model, candidate=candidate(), rank=2, matrix_learning_rate=.03)
    foreign = ExplorationZOMuon(model, candidate=candidate("energy", 4), rank=2)
    with pytest.raises(ValueError, match="configuration"):
        foreign.load_state_dict(opt.state_dict())
    assert model.calls == 0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Tiny MPS unavailable")
def test_tiny_mps_energy_resume_rng():
    model = Tiny("mps")
    opt = Capture(model, candidate=candidate("energy", 4.), rank=2)
    before = torch.mps.get_rng_state().clone()
    opt.step(model, seed=3)
    state = copy.deepcopy(opt.state_dict())
    model2 = Tiny("mps")
    model2.load_state_dict(model.state_dict())
    opt2 = Capture(model2, candidate=candidate("energy", 4.), rank=2)
    opt2.load_state_dict(state)
    opt.step(model, seed=4)
    opt2.step(model2, seed=4)
    assert estimator_fingerprint(opt.state_dict()) == estimator_fingerprint(opt2.state_dict())
    for p1, p2 in zip(model.parameters(), model2.parameters(), strict=True):
        assert torch.equal(p1, p2)
    assert torch.equal(before, torch.mps.get_rng_state())


@pytest.mark.parametrize("scale", [2.**-50, .125, 2.**50])
@pytest.mark.parametrize("family", ["variance", "energy", "ema"])
def test_statistic_squared_units_and_filter_scale_invariance(family, scale):
    opts = [ExplorationZOMuon(Tiny(), candidate=candidate(family, 4.), rank=2)
            for _ in range(2)]
    coefficients = [1., -2., 3., 4.]
    estimates = {name: torch.zeros((2, p.shape[1]) if p.ndim == 2 else p.shape)
                 for name, p in opts[0].parameters}
    for i, d in enumerate(coefficients):
        with opts[0].noise_stream(100 + i) as noise:
            for name, z in noise:
                estimates[name].add_(z * d)
    opts[0]._prepare_matrix_filters(estimates, 100, coefficients)
    opts[1]._prepare_matrix_filters({n: h * scale for n, h in estimates.items()}, 100,
                                   [d * scale for d in coefficients])
    for name in list(opts[0]._statistics):
        s0, s1 = opts[0]._statistics[name], opts[1]._statistics[name]
        assert s1["rho"] == pytest.approx(s0["rho"] * scale**2, rel=2e-6)
        assert s1["e"] == pytest.approx(s0["e"] * scale**2, rel=2e-6)
        if family != "energy":
            assert s1["S"] == pytest.approx(s0["S"] * scale**2, rel=2e-6)
        out0 = opts[0]._matrix_filter(name, estimates[name] / 4)
        out1 = opts[1]._matrix_filter(name, estimates[name] * scale / 4)
        assert torch.allclose(out0, out1, atol=2e-6, rtol=2e-6)


def test_ema_original_trainer_validation_and_checkpoint_resume_exact(tmp_path):
    from cs182_project.trainer import Trainer, TrainingSettings

    def make(name):
        model = Tiny()
        opt = ExplorationZOMuon(model, candidate=candidate("ema", 4.), rank=2,
                                refresh_interval=2)
        return Trainer(model, opt, [str(i) for i in range(7)], lambda _: model(),
                       lambda: {"accuracy": .5, "loss": float(model())},
                       TrainingSettings(6, 2, 30, 10, 1, (2, 4)), {"tiny": 1},
                       tmp_path / name, torch.device("cpu"))

    full = make("full")
    full.run()
    resumed = make("resumed")
    resumed.resume(full.output / "update_000002.pt")
    resumed.run(initialize_validation=False, final_validation=False)
    assert estimator_fingerprint(full.estimator.state_dict()) == estimator_fingerprint(
        resumed.estimator.state_dict())
    for p0, p1 in zip(full.model.parameters(), resumed.model.parameters(), strict=True):
        assert torch.equal(p0, p1)
    assert full._training_state() == resumed._training_state()
    # Shared validation protects all optimizer state, including EMA, without a
    # separate exploration-specific validation implementation.
    state = estimator_fingerprint(full.estimator.state_dict())
    full._hook = full.model.register_forward_pre_hook(full._count_call)
    full.validate()
    full._hook.remove()
    assert state == estimator_fingerprint(full.estimator.state_dict())


@pytest.mark.parametrize("setting", CANDIDATES,
                         ids=lambda c: c.key)
def test_all_frozen_candidates_finite_five_calls_and_state_identity(setting):
    model = Tiny()
    opt = ExplorationZOMuon(model, candidate=setting, rank=2)
    row = opt.step(model, seed=106)
    assert model.calls == row["attempted_probes"] == 5
    assert row["matrix_learning_rate"] == setting.matrix_learning_rate
    assert row["vector_learning_rate"] == 1e-7
    assert all(torch.isfinite(p).all() for p in model.parameters())
    target = ExplorationZOMuon(Tiny(), candidate=setting, rank=2)
    target.load_state_dict(opt.state_dict())
    assert estimator_fingerprint(target.state_dict()) == estimator_fingerprint(opt.state_dict())
