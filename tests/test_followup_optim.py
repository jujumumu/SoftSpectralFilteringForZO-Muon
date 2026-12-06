"""Small synthetic CPU/MPS checks only; never construct a language model."""
import copy
import math
from contextlib import contextmanager

import pytest
import torch

from cs182_project.exploration_optim import ExplorationZOMuon
from cs182_project.exploration_policy import Candidate
from cs182_project.followup_optim import (
    EnergyShapeZOMuon,
    energy_shape_rho,
    make_estimator,
)
from cs182_project.followup_policy import (
    BY_KEY,
    FollowupCandidate,
    FollowupSchedule,
    jobs,
    reused,
)
from cs182_project.soft_math import _energy, soft_filter, soft_reference
from cs182_project.trainer import estimator_fingerprint
from cs182_project.zomuon import ZOMuon


class Tiny(torch.nn.Module):
    def __init__(self, device="cpu"):
        super().__init__()
        self.a = torch.nn.Parameter(torch.tensor([[.2, -.1], [.1, .3], [-.2, .1]], device=device))
        self.b = torch.nn.Parameter(torch.tensor([.1, -.2], device=device))
        self.c = torch.nn.Parameter(torch.tensor([[.1, .2], [.4, -.2]], device=device))
        self.calls = 0

    def forward(self):
        self.calls += 1
        return self.a.square().sum() + self.b.square().sum() + (2 * self.c).square().sum()


class CaptureEnergy(EnergyShapeZOMuon):
    streams = 0

    @contextmanager
    def noise_stream(self, seed):
        self.streams += 1
        with super().noise_stream(seed) as stream:
            yield stream

    def _matrix_filter(self, name, h):
        if not hasattr(self, "seen"):
            self.seen = {}
        out = super()._matrix_filter(name, h)
        self.seen[name] = (h.clone(), copy.deepcopy(self._rows[-1]), out.clone())
        return out


class CaptureVariance(ExplorationZOMuon):
    streams = 0

    @contextmanager
    def noise_stream(self, seed):
        self.streams += 1
        with super().noise_stream(seed) as stream:
            yield stream

    def _matrix_filter(self, name, h):
        if not hasattr(self, "seen"):
            self.seen = {}
        out = super()._matrix_filter(name, h)
        self.seen[name] = (h.clone(), copy.deepcopy(self._rows[-1]), out.clone())
        return out


@pytest.mark.parametrize("coefficient", (4, 8, 16))
def test_current_factory_is_accepted_arithmetic_state_refresh_rng(coefficient):
    m0, m1 = Tiny(), Tiny()
    candidate = BY_KEY[f"variance_c{coefficient}"]
    o0 = ExplorationZOMuon(m0, candidate=candidate, rank=2, refresh_interval=2)
    o1 = make_estimator(m1, candidate, rank=2, refresh_interval=2)
    assert type(o1) is ExplorationZOMuon
    rng = torch.get_rng_state().clone()
    for seed in range(3):
        rows = [o.step(m, seed=seed) for o, m in ((o0, m0), (o1, m1))]
        for key in ("loss_center", "probe_losses", "directional_coefficients", "basis_hash"):
            assert rows[0][key] == rows[1][key]
        assert estimator_fingerprint(o0.state_dict()) == estimator_fingerprint(o1.state_dict())
        assert all(torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters(), strict=True))
    assert o0.basis_generation == o1.basis_generation == 2
    assert torch.equal(rng, torch.get_rng_state())


def test_same_h_probes_ordinary_rng_and_no_variance_shadow(monkeypatch):
    m0, m1 = Tiny(), Tiny()
    o0 = CaptureVariance(m0, candidate=BY_KEY["variance_c8"], rank=2)
    o1 = CaptureEnergy(m1, rank=2)
    before = torch.get_rng_state().clone()
    r0 = o0.step(m0, seed=47)

    def forbidden(*args, **kwargs):
        raise AssertionError("Variance replay helper called by shortcut")

    monkeypatch.setattr("cs182_project.exploration_optim.residual_energy", forbidden)
    r1 = o1.step(m1, seed=47)
    assert o0.streams - o1.streams == 4
    for key in ("loss_center", "probe_losses", "directional_coefficients", "attempted_probes"):
        assert r0[key] == r1[key]
    for name in o0.seen:
        assert torch.equal(o0.seen[name][0], o1.seen[name][0])
        h, row, out = o1.seen[name]
        expected_rho = 8 * float(h.double().square().sum()) * (
            math.sqrt(h.shape[0]) + math.sqrt(h.shape[1]))**2 / h.numel()
        assert row["rho"] == pytest.approx(expected_rho, rel=3e-7)
        assert torch.allclose(out.double(), soft_reference(h, row["rho"]), atol=2e-6, rtol=2e-6)
        assert all(row[key] is None for key in ("S", "tau_squared", "v", "ema"))
    telemetry = r1["exploration_filter"]
    assert telemetry["replay_seconds"] == telemetry["variance_seconds"] == 0.
    assert telemetry["S_sum"] is None
    assert telemetry["policy"] == "energy-shape-v1"
    assert m0.calls == m1.calls == 5
    assert torch.equal(m0.b, m1.b)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("shape", [(2, 3), (3, 2), (4, 4)])
@pytest.mark.parametrize("scale", [2.**-100, 1., 2.**100])
def test_scalar_reference_scale_and_solver_extremes(shape, scale):
    h = torch.arange(1, 1 + math.prod(shape), dtype=torch.float32).reshape(shape) / 16
    energy = _energy(h)
    scaled = h * scale
    rho = energy_shape_rho(energy, list(shape))
    rho_scaled = energy_shape_rho(_energy(scaled), list(shape))
    assert rho_scaled == pytest.approx(rho * scale**2, rel=3e-7)
    assert rho == pytest.approx(8 * float(h.double().square().sum()) * (
        math.sqrt(shape[0]) + math.sqrt(shape[1]))**2 / math.prod(shape), rel=3e-7)
    output, _ = soft_filter(scaled, rho_scaled)
    assert torch.allclose(output.double(), soft_reference(scaled, rho_scaled), atol=2e-6, rtol=2e-6)


def test_zero_exact_output_nulls_and_no_floor():
    model = Tiny()
    opt = CaptureEnergy(model, rank=2)
    opt.step(lambda: model() * 0, seed=9)
    for _, stats, output in opt.seen.values():
        assert stats["h_energy"] == stats["rho"] == 0
        assert stats["rho_over_e"] is None
        assert stats["rho_over_e_reason"] == "zero_signal_energy"
        assert torch.count_nonzero(output) == 0
    assert energy_shape_rho(0., [2, 3]) == 0.


def test_scalar_order_avoids_intermediate_overflow_and_refuses_unrepresentable():
    assert energy_shape_rho(1e308, [1000, 1000]) == pytest.approx(3.2e306)
    with pytest.raises(FloatingPointError):
        energy_shape_rho(1e308, [1, 1])
    with pytest.raises(FloatingPointError):
        energy_shape_rho(5e-324, [10**100, 10**100])
    for value in (float("inf"), float("nan"), -1., True):
        with pytest.raises(FloatingPointError):
            energy_shape_rho(value, [2, 3])


def test_versioned_state_resume_and_foreign_policy_rejection():
    m0, m1 = Tiny(), Tiny()
    o0, o1 = EnergyShapeZOMuon(m0, rank=2, refresh_interval=2), EnergyShapeZOMuon(
        m1, rank=2, refresh_interval=2)
    o0.step(m0, seed=1)
    m1.load_state_dict(m0.state_dict())
    o1.load_state_dict(copy.deepcopy(o0.state_dict()))
    for seed in (2, 3, 4):
        o0.step(m0, seed=seed)
        o1.step(m1, seed=seed)
    assert estimator_fingerprint(o0.state_dict()) == estimator_fingerprint(o1.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(m0.parameters(), m1.parameters(), strict=True))
    legacy = ExplorationZOMuon(Tiny(), candidate=BY_KEY["variance_c8"], rank=2)
    for state in (legacy.state_dict(), ZOMuon(Tiny(), rank=2).state_dict()):
        with pytest.raises(ValueError, match="configuration"):
            o1.load_state_dict(state)
    with pytest.raises(ValueError):
        FollowupCandidate(coefficient=4.)
    with pytest.raises(ValueError):
        Candidate("energy_shape_c8", "energy-shape-v1", 8.)


def test_exact_six_jobs_eight_slots_nominal_accounting():
    s = FollowupSchedule()
    assert [j.job_id for j in jobs(s)] == ["variance_c8_seed7", "variance_c4_seed7",
        "variance_c16_seed6", "variance_c16_seed7", "energy_shape_c8_seed6",
        "energy_shape_c8_seed7"]
    assert len({j.job_id for j in (*jobs(s), *reused(s))}) == 8
    n = s.nominal()
    assert (n["training_forwards"], n["updates"], n["validation_passes"],
            n["validation_forwards"]) == (102000, 20400, 105, 3360)
    assert (n["historical_training_forwards"], n["historical_validation_passes"],
            n["combined_training_forwards"], n["combined_validation_passes"],
            n["combined_validation_forwards"]) == (58000, 63, 160000, 168, 5376)
    assert FollowupSchedule(target=40, parent=20, validation=10, recovery=5, pilot=5)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Tiny MPS unavailable")
def test_tiny_mps_shortcut_resume_rng():
    m0, m1 = Tiny("mps"), Tiny("mps")
    o0, o1 = EnergyShapeZOMuon(m0, rank=2), EnergyShapeZOMuon(m1, rank=2)
    before = torch.mps.get_rng_state().clone()
    o0.step(m0, seed=3)
    m1.load_state_dict(m0.state_dict())
    o1.load_state_dict(o0.state_dict())
    o0.step(m0, seed=4)
    o1.step(m1, seed=4)
    assert estimator_fingerprint(o0.state_dict()) == estimator_fingerprint(o1.state_dict())
    assert torch.equal(before, torch.mps.get_rng_state())
