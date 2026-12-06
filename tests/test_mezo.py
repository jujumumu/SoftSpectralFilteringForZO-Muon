"""Analytic and direct arithmetic references for full-space MeZO."""

import math

import pytest
import torch
from torch import nn

from cs182_project.mezo import MeZO, ProbeFailure


class Quadratic(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.7, -1.2, 2.5]))
        self.bias = nn.Parameter(torch.tensor([0.25]))

    def loss(self):
        # Analytic target gradient [2*.7, 3*(-1.2), 4*2.5, .25].
        return 0.5 * (self.weight.square() * torch.tensor([2., 3., 4.])).sum() + (
            0.5 * self.bias.square().sum()
        )


def direction(optimizer, seed):
    # Full concatenation is intentionally limited to tiny test references.
    with optimizer.noise_stream(seed) as noise:
        return torch.cat([z.reshape(-1) for _, z in noise])


def flattened(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def test_quadratic_derivative_probe_positions_and_update_direct_reference():
    model = Quadratic()
    optimizer = MeZO(model, epsilon=0.001, learning_rate=0.03)
    start = flattened(model).clone()
    z = direction(optimizer, 123)
    gradient = torch.tensor([1.4, -3.6, 10., .25])
    probes = []

    def loss():
        assert not torch.is_grad_enabled()
        assert not model.training
        probes.append(flattened(model).clone())
        return model.loss()

    result = optimizer.step(loss, seed=123)
    # Per-addition FP32 rounding: at this scale, <= 2 ulps near largest value.
    torch.testing.assert_close(probes[0], start + .001 * z, atol=3e-7, rtol=0)
    torch.testing.assert_close(probes[1], start - .001 * z, atol=3e-7, rtol=0)
    assert result["directional_derivative"] == pytest.approx(
        float(gradient @ z), abs=0.0015, rel=0
    )
    expected = start + .001 * z
    expected = expected - .002 * z
    expected = expected + .001 * z
    expected = expected - .03 * result["directional_derivative"] * z
    torch.testing.assert_close(flattened(model), expected, atol=3e-7, rtol=0)
    assert result["attempted_probes"] == 2
    assert all(p.grad is None for p in model.parameters())


def test_replay_deterministic_rng_isolation_and_zero_directional_difference():
    model = Quadratic()
    optimizer = MeZO(model)
    torch.manual_seed(345)
    before_rng = torch.get_rng_state().clone()
    z = direction(optimizer, 42)
    assert torch.equal(z, direction(optimizer, 42))
    assert not torch.equal(z, direction(optimizer, 43))
    assert torch.equal(before_rng, torch.get_rng_state())
    start = flattened(model).clone()
    result = optimizer.step(lambda: 2., seed=42)
    assert result["directional_derivative"] == result["update_scale"] == 0
    # Restoration can drift despite a zero intended update.
    assert float((flattened(model) - start).abs().max()) <= 2.5e-7
    assert torch.equal(before_rng, torch.get_rng_state())


def test_tied_parameters_updated_once_and_frozen_flag_does_not_exclude_weights():
    model = nn.Module()
    model.embedding = nn.Embedding(4, 3)
    model.head = nn.Linear(3, 4, bias=False)
    model.head.weight = model.embedding.weight
    model.embedding.weight.requires_grad_(False)
    optimizer = MeZO(model, learning_rate=.01)
    assert len(optimizer.parameter_order) == 1
    before = model.embedding.weight.detach().clone()
    z = direction(optimizer, 22).reshape_as(before)
    result = optimizer.step(lambda: model.embedding.weight.square().sum(), seed=22)
    expected = before + .001 * z
    expected = expected - .002 * z
    expected = expected + .001 * z
    expected = expected - .01 * result["directional_derivative"] * z
    torch.testing.assert_close(model.embedding.weight, expected, atol=5e-7, rtol=0)
    assert model.head.weight is model.embedding.weight


@pytest.mark.parametrize("failed_probe", [1, 2])
@pytest.mark.parametrize("kind", ["nan", "inf", "exception", "vector"])
def test_bad_probes_abort_and_poison_even_after_algebraic_restoration(failed_probe, kind):
    model = Quadratic()
    optimizer = MeZO(model)
    before = flattened(model).clone()
    calls = 0

    def loss():
        nonlocal calls
        calls += 1
        if calls != failed_probe:
            return model.loss()
        if kind == "exception":
            raise RuntimeError("injected forward failure")
        if kind == "vector":
            return torch.ones(2)
        return float(kind)

    with pytest.raises(ProbeFailure, match="reload a safe") as caught:
        optimizer.step(loss, seed=125)
    assert calls == caught.value.attempted_probes == failed_probe
    assert caught.value.recovery_required
    assert caught.value.restoration_attempted and caught.value.restoration_completed
    assert not caught.value.restoration_reliable
    assert float((flattened(model) - before).abs().max()) <= 2.5e-7
    with pytest.raises(RuntimeError, match="poisoned"):
        optimizer.step(model.loss, seed=126)
    with pytest.raises(RuntimeError, match="unsafe/poisoned"):
        optimizer.state_dict()


def test_mutation_failure_does_not_attempt_unreliable_whole_model_inverse(monkeypatch):
    model = Quadratic()
    optimizer = MeZO(model)
    original = optimizer.noise_stream
    calls = 0

    from contextlib import contextmanager

    @contextmanager
    def broken_noise(seed):
        nonlocal calls
        calls += 1
        if calls == 1:  # Initial validation in step.
            with original(seed) as stream:
                yield stream
            return

        def tensors():
            yield "weight", torch.ones_like(model.weight)
            raise RuntimeError("injected noise generation failure")
        yield tensors()

    monkeypatch.setattr(optimizer, "noise_stream", broken_noise)
    with pytest.raises(ProbeFailure) as caught:
        optimizer.step(model.loss, seed=1)
    assert caught.value.attempted_probes == 0
    assert not caught.value.restoration_attempted
    assert optimizer.poisoned


def test_parameter_identity_settings_and_seed_guards():
    model = Quadratic()
    optimizer = MeZO(model)
    state = optimizer.state_dict()
    optimizer.load_state_dict(state)
    state["epsilon"] *= 2
    with pytest.raises(ValueError, match="do not match"):
        optimizer.load_state_dict(state)
    for seed in [-1, 1_000_000_000, True, 1.5]:
        with pytest.raises(ValueError, match="seed"):
            optimizer.step(model.loss, seed=seed)
    model.bias = nn.Parameter(model.bias.detach().clone())
    with pytest.raises(RuntimeError, match="identity/order"):
        optimizer.step(model.loss, seed=2)
    with pytest.raises(ValueError, match="FP32"):
        MeZO(Quadratic().double())
    with pytest.raises(ValueError, match="positive"):
        MeZO(Quadratic(), epsilon=0.)


def test_gaussian_estimator_expectation_small_statistically_declared_check():
    optimizer = MeZO(Quadratic())
    g = torch.tensor([1.4, -3.6, 10., .25], dtype=torch.float64)
    samples = torch.stack([direction(optimizer, seed).double() for seed in range(2048)])
    estimates = (samples @ g)[:, None] * samples
    mean = estimates.mean(0)
    # For Gaussian z, Var[(g.z)z_j] = ||g||² + g_j². With four
    # coordinates, a simultaneous 5-standard-error threshold is conservative;
    # it catches norm/dimension factors without asserting one direction == g.
    standard_error = ((g.square().sum() + g.square()) / len(samples)).sqrt()
    assert torch.all((mean - g).abs() < 5 * standard_error)
    assert math.isfinite(float(mean.norm()))


def test_observer_order_and_sampled_restoration_update_reference():
    model = Quadratic()
    observed = []

    def observer(phase, seed):
        assert not torch.is_grad_enabled()
        observed.append((phase, seed, flattened(model).clone()))

    optimizer = MeZO(model, learning_rate=.01, observer=observer)
    start = flattened(model).clone()
    z = direction(optimizer, 125)
    result = optimizer.step(model.loss, seed=125)
    assert [(phase, seed) for phase, seed, _ in observed] == [
        ("before", 125), ("restored", 125), ("updated", 125)
    ]
    assert torch.equal(observed[0][2], start)
    restored = start + .001 * z
    restored = restored - .002 * z
    restored = restored + .001 * z
    torch.testing.assert_close(observed[1][2], restored, atol=3e-7, rtol=0)
    expected = observed[1][2] - .01 * result["directional_derivative"] * z
    torch.testing.assert_close(observed[2][2], expected, atol=3e-7, rtol=0)


@pytest.mark.parametrize("failed_phase, probes", [("before", 0), ("restored", 2), ("updated", 2)])
def test_observer_failure_aborts_and_poison(failed_phase, probes):
    model = Quadratic()

    def observer(phase, seed):
        if phase == failed_phase:
            raise RuntimeError("injected observer failure")

    optimizer = MeZO(model, observer=observer)
    with pytest.raises(ProbeFailure, match="observer failure") as caught:
        optimizer.step(model.loss, seed=1)
    assert caught.value.attempted_probes == probes
    assert optimizer.poisoned
    with pytest.raises(RuntimeError, match="unsafe/poisoned"):
        optimizer.state_dict()


def test_finite_coefficient_with_fp32_overflow_cannot_create_safe_boundary():
    model = nn.Linear(128, 1, bias=False)
    observed = []
    optimizer = MeZO(model, learning_rate=1., observer=lambda phase, _: observed.append(phase))
    losses = iter([3e35, -3e35])
    # The coefficient is finite and FP32-representable, but some |z| > 2
    # yield nonfinite weights. A scalar-only finite test would miss this.
    assert math.isfinite((3e35 - -3e35) / .002)
    with pytest.raises(ProbeFailure, match="Non-finite updated parameters") as caught:
        optimizer.step(lambda: next(losses), seed=1)
    assert caught.value.attempted_probes == 2
    assert observed == ["before", "restored"]
    assert optimizer.poisoned
    assert not torch.isfinite(model.weight).all()
    with pytest.raises(RuntimeError, match="unsafe/poisoned"):
        optimizer.state_dict()
