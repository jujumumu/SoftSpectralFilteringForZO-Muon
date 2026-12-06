"""Independent tiny-model estimator, mutation and replay checks (no OPT)."""

import copy
from contextlib import contextmanager

import pytest
import torch
from torch import nn

from cs182_project.mezo import ProbeFailure
from cs182_project.zomuon import ZOMuon


class Tiny(nn.Module):
    def __init__(self, zero=False):
        super().__init__()
        self.weight = nn.Parameter(
            torch.zeros(3, 2) if zero else torch.tensor([[0.2, -0.1], [0.3, 0.1], [-0.2, 0.4]])
        )
        self.bias = nn.Parameter(torch.zeros(2) if zero else torch.tensor([0.1, -0.2]))
        self.tied = self.weight


def independent_noise(seed, rank=2):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rank, 2, generator=generator), torch.randn(2, generator=generator)


def recurrence(h):
    x = h / (h.norm() + 1e-7)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    for _ in range(5):
        a = x @ x.T
        x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x
    return x.T if transposed else x


def optimizer(model, **kwargs):
    return ZOMuon(model, rank=2, basis_seed=91, **kwargs)


def test_joint_linear_direct_update_ties_orientation_rates_and_rng():
    model = Tiny()
    gradient = torch.tensor([[1.0, -2.0], [3.0, 0.5], [-1.0, 2.0]])
    vector_gradient = torch.tensor([2.0, -3.0])
    snapshots, basis_uses = [], []
    restored = {}
    opt = None

    def observer(phase, seed):
        basis_uses.append((phase, opt.basis_hash))
        if phase == "restored":
            restored.update({n: p.detach().clone() for n, p in opt.parameters})

    opt = optimizer(model, observer=observer, matrix_learning_rate=0.03, vector_learning_rate=1e-4)
    rng = torch.get_rng_state().clone()

    def loss():
        assert not torch.is_grad_enabled()
        assert not model.training
        snapshots.append((model.weight.detach().clone(), model.bias.detach().clone()))
        return (model.weight.double() * gradient).sum() + (
            model.bias.double() * vector_gradient
        ).sum()

    result = opt.step(loss, seed=17)
    assert torch.equal(rng, torch.get_rng_state())
    assert len(opt.parameter_order) == 2
    assert result["attempted_probes"] == opt.calls_per_step == len(snapshots) == 5
    assert result["direction_seeds"] == [17, 18, 19, 20]
    assert len({value for _, value in basis_uses}) == 1
    assert sum(phase == "probe_restored" for phase, _ in basis_uses) == 4
    basis = opt.bases["weight"]
    h, h_bias = torch.zeros(2, 2), torch.zeros(2)
    for i, coefficient in enumerate(result["directional_coefficients"]):
        u, z = independent_noise(17 + i)
        expected_d = (gradient * (basis @ u)).sum() + (vector_gradient * z).sum()
        assert abs(coefficient - expected_d.item()) < 2e-4
        assert torch.allclose(
            snapshots[i + 1][0] - snapshots[0][0], 0.001 * basis @ u, atol=8e-8, rtol=0
        )
        assert torch.allclose(snapshots[i + 1][1] - snapshots[0][1], 0.001 * z, atol=8e-8, rtol=0)
        h += coefficient * u
        h_bias += coefficient * z
    expected_weight = restored["weight"] - 0.03 * basis @ recurrence(h / 4)
    expected_bias = restored["bias"] - 1e-4 * h_bias / 4
    assert torch.allclose(model.weight, expected_weight, atol=3e-8, rtol=0)
    assert torch.allclose(model.bias, expected_bias, atol=2e-8, rtol=0)
    assert all(p.grad is None for p in model.parameters())


def test_quadratic_forward_difference_contains_curvature_not_central_derivative():
    model = Tiny(zero=True)
    opt = optimizer(model, matrix_learning_rate=0, vector_learning_rate=0)

    def quadratic():
        return sum(p.double().square().sum() / 2 for p in model.parameters())

    result = opt.step(quadratic, seed=81)
    assert result["loss_center"] == 0
    for i, coefficient in enumerate(result["directional_coefficients"]):
        u, z = independent_noise(81 + i)
        direction = opt.bases["weight"] @ u
        expected = 0.001 * (direction.double().square().sum() + z.double().square().sum()) / 2
        assert abs(coefficient - expected.item()) < 3e-9
        expected_fp32 = (
            (
                torch.tensor(result["probe_losses"][i], dtype=torch.float32)
                - torch.tensor(result["loss_center"], dtype=torch.float32)
            )
            / 0.001
        ).item()
        assert coefficient == expected_fp32
        assert coefficient > 0  # The true derivative at zero is zero.
    # Forward/inverse in FP32 can leave tiny cancellation roundoff even at zero.
    assert max(p.abs().max().item() for p in model.parameters()) <= 4e-9


def test_zero_loss_zero_update_and_every_inverse_restores_full_tiny_parameters():
    model = Tiny()
    original = {n: p.detach().clone() for n, p in model.named_parameters()}
    drifts = []

    def observe(phase, seed):
        if phase in ("probe_restored", "restored", "updated"):
            drifts.append(
                max((p - original[n]).abs().max().item() for n, p in model.named_parameters())
            )

    result = optimizer(model, observer=observe).step(lambda: 1.0, seed=999_999_999)
    assert result["directional_coefficients"] == [0] * 4
    assert max(drifts) <= 4 * torch.finfo(torch.float32).eps
    assert len(drifts) == 6


def test_noise_replay_is_private_and_reduced_shapes():
    opt = optimizer(Tiny())
    rng = torch.get_rng_state().clone()
    with opt.noise_stream(456) as stream:
        first = list(stream)
    with opt.noise_stream(456) as stream:
        second = list(stream)
    assert [tuple(z.shape) for _, z in first] == [(2, 2), (2,)]
    assert all(torch.equal(a, b) for (_, a), (_, b) in zip(first, second, strict=True))
    assert torch.equal(rng, torch.get_rng_state())
    with opt.noise_stream(457) as stream:
        assert not torch.equal(first[0][1], next(stream)[1])


@pytest.mark.parametrize("boundary", [0, 2, 3])
def test_cached_basis_checkpoint_before_and_after_refresh_replays(boundary):
    model = Tiny()
    opt = optimizer(model, refresh_interval=2)
    results = []
    for step in range(boundary):
        results.append(opt.step(lambda: model.weight.double().square().sum(), seed=step))
    state = copy.deepcopy(opt.state_dict())
    clone = Tiny()
    clone.load_state_dict(model.state_dict())
    resumed = optimizer(clone, refresh_interval=2)
    resumed.load_state_dict(state)
    for step in range(boundary, 5):
        a = opt.step(lambda: model.weight.double().square().sum(), seed=step)
        b = resumed.step(lambda: clone.weight.double().square().sum(), seed=step)
        results.append(a)
        assert a["basis_hash"] == b["basis_hash"]
        assert a["probe_losses"] == b["probe_losses"]
        assert a["directional_coefficients"] == b["directional_coefficients"]
        assert all(
            torch.equal(p, q) for p, q in zip(model.parameters(), clone.parameters(), strict=True)
        )
        assert all(torch.equal(p, resumed.bases[n]) for n, p in opt.bases.items())
    assert [i + 1 for i, r in enumerate(results) if r["basis_refreshed"]] == [1, 3, 5]
    assert results[0]["basis_hash"] == results[1]["basis_hash"]
    assert results[1]["basis_hash"] != results[2]["basis_hash"]
    assert torch.equal(opt.state_dict()["basis_rng"], resumed.state_dict()["basis_rng"])


@pytest.mark.parametrize("bad_call", [1, 2, 4, 5])
def test_nonfinite_and_failed_calls_poison_and_forbid_checkpoint(bad_call):
    model = Tiny()
    opt = optimizer(model)
    initial = copy.deepcopy(opt.state_dict())
    weights = copy.deepcopy(model.state_dict())
    calls = 0

    def loss():
        nonlocal calls
        calls += 1
        if calls == bad_call:
            return float("nan")
        return 1.0

    with pytest.raises(ProbeFailure) as info:
        opt.step(loss, seed=3)
    assert info.value.attempted_probes == calls == bad_call
    assert info.value.restoration_attempted == (bad_call > 1)
    assert info.value.restoration_completed == (bad_call > 1)
    assert not info.value.restoration_reliable
    with pytest.raises(RuntimeError, match="poisoned"):
        opt.step(lambda: 1.0, seed=4)
    with pytest.raises(RuntimeError, match="poisoned"):
        opt.state_dict()
    model.load_state_dict(weights)
    opt.load_state_dict(initial)
    opt.step(lambda: 1.0, seed=4)


def test_partial_perturbation_failure_never_claims_rollback(monkeypatch):
    model = Tiny()
    opt = optimizer(model)
    original_stream = opt.noise_stream

    @contextmanager
    def broken_stream(seed):
        with original_stream(seed) as stream:

            def values():
                yield next(stream)
                raise RuntimeError("injected after first mutation")

            yield values()

    monkeypatch.setattr(opt, "noise_stream", broken_stream)
    with pytest.raises(ProbeFailure) as info:
        opt.step(lambda: 1.0, seed=3)
    assert info.value.attempted_probes == 1
    assert not info.value.restoration_attempted
    assert opt.poisoned


def test_partial_update_failure_poisoned_after_all_probes(monkeypatch):
    opt = optimizer(Tiny())

    def fail(*args):
        opt.parameters[0][1].data.add_(1)
        raise RuntimeError("partial update")

    monkeypatch.setattr(opt, "_apply_update", fail)
    with pytest.raises(ProbeFailure) as info:
        opt.step(lambda: 1.0, seed=3)
    assert info.value.attempted_probes == 5
    assert opt.poisoned
    assert opt.completed_updates == 0


def test_nonfinite_update_arithmetic_is_poisoned():
    model = Tiny()
    opt = optimizer(model, matrix_learning_rate=1e300)
    calls = 0

    def loss():
        nonlocal calls
        calls += 1
        return float(calls)

    with pytest.raises(ProbeFailure):
        opt.step(loss, seed=3)
    assert opt.poisoned
    assert calls == 5


@pytest.mark.parametrize("corruption", ["rank", "algorithm", "counter", "basis", "hash", "rng"])
def test_checkpoint_rejects_incompatible_or_corrupt_state_without_commit(corruption):
    opt = optimizer(Tiny())
    opt.step(lambda: 1.0, seed=2)
    state = copy.deepcopy(opt.state_dict())
    if corruption == "rank":
        state["rank"] = 1
    elif corruption == "algorithm":
        state["algorithm"] = "mezo"
    elif corruption == "counter":
        state["basis_generation"] = 2
    elif corruption == "basis":
        state["bases"]["weight"].zero_()
    elif corruption == "hash":
        state["basis_hash"] = "wrong"
    else:
        state["basis_rng"] = torch.zeros(3, dtype=torch.uint8)
    fresh = optimizer(Tiny())
    with pytest.raises((ValueError, RuntimeError)):
        fresh.load_state_dict(state)
    assert fresh.completed_updates == 0
    assert not fresh.bases


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rank": 4},
        {"rank": 0},
        {"q": 0},
        {"epsilon": 0},
        {"matrix_learning_rate": float("inf")},
        {"basis_device": "cuda"},
    ],
)
def test_invalid_configuration_fails_before_any_model_work(kwargs):
    with pytest.raises(ValueError):
        ZOMuon(Tiny(), **({"rank": 2} | kwargs))


def test_parameter_identity_change_rejected_before_calls():
    model = Tiny()
    opt = optimizer(model)
    model.bias = nn.Parameter(model.bias.detach().clone())
    with pytest.raises(RuntimeError, match="identity/order"):
        opt.step(lambda: pytest.fail("must not call"), seed=1)
    assert not opt.poisoned


@pytest.mark.parametrize("value", [-1, 1_000_000_000, 1.5])
def test_invalid_base_seed_rejected_before_mutation(value):
    opt = optimizer(Tiny())
    with pytest.raises(ValueError):
        opt.step(lambda: pytest.fail("must not call"), seed=value)
    assert not opt.poisoned
    assert not opt.bases


def test_production_refresh_exactly_before_update_101_and_unchanged_rng_at_validation():
    model = Tiny()
    opt = optimizer(model)
    rows = [opt.step(lambda: 1.0, seed=i) for i in range(101)]
    assert [i + 1 for i, row in enumerate(rows) if row["basis_refreshed"]] == [1, 101]
    assert len({row["basis_hash"] for row in rows[:100]}) == 1
    assert rows[100]["basis_hash"] != rows[99]["basis_hash"]
    assert opt.completed_updates == 101
    assert opt.basis_generation == 2


def test_observer_failure_requires_recovery_even_before_center():
    def fail(phase, seed):
        raise RuntimeError("observer failure")

    opt = optimizer(Tiny(), observer=fail)
    with pytest.raises(ProbeFailure) as info:
        opt.step(lambda: pytest.fail("center must not execute"), seed=4)
    assert info.value.attempted_probes == 0
    assert opt.poisoned
    with pytest.raises(RuntimeError):
        opt.state_dict()


def test_parameter_shape_change_rejected_before_calls():
    model = Tiny()
    opt = optimizer(model)
    model.weight.data = model.weight.data.reshape(2, 3)
    with pytest.raises(RuntimeError, match="shape changed"):
        opt.step(lambda: pytest.fail("must not call"), seed=1)
    assert not opt.poisoned
