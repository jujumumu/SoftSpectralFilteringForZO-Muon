"""Independent sample-variance, spectral, scale and failure evidence (no models)."""

import math

import pytest
import torch

from cs182_project.soft_math import (
    direction_variance,
    residual_energy,
    soft_filter,
    soft_reference,
    variance_from_energy,
)


@pytest.mark.parametrize("q", [2, 4])
@pytest.mark.parametrize("kind", ["random", "equal", "zero", "opposing", "near", "mixed"])
def test_variance_matches_independently_stacked_cpu64(q, kind):
    generator = torch.Generator().manual_seed(912)
    x = torch.randn(q, 3, 7, generator=generator)
    if kind == "equal":
        x[:] = x[0].clone()
    elif kind == "zero":
        x.zero_()
    elif kind == "opposing":
        x[1::2] = -x[::2]
    elif kind == "near":
        x = 1000 + x * 0.001
    elif kind == "mixed":
        x[0] *= 1e15
        x[-1] *= 1e-15
    h = x.sum(dim=0) / q
    result = direction_variance(h, iter(x), q=q, c=1)
    # Match stored FP32 contributions/H, then evaluate independent CPU64 sum.
    expected_s = (x.double() - h.double()).square().sum().item()
    assert result["S"] == pytest.approx(expected_s, rel=4e-7, abs=1e-20)
    assert result["tau_squared"] == pytest.approx(expected_s / (q * (q - 1) * 21), rel=4e-7)
    assert result["rho"] == pytest.approx(
        expected_s / (q * (q - 1) * 21) * (math.sqrt(3) + math.sqrt(7)) ** 2, rel=4e-7
    )
    assert result["S"] >= 0
    if kind == "opposing":
        assert result["zero_h"] and result["rho_relative_mean_squared_singular"] is None


def test_scalar_hand_denominators_and_actual_second_dimension():
    contributions = [torch.tensor([[1.]]), torch.tensor([[3.]])]
    row = direction_variance(torch.tensor([[2.]]), contributions, q=2, c=0.25)
    assert row["S"] == 2 and row["tau_squared"] == 1 and row["rho"] == 1
    row = direction_variance(torch.tensor([[2., 2., 2.]]),
                             [x.repeat(1, 3) for x in contributions], q=2, c=4)
    assert row["S"] == pytest.approx(6, rel=2e-7)
    assert row["tau_squared"] == pytest.approx(1, rel=2e-7)
    assert row["rho"] == pytest.approx(4 * (1 + math.sqrt(3)) ** 2, rel=2e-7)


@pytest.mark.parametrize("q", [0, 1, -1, 2.0, True])
def test_q_one_has_no_fallback(q):
    with pytest.raises(ValueError):
        variance_from_energy(torch.ones(1, 1), 2, q=q, c=1)


@pytest.mark.parametrize("c", [-1, 0, 0.5, float("nan"), float("inf"), True])
def test_disallowed_c(c):
    with pytest.raises(ValueError):
        variance_from_energy(torch.ones(1, 1), 2, q=4, c=c)


def test_count_and_nonfinite_rejections():
    h = torch.ones(2, 3)
    for count in (1, 3):
        with pytest.raises(ValueError):
            direction_variance(h, [h] * count, q=2, c=1)
    for energy in (-1, float("inf"), float("nan")):
        with pytest.raises(FloatingPointError):
            variance_from_energy(h, energy, q=4, c=1)
    with pytest.raises(FloatingPointError):
        residual_energy(torch.full_like(h, float("inf")), h)
    with pytest.raises(ValueError):
        residual_energy(torch.ones(3, 2), h)


@pytest.mark.parametrize("alpha", [1e-20, 1e-10, 0.25, 16., 1e10, 1e20, -0.5, -1e15])
@pytest.mark.parametrize("c", [0.25, 1, 4])
def test_adaptive_scale_law_and_sign(alpha, c):
    x = torch.randn(4, 4, 9, generator=torch.Generator().manual_seed(391))
    h = x.sum(dim=0) / 4
    baseline = direction_variance(h, x, q=4, c=c)
    out, _ = soft_filter(h, baseline["rho"])
    scaled_x = x * alpha
    scaled_h = h * alpha
    scaled = direction_variance(scaled_h, scaled_x, q=4, c=c)
    assert scaled["rho"] == pytest.approx(baseline["rho"] * alpha**2, rel=4e-7)
    actual, _ = soft_filter(scaled_h, scaled["rho"])
    torch.testing.assert_close(actual, out * math.copysign(1, alpha), atol=2e-6, rtol=2e-5)


def test_known_average_variance_statistical_bound():
    # Predeclared 2% relative bound. 6000 independent trials x 6 entries x (q-1)
    # df gives standard error sqrt(2/108000)=.00431, so bound is >4.6 SE.
    q, trials, sigma = 4, 6000, 3.
    x = sigma * torch.randn(trials, q, 2, 3, generator=torch.Generator().manual_seed(5581))
    deviations = x.double() - x.double().mean(dim=1, keepdim=True)
    tau = deviations.square().sum(dim=(1, 2, 3)) / (q * (q - 1) * 6)
    known = sigma**2 / q
    assert abs(tau.mean().item() / known - 1) <= 0.02
    # Verify the production estimator itself on independent subset trials.
    measured = [direction_variance(v.sum(dim=0) / q, v, q=q, c=1)["tau_squared"]
                for v in x[:100]]
    torch.testing.assert_close(torch.tensor(measured).double(), tau[:100], atol=5e-7, rtol=5e-7)


@pytest.mark.parametrize("shape", [(4, 11), (11, 4), (4, 4), (1, 5), (5, 1), (64, 129)])
@pytest.mark.parametrize("c", [0.25, 1, 4])
def test_adaptive_solver_independent_svd(shape, c):
    x = torch.randn((4, *shape), generator=torch.Generator().manual_seed(9281))
    h = x.sum(dim=0) / 4
    row = direction_variance(h, x, q=4, c=c)
    original = h.clone()
    actual, info = soft_filter(h, row["rho"])
    reference = soft_reference(h, row["rho"])
    error = torch.linalg.vector_norm(actual.double() - reference) / reference.norm()
    assert error <= 1e-3
    assert info["solver_iterations"] <= 50
    assert info["inverse_residual"] <= 1e-4
    assert torch.equal(h, original)


@pytest.mark.parametrize("rho", [0, 1e-5, 0.1, 1e5])
@pytest.mark.parametrize("scale", [1e-30, 1, 1e30])
def test_analytic_diagonal_spectra_and_extreme_representable_scales(rho, scale):
    h = torch.diag(torch.tensor([1., 0.5, 0.1])) * scale
    actual, _ = soft_filter(h, rho * scale**2)
    target = torch.diag(1 / torch.sqrt(1 + rho / torch.tensor([1., 0.5, 0.1]).double()**2))
    torch.testing.assert_close(actual.double(), target, atol=1e-5, rtol=1e-3)


@pytest.mark.parametrize("rho", [0, 0.1, 1e20])
def test_zero_and_structural_nulls(rho):
    zero, info = soft_filter(torch.zeros(4, 8), rho)
    assert torch.count_nonzero(zero) == 0 and info["solver_iterations"] == 0
    h = torch.tensor([[1., 2., 3.], [0., 0., 0.]])
    actual, _ = soft_filter(h, rho)
    torch.testing.assert_close(actual.double(), soft_reference(h, rho), atol=1e-5, rtol=1e-3)
    assert torch.count_nonzero(actual[1]) == 0


def test_rotated_rank_deficiency_and_weak_unresolved_damping_fail_safely():
    # No full inverse exists; nonzero rows hide the null mode from structural
    # zero-row checks. This production version explicitly refuses this case.
    rank_deficient = torch.tensor([[1., 2., 3.], [2., 4., 6.]])
    with pytest.raises(FloatingPointError, match="nonconvergence|amplification|non-finite"):
        soft_filter(rank_deficient, 0)
    with pytest.raises(FloatingPointError, match="nonconvergence|amplification|non-finite"):
        soft_filter(rank_deficient, 1e-12)
    actual, _ = soft_filter(rank_deficient, 0.5)
    torch.testing.assert_close(actual.double(), soft_reference(rank_deficient, 0.5),
                               atol=2e-5, rtol=1e-3)
    with pytest.raises(FloatingPointError, match="amplification|nonconvergence"):
        soft_filter(torch.diag(torch.tensor([1., 1e-5])), 0)


def test_explicit_cap_and_nonfinite_failures():
    with pytest.raises(FloatingPointError, match="nonconvergence at cap 1"):
        soft_filter(torch.diag(torch.tensor([1., 0.5])), 0.1, max_iterations=1)
    for cap in (0, 51, 1.5, True):
        with pytest.raises(ValueError):
            soft_filter(torch.ones(1, 1), 1, max_iterations=cap)
    for rho in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            soft_filter(torch.ones(1, 1), rho)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        soft_filter(torch.tensor([[float("nan")]]), 1)
    with pytest.raises(FloatingPointError, match="not representable"):
        soft_filter(torch.ones(2, 2), 1e-100)


def test_controlled_signal_noise_spectrum_attenuation_illustration():
    # Analytic diagonal illustrates the map only: actual ZO noise is correlated.
    h = torch.diag(torch.tensor([10., 1., 0.1]))
    actual, _ = soft_filter(h, 1)
    attenuation = actual.diag().double() / h.diag().double()
    assert attenuation[0] < attenuation[1] < attenuation[2]
    assert actual.diag()[0] > actual.diag()[1] > actual.diag()[2]
    torch.testing.assert_close(actual.double(), soft_reference(h, 1), atol=2e-5, rtol=1e-3)


@pytest.mark.parametrize(("scale", "rho"), [(1e-30, 1e-40), (1., 1e20), (1e-10, 1e-4)])
def test_tiny_nonzero_output_uses_reference_scaled_absolute_tolerance(scale, rho):
    h = torch.tensor([[1., .2, -.3], [.1, .5, .7]]) * scale
    actual, _ = soft_filter(h, rho)
    reference = soft_reference(h, rho)
    # An absolute tolerance proportional to the reference scale cannot silently
    # accept a zero result for a small but resolvable output.
    error = (actual.cpu().double() - reference).norm().item()
    target_scale = reference.norm().item()
    assert target_scale > 0
    assert error <= 1e-3 * target_scale + torch.finfo(torch.float32).tiny
