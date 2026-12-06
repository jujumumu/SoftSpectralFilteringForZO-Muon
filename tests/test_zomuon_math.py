"""Independent numerical checks for source basis and approximate quintic."""

import pytest
import torch

from cs182_project.zomuon_math import (
    gaussian_qr,
    polar_reference,
    production_filter,
    sample_basis,
)


def test_basis_orthogonality_replay_and_rng_isolation():
    external = torch.get_rng_state().clone()
    generator = torch.Generator().manual_seed(314159)
    state = generator.get_state().clone()
    p = sample_basis(129, 17, generator=generator, device=torch.device("cpu"))
    assert p.shape == (129, 17)
    # FP32 QR orthogonality accumulates at most a few ULPs for these dimensions.
    torch.testing.assert_close(p.T @ p, torch.eye(17), atol=1e-6, rtol=0)
    generator.set_state(state)
    replay = sample_basis(129, 17, generator=generator, device=torch.device("cpu"))
    assert torch.equal(p, replay)
    assert torch.equal(external, torch.get_rng_state())
    next_p = sample_basis(129, 17, generator=generator, device=torch.device("cpu"))
    assert not torch.equal(p, next_p)


def test_qr_sign_convention_and_zero_diagonal():
    matrix = torch.tensor([[-3., 1.], [0., -2.], [0., 0.]])
    p = gaussian_qr(matrix)
    r = p.T @ matrix
    assert bool((torch.diagonal(r) > 0).all())
    torch.testing.assert_close(p @ r, matrix)
    # A zero column makes the corresponding R diagonal exactly zero; sign +1
    # must keep an orthonormal column rather than multiply it by zero.
    zero_column = gaussian_qr(torch.tensor([[1., 0.], [0., 0.], [0., 0.]]))
    torch.testing.assert_close(zero_column.T @ zero_column, torch.eye(2))


@pytest.mark.parametrize("rows,rank", [(3, 4), (0, 1), (5, 0), (5, -1), (5, 1.5)])
def test_basis_rejects_invalid_rank_without_clamping(rows, rank):
    with pytest.raises(ValueError):
        sample_basis(rows, rank, generator=torch.Generator(), device=torch.device("cpu"))


def independent_spectral_recurrence(h):
    # Float64 SVD diagonalizes the polynomial independently of matrix product
    # implementation/orientation; allowance below covers FP32 product roundoff.
    host = h.double()
    u, s, vh = torch.linalg.svd(host, full_matrices=False)
    s = s / (torch.linalg.vector_norm(host) + 1e-7)
    for _ in range(5):
        s = 3.4445 * s - 4.7750 * s**3 + 2.0315 * s**5
    return (u * s) @ vh


@pytest.mark.parametrize("shape", [(3, 8), (8, 3), (4, 4), (1, 7), (7, 1)])
def test_production_matches_independent_scalar_spectral_recurrence(shape):
    h = torch.randn(shape, generator=torch.Generator().manual_seed(82))
    result = production_filter(h)
    assert result.shape == h.shape and result.dtype == torch.float32
    torch.testing.assert_close(result.double(), independent_spectral_recurrence(h),
                               atol=8e-6, rtol=8e-6)
    assert torch.equal(h, torch.randn(shape, generator=torch.Generator().manual_seed(82)))


def test_exact_release_matrix_expression_order():
    h = torch.randn(4, 9, generator=torch.Generator().manual_seed(912))
    x = h / (h.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(5):
        a = x @ x.mT
        b = -4.7750 * a + 2.0315 * a @ a
        x = 3.4445 * x + b @ x
    assert torch.equal(production_filter(h), x)


@pytest.mark.parametrize("h", [
    torch.zeros(3, 5),
    torch.eye(3) * 1e-20,
    torch.diag(torch.tensor([1., 0., 0.])),
    torch.diag(torch.tensor([1., 1e-5, 1e-10])),
    torch.tensor([[1., 2., 3.], [2., 4., 6.]]),
])
def test_edge_filters_are_finite_and_approximation_is_measured(h):
    production = production_filter(h)
    reference = polar_reference(h)
    assert bool(torch.isfinite(production).all())
    assert bool(torch.isfinite(reference).all())
    discrepancy = torch.linalg.vector_norm(production.double() - reference).item()
    assert discrepancy >= 0
    torch.testing.assert_close(production.double(), independent_spectral_recurrence(h),
                               atol=8e-6, rtol=8e-6)
    if not bool(h.any()):
        assert torch.count_nonzero(production) == torch.count_nonzero(reference) == 0
    elif h.abs().max() < 1e-15:
        assert discrepancy > 1  # Source floor attenuates tiny inputs.


def test_partial_polar_zeroes_null_modes_and_preserves_tiny_nonzero_modes():
    h = torch.diag(torch.tensor([3., 0., 0.], dtype=torch.float64))
    expected = torch.diag(torch.tensor([1., 0., 0.], dtype=torch.float64))
    torch.testing.assert_close(polar_reference(h), expected, atol=0, rtol=0)
    tiny = torch.eye(3, dtype=torch.float64) * 1e-100
    torch.testing.assert_close(polar_reference(tiny), torch.eye(3, dtype=torch.float64))
    below_threshold = torch.diag(torch.tensor([1., 1e-20], dtype=torch.float64))
    torch.testing.assert_close(polar_reference(below_threshold),
                               torch.diag(torch.tensor([1., 0.], dtype=torch.float64)))


def test_quintic_is_not_exact_polar_and_no_extra_iterations_are_added():
    # One normalized singular value gives f(1)=.7010 on the first iteration.
    assert abs(3.4445 - 4.7750 + 2.0315 - .7010) < 1e-12
    value = torch.ones(1, 1)
    result = production_filter(value)
    torch.testing.assert_close(result.double(), independent_spectral_recurrence(value),
                               atol=5e-6, rtol=0)
    assert (result.double() - polar_reference(value)).abs().item() > .1


@pytest.mark.parametrize("function", [gaussian_qr, production_filter, polar_reference])
@pytest.mark.parametrize("invalid", [torch.tensor([[float("nan")]]),
                                    torch.tensor([[float("inf")]])])
def test_nonfinite_inputs_rejected(function, invalid):
    with pytest.raises(FloatingPointError):
        function(invalid)


@pytest.mark.parametrize("invalid", [torch.zeros(3), torch.zeros(0, 2), torch.zeros(2, 0)])
def test_invalid_matrix_shape_rejected(invalid):
    for function in (gaussian_qr, production_filter, polar_reference):
        with pytest.raises(ValueError):
            function(invalid)


def test_production_rejects_non_fp32_and_overflowed_norm():
    for function in (gaussian_qr, production_filter):
        with pytest.raises(TypeError):
            function(torch.ones(2, 2, dtype=torch.float64))
    with pytest.raises(FloatingPointError, match="Frobenius norm"):
        production_filter(torch.full((2, 2), torch.finfo(torch.float32).max))
