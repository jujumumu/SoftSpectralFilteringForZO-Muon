"""Basis construction and the single production spectral map for ZO-Muon.

Source: OPTML-Group/ZO-Muon, commit 166a8f33d88d54906dad13702a38f31910b5da26,
llm/LowDimTrainer.py:_sample_orthogonal_P and zeropower_via_newtonschulz5.
The production map is the released five-step quintic in FP32. It is an
approximate spectral transform, not an exact polar factor. ``polar_reference``
is a small-matrix CPU float64 diagnostic and is never used for training.
"""

from __future__ import annotations

import torch
from torch import Tensor

FILTER_SETTINGS = {
    "name": "released-quintic-fp32-v1",
    "iterations": 5,
    "coefficients": [3.4445, -4.7750, 2.0315],
    "normalization_floor": 1e-7,
    "dtype": "torch.float32",
}


def _matrix(value: Tensor, *, fp32: bool) -> None:
    if not isinstance(value, Tensor) or value.ndim != 2 or min(value.shape) < 1:
        raise ValueError("Expected a nonempty two-dimensional matrix")
    if not value.is_floating_point() or (fp32 and value.dtype != torch.float32):
        raise TypeError("Production matrix arithmetic requires FP32" if fp32 else
                        "Reference matrix must have a real floating dtype")
    if not bool(torch.isfinite(value).all().item()):
        raise FloatingPointError("Non-finite matrix input")


@torch.no_grad()
def gaussian_qr(matrix: Tensor) -> Tensor:
    """Thin QR with nonnegative R diagonal, in the supplied matrix's device.

    For an m-by-r Gaussian input, returns the source's m-by-r orthonormal
    left basis. A zero diagonal uses sign +1. No scaling or rank clamp occurs.
    Unsupported device operations propagate; there is no implicit fallback.
    """
    _matrix(matrix, fp32=True)
    if matrix.shape[0] < matrix.shape[1]:
        raise ValueError("Basis rank cannot exceed the stored matrix row count")
    q, r = torch.linalg.qr(matrix, mode="reduced")
    diagonal = torch.diagonal(r)
    signs = torch.where(diagonal == 0, torch.ones_like(diagonal), torch.sign(diagonal))
    result = q * signs
    if not bool(torch.isfinite(result).all().item()):
        raise FloatingPointError("Non-finite QR basis")
    return result


@torch.no_grad()
def sample_basis(
    rows: int, rank: int, *, generator: torch.Generator, device: torch.device,
) -> Tensor:
    """Sample using the explicit private generator's device, then transfer.

    A CPU generator explicitly selects CPU FP32 Gaussian sampling and QR,
    followed by transfer to ``device``. This supports an audited CPU QR route
    when the model device lacks QR. Caller owns the independent RNG state and
    records route/timing. CPU and MPS random streams need not be bitwise equal.
    """
    if type(rows) is not int or type(rank) is not int or not 1 <= rank <= rows:
        raise ValueError("Basis requires integer rows >= rank >= 1; no rank clamp")
    matrix = torch.randn(
        rows, rank, dtype=torch.float32, device=generator.device, generator=generator,
    )
    return gaussian_qr(matrix).to(device=device)


@torch.no_grad()
def production_filter(h: Tensor) -> Tensor:
    """Released quintic, preserving source multiplication order in FP32.

    Divide by Frobenius norm + 1e-7, temporarily transpose tall inputs, then
    repeat five times: A=X@X.T; B=-4.7750*A+(2.0315*A)@A;
    X=3.4445*X+B@X. The approved plan normalizes before transposing; the release transposes
    before normalizing. Frobenius norm is mathematically transpose-invariant.
    The explicit ``(c*A)@A`` retains the release's Python expression order.
    """
    _matrix(h, fp32=True)
    transposed = h.shape[0] > h.shape[1]
    norm = h.norm(dim=(-2, -1), keepdim=True)
    if not bool(torch.isfinite(norm).all().item()):
        raise FloatingPointError("Non-finite Frobenius norm in production filter")
    x = h / (norm + 1e-7)
    x = x.mT if transposed else x
    for _ in range(5):
        a = x @ x.mT
        b = -4.7750 * a + (2.0315 * a) @ a
        x = 3.4445 * x + b @ x
    result = x.mT if transposed else x
    if not bool(torch.isfinite(result).all().item()):
        raise FloatingPointError("Non-finite production filter output")
    return result


@torch.no_grad()
def polar_reference(h: Tensor) -> Tensor:
    """Return a zero-preserving partial polar factor on CPU in float64.

    Singular values <= max(m,n)*eps(float64)*s_max are numerical null modes
    and contribute zero. This standard relative rank threshold preserves tiny
    well-conditioned inputs, while zero maps exactly to zero. Rank is judged
    on the supplied values: rounding an exactly rank-deficient mathematical
    matrix to FP32 may introduce small nonzero singular values. This helper is
    for small diagnostic inputs only and does not replace the production map.
    """
    _matrix(h, fp32=False)
    host = h.detach().to(device="cpu", dtype=torch.float64)
    u, singular, vh = torch.linalg.svd(host, full_matrices=False)
    threshold = max(host.shape) * torch.finfo(torch.float64).eps * singular.max()
    active = (singular > threshold).to(torch.float64)
    return (u * active) @ vh
