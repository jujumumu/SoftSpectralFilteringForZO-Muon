"""Versioned direction variance and guarded FP32 coupled Newton--Schulz.

The variance rule is this project's candidate, not a published noise theorem.
The SVD helper is a small CPU64 reference and is never a production fallback.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import Tensor

from .zomuon_math import _matrix

RHO_SETTINGS = {
    "name": "direction-sample-variance-v1",
    "normalization": "S/[q*(q-1)*r*n]",
    "spectral_multiplier": "c*(sqrt(r)+sqrt(n))**2",
    "allowed_c": [0.25, 1.0, 4.0],
    "residual_dtype": "torch.float32",
    "energy_reduction": "max-scaled FP32 norm; Python float64 squares/sum",
    "zero_h": "exact zero output before solver divisions",
    "rho_floor": None,
}
SOLVER_SETTINGS = {
    "name": "coupled-ns-fp32-v1",
    "max_iterations": 50,
    "inverse_residual_tolerance": 1e-4,
    "roundoff_amplification_limit": 1e-3,
    "dtype": "torch.float32",
    "scaling": "common exact power-of-two normalization of H and rho",
    "zero_rho_rule": "partial polar; certify active rows, refuse unresolved null modes",
    "failure": "raise; no damping floor, SVD fallback or iteration extension",
}


def _energy(value: Tensor, *, owned: bool = False) -> float:
    """Avoid FP32 squaring overflow/underflow; preserve nonnegative summands."""
    maximum = value.abs().max().item()
    if not math.isfinite(maximum):
        raise FloatingPointError("Non-finite residual/estimate")
    if maximum == 0:
        return 0.0
    normalized = value.div_(maximum) if owned else value / maximum
    norm = torch.linalg.vector_norm(normalized).item()
    energy = (maximum * norm) ** 2
    if not math.isfinite(energy) or energy == 0:
        raise FloatingPointError("Residual energy overflow/underflow")
    return energy


@torch.no_grad()
def residual_energy(contribution: Tensor, h: Tensor) -> float:
    """One streamed FP32 centered contribution; never subtract large energies."""
    _matrix(h, fp32=True)
    if contribution.shape != h.shape or contribution.device != h.device:
        raise ValueError("Contribution must have estimate shape/device")
    _matrix(contribution, fp32=True)
    return _energy(contribution - h, owned=True)


@torch.no_grad()
def variance_from_energy(h: Tensor, energy: float, *, q: int, c: float) -> dict:
    """Normalize S into entry variance of the average, then heuristic rho."""
    _matrix(h, fp32=True)
    if type(q) is not int or q <= 1:
        raise ValueError("Direction sample variance requires integer q > 1")
    if c not in (0.25, 1.0, 4.0) or isinstance(c, bool):
        raise ValueError("c must be one of 0.25, 1, 4")
    if not math.isfinite(energy) or energy < 0:
        raise FloatingPointError("S must be finite and nonnegative")
    r, n = h.shape
    tau = energy / (q * (q - 1) * r * n)
    rho = c * tau * (math.sqrt(r) + math.sqrt(n)) ** 2
    if not all(math.isfinite(value) and value >= 0 for value in (tau, rho)):
        raise FloatingPointError("Non-finite variance/rho")
    if energy > 0 and (tau == 0 or rho == 0):
        raise FloatingPointError("Variance/rho underflow")
    h_squared = _energy(h)
    return {
        "shape": [r, n], "q": q, "c": float(c), "S": energy,
        "tau_squared": tau, "rho": rho, "h_norm": math.sqrt(h_squared),
        "rho_relative_mean_squared_singular": (
            rho / (h_squared / min(r, n)) if h_squared else None
        ),
        "zero_h": h_squared == 0,
    }


@torch.no_grad()
def direction_variance(h: Tensor, contributions: Iterable[Tensor], *, q: int, c: float) -> dict:
    """Convenience wrapper; production can aggregate one q-wide noise replay."""
    energies = []  # q scalar values, no retained matrix contributions
    for value in contributions:
        if len(energies) >= q:
            raise ValueError("More contributions than q")
        energies.append(residual_energy(value, h))
    if len(energies) != q:
        raise ValueError("Contribution count differs from q")
    return variance_from_energy(h, math.fsum(energies), q=q, c=c)


@torch.no_grad()
def soft_reference(h: Tensor, rho: float) -> Tensor:
    """Small CPU64 SVD reference; rho=0 uses max(shape)*eps64*smax rank cutoff."""
    _matrix(h, fp32=False)
    if not math.isfinite(rho) or rho < 0:
        raise ValueError("rho must be finite and nonnegative")
    host = h.detach().cpu().double()
    u, singular, vh = torch.linalg.svd(host, full_matrices=False)
    if rho:
        # hypot avoids overflow/underflow of sigma**2 in the reference too.
        factors = singular / torch.hypot(singular, torch.full_like(singular, math.sqrt(rho)))
    else:
        threshold = max(host.shape) * torch.finfo(torch.float64).eps * singular.max()
        factors = (singular > threshold).double()
    return (u * factors) @ vh


@torch.no_grad()
def soft_filter(h: Tensor, rho: float, *, max_iterations: int = 50) -> tuple[Tensor, dict]:
    """Coupled NS, recomputed inverse residual and amplification guard.

    With exact arithmetic, residual ||I-Z(A/a)Z||_F bounds whitening error
    on the checked subspace. FP32 residuals are *not* a universal accuracy
    certificate for the original Gram: the additional epsilon*||A/a||_F*
    ||Z||_F**2 guard rejects highly amplified roundoff. Accuracy is measured
    independently over the documented test range; unresolved cases fail.
    Exact zero rows can be excluded from the residual at rho=0, preserving
    their zero product. Generic rotated rank deficiency may be refused.
    """
    _matrix(h, fp32=True)
    if not math.isfinite(rho) or rho < 0:
        raise ValueError("rho must be finite and nonnegative")
    if type(max_iterations) is not int or not 1 <= max_iterations <= 50:
        raise ValueError("max_iterations must be an integer in [1,50]")
    maximum = h.abs().max().item()
    if maximum == 0:
        return torch.zeros_like(h), {
            "solver_iterations": 0, "solver_status": "zero_h", "inverse_residual": 0.0,
            "roundoff_amplification": 0.0, "filtered_norm": 0.0, "scaling_exponent": 0,
        }
    # ldexp uses exact binary scale factors, avoiding H@H.T overflow/underflow.
    exponent = math.frexp(max(maximum, math.sqrt(rho)))[1]
    normalized = torch.ldexp(h, torch.tensor(-exponent, device=h.device))
    normalized_rho = math.ldexp(rho, -2 * exponent)
    if not bool(torch.isfinite(normalized).all().item()) or bool(
        ((h != 0) & (normalized == 0)).any().item()
    ):
        raise FloatingPointError("H loses nonzero entries under solver normalization")
    rho32 = torch.tensor(normalized_rho, dtype=torch.float32, device=h.device)
    if rho > 0 and (rho32.item() == 0 or not math.isfinite(rho32.item())):
        raise FloatingPointError("Positive damping not representable after normalization")
    gram = normalized @ normalized.mT
    identity = torch.eye(h.shape[0], dtype=torch.float32, device=h.device)
    a_matrix = gram + rho32 * identity
    a = torch.linalg.vector_norm(a_matrix)
    if not bool(torch.isfinite(a).item()) or a.item() == 0:
        raise FloatingPointError("Invalid normalized Gram norm")
    y_initial = a_matrix / a
    y, z = y_initial.clone(), identity.clone()
    active = (normalized != 0).any(dim=1) if rho == 0 else torch.ones(
        h.shape[0], dtype=torch.bool, device=h.device
    )
    active_identity = identity[active][:, active]
    residual = amplification = float("inf")
    for iteration in range(1, max_iterations + 1):
        t = (3 * identity - z @ y) * 0.5
        y, z = y @ t, t @ z  # same old Y,Z for both expressions
        if not bool(torch.isfinite(y).all().item() and torch.isfinite(z).all().item()):
            raise FloatingPointError("Coupled NS non-finite iterates")
        active_z = z[active][:, active]
        active_a = y_initial[active][:, active]
        check = active_z @ active_a @ active_z - active_identity
        residual = torch.linalg.vector_norm(check).item()
        amplification = (
            torch.finfo(torch.float32).eps * torch.linalg.vector_norm(active_a).item()
            * torch.linalg.vector_norm(active_z).item() ** 2
        )
        if residual <= SOLVER_SETTINGS["inverse_residual_tolerance"]:
            if amplification > SOLVER_SETTINGS["roundoff_amplification_limit"]:
                raise FloatingPointError(
                    f"Coupled NS roundoff amplification {amplification:.6g} exceeds limit"
                )
            output = (z @ normalized) / torch.sqrt(a)
            if not bool(torch.isfinite(output).all().item()):
                raise FloatingPointError("Non-finite coupled NS output")
            return output, {
                "solver_iterations": iteration, "solver_status": "inverse_residual",
                "inverse_residual": residual, "roundoff_amplification": amplification,
                "filtered_norm": math.sqrt(_energy(output)), "scaling_exponent": exponent,
            }
    raise FloatingPointError(
        f"Coupled NS nonconvergence at cap {max_iterations}: inverse residual={residual:.6g}, "
        f"roundoff amplification={amplification:.6g}; unresolved conditioning/nullspace"
    )
