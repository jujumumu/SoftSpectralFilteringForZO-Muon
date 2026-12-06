"""Versioned replay-free scalar policy over the accepted ZOMuon training loop."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict

import torch

from .exploration_optim import ExplorationZOMuon
from .exploration_policy import Candidate
from .followup_policy import FollowupCandidate
from .runtime import synchronize
from .soft_math import SOLVER_SETTINGS, _energy, soft_filter
from .zomuon import ZOMuon

ENERGY_SHAPE_SETTINGS = {
    "name": "energy-shape-v1",
    "rho": "E * (c * ((sqrt(r)+sqrt(n))**2/(r*n)))",
    "energy": "accepted max-scaled FP32 norm; Python float64 square",
    "H": "accepted FP32 sum(d_i*U_i) then div_(q)",
    "allowed_c": [8.0], "variance_replay": False, "rho_floor": None,
    "zero": "exact zero H -> zero rho and exact zero output",
    "solver": SOLVER_SETTINGS,
}


def energy_shape_rho(energy: float, shape: tuple[int, int] | list[int], c: float = 8.) -> float:
    """Frozen multiplication order; no calibration, floor or relative-zero hack."""
    if isinstance(c, bool) or c != 8.:
        raise ValueError("energy-shape-v1 permits c8 only")
    if (len(shape) != 2 or any(type(v) is not int or v <= 0 for v in shape)):
        raise ValueError("Reduced shape must contain two positive dimensions")
    if isinstance(energy, bool) or not math.isfinite(energy) or energy < 0:
        raise FloatingPointError("Energy must be finite and nonnegative")
    r, n = shape
    factor = c * ((math.sqrt(r) + math.sqrt(n)) ** 2 / (r * n))
    rho = energy * factor
    if not math.isfinite(rho) or rho < 0 or (energy > 0 and rho == 0):
        raise FloatingPointError("Energy-shape rho overflow/underflow")
    return rho


class EnergyShapeZOMuon(ZOMuon):
    algorithm = "followup-energy-shape-zomuon-v1"

    def __init__(self, model, *, candidate: FollowupCandidate | None = None, **kwargs):
        candidate = candidate or FollowupCandidate()
        if not isinstance(candidate, FollowupCandidate):
            raise TypeError("Expected a validated FollowupCandidate")
        if "matrix_learning_rate" in kwargs:
            raise ValueError("Candidate owns matrix learning rate")
        super().__init__(model, matrix_learning_rate=candidate.matrix_learning_rate, **kwargs)
        if self.q <= 1:
            raise ValueError("Follow-up requires q > 1")
        self.candidate = candidate
        self._statistics, self._rows = {}, []
        self._statistic_seconds = self._solver_seconds = 0.
        self._ordinary_displacement_squared = 0.

    def _configuration(self):
        return {**super()._configuration(), "filter": copy.deepcopy(ENERGY_SHAPE_SETTINGS),
                "candidate": asdict(self.candidate)}

    @torch.no_grad()
    def _prepare_matrix_filters(self, estimates, seed, coefficients):
        # Intentionally NO noise_stream/residual_energy calls here, even for logs.
        self._statistics, self._rows = {}, []
        self._solver_seconds = self._ordinary_displacement_squared = 0.
        synchronize(self.device)
        start = time.perf_counter()
        for name, p in self.parameters:
            h = estimates[name] / self.q
            energy = _energy(h)
            if p.ndim != 2:
                self._ordinary_displacement_squared += energy * self.vector_learning_rate**2
                continue
            rho = energy_shape_rho(energy, list(h.shape), self.candidate.coefficient)
            e = energy / min(h.shape)
            if energy and e == 0:
                raise FloatingPointError("Signal energy underflow")
            ratio, reason = (rho / e, None) if e else (None, "zero_signal_energy")
            if ratio is not None and not math.isfinite(ratio):
                ratio, reason = None, "ratio_overflow"
            self._statistics[name] = {
                "shape": list(h.shape), "q": self.q, "c": self.candidate.coefficient,
                "h_energy": energy, "h_norm": math.sqrt(energy), "zero_h": energy == 0,
                "S": None, "tau_squared": None, "v": None, "ema": None,
                "variance_status": "not_computed_energy_shape_v1", "rho": rho,
                "e": e, "rho_over_e": ratio, "rho_over_e_reason": reason,
                "rho_relative_mean_squared_singular": ratio,
            }
        synchronize(self.device)
        self._statistic_seconds = time.perf_counter() - start

    @torch.no_grad()
    def _matrix_filter(self, name, h):
        stats = self._statistics.pop(name)
        synchronize(self.device)
        start = time.perf_counter()
        try:
            output, solver = soft_filter(h, stats["rho"])
        except (FloatingPointError, ValueError) as error:
            raise FloatingPointError(
                f"energy-shape-v1 filter failed for {name}, shape={tuple(h.shape)}, "
                f"rho={stats['rho']}: {error}") from error
        synchronize(self.device)
        elapsed = time.perf_counter() - start
        self._solver_seconds += elapsed
        self._rows.append({"name": name, **stats, **solver, "solver_seconds": elapsed})
        return output

    def step(self, loss_fn, *, seed):
        result = super().step(loss_fn, seed=seed)
        rows = self._rows
        norm = math.sqrt(sum(row["filtered_norm"]**2 for row in rows))
        result["exploration_filter"] = {
            "policy": "energy-shape-v1", "candidate": asdict(self.candidate),
            "matrices": len(rows), "replay_seconds": 0.,
            "statistic_seconds": self._statistic_seconds,
            "variance_seconds": 0., "variance_status": "not_computed_energy_shape_v1",
            "solver_seconds": self._solver_seconds,
            "diagnostic_seconds": self._statistic_seconds + self._solver_seconds,
            "h_energy_sum": sum(row["h_energy"] for row in rows),
            "e_min": min((r["e"] for r in rows), default=0.),
            "e_max": max((r["e"] for r in rows), default=0.),
            "v_min": None, "v_max": None, "ema_min": None, "ema_max": None,
            "rho_min": min((r["rho"] for r in rows), default=0.),
            "rho_max": max((r["rho"] for r in rows), default=0.),
            "rho_over_e_max": max((r["rho_over_e"] for r in rows
                                    if r["rho_over_e"] is not None), default=None),
            "S_sum": None, "filtered_matrix_norm": norm,
            "matrix_displacement_norm_basis_isometry_estimate": self.matrix_learning_rate * norm,
            "displacement_norm_note": "eta*||O|| using approximate basis isometry; no extra lift",
            "ordinary_displacement_norm": math.sqrt(self._ordinary_displacement_squared),
            "solver_iterations_max": max((r["solver_iterations"] for r in rows), default=0),
            "inverse_residual_max": max((r["inverse_residual"] for r in rows), default=0.),
            "roundoff_amplification_max": max(
                (r["roundoff_amplification"] for r in rows), default=0.),
            "solver_status_counts": {s: sum(r["solver_status"] == s for r in rows)
                                     for s in sorted({r["solver_status"] for r in rows})},
            "details": rows[:8] if self.completed_updates == 1
            or self.completed_updates % 10 == 0 else [],
            "detail_policy": "first 8 matrices on successful updates 1 and multiples of 10",
        }
        self._rows = []
        return result


def make_estimator(model, candidate, **kwargs):
    """Current-rule paths are the accepted class, with its original state schema."""
    if isinstance(candidate, Candidate):
        if candidate.family != "variance" or candidate.coefficient not in (4., 8., 16.):
            raise ValueError("Unapproved current-rule follow-up candidate")
        return ExplorationZOMuon(model, candidate=candidate, **kwargs)
    if isinstance(candidate, FollowupCandidate):
        return EnergyShapeZOMuon(model, candidate=candidate, **kwargs)
    raise TypeError("Expected a validated follow-up candidate")
