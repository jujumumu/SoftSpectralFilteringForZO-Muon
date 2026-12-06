"""Versioned exploratory damping over the accepted estimator and guarded solver.

Only statistic/filter hooks change. In particular this module has no model-call,
perturbation, basis-refresh, lifting, or training-loop implementation of its own.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict
from typing import Any

import torch

from .exploration_policy import Candidate
from .runtime import synchronize
from .soft_math import SOLVER_SETTINGS, _energy, residual_energy, soft_filter, variance_from_energy
from .zomuon import ZOMuon

EXPLORATION_FILTER = {
    "name": "exploration-damping-v1",
    "variance": "S/[q*(q-1)*r*n]*(sqrt(r)+sqrt(n))**2",
    "energy": "scaled_energy(H)/min(r,n)",
    "ema": "first v; then 0.9*m+0.1*v in Python float64; per-matrix",
    "H": "baseline FP32 sum(d_i*U_i) then div_(q)",
    "residual": "accepted FP32 centered replay including vector draws",
    "energy_replay": False,
    "rho_floor": None,
    "solver": SOLVER_SETTINGS,
}


class ExplorationZOMuon(ZOMuon):
    """Experimental families with pending EMA committed after an entire update."""

    algorithm = "exploration-zomuon-v1"

    def __init__(self, model, *, candidate: Candidate, **kwargs):
        if not isinstance(candidate, Candidate):
            raise TypeError("candidate must be a validated Candidate")
        if "matrix_learning_rate" in kwargs:
            raise ValueError("Candidate owns matrix_learning_rate")
        super().__init__(model, matrix_learning_rate=candidate.matrix_learning_rate, **kwargs)
        if self.q <= 1:
            raise ValueError("Exploratory variance requires q > 1")
        self.candidate = candidate
        self.ema: dict[str, float] = {}
        self._pending_ema: dict[str, float] = {}
        self._statistics: dict[str, dict] = {}
        self._rows: list[dict] = []
        self._replay_seconds = self._statistic_seconds = self._solver_seconds = 0.0
        self._ordinary_displacement_squared = 0.0

    def _configuration(self) -> dict[str, Any]:
        return {
            **super()._configuration(),
            "filter": copy.deepcopy(EXPLORATION_FILTER),
            "candidate": asdict(self.candidate),
        }

    @torch.no_grad()
    def _prepare_matrix_filters(self, estimates, seed, coefficients):
        self._rows = []
        self._pending_ema = {}
        self._statistics = {}
        self._solver_seconds = self._replay_seconds = 0.0
        family, coefficient = self.candidate.family, self.candidate.coefficient
        matrices = {name for name, p in self.parameters if p.ndim == 2}
        energies = dict.fromkeys(matrices, 0.0)
        if family != "energy":
            synchronize(self.device)
            start = time.perf_counter()
            # Same q traversals and addition order as accepted SoftZOMuon.
            # Vector draws must be consumed even though their variance is unused.
            for i, d in enumerate(coefficients):
                with self.noise_stream(seed + i) as noise:
                    for name, z in noise:
                        if name in energies:
                            energies[name] += residual_energy(z * d, estimates[name] / self.q)
                        del z
            synchronize(self.device)
            self._replay_seconds = time.perf_counter() - start
        synchronize(self.device)
        start = time.perf_counter()
        self._ordinary_displacement_squared = 0.0
        for name, p in self.parameters:
            h = estimates[name] / self.q
            h_energy = _energy(h)
            if p.ndim != 2:
                self._ordinary_displacement_squared += h_energy * self.vector_learning_rate**2
                continue
            e = h_energy / min(h.shape)
            if h_energy and e == 0:
                raise FloatingPointError("Signal energy underflow")
            if family == "energy":
                stats = {
                    "shape": list(h.shape), "q": self.q, "h_norm": math.sqrt(h_energy),
                    "zero_h": h_energy == 0, "S": None, "tau_squared": None,
                    "v": None, "ema": None, "rho": coefficient * e,
                    "variance_status": "not_computed_energy_family",
                }
            else:
                # Preserve legacy c arithmetic exactly (c*tau*edge, not
                # reassociated c*(tau*edge)) for the accepted coefficients.
                legacy_c = coefficient if family != "ema" and coefficient in (.25, 1., 4.) else 1.
                base = variance_from_energy(h, energies[name], q=self.q, c=legacy_c)
                r, n = h.shape
                edge = (math.sqrt(r) + math.sqrt(n))**2
                v = base["tau_squared"] * edge
                if family == "ema":
                    m = v if name not in self.ema else .9 * self.ema[name] + .1 * v
                    self._pending_ema[name] = m
                    rho = coefficient * m
                elif coefficient in (.25, 1.0, 4.0):
                    rho = base["rho"]
                else:
                    rho = coefficient * base["tau_squared"] * edge
                stats = {**base, "c": coefficient, "v": v,
                         "ema": self._pending_ema.get(name), "rho": rho,
                         "variance_status": "computed_centered_replay"}
            rho = stats["rho"]
            if not math.isfinite(rho) or rho < 0:
                raise FloatingPointError("Nonfinite exploratory rho")
            scale = e if family == "energy" else (
                stats["ema"] if family == "ema" else stats["v"])
            if scale and rho == 0:
                raise FloatingPointError("Positive exploratory rho underflow")
            ratio = rho / e if e else None
            ratio_reason = "zero_signal_energy" if not e else None
            if ratio is not None and not math.isfinite(ratio):
                ratio, ratio_reason = None, "ratio_overflow"
            stats.update(
                h_energy=h_energy, e=e, rho_over_e=ratio,
                rho_over_e_reason=ratio_reason,
                rho_relative_mean_squared_singular=ratio,
            )
            self._statistics[name] = stats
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
                f"Exploration filter failed for {name}, shape={tuple(h.shape)}, "
                f"rho={stats['rho']}, v={stats['v']}, e={stats['e']}: {error}"
            ) from error
        synchronize(self.device)
        elapsed = time.perf_counter() - start
        self._solver_seconds += elapsed
        self._rows.append({"name": name, **stats, **solver, "solver_seconds": elapsed})
        return output

    def step(self, loss_fn, *, seed: int) -> dict[str, Any]:
        try:
            result = super().step(loss_fn, seed=seed)
            rows = self._rows
            telemetry = {
                "policy": EXPLORATION_FILTER["name"], "candidate": asdict(self.candidate),
                "matrices": len(rows), "replay_seconds": self._replay_seconds,
                "statistic_seconds": self._statistic_seconds,
                "variance_seconds": self._replay_seconds + self._statistic_seconds,
                "solver_seconds": self._solver_seconds,
                "diagnostic_seconds": (self._replay_seconds + self._statistic_seconds
                                       + self._solver_seconds),
                "h_energy_sum": sum(row["h_energy"] for row in rows),
                "e_min": min((row["e"] for row in rows), default=0.0),
                "e_max": max((row["e"] for row in rows), default=0.0),
                "v_min": min((row["v"] for row in rows if row["v"] is not None),
                             default=None),
                "v_max": max((row["v"] for row in rows if row["v"] is not None),
                             default=None),
                "ema_min": min((row["ema"] for row in rows if row["ema"] is not None),
                               default=None),
                "ema_max": max((row["ema"] for row in rows if row["ema"] is not None),
                               default=None),
                "rho_min": min((row["rho"] for row in rows), default=0.0),
                "rho_max": max((row["rho"] for row in rows), default=0.0),
                "rho_over_e_max": max((row["rho_over_e"] for row in rows
                                       if row["rho_over_e"] is not None), default=None),
                "S_sum": (None if self.candidate.family == "energy"
                          else sum(row["S"] for row in rows)),
                "filtered_matrix_norm": math.sqrt(sum(row["filtered_norm"]**2 for row in rows)),
                "matrix_displacement_norm_basis_isometry_estimate": (
                    self.matrix_learning_rate
                    * math.sqrt(sum(row["filtered_norm"]**2 for row in rows))),
                "displacement_norm_note": (
                    "eta*||O|| using approximate basis isometry; no extra lift"),
                "ordinary_displacement_norm": math.sqrt(self._ordinary_displacement_squared),
                "solver_iterations_max": max((row["solver_iterations"] for row in rows), default=0),
                "inverse_residual_max": max((row["inverse_residual"] for row in rows), default=0.0),
                "roundoff_amplification_max": max(
                    (row["roundoff_amplification"] for row in rows), default=0.0),
                "solver_status_counts": {status: sum(row["solver_status"] == status for row in rows)
                                         for status in sorted({r["solver_status"] for r in rows})},
                "details": rows[:8] if self.completed_updates == 1
                or self.completed_updates % 10 == 0 else [],
                "detail_policy": "first 8 matrices on successful updates 1 and multiples of 10",
            }
        except BaseException:
            self._pending_ema = {}
            self.poisoned = True
            raise
        self.ema.update(self._pending_ema)
        self._pending_ema = {}
        self._rows = []
        result["exploration_filter"] = telemetry
        return result

    def state_dict(self):
        return {**super().state_dict(),
                "exploration_state": {"schema": 1, "ema": self.ema.copy()}}

    def load_state_dict(self, state):
        if not isinstance(state, dict) or "exploration_state" not in state:
            raise ValueError("Missing exploratory optimizer state")
        extra = state["exploration_state"]
        if (not isinstance(extra, dict) or set(extra) != {"schema", "ema"}
            or type(extra["schema"]) is not int or extra["schema"] != 1):
            raise ValueError("Invalid exploratory state schema")
        ema = extra["ema"]
        expected_names = ({n for n, p in self.parameters if p.ndim == 2}
                          if self.candidate.family == "ema" and state.get("completed_updates", 0)
                          else set())
        if (not isinstance(ema, dict) or set(ema) != expected_names
            or any(type(v) is not float or not math.isfinite(v) or v < 0 for v in ema.values())):
            raise ValueError("Invalid per-matrix EMA state")
        base = {key: value for key, value in state.items() if key != "exploration_state"}
        super().load_state_dict(base)
        self.ema = ema.copy()
        self._pending_ema = {}
        self._statistics, self._rows = {}, []
