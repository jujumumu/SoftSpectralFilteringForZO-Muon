"""Approved sample-variance damping over the unchanged common-P estimator.

Only reduced-matrix statistics/filtering differ from ZOMuon. No model invocation
occurs here; the extra direction replay preserves unique parameter draw order.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import torch
from torch import Tensor

from .runtime import synchronize
from .soft_math import (
    RHO_SETTINGS,
    SOLVER_SETTINGS,
    residual_energy,
    soft_filter,
    variance_from_energy,
)
from .zomuon import ZOMuon


class SoftZOMuon(ZOMuon):
    algorithm = "soft-zomuon-direction-sample-variance-v1"

    def __init__(self, model, *, c: float = 1.0, **kwargs):
        if isinstance(c, bool) or c not in (0.25, 1.0, 4.0):
            raise ValueError("c must be one of 0.25, 1, 4")
        super().__init__(model, **kwargs)
        if self.q <= 1:
            raise ValueError("Direction sample variance requires q > 1")
        self.c = float(c)
        self._statistics: dict[str, dict[str, Any]] = {}
        self._filter_rows: list[dict[str, Any]] = []
        self._variance_seconds = 0.0
        self._solver_seconds = 0.0

    def _configuration(self) -> dict[str, Any]:
        config = super()._configuration()
        config["filter"] = {
            "rho": copy.deepcopy(RHO_SETTINGS),
            "solver": copy.deepcopy(SOLVER_SETTINGS),
            "c": self.c,
            "q": self.q,
            "shape": "stored reduced (rank, parameter.shape[1])",
            "H": "baseline FP32 sum(d_i*U_i) then div_(q)",
            "contribution": "FP32 d_i*U_i; FP32 centered residual; scaled scalar energy",
            "zero": "zero H gives exactly zero output before solver divisions",
        }
        return config

    @torch.no_grad()
    def _prepare_matrix_filters(self, estimates, seed, coefficients):
        synchronize(self.device)
        start = time.perf_counter()
        energy = {name: 0.0 for name, p in self.parameters if p.ndim == 2}
        # Exactly q extra traversals, not q traversals per matrix. Vector draws
        # are consumed so subsequent matrix noise matches baseline replay.
        for i, coefficient in enumerate(coefficients):
            with self.noise_stream(seed + i) as noise:
                for name, z in noise:
                    if name in energy:
                        energy[name] += residual_energy(z * coefficient, estimates[name] / self.q)
                    del z
        self._statistics = {
            name: variance_from_energy(estimates[name] / self.q, value, q=self.q, c=self.c)
            for name, value in energy.items()
        }
        self._filter_rows = []
        self._solver_seconds = 0.0
        synchronize(self.device)
        self._variance_seconds = time.perf_counter() - start

    @torch.no_grad()
    def _matrix_filter(self, name: str, h: Tensor) -> Tensor:
        stats = self._statistics.pop(name)
        synchronize(self.device)
        start = time.perf_counter()
        try:
            output, solver = soft_filter(h, stats["rho"])
        except (FloatingPointError, ValueError) as error:
            raise FloatingPointError(
                f"Soft filter failed for {name} shape={tuple(h.shape)}, "
                f"H_norm={stats['h_norm']:.8g}, S={stats['S']:.8g}, "
                f"rho={stats['rho']:.8g}: {error}"
            ) from error
        synchronize(self.device)
        elapsed = time.perf_counter() - start
        self._solver_seconds += elapsed
        self._filter_rows.append({"name": name, "shape": list(h.shape), **stats, **solver,
                                  "solver_seconds": elapsed})
        return output

    def step(self, loss_fn, *, seed: int) -> dict[str, Any]:
        result = super().step(loss_fn, seed=seed)
        rows = self._filter_rows
        # Compact aggregates every step, at most eight layer records initially
        # and every ten updates. The bound is independent of model size/run length.
        result["soft_filter"] = {
            "formula": RHO_SETTINGS,
            "c": self.c,
            "matrices": len(rows),
            "variance_seconds": self._variance_seconds,
            "solver_seconds": self._solver_seconds,
            "diagnostic_seconds": self._variance_seconds + self._solver_seconds,
            "rho_min": min((row["rho"] for row in rows), default=0.0),
            "rho_max": max((row["rho"] for row in rows), default=0.0),
            "h_norm_sum": sum(row["h_norm"] for row in rows),
            "S_sum": sum(row["S"] for row in rows),
            "tau_squared_min": min((row["tau_squared"] for row in rows), default=0.0),
            "tau_squared_max": max((row["tau_squared"] for row in rows), default=0.0),
            "rho_relative_mean_squared_singular_max": max(
                (row["rho_relative_mean_squared_singular"] for row in rows
                 if row["rho_relative_mean_squared_singular"] is not None), default=None
            ),
            "filtered_norm_sum": sum(row["filtered_norm"] for row in rows),
            "solver_iterations_max": max((row["solver_iterations"] for row in rows), default=0),
            "inverse_residual_max": max((row["inverse_residual"] for row in rows), default=0.0),
            "roundoff_amplification_max": max(
                (row["roundoff_amplification"] for row in rows), default=0.0
            ),
            "solver_status_counts": {
                status: sum(row["solver_status"] == status for row in rows)
                for status in sorted({row["solver_status"] for row in rows})
            },
            "details": rows[:8] if self.completed_updates == 1 or self.completed_updates % 10 == 0
            else [],
            "detail_policy": "first 8 stored matrices on updates 1 and multiples of 10",
        }
        self._filter_rows = []
        return result
