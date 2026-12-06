"""Release-policy ZO-Muon reconstruction with one common cached left basis.

Source: OPTML-Group/ZO-Muon, commit 166a8f33d88d54906dad13702a38f31910b5da26,
llm/LowDimTrainer.py:526-716. Local adaptations: fixed common-P refresh semantics,
FP32 arithmetic, independent RNG streams, seeded noise replay and failure poisoning.
Algebraic inverse perturbations do not promise FP32 bitwise rollback.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import Tensor, nn

from .mezo import MeZO, ProbeFailure
from .runtime import synchronize
from .zomuon_math import production_filter, sample_basis


class ZOMuon:
    """Joint forward differences in a fixed rank-r left subspace, no autograd.

    Direction i uses seed+i and draws reduced matrices/vector noise in unique
    named-parameter order. The four noise sets are regenerated for estimation;
    only one accumulated reduced estimate per parameter is retained. Basis RNG
    never draws from the direction or data streams. CPU/MPS RNG bits may differ.
    """

    algorithm = "zomuon-forward-common-p-v1"

    def __init__(
        self,
        model: nn.Module,
        *,
        epsilon: float = 0.001,
        matrix_learning_rate: float = 0.01,
        vector_learning_rate: float = 1e-7,
        rank: int = 64,
        q: int = 4,
        refresh_interval: int = 100,
        basis_seed: int = 2_000_003,
        basis_device: str = "cpu",
        observer: Callable[[str, int], None] | None = None,
    ) -> None:
        for name, value in (
            ("epsilon", epsilon),
            ("matrix_learning_rate", matrix_learning_rate),
            ("vector_learning_rate", vector_learning_rate),
        ):
            if not math.isfinite(value) or value < 0 or (name == "epsilon" and value == 0):
                requirement = "positive" if name == "epsilon" else "nonnegative"
                raise ValueError(f"{name} must be finite and {requirement}")
        if any(type(x) is not int or x <= 0 for x in (rank, q, refresh_interval)):
            raise ValueError("rank, q and refresh_interval must be positive integers")
        if type(basis_seed) is not int or not 0 <= basis_seed < 2**63:
            raise ValueError("basis_seed must be an integer in [0, 2^63)")
        self.model = model
        self.epsilon = float(epsilon)
        self.matrix_learning_rate = float(matrix_learning_rate)
        self.vector_learning_rate = float(vector_learning_rate)
        self.rank, self.q, self.refresh_interval = rank, q, refresh_interval
        self.calls_per_step = q + 1
        self.basis_seed, self.basis_device, self.observer = basis_seed, basis_device, observer
        self.parameters = list(model.named_parameters(remove_duplicate=True))
        if not self.parameters:
            raise ValueError("ZO-Muon needs at least one parameter")
        devices = {p.device for _, p in self.parameters}
        if len(devices) != 1 or next(iter(devices)).type not in {"cpu", "mps"}:
            raise ValueError("ZO-Muon requires one explicit CPU or MPS model device")
        self.device = next(iter(devices))
        if basis_device not in {"cpu", "mps"} or (
            basis_device == "mps" and self.device.type != "mps"
        ):
            raise ValueError("basis_device must be cpu or the model's mps device")
        for name, p in self.parameters:
            if p.dtype != torch.float32:
                raise ValueError("ZO-Muon protocol requires every parameter in FP32")
            if p.ndim not in (1, 2) or p.numel() == 0:
                raise ValueError(f"Unsupported parameter shape: {name} {tuple(p.shape)}")
            if p.ndim == 2 and p.shape[0] < rank:
                raise ValueError(
                    f"Stored matrix {name} has {p.shape[0]} rows < rank {rank}; no rank clamp"
                )
        self.parameter_order = [
            {
                "name": n,
                "shape": list(p.shape),
                "dtype": str(p.dtype),
                "group": "matrix" if p.ndim == 2 else "ordinary",
            }
            for n, p in self.parameters
        ]
        self.bases: dict[str, Tensor] = {}
        self.completed_updates = self.basis_generation = 0
        self.basis_hash: str | None = None
        self.poisoned = False
        self._safe_boundary = True
        self._basis_generator = torch.Generator(device=basis_device).manual_seed(basis_seed)

    def _check_parameters(self) -> None:
        current = list(self.model.named_parameters(remove_duplicate=True))
        if len(current) != len(self.parameters) or any(
            name != saved_name or p is not saved_p
            for (name, p), (saved_name, saved_p) in zip(current, self.parameters, strict=True)
        ):
            raise RuntimeError("Model parameter identity/order changed after construction")
        if any(p.device != self.device or p.dtype != torch.float32 for _, p in current):
            raise RuntimeError("Model parameter dtype/device changed after construction")
        if any(
            list(p.shape) != spec["shape"]
            for (_, p), spec in zip(current, self.parameter_order, strict=True)
        ):
            raise RuntimeError("Model parameter shape changed after construction")

    @contextmanager
    def noise_stream(self, seed: int) -> Iterator[Iterator[tuple[str, Tensor]]]:
        """Replay reduced U/vector z without advancing the caller's RNG state."""
        if type(seed) is not int or not 0 <= seed < 1_000_000_000 + self.q:
            raise ValueError("Direction seed outside supported base-seed+i range")
        self._check_parameters()
        generator = None
        saved = None
        if self.device.type == "cpu":
            generator = torch.Generator(device="cpu").manual_seed(seed)
        else:
            saved = torch.mps.get_rng_state().clone()
            torch.mps.manual_seed(seed)
        try:
            yield (
                (
                    name,
                    torch.randn(
                        (self.rank, p.shape[1]) if p.ndim == 2 else p.shape,
                        dtype=torch.float32,
                        device=self.device,
                        generator=generator,
                    ),
                )
                for name, p in self.parameters
            )
        finally:
            if saved is not None:
                torch.mps.set_rng_state(saved)

    @staticmethod
    def _hash_bases(bases: dict[str, Tensor]) -> str:
        hasher = hashlib.sha256()
        for name, p in bases.items():
            hasher.update(name.encode())
            hasher.update(p.detach().cpu().contiguous().numpy().tobytes())
        return hasher.hexdigest()

    @torch.no_grad()
    def _refresh_bases(self) -> dict[str, Any]:
        synchronize(self.device)
        start, transfer_seconds = time.perf_counter(), 0.0
        fresh = {}
        for name, parameter in self.parameters:
            if parameter.ndim != 2:
                continue
            p = sample_basis(
                parameter.shape[0],
                self.rank,
                generator=self._basis_generator,
                device=torch.device(self.basis_device),
            )
            t0 = time.perf_counter()
            if p.device != self.device:
                p = p.to(self.device)
                synchronize(self.device)
                transfer_seconds += time.perf_counter() - t0
            fresh[name] = p
        self.bases = fresh
        self.basis_generation += 1
        self.basis_hash = self._hash_bases(fresh)
        orthogonality = max(
            (
                (p.T @ p - torch.eye(self.rank, device=p.device)).abs().max().item()
                for p in fresh.values()
            ),
            default=0.0,
        )
        if orthogonality > 2e-5:
            raise FloatingPointError(f"FP32 basis orthogonality error {orthogonality} > 2e-5")
        synchronize(self.device)
        return {
            "basis_refresh_seconds": time.perf_counter() - start,
            "basis_refresh_transfer_seconds": transfer_seconds,
            "basis_orthogonality_max_abs": orthogonality,
        }

    @torch.no_grad()
    def perturb(self, seed: int, scale: float) -> None:
        """Apply an absolute scale; any partial traversal poisons this instance."""
        if self.poisoned:
            raise RuntimeError("Optimizer is poisoned; recover a safe checkpoint")
        if not math.isfinite(scale):
            raise ValueError("Perturbation scale must be finite")
        try:
            with self.noise_stream(seed) as noise:
                for (name, p), (_, z) in zip(self.parameters, noise, strict=True):
                    direction = self.bases[name] @ z if p.ndim == 2 else z
                    p.add_(direction, alpha=scale)
                    del direction, z
        except BaseException:
            self.poisoned = True
            raise

    @torch.no_grad()
    def _apply_update(self, seed: int, coefficients: list[float]) -> None:
        # One reduced estimate per parameter (~sum r*n + vectors), never q full
        # model perturbations or a permanent model-weight backup.
        estimates = {
            n: torch.zeros(
                (self.rank, p.shape[1]) if p.ndim == 2 else p.shape,
                device=self.device,
                dtype=torch.float32,
            )
            for n, p in self.parameters
        }
        for i, coefficient in enumerate(coefficients):
            with self.noise_stream(seed + i) as noise:
                for name, z in noise:
                    estimates[name].add_(z * coefficient)
                    del z
        self._prepare_matrix_filters(estimates, seed, coefficients)
        for name, p in self.parameters:
            h = estimates.pop(name)
            h.div_(self.q)
            if not bool(torch.isfinite(h).all().item()):
                raise FloatingPointError(f"Non-finite reduced estimate: {name}")
            update = self.bases[name] @ self._matrix_filter(name, h) if p.ndim == 2 else h
            rate = self.matrix_learning_rate if p.ndim == 2 else self.vector_learning_rate
            if not bool(torch.isfinite(update).all().item()):
                raise FloatingPointError(f"Non-finite intended update: {name}")
            p.add_(update, alpha=-rate)
            del h, update
        finite = torch.ones((), dtype=torch.bool, device=self.device)
        for _, p in self.parameters:
            finite &= torch.isfinite(p).all()
        if not bool(finite.item()):
            raise FloatingPointError("Non-finite updated parameters; recover checkpoint")

    def _prepare_matrix_filters(
        self, estimates: dict[str, Tensor], seed: int, coefficients: list[float]
    ) -> None:
        """Narrow extension after unchanged accumulation, before in-place /q.

        The baseline performs no additional work. Extensions must not mutate
        estimates, parameters, bases or caller RNG, or invoke the model.
        """

    def _matrix_filter(self, name: str, h: Tensor) -> Tensor:
        return production_filter(h)

    @torch.no_grad()
    def _observe(self, phase: str, seed: int) -> None:
        if self.observer is not None:
            self.observer(phase, seed)

    def step(self, loss_fn: Callable[[], Tensor | float], *, seed: int) -> dict[str, Any]:
        if self.poisoned or not self._safe_boundary:
            raise RuntimeError("Optimizer is poisoned/unsafe; recover a safe checkpoint")
        if type(seed) is not int or not 0 <= seed < 1_000_000_000:
            raise ValueError("Base perturbation seed must be an integer in [0, 10^9)")
        self._check_parameters()
        self.model.eval()
        self._safe_boundary = False
        attempted_probes = 0
        offset_seed = None
        refreshed = self.completed_updates % self.refresh_interval == 0
        refresh_metrics = {"basis_refresh_seconds": 0.0, "basis_refresh_transfer_seconds": 0.0}
        try:
            if refreshed:
                refresh_metrics = self._refresh_bases()
            self._observe("before", seed)
            with torch.inference_mode():
                attempted_probes += 1
                center = MeZO._loss_value(loss_fn())
            losses, coefficients = [], []
            for i in range(self.q):
                self.perturb(seed + i, self.epsilon)
                offset_seed = seed + i
                with torch.inference_mode():
                    attempted_probes += 1
                    value = MeZO._loss_value(loss_fn())
                # Scalar arithmetic is FP32 on the model device, as in the
                # source tensor subtraction/division before .item(). Logging
                # floats preserve the original FP32 loss bits exactly.
                coefficient = (
                    (
                        torch.tensor(value, dtype=torch.float32, device=self.device)
                        - torch.tensor(center, dtype=torch.float32, device=self.device)
                    )
                    / self.epsilon
                ).item()
                if not math.isfinite(coefficient):
                    raise FloatingPointError("Non-finite directional coefficient")
                losses.append(value)
                coefficients.append(coefficient)
                self.perturb(seed + i, -self.epsilon)
                offset_seed = None
                self._observe("probe_restored", seed)
            self._observe("restored", seed)
            self._apply_update(seed, coefficients)
            self._observe("updated", seed)
            self.completed_updates += 1
            self._safe_boundary = True
        except BaseException as error:
            attempted, restored = False, False
            if not self.poisoned and offset_seed is not None:
                attempted = True
                try:
                    self.perturb(offset_seed, -self.epsilon)
                    restored = True
                except BaseException:
                    pass
            self.poisoned = True
            raise ProbeFailure(
                f"ZO-Muon step failed ({type(error).__name__}: {error}); "
                "reload a safe completed-update checkpoint before continuing",
                restoration_attempted=attempted,
                restoration_completed=restored,
                attempted_probes=attempted_probes,
            ) from error
        return {
            "seed": seed,
            "loss_center": center,
            "probe_losses": losses,
            "directional_coefficients": coefficients,
            "direction_seeds": [seed + i for i in range(self.q)],
            "epsilon": self.epsilon,
            "q": self.q,
            "rank": self.rank,
            "matrix_learning_rate": self.matrix_learning_rate,
            "vector_learning_rate": self.vector_learning_rate,
            "attempted_probes": attempted_probes,
            "basis_generation": self.basis_generation,
            "basis_hash": self.basis_hash,
            "basis_refreshed": refreshed,
            "basis_device": self.basis_device,
            "direction_rng_device": str(self.device),
            "basis_bytes": sum(p.numel() * p.element_size() for p in self.bases.values()),
            "reduced_estimate_bytes": sum(
                (self.rank * p.shape[1] if p.ndim == 2 else p.numel()) * 4
                for _, p in self.parameters
            ),
            **refresh_metrics,
        }

    def _configuration(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "parameter_order": self.parameter_order,
            "epsilon": self.epsilon,
            "matrix_learning_rate": self.matrix_learning_rate,
            "vector_learning_rate": self.vector_learning_rate,
            "rank": self.rank,
            "q": self.q,
            "refresh_interval": self.refresh_interval,
            "basis_seed": self.basis_seed,
            "basis_device": self.basis_device,
            "direction_rng_device": str(self.device),
            "calls_per_step": self.calls_per_step,
            "filter": "quintic-five-fp32-3.4445,-4.7750,2.0315-floor1e-7",
        }

    def state_dict(self) -> dict[str, Any]:
        if self.poisoned or not self._safe_boundary:
            raise RuntimeError("Cannot checkpoint an unsafe/poisoned optimizer")
        self._check_parameters()
        return {
            **self._configuration(),
            "schema": 1,
            "completed_updates": self.completed_updates,
            "basis_generation": self.basis_generation,
            "basis_hash": self.basis_hash,
            "bases": {n: p.detach().cpu().clone() for n, p in self.bases.items()},
            "basis_rng": self._basis_generator.get_state().clone(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Validate before commit; safe weights must also be explicitly restored."""
        self._check_parameters()
        expected = self._configuration()
        required_keys = set(expected) | {
            "schema",
            "completed_updates",
            "basis_generation",
            "basis_hash",
            "bases",
            "basis_rng",
        }
        if (
            not isinstance(state, dict)
            or set(state) != required_keys
            or any(state.get(k) != v for k, v in expected.items())
            or state.get("schema") != 1
        ):
            raise ValueError("Saved ZO-Muon configuration/parameter order mismatch")
        updates, generation = state["completed_updates"], state["basis_generation"]
        if type(updates) is not int or updates < 0 or type(generation) is not int:
            raise ValueError("Invalid completed-update/basis generation counters")
        expected_generation = (updates - 1) // self.refresh_interval + 1 if updates else 0
        if generation != expected_generation:
            raise ValueError("Incompatible basis refresh position")
        names = {n for n, p in self.parameters if p.ndim == 2} if generation else set()
        bases = state["bases"]
        if not isinstance(bases, dict) or set(bases) != names:
            raise ValueError("Saved basis names do not match matrix groups")
        restored = {}
        for name, p in self.parameters:
            if name not in bases:
                continue
            basis = bases[name]
            if (
                not isinstance(basis, Tensor)
                or basis.dtype != torch.float32
                or tuple(basis.shape) != (p.shape[0], self.rank)
                or not bool(torch.isfinite(basis).all().item())
            ):
                raise ValueError(f"Invalid active basis: {name}")
            error = (basis.cpu().T @ basis.cpu() - torch.eye(self.rank)).abs().max().item()
            if error > 2e-5:
                raise ValueError(f"Non-orthonormal saved basis: {name}")
            restored[name] = basis.to(self.device).clone()
        basis_hash = self._hash_bases(bases) if generation else None
        if state["basis_hash"] != basis_hash:
            raise ValueError("Saved basis hash mismatch")
        generator = torch.Generator(device=self.basis_device)
        generator.set_state(state["basis_rng"].cpu())
        self.bases, self.basis_hash = restored, basis_hash
        self.completed_updates, self.basis_generation = updates, generation
        self._basis_generator = generator
        self.poisoned = False
        self._safe_boundary = True
