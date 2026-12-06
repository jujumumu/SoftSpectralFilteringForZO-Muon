"""Read-only E2 measurements using the accepted finite-difference primitives.

D is the intended descent displacement, so a hypothetical update is -D. Only
finite-difference probes mutate weights; every independent measurement starts
from an exact CPU-backed reset, including on failure. This module never trains.
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor, nn

from .mezo import MeZO
from .runtime import memory_snapshot, synchronize
from .soft_math import RHO_SETTINGS, SOLVER_SETTINGS, soft_filter
from .soft_zomuon import SoftZOMuon
from .zomuon import ZOMuon
from .zomuon_math import production_filter


def tensor_hash(value: Tensor) -> str:
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class MetricAccumulator:
    """Chunked CPU64 scalar reductions, without full-model double copies."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, name: str, displacement: Tensor, gradient: Tensor | None) -> None:
        d = displacement.detach().reshape(-1)
        g = gradient.detach().reshape(-1) if gradient is not None else None
        if g is not None and d.shape != g.shape:
            raise ValueError(f"Displacement/gradient shape differs: {name}")
        dots, ds, gs = [], [], []
        for start in range(0, d.numel(), 262_144):
            end = start + 262_144
            dc = d[start:end].cpu().double()
            gc = g[start:end].cpu().double() if g is not None else None
            ds.append(torch.sum(dc.square()).item())
            gs.append(torch.sum(gc.square()).item() if gc is not None else 0.0)
            dots.append(torch.sum(dc * gc).item() if gc is not None else 0.0)
        self.rows.append({
            "name": name, "group": "matrix" if displacement.ndim == 2 else "ordinary",
            "alignment": math.fsum(dots), "update_squared_norm": math.fsum(ds),
            "gradient_squared_norm": math.fsum(gs),
        })

    @staticmethod
    def _finish(rows: list[dict[str, Any]]) -> dict[str, Any]:
        alignment = math.fsum(row["alignment"] for row in rows)
        dn = math.sqrt(math.fsum(row["update_squared_norm"] for row in rows))
        gn = math.sqrt(math.fsum(row["gradient_squared_norm"] for row in rows))
        if not all(math.isfinite(value) for value in (alignment, dn, gn)):
            raise FloatingPointError("Non-finite alignment reduction")
        reason = "zero_update_and_gradient_norm" if dn == gn == 0 else (
            "zero_update_norm" if dn == 0 else "zero_gradient_norm" if gn == 0 else None
        )
        return {"alignment": alignment, "update_norm": dn, "gradient_norm": gn,
                "cosine": alignment / (dn * gn) if reason is None else None,
                "undefined_cosine_reason": reason, "parameter_groups": len(rows)}

    def result(self) -> dict[str, Any]:
        return {"all": self._finish(self.rows),
                **{group: self._finish([r for r in self.rows if r["group"] == group])
                   for group in ("matrix", "ordinary")}, "parameters": self.rows}


class _ExtractZOMuon(ZOMuon):
    """Reuse accepted probe loop; replace its update hook with estimate extraction.

    The small accumulator is the original sum/replay/divide order verbatim.
    Its output is consumed by both candidates; no training update is called.
    """

    def __init__(self, model: nn.Module, *, c: float, **kwargs: Any) -> None:
        super().__init__(model, **kwargs)
        self.c = c
        self.estimates: dict[str, Tensor] = {}
        self._statistics: dict[str, dict[str, Any]] = {}

    @torch.no_grad()
    def _apply_update(self, seed: int, coefficients: list[float]) -> None:
        estimates = {
            n: torch.zeros((self.rank, p.shape[1]) if p.ndim == 2 else p.shape,
                           device=self.device, dtype=torch.float32)
            for n, p in self.parameters
        }
        for i, coefficient in enumerate(coefficients):
            with self.noise_stream(seed + i) as noise:
                for name, z in noise:
                    estimates[name].add_(z * coefficient)
                    del z
        # Reuse the production stable centered-energy replay, without filtering
        # or changing the unchanged baseline sum before its in-place division.
        SoftZOMuon._prepare_matrix_filters(self, estimates, seed, coefficients)
        for name, h in estimates.items():
            h.div_(self.q)
            if not bool(torch.isfinite(h).all().item()):
                raise FloatingPointError(f"Non-finite reduced estimate: {name}")
        self.estimates = estimates


def measure_context(
    model: nn.Module,
    loss_fn: Callable[[], Tensor],
    optimizer_state: dict[str, Any],
    base_seed: int,
    *,
    charge: Callable[[str], None],
    phase: Callable[[str], None] = lambda _: None,
    mezo_rate: float = 3e-7,
    matrix_rate: float = 0.03,
    vector_rate: float = 1e-7,
    c: float = 4.0,
) -> dict[str, Any]:
    """Measure a context and return JSON ``record`` plus CPU H ``matrices``.

    ``optimizer_state`` is the original accepted ZOMuon state, not a migrated
    training state. ``charge`` runs immediately before every attempted forward
    or backward, including failing calls. The caller owns durable accounting.
    Private seed mapping MeZO=(base_seed+500000003)%1e9 is independent of the
    reduced Gaussian stream; this does not claim shared full-space directions.
    """
    if type(base_seed) is not int or not 0 <= base_seed < 1_000_000_000:
        raise ValueError("Base perturbation seed must be an integer in [0, 10^9)")
    if c != 4.0 or isinstance(c, bool):
        raise ValueError("E2 selected soft c must be 4")
    if any(not math.isfinite(rate) or rate < 0 for rate in (mezo_rate, matrix_rate, vector_rate)):
        raise ValueError("Candidate rates must be finite and nonnegative")
    parameters = list(model.named_parameters(remove_duplicate=True))
    if not parameters:
        raise ValueError("E2 requires unique parameters")
    if any(p.dtype != torch.float32 for _, p in parameters):
        raise ValueError("E2 requires FP32 model parameters")
    # Construct/validate the archived optimizer before any charged model calls.
    opt = _ExtractZOMuon(
        model, c=c, epsilon=optimizer_state["epsilon"],
        matrix_learning_rate=matrix_rate, vector_learning_rate=vector_rate,
        rank=optimizer_state["rank"], q=optimizer_state["q"],
        refresh_interval=optimizer_state["refresh_interval"],
        basis_seed=optimizer_state["basis_seed"], basis_device=optimizer_state["basis_device"],
    )
    opt.load_state_dict(optimizer_state)
    if opt.q <= 1:
        raise ValueError("E2 sample variance requires q > 1")
    mezo_seed = (base_seed + 500_000_003) % 1_000_000_000
    mezo = MeZO(model, epsilon=opt.epsilon, learning_rate=mezo_rate)
    # Parameters are unique (tied embedding/head once), so backups do not
    # duplicate ties. Buffers are also restored in case a tiny/custom model has
    # them; eval mode is enforced for the objective and all probes.
    original = {name: p.detach().cpu().clone() for name, p in parameters}
    buffers = {name: b.detach().cpu().clone() for name, b in model.named_buffers()}
    flags = {name: p.requires_grad for name, p in parameters}
    training_flags = [(module, module.training) for module in model.modules()]
    resets: list[dict[str, Any]] = []
    charges: dict[str, int] = {}
    timings: dict[str, float] = {}
    start = time.perf_counter()
    before_memory = memory_snapshot(opt.device)

    def charged(kind: str) -> None:
        charge(kind)
        charges[kind] = charges.get(kind, 0) + 1

    @torch.no_grad()
    def reset(label: str, *, notify: bool = True) -> None:
        reset_start = time.perf_counter()
        for name, p in parameters:
            p.copy_(original[name])
        for name, b in model.named_buffers():
            b.copy_(buffers[name])
        verified = all(torch.equal(p.detach().cpu(), original[name]) for name, p in parameters)
        verified = verified and all(
            torch.equal(b.detach().cpu(), buffers[name]) for name, b in model.named_buffers()
        )
        if not verified:
            raise RuntimeError("Exact original reset verification failed")
        elapsed = time.perf_counter() - reset_start
        timings["exact_reset_seconds"] = timings.get("exact_reset_seconds", 0.0) + elapsed
        resets.append({"before": label, "exact_equal": True, "seconds": elapsed})
        if notify:
            phase(f"exact reset: {label}")

    def drift() -> dict[str, Any]:
        maxima, energy = [], []
        for name, p in parameters:
            current = p.detach().reshape(-1)
            saved = original[name].reshape(-1)
            for offset in range(0, current.numel(), 262_144):
                difference = (current[offset:offset + 262_144].cpu().double()
                              - saved[offset:offset + 262_144].double())
                maxima.append(difference.abs().max().item())
                energy.append(difference.square().sum().item())
        return {"max_abs": max(maxima), "frobenius_norm": math.sqrt(math.fsum(energy)),
                "interpretation": "algebraic probe restoration drift; excluded from candidate D"}

    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        reset("true_gradient")
        phase("true gradient forward (autograd enabled)")
        synchronize(opt.device)
        tick = time.perf_counter()
        with torch.inference_mode(False), torch.enable_grad():
            for _, p in parameters:
                p.requires_grad_(True)
            charged("gradient_forward")
            loss = loss_fn()
            if not isinstance(loss, Tensor) or loss.numel() != 1 or not loss.requires_grad:
                raise ValueError("True-gradient objective must return an autograd scalar tensor")
            gradient_loss = MeZO._loss_value(loss)
            phase("true gradient backward")
            charged("backward")
            loss.backward()
            del loss
        synchronize(opt.device)
        timings["gradient_seconds"] = time.perf_counter() - tick
        unused = [name for name, p in parameters if p.grad is None]
        if any(p.grad is not None and not bool(torch.isfinite(p.grad).all().item())
               for _, p in parameters):
            raise FloatingPointError("Non-finite true gradient")
        gradient_memory = memory_snapshot(opt.device)
        # Probes may use the accepted inference path; the gradient stays fixed.
        reset("mezo")
        phase("MeZO central probes")
        synchronize(opt.device)
        tick = time.perf_counter()
        with torch.inference_mode():
            mezo.perturb(mezo_seed, mezo.epsilon)
            charged("mezo_forward")
            positive = MeZO._loss_value(loss_fn())
            mezo.perturb(mezo_seed, -2 * mezo.epsilon)
            charged("mezo_forward")
            negative = MeZO._loss_value(loss_fn())
            derivative = (positive - negative) / (2 * mezo.epsilon)
            if not math.isfinite(derivative):
                raise FloatingPointError("Non-finite MeZO coefficient")
            mezo.perturb(mezo_seed, mezo.epsilon)
        mezo_drift = drift()
        mezo_metrics = MetricAccumulator()
        phase("MeZO candidate scalar reductions")
        with torch.no_grad(), mezo.noise_stream(mezo_seed) as noise:
            for (name, p), (_, z) in zip(parameters, noise, strict=True):
                z.mul_(mezo_rate * derivative)
                mezo_metrics.add(name, z, p.grad)
        synchronize(opt.device)
        timings["mezo_seconds"] = time.perf_counter() - tick
        reset("shared_zomuon_soft")
        phase("shared ZO/soft next-update basis and probes")
        synchronize(opt.device)
        tick = time.perf_counter()

        def zo_loss() -> Tensor:
            phase(f"shared ZO/soft probe {charges.get('zomuon_forward', 0) + 1}/{opt.q + 1}")
            charged("zomuon_forward")
            return loss_fn()

        estimate_record = opt.step(zo_loss, seed=base_seed)
        zo_drift = drift()
        synchronize(opt.device)
        timings["shared_estimate_seconds"] = time.perf_counter() - tick
        reset("candidate_transformations")
        phase("shared candidates and all-group scalar reductions")
        tick = time.perf_counter()
        zo_metrics, soft_metrics = MetricAccumulator(), MetricAccumulator()
        matrices, solvers = [], []
        with torch.no_grad():
            for name, p in parameters:
                h = opt.estimates.pop(name)
                if p.ndim == 2:
                    stats = opt._statistics[name]
                    matrices.append({"name": name, "h": h.detach().cpu().clone(),
                                     "stats": {**stats, "formula": RHO_SETTINGS["name"],
                                               "dtype": "torch.float32"}})
                    phase(f"ZO quintic: {name}")
                    displacement = opt.bases[name] @ production_filter(h)
                    displacement.mul_(matrix_rate)
                    zo_metrics.add(name, displacement, p.grad)
                    del displacement
                    phase(f"soft c4: {name}")
                    output, solver = soft_filter(h, stats["rho"])
                    displacement = opt.bases[name] @ output
                    displacement.mul_(matrix_rate)
                    soft_metrics.add(name, displacement, p.grad)
                    solvers.append({"name": name, **solver})
                    del displacement, output
                else:
                    h.mul_(vector_rate)
                    zo_metrics.add(name, h, p.grad)
                    soft_metrics.add(name, h, p.grad)
                del h
        synchronize(opt.device)
        timings["candidate_seconds"] = time.perf_counter() - tick
        timings["total_seconds"] = time.perf_counter() - start
        record = {
            "displacement_convention": "D is descent displacement; hypothetical change=-D",
            "methods": {"mezo": mezo_metrics.result(), "zomuon": zo_metrics.result(),
                        "soft": soft_metrics.result()},
            "rates": {"mezo": mezo_rate, "matrix": matrix_rate, "ordinary": vector_rate},
            "c": c, "rho_settings": RHO_SETTINGS, "solver_settings": SOLVER_SETTINGS,
            "gradient": {"loss": gradient_loss, "objective": "unchanged caller objective",
                         "unused_parameter_zero_gradients": unused,
                         "unique_parameter_groups": len(parameters)},
            "mezo": {"seed": mezo_seed, "seed_mapping": "(base_seed+500000003)%1000000000",
                     "directional_derivative": derivative, "loss_plus": positive,
                     "loss_minus": negative, "epsilon": mezo.epsilon},
            "shared_estimate": estimate_record,
            "basis": {"policy": "next-update", "original_generation":
                      optimizer_state["basis_generation"], "original_hash":
                      optimizer_state["basis_hash"], "original_rng_sha256":
                      tensor_hash(optimizer_state["basis_rng"]), "effective_generation":
                      opt.basis_generation, "effective_hash": opt.basis_hash,
                      "effective_rng_sha256": tensor_hash(opt._basis_generator.get_state())},
            "probe_restoration_drift": {"mezo": mezo_drift, "shared_zomuon_soft": zo_drift},
            "reset_evidence": resets, "costs": {**charges, "model_forwards":
                sum(value for key, value in charges.items() if key.endswith("forward")),
                "backwards": charges.get("backward", 0)},
            "timings": timings, "soft_solvers": solvers,
            "memory": {"before": before_memory, "with_gradient": gradient_memory,
                       "cpu_original_parameter_backup_bytes":
                       sum(p.numel() * p.element_size() for p in original.values()),
                       "gradient_bytes": sum(p.grad.numel() * p.grad.element_size()
                                             for _, p in parameters if p.grad is not None),
                       "samples_are_not_peak": True},
        }
        return {"record": record, "matrices": matrices}
    finally:
        # This also executes when a forward, backward, filter, callback or second
        # interrupt fails. Never leave a caller holding finite-difference weights.
        try:
            reset("final_return_or_failure", notify=False)
        finally:
            model.zero_grad(set_to_none=True)
            for name, p in parameters:
                p.requires_grad_(flags[name])
            for module, training in training_flags:
                module.training = training
            timings["total_seconds"] = time.perf_counter() - start
