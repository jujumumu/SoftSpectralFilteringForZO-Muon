"""Full-space, q=1 central MeZO with bounded-memory seeded noise replay.

Algorithm: MeZO commit 552cb1b710767f9a6e1dc8f9645d7640376f9941,
large_models/trainer.py:699-817. Unlike the source's process-wide seed reset,
replay here preserves the caller's device RNG state. Floating-point restoration
is algebraic, not bitwise rollback. A failed step always requires checkpoint
recovery; this module never certifies an error-path model as a safe checkpoint.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import Tensor, nn


class ProbeFailure(RuntimeError):
    """A failed/possibly partial mutation; reload a safe model checkpoint.

    ``restoration_completed`` means the inverse traversal returned, not that
    original FP32 bits were recovered. Actual model calls remain the trainer's
    responsibility, including calls whose forward raised an exception.
    """

    def __init__(
        self, message: str, *, restoration_attempted: bool, restoration_completed: bool,
        attempted_probes: int,
    ) -> None:
        super().__init__(message)
        self.restoration_attempted = restoration_attempted
        self.restoration_completed = restoration_completed
        self.restoration_reliable = False
        self.recovery_required = True
        self.attempted_probes = attempted_probes


class MeZO:
    """All unique FP32 parameters, no normalization, decay, or momentum.

    ``loss_fn`` must use an already frozen minibatch; each invocation is one
    objective evaluation. It must not mutate parameters or device RNG state.
    Sampling and actual-forward accounting belong to the caller. This instance
    is deliberately unusable following any failure until safe weights and a
    corresponding saved optimizer state have explicitly been reloaded.
    """

    calls_per_step = 2

    def __init__(
        self, model: nn.Module, *, epsilon: float = 0.001, learning_rate: float = 1e-7,
        observer: Callable[[str, int], None] | None = None,
    ) -> None:
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if not math.isfinite(learning_rate) or learning_rate < 0:
            raise ValueError("learning_rate must be finite and nonnegative")
        self.model = model
        self.epsilon = float(epsilon)
        self.learning_rate = float(learning_rate)
        self.observer = observer
        self.parameters = list(model.named_parameters(remove_duplicate=True))
        if not self.parameters:
            raise ValueError("MeZO needs at least one parameter")
        devices = {p.device for _, p in self.parameters}
        if len(devices) != 1 or next(iter(devices)).type not in {"cpu", "mps"}:
            raise ValueError("MeZO requires a single explicit CPU or MPS device")
        if any(p.dtype != torch.float32 for _, p in self.parameters):
            raise ValueError("This protocol requires every parameter in FP32")
        self.device = next(iter(devices))
        self.parameter_order = [
            {"name": name, "shape": list(p.shape), "dtype": str(p.dtype)}
            for name, p in self.parameters
        ]
        self.poisoned = False
        self._safe_boundary = True

    def _check_parameters(self) -> None:
        current = list(self.model.named_parameters(remove_duplicate=True))
        if len(current) != len(self.parameters) or any(
            name != saved_name or parameter is not saved_parameter
            for (name, parameter), (saved_name, saved_parameter)
            in zip(current, self.parameters, strict=True)
        ):
            raise RuntimeError(
                "Model parameter identity/order changed after optimizer construction"
            )
        if any(p.device != self.device or p.dtype != torch.float32 for _, p in current):
            raise RuntimeError("Model parameter dtype/device changed after optimizer construction")

    @contextmanager
    def noise_stream(self, seed: int) -> Iterator[Iterator[tuple[str, Tensor]]]:
        """Yield one Gaussian tensor at a time; consume inside the context only.

        CPU uses a private generator. MPS uses its device generator with a saved
        state because availability of user-created MPS generators varies across
        PyTorch versions. The context restores the external MPS RNG even if a
        traversal raises. Calls must be sequential, not concurrent device work.
        CPU and MPS streams are not expected to match each other.
        """
        if type(seed) is not int or not 0 <= seed < 1_000_000_000:
            raise ValueError("Perturbation seed must be an integer in [0, 10^9)")
        self._check_parameters()
        if self.device.type == "cpu":
            generator = torch.Generator(device=self.device).manual_seed(seed)
            yield (
                (name, torch.randn(p.shape, dtype=p.dtype, device=p.device, generator=generator))
                for name, p in self.parameters
            )
        else:
            saved = torch.mps.get_rng_state().clone()
            try:
                torch.mps.manual_seed(seed)
                yield (
                    (name, torch.randn(p.shape, dtype=p.dtype, device=p.device))
                    for name, p in self.parameters
                )
            finally:
                torch.mps.set_rng_state(saved)

    @torch.no_grad()
    def perturb(self, seed: int, scale: float) -> None:
        """Replay ``parameter += scale * z``; scale is an absolute coefficient.

        This low-level diagnostic primitive does not assert a safe boundary.
        Production updates must use ``step``. A mutation exception poisons this
        optimizer because the traversal may have stopped halfway through.
        """
        if self.poisoned:
            raise RuntimeError("Optimizer is poisoned; recover a safe checkpoint")
        if not math.isfinite(scale):
            raise ValueError("Perturbation scale must be finite")
        try:
            with self.noise_stream(seed) as noise:
                for (_, parameter), (_, z) in zip(self.parameters, noise, strict=True):
                    parameter.add_(z, alpha=scale)
                    del z  # Release before generating the next parameter's direction.
        except BaseException:
            self.poisoned = True
            raise

    @staticmethod
    def _loss_value(value: Tensor | float) -> float:
        if isinstance(value, Tensor):
            if value.numel() != 1:
                raise ValueError("The objective must return a scalar loss")
            value = value.item()
        result = float(value)
        if not math.isfinite(result):
            raise FloatingPointError("Non-finite probe loss")
        return result

    @torch.no_grad()
    def _check_finite_parameters(self) -> None:
        # Reduce one parameter mask at a time, then synchronize one scalar.
        # This checks actual FP32 arithmetic, not only the Python coefficient:
        # a finite coefficient/noise can still overflow a resulting weight.
        finite = torch.ones((), dtype=torch.bool, device=self.device)
        for _, parameter in self.parameters:
            finite = finite & torch.isfinite(parameter).all()
        if not bool(finite.item()):
            raise FloatingPointError("Non-finite updated parameters; checkpoint recovery required")

    @torch.no_grad()
    def _observe(self, phase: str, seed: int) -> None:
        if self.observer is not None:
            self.observer(phase, seed)

    def step(self, loss_fn: Callable[[], Tensor | float], *, seed: int) -> dict[str, Any]:
        """Run the +eps, -2eps, +eps restoration, then descent replay sequence.

        The optional constructor observer receives ``before``, ``restored``,
        ``updated`` and the perturbation seed. It may read bounded samples for
        numerical evidence but must not mutate model/RNG state. Its exceptions
        abort/poison the step just like an objective failure.
        """
        if self.poisoned or not self._safe_boundary:
            raise RuntimeError("Optimizer is poisoned/unsafe; recover a safe checkpoint")
        # Validate seed/order before declaring mutation or starting a model call.
        with self.noise_stream(seed):
            pass
        self.model.eval()
        self._safe_boundary = False
        offset = 0.0
        attempted_probes = 0
        try:
            self._observe("before", seed)
            self.perturb(seed, self.epsilon)
            offset = self.epsilon
            with torch.inference_mode():
                attempted_probes += 1
                positive = self._loss_value(loss_fn())
            self.perturb(seed, -2 * self.epsilon)
            offset = -self.epsilon
            with torch.inference_mode():
                attempted_probes += 1
                negative = self._loss_value(loss_fn())
            difference = positive - negative
            derivative = difference / (2 * self.epsilon)
            update_scale = -self.learning_rate * derivative
            if not math.isfinite(derivative) or not math.isfinite(update_scale):
                raise FloatingPointError("Non-finite directional derivative/update")
            self.perturb(seed, self.epsilon)
            offset = 0.0
            self._observe("restored", seed)
            self.perturb(seed, update_scale)
            self._check_finite_parameters()
            self._observe("updated", seed)
            self._safe_boundary = True
        except BaseException as error:
            attempted = False
            restored = False
            # Only complete perturb traversals have known offsets. A partial
            # traversal cannot be safely inverted without storing progress.
            if not self.poisoned and offset != 0:
                attempted = True
                try:
                    self.perturb(seed, -offset)
                    restored = True
                except BaseException:
                    pass
            self.poisoned = True
            raise ProbeFailure(
                f"MeZO step failed ({type(error).__name__}: {error}); "
                "reload a safe completed-update checkpoint before continuing",
                restoration_attempted=attempted,
                restoration_completed=restored,
                attempted_probes=attempted_probes,
            ) from error
        return {
            "seed": seed,
            "loss_plus": positive,
            "loss_minus": negative,
            "difference": difference,
            "directional_derivative": derivative,
            "epsilon": self.epsilon,
            "learning_rate": self.learning_rate,
            "update_scale": update_scale,
            "attempted_probes": attempted_probes,
        }

    def state_dict(self) -> dict[str, Any]:
        if self.poisoned or not self._safe_boundary:
            raise RuntimeError("Cannot checkpoint an unsafe/poisoned optimizer")
        return {
            "algorithm": "mezo-central-q1-v1",
            "epsilon": self.epsilon,
            "learning_rate": self.learning_rate,
            "parameter_order": self.parameter_order,
            "weight_decay": 0.0,
            "calls_per_step": self.calls_per_step,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Validate configuration; caller must first reload the saved weights."""
        self._check_parameters()
        expected = {
            "algorithm": "mezo-central-q1-v1",
            "epsilon": self.epsilon,
            "learning_rate": self.learning_rate,
            "parameter_order": self.parameter_order,
            "weight_decay": 0.0,
            "calls_per_step": self.calls_per_step,
        }
        if state != expected:
            raise ValueError("Saved MeZO settings/parameter order do not match")
        self.poisoned = False
        self._safe_boundary = True
