"""Small estimator-independent loop with durable actual-invocation accounting.

Checkpoints are trusted local pickle files. Never load one from an untrusted source.
The JSONL ledger is fsynced before entering each model invocation, including failed
calls. A killed process's probe weights are never a resumable boundary.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import random
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import torch

from .core import canonical_json, digest
from .runtime import memory_snapshot, synchronize
from .training_state import (
    DeterministicSampler,
    atomic_torch_save,
    better_validation,
    capture_rng_state,
    file_sha256,
    load_checkpoint,
    restore_rng_state,
)


def model_fingerprint(model: torch.nn.Module) -> str:
    """Hash one CPU tensor at a time, including buffers, without a model backup."""
    hasher = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        hasher.update(name.encode())
        host = tensor.detach().cpu().contiguous()
        hasher.update(host.numpy().tobytes())
        del host
    return hasher.hexdigest()


def estimator_fingerprint(state: dict) -> str:
    """Hash explicit optimizer state, including cached bases, without JSON tensors."""
    def summarize(value):
        if isinstance(value, torch.Tensor):
            host = value.detach().cpu().contiguous()
            return {"tensor_shape": list(host.shape), "dtype": str(host.dtype),
                    "sha256": hashlib.sha256(host.numpy().tobytes()).hexdigest()}
        if isinstance(value, dict):
            return {key: summarize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [summarize(item) for item in value]
        return value

    return digest(summarize(state))


def read_ledger(path: Path) -> tuple[list[dict], str | None]:
    """Only a final unterminated crash fragment can be ignored during recovery."""
    lines = path.read_bytes().splitlines(keepends=True)
    fragment = None
    if lines and not lines[-1].endswith(b"\n"):
        fragment = lines.pop().decode("utf-8", errors="replace")
    records = [json.loads(line) for line in lines]
    if [row["sequence"] for row in records] != list(range(1, len(records) + 1)):
        raise ValueError("Parent ledger sequence is corrupt")
    return records, fragment


class TrainingInterrupted(Exception):
    """Evaluation may raise this after safely committing its current batch."""


class Estimator(Protocol):
    calls_per_step: int

    def step(self, loss_fn: Callable, *, seed: int) -> dict: ...
    def state_dict(self) -> dict: ...
    def load_state_dict(self, state: dict) -> None: ...


@dataclass(frozen=True)
class TrainingSettings:
    seed: int
    batch_examples: int
    training_forward_budget: int
    validation_interval_forwards: int
    checkpoint_interval_updates: int
    checkpoint_updates: tuple[int, ...] = ()

    def __post_init__(self):
        if (
            self.seed < 0
            or min(
                self.batch_examples,
                self.training_forward_budget,
                self.validation_interval_forwards,
                self.checkpoint_interval_updates,
            )
            <= 0
        ):
            raise ValueError("Training counts must be positive and seed nonnegative")
        if any(type(n) is not int or n <= 0 for n in self.checkpoint_updates):
            raise ValueError("Explicit checkpoint updates must be positive integers")


class Trainer:
    """Caller supplies the shared loss and evaluation; only this loop samples data."""

    def __init__(
        self,
        model: torch.nn.Module,
        estimator: Estimator,
        ids: list[str],
        loss: Callable[[list[int]], torch.Tensor],
        validation: Callable[[], dict],
        settings: TrainingSettings,
        compatibility: dict,
        output: Path,
        device: torch.device,
        *,
        event_callback: Callable[[dict], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
        rolling_checkpoints: bool = False,
    ):
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"Output must be new or empty: {output}")
        output.mkdir(parents=True, exist_ok=True)
        self.model, self.estimator = model, estimator
        self.loss, self.validation = loss, validation
        self.settings, self.compatibility = settings, compatibility
        self.output, self.device = output, device
        self.event_callback = event_callback
        self.should_stop = should_stop or (lambda: False)
        self.rolling_checkpoints = rolling_checkpoints
        self.timings = dict(training_seconds=0.0, validation_seconds=0.0, save_seconds=0.0)
        # A saved rolling checkpoint can still refer to a superseded best.
        self._checkpoint_best_refs: dict[str, str | None] = {}
        self.sampler = DeterministicSampler(ids, settings.batch_examples, settings.seed)
        self.perturbation_rng = random.Random(settings.seed + 1_000_003)
        self.counters = dict(
            training_forwards=0,
            validation_forwards=0,
            diagnostic_forwards=0,
            successful_updates=0,
            failed_attempts=0,
        )
        self.local_calls = dict(training=0, validation=0, diagnostic=0)
        self.history: list[dict] = []
        self.best: dict | None = None
        self.best_checkpoint: str | None = None
        self.lineage: dict = {"kind": "fresh_pretrained"}
        self.category: str | None = None
        self.safe = True
        self.last_checkpoint: str | None = None
        self.sequence = 0
        self.ledger_path = output / "ledger.jsonl"
        self.ledger_path.touch()
        self._hook = model.register_forward_pre_hook(self._count_call)

    def event(self, kind: str, **values) -> None:
        self.sequence += 1
        row = {"sequence": self.sequence, "kind": kind, **values}
        with self.ledger_path.open("a") as stream:
            stream.write(canonical_json(row) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        if self.event_callback is not None:
            self.event_callback(row)

    def training_position(self) -> int:
        """Scheduling position; defaults to historical charged-call semantics."""
        return self.counters["training_forwards"]

    def validation_position(self, row: dict) -> int:
        """Position of a completed evaluation under the scheduling convention."""
        return row["training_forwards"]

    def _count_call(self, module, args):
        if self.category is None:
            raise RuntimeError("Model invocation outside an accounting scope")
        key = self.category + "_forwards"
        if self.category == "training" and (
            self.training_position() >= self.settings.training_forward_budget
        ):
            raise RuntimeError("Training forward budget exhausted")
        self.counters[key] += 1
        self.local_calls[self.category] += 1
        self.event("model_call", category=self.category, counters=self.counters.copy())

    @contextmanager
    def calls(self, category: str):
        if category not in self.local_calls or self.category is not None:
            raise ValueError("Invalid or nested accounting scope")
        self.category = category
        try:
            yield
        finally:
            self.category = None

    def _training_state(self) -> dict:
        return {
            "sampler": self.sampler.state_dict(),
            "perturbation_rng": self.perturbation_rng.getstate(),
        }

    def validate(self) -> dict:
        if not self.safe:
            raise RuntimeError("Validation requires a safe update boundary")
        start = time.perf_counter()
        self.event("validation_start", training_forwards=self.counters["training_forwards"])
        before = copy.deepcopy(self._training_state())
        estimator_before = estimator_fingerprint(self.estimator.state_dict())
        weights_before = model_fingerprint(self.model)
        rng = capture_rng_state(self.device)
        try:
            with self.calls("validation"), torch.inference_mode():
                metrics = self.validation()
        finally:
            restore_rng_state(rng, self.device)
            if model_fingerprint(self.model) != weights_before:
                self.safe = False
                raise RuntimeError(
                    "Validation mutated model parameters/buffers; recover checkpoint"
                )
            if estimator_fingerprint(self.estimator.state_dict()) != estimator_before:
                self.safe = False
                raise RuntimeError("Validation mutated optimizer state; recover checkpoint")
            if before != self._training_state():
                self.safe = False
                raise RuntimeError("Validation altered training randomness")
        import math

        if not (math.isfinite(metrics["loss"]) and 0 <= metrics["accuracy"] <= 1):
            raise ValueError("Invalid validation metrics")
        row = {
            **metrics,
            "update": self.counters["successful_updates"],
            "training_forwards": self.counters["training_forwards"],
        }
        elapsed = time.perf_counter() - start
        self.timings["validation_seconds"] += elapsed
        row["validation_elapsed_seconds"] = elapsed
        self.history.append(row)
        self.event("validation", **row)
        if better_validation(row, self.best):
            self.best = row
            name = f"best_update_{self.counters['successful_updates']:06d}.pt"
            self.best_checkpoint = str((self.output / name).resolve())
            self.save(name)
            if self.rolling_checkpoints:
                self._link_checkpoint(self.output / name, self.output / "best.pt")
                self._checkpoint_best_refs["best.pt"] = self.best_checkpoint
            else:
                self.save("best.pt")
        return row

    @staticmethod
    def _link_checkpoint(source: Path, destination: Path) -> None:
        """Atomically publish another name for immutable bytes on the same volume."""
        temporary = destination.with_name(f".{destination.name}.link-{os.getpid()}")
        try:
            temporary.unlink(missing_ok=True)
            os.link(source, temporary)
            os.replace(temporary, destination)
            directory = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)

    def _prune_best(self) -> None:
        if not self.rolling_checkpoints:
            return
        referenced = set(self._checkpoint_best_refs.values()) | {self.best_checkpoint}
        for path in self.output.glob("best_update_*.pt"):
            if str(path.resolve()) not in referenced:
                path.unlink()

    def save(self, name: str) -> Path:
        if not self.safe:
            raise RuntimeError("Cannot checkpoint a probe or failed state")
        path = self.output / name
        start = time.perf_counter()
        self.event("checkpoint_start", path=str(path), update=self.counters["successful_updates"])
        if self.rolling_checkpoints and name == "latest.pt" and path.is_file():
            self._link_checkpoint(path, self.output / "previous.pt")
            self._checkpoint_best_refs["previous.pt"] = self._checkpoint_best_refs.get(name)
            self.event("checkpoint", path=str(self.output / "previous.pt"),
                       update=None, elapsed_seconds=0.0, rotation=True)
        payload = {
            "schema": "cs182-training-v1",
            "timings": self.timings.copy(),
            "model": self.model.state_dict(),
            "estimator": self.estimator.state_dict(),
            "settings": asdict(self.settings),
            "compatibility": self.compatibility,
            "counters": self.counters.copy(),
            "training_state": self._training_state(),
            "rng": capture_rng_state(self.device),
            "history": self.history,
            "best": self.best,
            "best_checkpoint": self.best_checkpoint,
            "lineage": self.lineage,
            "ledger_path": str(self.ledger_path.resolve()),
            "ledger_sequence": self.sequence,
            "ledger_prefix_hash": digest(read_ledger(self.ledger_path)[0]),
        }
        atomic_torch_save(path, payload)
        self.last_checkpoint = str(path.resolve())
        if not name.startswith("best_update_"):
            self._checkpoint_best_refs[name] = self.best_checkpoint
        self._prune_best()
        elapsed = time.perf_counter() - start
        self.timings["save_seconds"] += elapsed
        self.event("checkpoint", path=str(path), update=self.counters["successful_updates"],
                   elapsed_seconds=elapsed)
        return path

    def resume(self, path: Path, *, charge_completed_tail: bool = False) -> None:
        """Restore safe state; E0 recovery charges even a completed discarded tail.

        The default preserves historical explicit branch-comparison semantics.
        Automatic recovery must opt in because a corrupted completion artifact
        does not make calls in its discarded trajectory free.
        """
        state = load_checkpoint(path)
        if (
            state.get("schema") != "cs182-training-v1"
            or state["settings"] != asdict(self.settings)
            or state["compatibility"] != self.compatibility
        ):
            raise ValueError("Checkpoint schema/config/data/source/device incompatibility")
        parent_ledger = Path(state["ledger_path"])
        if not parent_ledger.is_file():
            raise ValueError("Parent ledger required to preserve failed-attempt call costs")
        records, fragment = read_ledger(parent_ledger)
        if (
            len(records) < state["ledger_sequence"]
            or digest(records[: state["ledger_sequence"]]) != state["ledger_prefix_hash"]
        ):
            raise ValueError("Parent ledger checkpoint prefix mismatch")
        # Stateful estimators use their completed-update position for refresh.
        # Reject inconsistent counters before loading any target state.
        if "completed_updates" in state["estimator"] and (
            state["estimator"]["completed_updates"] != state["counters"]["successful_updates"]
        ):
            raise ValueError("Checkpoint optimizer/trainer completed-update counters differ")
        self.safe = False
        self.estimator.load_state_dict(state["estimator"])
        self.sampler.load_state_dict(state["training_state"]["sampler"])
        self.model.load_state_dict(state["model"], strict=True)
        self.perturbation_rng.setstate(state["training_state"]["perturbation_rng"])
        self.counters = state["counters"].copy()
        self.history, self.best = state["history"], state["best"]
        self.timings.update(state.get("timings", {}))
        self.best_checkpoint = state["best_checkpoint"]
        tail = records[state["ledger_sequence"] :]
        # Completed later work belongs to the parent branch. Failed/open attempts
        # after the chosen boundary remain charged in a recovery continuation.
        pending_calls = 0
        recovered_calls = 0
        failures = 0
        extra_evaluation_calls = dict(validation=0, diagnostic=0)
        for event in tail:
            if event["kind"] == "attempt":
                pending_calls = 0
            elif event["kind"] == "model_call" and event["category"] == "training":
                pending_calls += 1
            elif event["kind"] == "model_call":
                extra_evaluation_calls[event["category"]] += 1
            elif event["kind"] == "step":
                pending_calls = 0
            elif event["kind"] == "failure":
                recovered_calls += pending_calls
                pending_calls = 0
                failures += 1
        recovered_calls += pending_calls
        failures += int(pending_calls > 0)
        completed_parent = any(event["kind"] == "complete" for event in tail)
        if not completed_parent or charge_completed_tail:
            recovered_calls = sum(
                event["kind"] == "model_call" and event["category"] == "training" for event in tail
            )
        self.counters["training_forwards"] += recovered_calls
        self.counters["failed_attempts"] += failures
        # A completed parent is a deliberate branch comparison. On recovery from
        # an incomplete/failed parent retain all evaluation calls since boundary.
        if not completed_parent or charge_completed_tail:
            for category, count in extra_evaluation_calls.items():
                self.counters[category + "_forwards"] += count
        self.lineage = {
            "kind": "continuation",
            "parent_checkpoint": str(path.resolve()),
            "parent_checkpoint_sha256": file_sha256(path),
            "parent_lineage": state["lineage"],
            "parent_ledger_sha256": file_sha256(parent_ledger),
            "recovery_failed_calls": recovered_calls,
            "parent_tail_evaluation_calls": extra_evaluation_calls,
            "inherited_best_checkpoint": self.best_checkpoint,
            "inherited_best_checkpoint_sha256": (
                file_sha256(Path(self.best_checkpoint)) if self.best_checkpoint else None
            ),
            "ignored_unterminated_ledger_fragment": fragment,
        }
        restore_rng_state(state["rng"], self.device)
        self.last_checkpoint = str(path.resolve())
        # The save event follows payload serialization. Recover its timing (and
        # later discarded work) from the durable tail without counting offline time.
        for event in tail:
            timing_key = {"step": "training_seconds", "checkpoint": "save_seconds",
                          "checkpoint_registry": "save_seconds",
                          "validation": "validation_seconds"}.get(event["kind"])
            if timing_key:
                elapsed_key = "validation_elapsed_seconds" if event["kind"] == "validation" \
                    else "elapsed_seconds"
                self.timings[timing_key] += event.get(elapsed_key, 0.0)
        self.event("resume", lineage=self.lineage, counters=self.counters)
        self.safe = True

    def run(
        self,
        *,
        initialize_validation: bool = True,
        final_validation: bool = True,
        stop_after_updates: int | None = None,
    ) -> dict:
        if not self.safe:
            raise RuntimeError("Trainer is unsafe; explicitly recover a safe checkpoint")
        start = time.perf_counter()
        interrupted = False
        try:
            # The first durable state precedes even initialization validation.
            self.save("latest.pt")
            if (self.rolling_checkpoints and self.counters["successful_updates"] == 0
                and not self.history):
                # E0 requires a zero-update state even if initialization scoring
                # crashes before its best/history can be committed.
                self.save("initial.pt")
            if self.should_stop():
                raise TrainingInterrupted()
            if initialize_validation and not self.history:
                self.validate()
                if not self.rolling_checkpoints:
                    self.save("initial.pt")
            if self.should_stop():
                raise TrainingInterrupted()
            # An evaluation may have stopped after committing only some batches.
            # Finish the same safe boundary before taking another optimizer step.
            interval = self.settings.validation_interval_forwards
            last_validation = self.validation_position(self.history[-1]) if self.history else 0
            if last_validation // interval < self.training_position() // interval:
                self.validate()
            while (
                self.training_position() + self.estimator.calls_per_step
                <= self.settings.training_forward_budget
            ):
                if self.should_stop():
                    raise TrainingInterrupted()
                if (
                    stop_after_updates is not None
                    and self.counters["successful_updates"] >= stop_after_updates
                ):
                    break
                indices = self.sampler.next_batch()
                seed = self.perturbation_rng.randrange(1_000_000_000)
                self.safe = False
                before = self.counters["training_forwards"]
                self.event(
                    "attempt",
                    update=self.counters["successful_updates"] + 1,
                    seed=seed,
                    batch_ids=[self.sampler.ids[i] for i in indices],
                )
                synchronize(self.device)
                t0 = time.perf_counter()
                with self.calls("training"):
                    result = self.estimator.step(lambda: self.loss(indices), seed=seed)
                synchronize(self.device)
                if self.counters["training_forwards"] - before != self.estimator.calls_per_step:
                    raise RuntimeError(
                        "Estimator declared cost differs from actual model invocations"
                    )
                if any(p.grad is not None for p in self.model.parameters()):
                    raise RuntimeError("Unexpected retained model autograd gradients")
                self.counters["successful_updates"] += 1
                self.safe = True
                elapsed = time.perf_counter() - t0
                self.timings["training_seconds"] += elapsed
                self.event(
                    "step",
                    **result,
                    update=self.counters["successful_updates"],
                    training_forwards=self.counters["training_forwards"],
                    batch_ids=[self.sampler.ids[i] for i in indices],
                    batch_size=len(indices),
                    elapsed_seconds=elapsed,
                    memory=memory_snapshot(self.device),
                )
                # Retain required diagnostic states before validation can stop
                # after a batch; the exact optimizer position must never be lost.
                explicit = self.counters["successful_updates"] in self.settings.checkpoint_updates
                periodic = (
                    self.counters["successful_updates"] % self.settings.checkpoint_interval_updates
                    == 0
                )
                if explicit:
                    self.save(f"update_{self.counters['successful_updates']:06d}.pt")
                interval = self.settings.validation_interval_forwards
                last_validation = self.validation_position(self.history[-1]) if self.history else 0
                if last_validation // interval < self.training_position() // interval:
                    self.validate()
                if periodic and not explicit and not self.rolling_checkpoints:
                    self.save(f"update_{self.counters['successful_updates']:06d}.pt")
                if periodic or explicit:
                    self.save("latest.pt")
                if self.should_stop():
                    raise TrainingInterrupted()
            if self.should_stop():
                raise TrainingInterrupted()
            if final_validation and (
                not self.history
                or self.history[-1]["training_forwards"] != self.counters["training_forwards"]
                or self.history[-1]["update"] != self.counters["successful_updates"]
            ):
                self.validate()
            if self.should_stop():
                raise TrainingInterrupted()
            self.save("final.pt")
            if self.should_stop():
                raise TrainingInterrupted()
            self.save("latest.pt")
            if self.should_stop():
                raise TrainingInterrupted()
        except TrainingInterrupted:
            if not self.safe:
                raise RuntimeError("Stop requested from unsafe estimator state; recover checkpoint")
            interrupted = True
            self.save("latest.pt")
        except BaseException as exc:
            self.counters["failed_attempts"] += int(not self.safe)
            self.event(
                "failure",
                error=repr(exc),
                error_type=type(exc).__name__,
                cause_type=type(exc.__cause__).__name__ if exc.__cause__ else None,
                counters=self.counters,
                safe_boundary=self.safe,
                recovery_checkpoint=self.last_checkpoint,
                instruction="Abort; resume explicitly from a safe checkpoint",
            )
            raise
        finally:
            self._hook.remove()
        synchronize(self.device)
        retained = self.counters["successful_updates"] * self.estimator.calls_per_step
        summary = {
            "status": "interrupted" if interrupted else "complete",
            "counters": self.counters,
            "local_model_calls": self.local_calls,
            "elapsed_seconds": time.perf_counter() - start,
            "timings": self.timings.copy(),
            "retained_training_forwards": retained,
            "discarded_training_forwards": self.counters["training_forwards"] - retained,
            "history": self.history,
            "best": self.best,
            "best_checkpoint": self.best_checkpoint,
            "lineage": self.lineage,
            "unused_training_budget": self.settings.training_forward_budget
            - self.counters["training_forwards"],
        }
        self.event("interrupted" if interrupted else "complete", **summary)
        return summary
