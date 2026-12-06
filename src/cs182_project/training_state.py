"""Independent sampling/RNG state and durable local training checkpoints.

Checkpoint files are trusted local pickle payloads, not an interchange format for
untrusted downloads. The trainer owns schema, compatibility, and safe-boundary
checks; this module owns atomic persistence and the discrete sampling state.
"""

from __future__ import annotations

import hashlib
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .core import digest


class DeterministicSampler:
    """Shuffled complete epochs, with an independent Python random stream.

    Epoch zero is shuffled at construction. An exhausted epoch remains at its
    final cursor until the next request, so checkpoints identify that boundary
    without skipping the final partial minibatch or pre-consuming the next order.
    """

    def __init__(self, ids: list[str], batch_size: int, seed: int):
        if not ids or any(not isinstance(value, str) for value in ids):
            raise ValueError("Sampler needs nonempty string IDs")
        if len(set(ids)) != len(ids):
            raise ValueError("Sampler IDs must be unique")
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("Sampler batch_size must be a positive integer")
        if type(seed) is not int:
            raise ValueError("Sampler seed must be an integer")
        self.ids = tuple(ids)
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        self.cursor = 0
        self._rng = random.Random(seed)
        self.order = list(range(len(ids)))
        self._rng.shuffle(self.order)

    def next_batch(self) -> list[int]:
        if self.cursor == len(self.ids):
            self.epoch += 1
            self.cursor = 0
            self.order = list(range(len(self.ids)))
            self._rng.shuffle(self.order)
        end = min(self.cursor + self.batch_size, len(self.ids))
        indices = self.order[self.cursor : end]
        self.cursor = end
        return indices

    def state_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "ids_sha256": digest(list(self.ids)),
            "size": len(self.ids),
            "batch_size": self.batch_size,
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "order": self.order.copy(),
            "rng_state": self._rng.getstate(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        expected_keys = set(self.state_dict())
        if not isinstance(state, dict) or set(state) != expected_keys:
            raise ValueError("Invalid sampler state schema")
        compatibility = {
            "version": 1,
            "ids_sha256": digest(list(self.ids)),
            "size": len(self.ids),
            "batch_size": self.batch_size,
            "seed": self.seed,
        }
        for key, value in compatibility.items():
            if type(state[key]) is not type(value) or state[key] != value:
                raise ValueError(f"Sampler compatibility mismatch: {key}")
        epoch, cursor, order = state["epoch"], state["cursor"], state["order"]
        if type(epoch) is not int or epoch < 0:
            raise ValueError("Invalid sampler epoch")
        if type(cursor) is not int or not 0 <= cursor <= len(self.ids):
            raise ValueError("Invalid sampler cursor")
        if cursor != len(self.ids) and cursor % self.batch_size:
            raise ValueError("Sampler cursor is not a minibatch boundary")
        if (
            not isinstance(order, list)
            or any(type(index) is not int for index in order)
            or sorted(order) != list(range(len(self.ids)))
        ):
            raise ValueError("Sampler order must be an exact index permutation")
        restored_rng = random.Random()
        try:
            restored_rng.setstate(state["rng_state"])
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid sampler RNG state") from error
        # Commit only after every check; a rejected state cannot partially load.
        self.epoch, self.cursor, self.order = epoch, cursor, order.copy()
        self._rng = restored_rng


def capture_rng_state(device: torch.device) -> dict[str, Any]:
    """Capture process RNGs; independent sampler/seed streams save separately."""
    if device.type not in ("cpu", "mps"):
        raise ValueError("Only explicit CPU and MPS RNG state is supported")
    result = {
        "version": 1,
        "device": str(device),
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_mps": None,
    }
    if device.type == "mps":
        result["torch_mps"] = torch.mps.get_rng_state().cpu().clone()
    return result


def restore_rng_state(state: dict[str, Any], device: torch.device | None = None) -> None:
    """Restore captured process state, rejecting a different requested device."""
    if state.get("version") != 1:
        raise ValueError("Unsupported RNG state version")
    recorded_device = torch.device(state["device"])
    if recorded_device.type not in ("cpu", "mps"):
        raise ValueError("Unsupported saved RNG device")
    if device is not None and str(device) != str(recorded_device):
        raise ValueError("RNG device mismatch")
    if (recorded_device.type == "mps") != (state["torch_mps"] is not None):
        raise ValueError("Inconsistent saved MPS RNG state")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if recorded_device.type == "mps":
        torch.mps.set_rng_state(state["torch_mps"].cpu())


def atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    """Serialize, fsync, atomically replace, then fsync the containing directory.

    Failures before replace leave the prior checkpoint untouched. A failure of
    directory fsync after replace is reported; the new file is already complete
    but crash durability is then unconfirmed. Temp files are on the same volume.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w+b", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load a trusted local checkpoint on CPU; trainer validates compatibility."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must contain a dictionary")
    return payload


def file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def better_validation(candidate: dict[str, Any], incumbent: dict[str, Any] | None) -> bool:
    """Accuracy first, lower loss second; an exact tie retains the earlier state."""
    values = (candidate["accuracy"], candidate["loss"])
    if not all(math.isfinite(value) for value in values) or not 0 <= values[0] <= 1:
        raise ValueError("Validation accuracy/loss must be finite with accuracy in [0, 1]")
    if incumbent is None:
        return True
    return (candidate["accuracy"], -candidate["loss"]) > (
        incumbent["accuracy"], -incumbent["loss"]
    )
