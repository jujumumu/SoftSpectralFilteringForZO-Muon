"""Atomic local study records and an OS-owned, cross-method execution lock."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .core import canonical_json


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                         prefix=f".{path.name}.") as stream:
            temporary = Path(stream.name)
            stream.write(canonical_json(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


@contextmanager
def model_lock(path: Path, identity: dict):
    """The kernel releases flock after normal exit, SIGKILL, or process death."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            stream.seek(0)
            raise RuntimeError(f"Another E0 process owns {path}: {stream.read()}") from error
        try:
            stream.seek(0)
            stream.truncate()
            stream.write(canonical_json({**identity, "pid": os.getpid()}))
            stream.flush()
            os.fsync(stream.fileno())
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
