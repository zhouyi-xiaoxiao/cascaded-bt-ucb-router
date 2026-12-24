"""Reading, writing and locking the JSON state file."""
from __future__ import annotations

import json
import os
import tempfile
from contextlib import contextmanager
from typing import Any, Dict, Iterator


class StateError(RuntimeError):
    """Raised when a state file cannot be used. The file is left untouched."""


def read_state(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)
    except OSError as exc:
        raise StateError(f"cannot read state file {path}: {exc.strerror}") from exc
    except ValueError as exc:
        raise StateError(f"state file {path} is not valid JSON; move it away to start fresh") from exc
    if not isinstance(value, dict):
        raise StateError(f"state file {path} does not contain a JSON object")
    return value


def write_state(path: str, value: Dict[str, Any]) -> None:
    """Replace ``path`` atomically. The new file is readable by its owner only."""
    target = os.path.realpath(path)
    directory = os.path.dirname(target)
    os.makedirs(directory, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".router-state-", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, target)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


@contextmanager
def state_lock(path: str) -> Iterator[None]:
    """Hold an exclusive lock on ``<path>.lock`` so processes take turns."""
    target = os.path.realpath(path)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    fd = os.open(target + ".lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)
