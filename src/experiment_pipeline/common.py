"""Shared experiment-pipeline helpers for reproducible, resumable runs."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence

ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """Raised when an experiment configuration is incomplete or invalid."""


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )


def stable_hash(value: Any, length: int = 16) -> str:
    digest = hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
    return digest[:length]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_writable_output_root(path: str | Path) -> Path:
    """Validate that an output root is writable without touching shared data."""
    target = Path(path).expanduser().resolve()
    if target.exists():
        if not target.is_dir():
            raise NotADirectoryError(f"output root is not a directory: {target}")
        mode = target.stat().st_mode
        if (mode & 0o222) == 0 or not os.access(target, os.W_OK):
            raise PermissionError(f"output root is not writable: {target}")
        return target
    parent = target.parent
    while not parent.exists():
        if parent == parent.parent:
            break
        parent = parent.parent
    mode = parent.stat().st_mode
    if (mode & 0o222) == 0 or not os.access(parent, os.W_OK):
        raise PermissionError(
            f"parent of output root is not writable: {parent} (for {target})"
        )
    return target


def expand_env(
    value: Any,
    environ: Optional[Mapping[str, str]] = None,
    *,
    strict: bool = True,
) -> Any:
    env = os.environ if environ is None else environ

    def replace(match: re.Match) -> str:
        name, default = match.group(1), match.group(2)
        if name in env and env[name] != "":
            return env[name]
        if default is not None:
            return default
        if strict:
            raise ConfigError(f"required environment variable {name!r} is not set")
        return match.group(0)

    if isinstance(value, str):
        return ENV_PATTERN.sub(replace, value)
    if isinstance(value, list):
        return [expand_env(item, env, strict=strict) for item in value]
    if isinstance(value, dict):
        return {
            key: expand_env(item, env, strict=strict)
            for key, item in value.items()
        }
    return value


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: str | Path, payload: Any, *, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=indent, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def append_jsonl(path: str | Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(payload), ensure_ascii=False) + "\n")
        handle.flush()


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return json_safe(item())
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            return json_safe(value.tolist())
        except Exception:
            pass
    return str(value)


def file_fingerprint(path: str | Path) -> Dict[str, Any]:
    target = Path(path)
    if not target.exists():
        return {"path": str(target), "exists": False}
    if target.is_file():
        stat = target.stat()
        return {
            "path": str(target),
            "exists": True,
            "kind": "file",
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
    total_size = 0
    count = 0
    latest_mtime = 0
    for child in target.rglob("*"):
        if child.is_file():
            stat = child.stat()
            total_size += stat.st_size
            latest_mtime = max(latest_mtime, stat.st_mtime_ns)
            count += 1
    return {
        "path": str(target),
        "exists": True,
        "kind": "directory",
        "size": total_size,
        "num_files": count,
        "mtime_ns": latest_mtime,
    }


@contextlib.contextmanager
def file_lock(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.seek(0)
            holder = handle.read().strip()
            raise RuntimeError(
                f"stage lock already held: {path}" + (f" ({holder})" if holder else "")
            ) from exc
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()} started={utc_now()}\n")
        handle.flush()
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def run_command(
    command: Sequence[str],
    *,
    cwd: str | Path,
    env: Optional[Mapping[str, str]] = None,
    log_path: str | Path,
    echo: bool = True,
) -> Dict[str, Any]:
    command = [str(part) for part in command]
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    merged_env = os.environ.copy()
    if env:
        merged_env.update({str(key): str(value) for key, value in env.items()})
    started = time.monotonic()
    started_at = utc_now()
    with open(log_path, "w", encoding="utf-8") as log_handle:
        log_handle.write(f"$ {shlex.join(command)}\n")
        log_handle.flush()
        process = subprocess.Popen(
            command,
            cwd=str(cwd),
            env=merged_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        try:
            for line in process.stdout:
                log_handle.write(line)
                log_handle.flush()
                if echo:
                    sys.stdout.write(line)
                    sys.stdout.flush()
            returncode = process.wait()
        except BaseException:
            process.kill()
            process.wait()
            raise
    finished_at = utc_now()
    duration = time.monotonic() - started
    with open(log_path, "a", encoding="utf-8") as log_handle:
        log_handle.write(
            f"\n[exit_code={returncode} duration_sec={duration:.3f} finished={finished_at}]\n"
        )
    return {
        "command": command,
        "cwd": str(cwd),
        "returncode": returncode,
        "duration_sec": duration,
        "started_at": started_at,
        "finished_at": finished_at,
        "log_path": str(log_path),
        "ok": returncode == 0,
    }


def flatten_mapping(
    metrics: Mapping[str, Any],
    *,
    prefix: str = "",
) -> Dict[str, Any]:
    flattened: Dict[str, Any] = {}
    for key, value in metrics.items():
        name = f"{prefix}/{key}" if prefix and key else str(key)
        if isinstance(value, Mapping):
            flattened.update(flatten_mapping(value, prefix=name))
        else:
            flattened[name] = value
    return flattened


def sanitize_metrics(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    flattened = flatten_mapping(metrics)
    cleaned: Dict[str, Any] = {}
    for key, value in flattened.items():
        if value is None or isinstance(value, (str, bool, int)):
            cleaned[key] = value
            continue
        if isinstance(value, float):
            if math.isfinite(value):
                cleaned[key] = value
            else:
                cleaned[key] = None
            continue
        item = getattr(value, "item", None)
        if callable(item):
            try:
                scalar = item()
                cleaned[key] = sanitize_metrics({key: scalar})[key]
                continue
            except Exception:
                pass
        cleaned[key] = str(value)
    return cleaned


def swanlab_scalars(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    scalars: Dict[str, Any] = {}
    for key, value in sanitize_metrics(metrics).items():
        if value is None:
            continue
        if isinstance(value, bool):
            scalars[key] = int(value)
        elif isinstance(value, (int, float, str)):
            scalars[key] = value
    return scalars


def mean(values: Iterable[float]) -> Optional[float]:
    items = [float(value) for value in values]
    if not items:
        return None
    return sum(items) / len(items)
