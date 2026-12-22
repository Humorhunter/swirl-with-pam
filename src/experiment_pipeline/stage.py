"""Resumable, fingerprinted stage execution with atomic status and locks."""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence

from .common import (
    atomic_write_json,
    canonical_json,
    file_fingerprint,
    file_lock,
    json_safe,
    read_json,
    stable_hash,
    utc_now,
)


def code_fingerprint(repo_root: str | Path, relative_paths: Sequence[str]) -> str:
    root = Path(repo_root)
    records = []
    for relative in sorted(relative_paths):
        path = root / relative
        records.append({"path": relative, "fingerprint": file_fingerprint(path)})
    return stable_hash(records, 24)


class StageRunner:
    def __init__(
        self,
        output_root: str | Path,
        stage_name: str,
        fingerprint_payload: Mapping[str, Any],
        *,
        force: bool = False,
        dry_run: bool = False,
    ):
        self.output_root = Path(output_root)
        self.stage_name = stage_name
        self.fingerprint_payload = dict(fingerprint_payload)
        self.key = stable_hash(self.fingerprint_payload, 16)
        self.stage_root = self.output_root / "stages" / stage_name
        self.stage_dir = self.stage_root / self.key
        self.status_path = self.stage_dir / "status.json"
        self.summary_path = self.stage_dir / "summary.json"
        self.metrics_path = self.stage_dir / "metrics.json"
        self.plan_path = self.stage_dir / "plan.json"
        self.lock_path = self.stage_root / f".{self.key}.lock"
        self.force = force
        self.dry_run = dry_run

    def load_status(self) -> Optional[Dict[str, Any]]:
        if not self.status_path.exists():
            return None
        return read_json(self.status_path)

    def completed(self) -> bool:
        status = self.load_status()
        if not status or status.get("status") != "succeeded":
            return False
        artifacts = status.get("artifacts") or {}
        for value in artifacts.values():
            if value is None:
                continue
            paths = value if isinstance(value, list) else [value]
            for path in paths:
                if isinstance(path, str) and not Path(path).exists():
                    return False
        return True

    def completed_summary(self) -> Optional[Dict[str, Any]]:
        if not self.completed():
            return None
        status = self.load_status()
        assert status is not None
        summary = self.summary_path if self.summary_path.exists() else status.get("summary")
        if isinstance(summary, (str, Path)):
            if Path(summary).exists():
                return read_json(summary)
            return {}
        return summary or {}

    def run(
        self,
        description: str,
        action: Callable[[Path], Mapping[str, Any]],
        *,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        if self.dry_run:
            return {
                "status": "planned" if not self.completed() else "skipped",
                "stage": self.stage_name,
                "key": self.key,
                "description": description,
                "stage_dir": str(self.stage_dir),
                "dry_run": True,
                "forced": bool(self.force),
            }
        self.stage_root.mkdir(parents=True, exist_ok=True)
        with file_lock(self.lock_path):
            if self.completed() and not self.force:
                status = self.load_status()
                assert status is not None
                status = dict(status)
                status["skipped"] = True
                status["summary"] = self.completed_summary()
                return status
            self.stage_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                self.plan_path,
                {
                    "stage": self.stage_name,
                    "key": self.key,
                    "description": description,
                    "metadata": json_safe(dict(metadata or {})),
                    "fingerprint": json_safe(self.fingerprint_payload),
                    "created_at": utc_now(),
                },
            )
            started_at = utc_now()
            started = time.monotonic()
            atomic_write_json(
                self.status_path,
                {
                    "status": "running",
                    "stage": self.stage_name,
                    "key": self.key,
                    "description": description,
                    "started_at": started_at,
                    "stage_dir": str(self.stage_dir),
                },
            )
            try:
                result = dict(action(self.stage_dir) or {})
                artifacts = {
                    str(key): value
                    for key, value in dict(result.get("artifacts") or {}).items()
                }
                for name, value in artifacts.items():
                    if value is None:
                        continue
                    paths = value if isinstance(value, list) else [value]
                    for path in paths:
                        if not Path(path).exists():
                            raise RuntimeError(
                                f"stage {self.stage_name} declared missing artifact "
                                f"{name}: {path}"
                            )
                summary = json_safe(dict(result.get("summary") or {}))
                metrics = json_safe(dict(result.get("metrics") or {}))
                finished_at = utc_now()
                total_duration = time.monotonic() - started
                atomic_write_json(self.summary_path, summary)
                atomic_write_json(self.metrics_path, metrics)
                status = {
                    "status": "succeeded",
                    "stage": self.stage_name,
                    "key": self.key,
                    "description": description,
                    "started_at": started_at,
                    "finished_at": finished_at,
                    "duration_sec": total_duration,
                    "stage_dir": str(self.stage_dir),
                    "artifacts": artifacts,
                    "summary_path": str(self.summary_path),
                    "metrics_path": str(self.metrics_path),
                    "metrics": metrics,
                    "summary": summary,
                }
                atomic_write_json(self.status_path, status)
                return status
            except Exception as exc:
                status = {
                    "status": "failed",
                    "stage": self.stage_name,
                    "key": self.key,
                    "description": description,
                    "started_at": started_at,
                    "finished_at": utc_now(),
                    "duration_sec": time.monotonic() - started,
                    "stage_dir": str(self.stage_dir),
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                }
                atomic_write_json(self.status_path, status)
                raise
