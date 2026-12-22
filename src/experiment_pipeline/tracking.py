"""SwanLab and local JSONL experiment tracking with graceful fallback."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .common import append_jsonl, atomic_write_json, json_safe, sanitize_metrics, swanlab_scalars, utc_now


def _netrc_has_credentials() -> bool:
    if os.environ.get("SWANLAB_API_KEY"):
        return True
    for path in (Path.home() / ".swanlab" / ".netrc", Path.home() / ".netrc"):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if "machine" in text and "password" in text:
            return True
    return False


def resolve_swanlab_mode(mode: Optional[str]) -> str:
    selected = (mode or os.environ.get("SWIRL_TRACK_MODE") or os.environ.get("SWANLAB_MODE") or "auto").strip().lower()
    if selected in {"disabled", "off", "none", "false"}:
        return "disabled"
    if selected in {"online", "local", "offline"}:
        return selected
    if selected != "auto":
        raise ValueError(f"unknown SwanLab mode: {mode!r}")
    return "online" if _netrc_has_credentials() else "local"


@dataclass
class TrackingSettings:
    project: str = "swirl-pam"
    mode: str = "auto"
    run_name: Optional[str] = None
    group: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    job_type: str = "train"
    log_dir: str = "tracking"
    description: Optional[str] = None

    @classmethod
    def from_env(
        cls,
        *,
        project: str = "swirl-pam",
        run_name: Optional[str] = None,
        log_dir: str | Path = "tracking",
        job_type: str = "train",
        group: Optional[str] = None,
        tags: Optional[Sequence[str]] = None,
    ) -> "TrackingSettings":
        env_tags = os.environ.get("SWIRL_TRACK_TAGS", "")
        tag_values = list(tags or []) + [
            item.strip() for item in env_tags.split(",") if item.strip()
        ]
        return cls(
            project=os.environ.get("SWIRL_TRACK_PROJECT")
            or os.environ.get("SWANLAB_PROJECT")
            or project,
            mode=os.environ.get("SWIRL_TRACK_MODE")
            or os.environ.get("SWANLAB_MODE")
            or "auto",
            run_name=os.environ.get("SWIRL_TRACK_RUN_NAME") or run_name,
            group=os.environ.get("SWIRL_TRACK_GROUP") or group,
            tags=list(dict.fromkeys(tag_values)),
            job_type=os.environ.get("SWIRL_TRACK_JOB_TYPE") or job_type,
            log_dir=os.environ.get("SWIRL_TRACK_LOG_DIR") or str(log_dir),
            description=os.environ.get("SWIRL_TRACK_DESCRIPTION"),
        )


class ExperimentTracker:
    """Logs every scalar to local JSONL and mirrors valid scalars to SwanLab."""

    def __init__(
        self,
        settings: TrackingSettings,
        *,
        config: Optional[Mapping[str, Any]] = None,
    ):
        self.settings = settings
        self.config = json_safe(dict(config or {}))
        self.mode = resolve_swanlab_mode(settings.mode)
        self.log_dir = Path(settings.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.log_dir / "metrics.jsonl"
        self.meta_path = self.log_dir / "run_meta.json"
        self._lock = threading.Lock()
        self._swanlab = None
        self._swanlab_run = None
        self.swanlab_error: Optional[str] = None
        self.started_at = utc_now()
        self.step = 0
        self._finished = False
        self.swanlab_run_id: Optional[str] = None
        self._init_tracking(config)
        self._write_meta("running")

    def _init_tracking(self, config: Optional[Mapping[str, Any]]) -> None:
        if self.mode == "disabled":
            return
        try:
            import swanlab

            run = swanlab.init(
                project=self.settings.project,
                name=self.settings.run_name,
                config=dict(config or {}),
                log_dir=str(self.log_dir),
                mode=self.mode,
                group=self.settings.group,
                tags=self.settings.tags or None,
                job_type=self.settings.job_type,
                description=self.settings.description,
            )
            self._swanlab = swanlab
            self._swanlab_run = run
            self.swanlab_run_id = getattr(run, "run_id", None) or getattr(run, "id", None)
        except Exception as exc:
            self.swanlab_error = f"{type(exc).__name__}: {exc}"
            self._swanlab = None
            self._swanlab_run = None

    def _write_meta(self, status: str, error: Optional[str] = None) -> None:
        payload = {
            "project": self.settings.project,
            "name": self.settings.run_name,
            "group": self.settings.group,
            "tags": self.settings.tags,
            "job_type": self.settings.job_type,
            "requested_mode": self.settings.mode,
            "resolved_mode": self.mode,
            "status": status,
            "error": error,
            "swanlab_run_id": self.swanlab_run_id,
            "swanlab_error": self.swanlab_error,
            "hostname": socket.gethostname(),
            "pid": os.getpid(),
            "started_at": self.started_at,
            "updated_at": utc_now(),
            "metrics_path": str(self.metrics_path),
            "config": self.config,
        }
        atomic_write_json(self.meta_path, payload)

    def log(
        self,
        metrics: Mapping[str, Any],
        *,
        step: Optional[int] = None,
        log_to_swanlab: bool = True,
        walltime: bool = True,
    ) -> Dict[str, Any]:
        cleaned = sanitize_metrics(metrics)
        if step is None:
            step_value = self.step
            self.step += 1
        else:
            step_value = int(step)
            self.step = max(self.step, step_value + 1)
        record: Dict[str, Any] = {
            "timestamp": utc_now(),
            "step": step_value,
            "metrics": cleaned,
        }
        if walltime:
            record["unix_time"] = time.time()
        with self._lock:
            append_jsonl(self.metrics_path, record)
            if log_to_swanlab and self._swanlab is not None:
                scalars = swanlab_scalars(cleaned)
                if scalars:
                    try:
                        self._swanlab.log(scalars, step=step_value)
                    except Exception as exc:
                        self.swanlab_error = f"{type(exc).__name__}: {exc}"
        return record

    def finish(self, state: str = "success", error: Optional[str] = None) -> None:
        if self._finished:
            return
        self._finished = True
        if self._swanlab is not None:
            swan_state = {"success": "success", "failed": "crashed", "aborted": "aborted"}.get(
                state, "crashed"
            )
            try:
                self._swanlab.finish(state=swan_state, error=error)
            except Exception as exc:
                self.swanlab_error = f"{type(exc).__name__}: {exc}"
        self._write_meta(state, error)

    def __enter__(self) -> "ExperimentTracker":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.finish("failed" if exc is not None else "success", str(exc) if exc else None)
        return False


class NullTracker:
    """No-op tracker used on non-main distributed ranks."""

    def __init__(self, settings: TrackingSettings):
        self.settings = settings
        self.mode = "disabled"
        self.swanlab_error = None
        self.swanlab_run_id = None

    def log(self, *args, **kwargs):
        return None

    def finish(self, *args, **kwargs) -> None:
        return None

    def __enter__(self) -> "NullTracker":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


def _current_rank() -> int:
    raw = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def tracker_from_env(
    *,
    project: str = "swirl-pam",
    run_name: Optional[str] = None,
    log_dir: str | Path = "tracking",
    job_type: str = "train",
    group: Optional[str] = None,
    tags: Optional[Sequence[str]] = None,
    config: Optional[Mapping[str, Any]] = None,
) -> ExperimentTracker | NullTracker:
    settings = TrackingSettings.from_env(
        project=project,
        run_name=run_name,
        log_dir=log_dir,
        job_type=job_type,
        group=group,
        tags=tags,
    )
    if _current_rank() != 0:
        return NullTracker(settings)
    return ExperimentTracker(settings, config=config)


def make_trainer_callback(tracker: ExperimentTracker):
    from transformers import TrainerCallback

    class SwanLabMetricsCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs is None:
                return
            payload: Dict[str, Any] = {}
            for key, value in logs.items():
                if key == "total_flos":
                    continue
                if "/" in key:
                    name = key
                elif key.startswith("eval_"):
                    name = f"eval/{key[len('eval_'):]}"
                else:
                    name = f"train/{key}"
                payload[name] = value
            payload["train/global_step"] = int(getattr(state, "global_step", 0))
            tracker.log(payload, step=int(getattr(state, "global_step", 0)))

        def on_train_end(self, args, state, control, **kwargs):
            runtime = getattr(state, "runtime", None)
            if runtime is not None:
                tracker.log(
                    {
                        "train/runtime_sec": float(runtime),
                        "train/final_global_step": int(getattr(state, "global_step", 0)),
                    },
                    step=int(getattr(state, "global_step", 0)),
                )

    return SwanLabMetricsCallback()


def tracking_env(
    *,
    project: str,
    mode: str,
    run_name: str,
    group: Optional[str],
    tags: Sequence[str],
    log_dir: str | Path,
    job_type: str,
    description: Optional[str] = None,
) -> Dict[str, str]:
    env = {
        "SWIRL_TRACK_PROJECT": str(project),
        "SWIRL_TRACK_MODE": str(mode),
        "SWIRL_TRACK_RUN_NAME": str(run_name),
        "SWIRL_TRACK_GROUP": str(group or ""),
        "SWIRL_TRACK_TAGS": ",".join(str(tag) for tag in tags),
        "SWIRL_TRACK_LOG_DIR": str(log_dir),
        "SWIRL_TRACK_JOB_TYPE": str(job_type),
    }
    if description:
        env["SWIRL_TRACK_DESCRIPTION"] = description
    return env
