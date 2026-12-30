#!/usr/bin/env python3
"""Pause the G4 validation queue after 21 gate-required stages and run an interim gate."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE = Path("/data/swirl-with-pam")
REPO = WORKSPACE / "repo"
OUT_ROOT = REPO / "outputs" / "paper_pam" / "g4_v3"
EVAL_STATUS = OUT_ROOT / "eval_queue_status.json"
EVAL_LOG = WORKSPACE / "logs" / "g4_v3_eval_queue.log"
PAUSE_LOG = WORKSPACE / "logs" / "g4_v3_pause_after_gate_inputs.log"
GATE_LOG = WORKSPACE / "logs" / "g4_v3_gate_val_stage21.log"
GATE_OUTPUT = OUT_ROOT / "gates" / "validation_stage21"
COMPARE = REPO / "scripts" / "compare_arms.py"
PY = WORKSPACE / "envs" / "swirl" / "bin" / "python"
LOCK = WORKSPACE / "tmp" / "g4_v3_pause_after_gate_inputs.lock"
SEEDS = (42, 43, 44)
EXPECTED_REQUIRED = 21


def now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def log(message: str) -> None:
    print(f"{now()} {message}", flush=True)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def pid_alive(pid: int) -> bool:
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text(encoding="utf-8")
        if stat.rsplit(")", 1)[1].split()[0] == "Z":
            return False
    except (OSError, IndexError):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def descendants(root_pid: int) -> list[int]:
    children: dict[int, list[int]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            text = (entry / "stat").read_text(encoding="utf-8")
            rest = text.rsplit(")", 1)[1].split()
            ppid = int(rest[1])
        except (OSError, IndexError, ValueError):
            continue
        children.setdefault(ppid, []).append(int(entry.name))
    result: list[int] = []
    stack = [root_pid]
    while stack:
        parent = stack.pop()
        for child in children.get(parent, []):
            if child not in result:
                result.append(child)
                stack.append(child)
    return result


def terminate_descendants(root_pid: int) -> list[int]:
    pids = descendants(root_pid)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.time() + 3.0
    while time.time() < deadline and any(pid_alive(pid) for pid in pids):
        time.sleep(0.1)
    for pid in pids:
        if pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    return pids


def gate_arm_specs() -> list[str]:
    specs: list[str] = []
    missing: list[str] = []
    for seed in SEEDS:
        arms = (
            ("pam_full", OUT_ROOT / "full" / "evaluations" / f"pam_full_s{seed}.json"),
            ("full", OUT_ROOT / "full" / "evaluations" / f"full_s{seed}.json"),
            (
                "no_pam_reward",
                OUT_ROOT / "no_pam_reward" / "evaluations" / f"no_pam_reward_s{seed}.json",
            ),
            (
                "full_fdm_pam",
                OUT_ROOT / "full" / "evaluations" / f"full_fdm_pam_s{seed}.json",
            ),
            (
                "full_fdm_copy",
                OUT_ROOT / "full" / "evaluations" / f"full_fdm_copy_s{seed}.json",
            ),
            (
                "no_pam_reward_fdm_pam",
                OUT_ROOT
                / "no_pam_reward"
                / "evaluations"
                / f"no_pam_reward_fdm_pam_s{seed}.json",
            ),
            (
                "two_body_fdm_copy",
                OUT_ROOT / "two_body" / "evaluations" / f"two_body_fdm_copy_s{seed}.json",
            ),
        )
        for name, path in arms:
            if not path.is_file():
                missing.append(str(path))
            specs.append(f"{name}@{seed}={path}")
    if missing:
        raise FileNotFoundError(f"missing gate-required artifacts: {missing}")
    return specs


def pause_queue(status: dict) -> dict:
    pid_raw = status.get("supervisor_pid")
    if not pid_raw:
        raise RuntimeError("eval queue status has no supervisor_pid")
    pid = int(pid_raw)
    if not pid_alive(pid):
        raise RuntimeError(f"eval queue supervisor pid {pid} is not alive")
    os.kill(pid, signal.SIGSTOP)
    time.sleep(0.2)
    killed = terminate_descendants(pid)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    deadline = time.time() + 5.0
    while time.time() < deadline and pid_alive(pid):
        time.sleep(0.1)
    if pid_alive(pid):
        raise RuntimeError(f"failed to stop eval queue supervisor pid {pid}")
    log(f"paused queue pid={pid} and terminated optional-stage descendants={killed}")

    latest = read_json(EVAL_STATUS) or status
    latest["status"] = "paused_after_gate_required"
    latest["updated_at"] = now()
    latest["paused_at"] = now()
    latest["pause_reason"] = (
        "21 gate-required validation stages completed; 18 optional full-arm FDM "
        "control stages deferred pending interim gate review."
    )
    jobs = latest.get("jobs") or {}
    reset_jobs: list[str] = []
    for name, job in jobs.items():
        if job.get("gate_required"):
            if job.get("status") != "success":
                raise RuntimeError(f"gate-required job not successful: {name}={job.get('status')}")
            continue
        if job.get("status") in {"running", "failed"}:
            job["status"] = "pending"
            job["started_at"] = None
            job["finished_at"] = None
            job["error"] = None
            job["progress"] = {}
            reset_jobs.append(name)
    latest["interim_gate"] = {"status": "pending", "output_dir": str(GATE_OUTPUT)}
    write_json_atomic(EVAL_STATUS, latest)
    with EVAL_LOG.open("a", encoding="utf-8") as handle:
        handle.write(
            f"{now()} PAUSED after_gate_required required_success=21 "
            f"reset_optional={reset_jobs} pid={pid}\n"
        )
    log(f"wrote paused status; reset optional jobs={reset_jobs}")
    return latest


def run_interim_gate() -> int:
    specs = gate_arm_specs()
    GATE_OUTPUT.mkdir(parents=True, exist_ok=True)
    command = [
        str(PY),
        str(COMPARE),
        "--bootstrap_samples",
        "2000",
        "--seed",
        "42",
        "--alpha",
        "0.05",
        "--expected_split",
        "val",
        "--require_training_seeds",
        "42,43,44",
        "--h1_arm",
        "pam_full",
        "--h2_candidate",
        "full",
        "--h2_control",
        "no_pam_reward",
        "--h3_candidate",
        "full_fdm_pam",
        "--h3_control_copy",
        "full_fdm_copy",
        "--h3_control_no_pam",
        "no_pam_reward_fdm_pam",
        "--h3_support",
        "two_body_fdm_copy",
        "--allow_failure",
    ]
    for spec in specs:
        command.extend(["--arm", spec])
    command.extend(["--output_dir", str(GATE_OUTPUT)])

    started = now()
    status_payload = read_json(EVAL_STATUS) or {}
    status_payload["status"] = "paused_after_gate_required"
    status_payload["updated_at"] = now()
    status_payload["interim_gate"] = {
        "status": "running",
        "started_at": started,
        "output_dir": str(GATE_OUTPUT),
        "scope": "21 gate-required validation artifacts; 18 optional full-arm FDM controls deferred; validation-only; locked test not run",
    }
    write_json_atomic(EVAL_STATUS, status_payload)
    log(f"running interim gate command={' '.join(command)}")
    with GATE_LOG.open("ab") as handle:
        handle.write(
            f"\n[{now()}] interim gate command={' '.join(command)}\n".encode("utf-8")
        )
        handle.flush()
        result = subprocess.run(
            command,
            cwd=str(REPO),
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    report_path = GATE_OUTPUT / "gate_report.json"
    report = read_json(report_path)
    if result.returncode != 0 or not isinstance(report, dict):
        status_payload["interim_gate"].update(
            {
                "status": "failed",
                "finished_at": now(),
                "returncode": result.returncode,
                "report_path": str(report_path),
            }
        )
        status_payload["updated_at"] = now()
        write_json_atomic(EVAL_STATUS, status_payload)
        log(f"interim gate failed rc={result.returncode} report={report_path}")
        return result.returncode or 1
    gates = {
        name: {
            "passed": bool(gate.get("passed")),
            "base_passed": bool(gate.get("base_passed")),
            "p_value": gate.get("p_value"),
            "holm_p": gate.get("holm_p"),
            "reasons": list(gate.get("reasons") or []),
        }
        for name, gate in (report.get("gates") or {}).items()
    }
    summary = {
        "status": "success",
        "started_at": started,
        "finished_at": now(),
        "returncode": 0,
        "output_dir": str(GATE_OUTPUT),
        "report_path": str(report_path),
        "markdown_path": str(GATE_OUTPUT / "gate_report.md"),
        "csv_path": str(GATE_OUTPUT / "gate_summary.csv"),
        "claim_eligible": bool(report.get("claim_eligible")),
        "gates": gates,
        "scope": "21 gate-required validation artifacts; 18 optional full-arm FDM controls deferred; validation-only; locked test not run",
    }
    status_payload["interim_gate"] = summary
    status_payload["updated_at"] = now()
    write_json_atomic(EVAL_STATUS, status_payload)
    log(
        "interim gate completed "
        f"claim_eligible={summary['claim_eligible']} "
        f"gates={ {name: item['passed'] for name, item in gates.items()} } "
        f"report={report_path}"
    )
    return 0


def main() -> int:
    PAUSE_LOG.parent.mkdir(parents=True, exist_ok=True)
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    lock_handle = LOCK.open("a+", encoding="utf-8")
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_handle.close()
        print("pause watcher already running", flush=True)
        return 1
    lock_handle.seek(0)
    lock_handle.truncate()
    lock_handle.write(f"{os.getpid()}\n")
    lock_handle.flush()
    log(f"pause watcher started pid={os.getpid()}")
    try:
        while True:
            status = read_json(EVAL_STATUS)
            if isinstance(status, dict):
                jobs = status.get("jobs") or {}
                successes = sum(
                    1
                    for job in jobs.values()
                    if job.get("gate_required") and job.get("status") == "success"
                )
                if successes >= EXPECTED_REQUIRED:
                    log(f"gate-required successes={successes}; pausing before optional controls")
                    paused = pause_queue(status)
                    if int(paused.get("supervisor_pid") or 0) != int(status.get("supervisor_pid") or 0):
                        raise RuntimeError("supervisor pid changed while pausing")
                    return run_interim_gate()
                if status.get("status") == "failed":
                    log(f"queue failed before gate inputs completed: {status.get('error')}")
                    return 2
                pid = status.get("supervisor_pid")
                if pid and not pid_alive(int(pid)):
                    time.sleep(1.0)
                    refreshed = read_json(EVAL_STATUS)
                    if isinstance(refreshed, dict):
                        jobs2 = refreshed.get("jobs") or {}
                        successes2 = sum(
                            1
                            for job in jobs2.values()
                            if job.get("gate_required") and job.get("status") == "success"
                        )
                        if successes2 >= EXPECTED_REQUIRED:
                            continue
                    log(f"queue supervisor pid={pid} is not alive before gate inputs completed")
                    return 2
            time.sleep(0.5)
    except Exception as exc:
        log(f"pause watcher failed: {type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        lock_handle.close()


if __name__ == "__main__":
    raise SystemExit(main())
