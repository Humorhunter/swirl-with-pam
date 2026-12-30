#!/usr/bin/env python3
"""Audit raw trajectory data and/or tokenized FDM/IDM/PAM datasets."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (REPO_ROOT / "src", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from experiment_pipeline.common import flatten_mapping
from experiment_pipeline.data_audit import (
    CANONICAL_SPLITS,
    TASKS,
    audit_raw_dataset,
    audit_tokenized_datasets,
    write_audit_report,
)
from experiment_pipeline.tracking import ExperimentTracker, TrackingSettings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_root", type=Path, required=True)
    parser.add_argument(
        "--raw_dataset_root",
        type=Path,
        default=None,
        help="Raw dataset root; defaults to --dataset_root",
    )
    parser.add_argument(
        "--tokenized_root",
        type=Path,
        default=None,
        help="Tokenized root to audit; defaults to <dataset_root>/tokenized",
    )
    parser.add_argument("--mode", choices=["raw", "tokenized", "all"], default="all")
    parser.add_argument("--tokenizer_path", type=str, default=None)
    parser.add_argument("--context_len", type=int, default=3)
    parser.add_argument("--gen_len", type=int, default=2)
    parser.add_argument("--frame_token_length", type=int, default=1024)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--splits", nargs="+", default=list(CANONICAL_SPLITS))
    parser.add_argument("--require_splits", nargs="+", default=["train", "val"])
    parser.add_argument("--include_sft", dest="include_sft", action="store_true", default=True)
    parser.add_argument("--no_sft", dest="include_sft", action="store_false")
    parser.add_argument("--max_samples_per_dataset", type=int, default=None)
    parser.add_argument("--check_vq_files", dest="check_vq_files", action="store_true", default=True)
    parser.add_argument("--no_check_vq_files", dest="check_vq_files", action="store_false")
    parser.add_argument("--allow_gaps", dest="allow_gaps", action="store_true", default=True)
    parser.add_argument("--no_allow_gaps", dest="allow_gaps", action="store_false")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--swanlab_project", type=str, default=None)
    parser.add_argument("--swanlab_mode", type=str, default=None)
    parser.add_argument("--swanlab_run_name", type=str, default=None)
    parser.add_argument("--no_track", action="store_true")
    return parser.parse_args()


def _tokenizer_ids(path: str | None):
    if not path:
        return None, None
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path)
    eos_id = tokenizer.eos_token_id
    eoi_ids = tokenizer.encode("<eoi>", add_special_tokens=False)
    eoi_id = int(eoi_ids[-1]) if eoi_ids else None
    return eoi_id, eos_id


def main() -> int:
    args = parse_args()
    raw_root = args.raw_dataset_root or args.dataset_root
    tokenized_root = args.tokenized_root or (args.dataset_root / "tokenized")
    if args.no_track:
        os.environ["SWIRL_TRACK_MODE"] = "disabled"
    if args.swanlab_project:
        os.environ["SWIRL_TRACK_PROJECT"] = args.swanlab_project
    if args.swanlab_mode:
        os.environ["SWIRL_TRACK_MODE"] = args.swanlab_mode
    if args.swanlab_run_name:
        os.environ["SWIRL_TRACK_RUN_NAME"] = args.swanlab_run_name

    settings = TrackingSettings.from_env(
        project="swirl-pam-data-audit",
        run_name=f"audit-{args.mode}-{args.dataset_root.name}",
        log_dir=args.output.parent / "tracking",
        job_type="audit",
        tags=["data-audit", args.mode],
    )
    if args.no_track:
        settings.mode = "disabled"
    tracker = ExperimentTracker(settings, config=vars(args) | {"output": str(args.output)})
    try:
        eoi_id, eos_id = _tokenizer_ids(args.tokenizer_path)
        report: Dict[str, Any]
        if args.mode == "raw":
            report = audit_raw_dataset(
                raw_root,
                context_len=args.context_len,
                gen_len=args.gen_len,
                check_vq_files=args.check_vq_files,
                allow_gaps=args.allow_gaps,
                frame_token_length=args.frame_token_length,
            )
        elif args.mode == "tokenized":
            check_raw = args.raw_dataset_root or (
                args.dataset_root if tokenized_root.name != "tokenized" else None
            )
            report = audit_tokenized_datasets(
                args.dataset_root,
                context_len=args.context_len,
                gen_len=args.gen_len,
                frame_token_length=args.frame_token_length,
                eoi_id=eoi_id,
                eos_id=eos_id,
                tasks=args.tasks,
                splits=args.splits,
                include_sft=args.include_sft,
                max_samples_per_dataset=args.max_samples_per_dataset,
                require_splits=args.require_splits,
                tokenized_root=tokenized_root,
                raw_dataset_root=check_raw,
            )
        else:
            raw_report = audit_raw_dataset(
                raw_root,
                context_len=args.context_len,
                gen_len=args.gen_len,
                check_vq_files=args.check_vq_files,
                allow_gaps=args.allow_gaps,
                frame_token_length=args.frame_token_length,
            )
            tokenized_report = audit_tokenized_datasets(
                args.dataset_root,
                context_len=args.context_len,
                gen_len=args.gen_len,
                frame_token_length=args.frame_token_length,
                eoi_id=eoi_id,
                eos_id=eos_id,
                tasks=args.tasks,
                splits=args.splits,
                include_sft=args.include_sft,
                max_samples_per_dataset=args.max_samples_per_dataset,
                require_splits=args.require_splits,
                tokenized_root=tokenized_root,
                raw_dataset_root=raw_root,
            )
            summary = {
                **{
                    f"raw_{key}": value
                    for key, value in flatten_mapping(raw_report["summary"]).items()
                },
                **{
                    f"tokenized_{key}": value
                    for key, value in flatten_mapping(tokenized_report["summary"]).items()
                },
            }
            report = {
                "kind": "combined_data_audit",
                "dataset_root": str(args.dataset_root),
                "raw_dataset_root": str(raw_root),
                "tokenized_root": str(tokenized_root),
                "params": raw_report["params"] | tokenized_report["params"],
                "raw": raw_report,
                "tokenized": tokenized_report,
                "summary": summary,
                "errors": raw_report["errors"] + tokenized_report["errors"],
                "warnings": raw_report["warnings"] + tokenized_report["warnings"],
                "passed": raw_report["passed"] and tokenized_report["passed"],
            }
        write_audit_report(report, args.output, args.csv)
        metrics = {
            f"data_audit/{key}": value
            for key, value in flatten_mapping(report.get("summary", {})).items()
        }
        metrics["data_audit/passed"] = int(bool(report.get("passed")))
        metrics["data_audit/num_errors"] = len(report.get("errors", []))
        metrics["data_audit/num_warnings"] = len(report.get("warnings", []))
        tracker.log(metrics)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "csv": str(args.csv) if args.csv else None,
                    "passed": report.get("passed"),
                    "summary": report.get("summary"),
                    "errors": report.get("errors", [])[:10],
                    "warnings": report.get("warnings", [])[:10],
                },
                indent=2,
            )
        )
        tracker.finish("success")
        return 0 if report.get("passed") else 1
    except Exception as exc:
        tracker.finish("failed", f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
