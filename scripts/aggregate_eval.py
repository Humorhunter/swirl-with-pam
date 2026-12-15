#!/usr/bin/env python3
"""Aggregate trajectory evaluation JSON files into a CSV table."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def infer_seed(path: Path, summary: Dict[str, Any]):
    if "seed" in summary:
        return summary["seed"]
    match = re.search(r"seed[_-]?(\d+)", path.name)
    return int(match.group(1)) if match else ""


def flatten(path: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    summary = payload.get("summary", payload)
    row = dict(summary)
    row["source"] = str(path)
    row["seed"] = infer_seed(path, summary)
    return row


def main():
    args = parse_args()
    rows: List[Dict[str, Any]] = []
    keys: List[str] = []
    for path in args.inputs:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        row = flatten(path, payload)
        rows.append(row)
        for key in row:
            if key not in keys:
                keys.append(key)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows -> {args.output}")


if __name__ == "__main__":
    main()
