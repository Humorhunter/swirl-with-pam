#!/usr/bin/env python3
"""Create a local, content-addressed manifest for the shared-repository import."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_TREES = [
    "docs/shared_snapshot_20261220",
    "models",
    "checkpoints",
    "eval",
    "data",
    "outputs",
    "PhysicalAI-datasets",
]
LOCAL_FILE_SETS = ["src", "scripts", "tests", "configs"]
LOCAL_TOP_LEVEL = ["pytest.ini", "src/ssim_compat.py"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_summary(root: Path) -> dict:
    files = sorted(path for path in root.rglob("*") if path.is_file())
    tree_digest = hashlib.sha256()
    total_bytes = 0
    for path in files:
        relative = path.relative_to(root).as_posix()
        size = path.stat().st_size
        total_bytes += size
        tree_digest.update(f"{relative}\0{size}\0{sha256_file(path)}\n".encode())
    return {
        "files": len(files),
        "bytes": total_bytes,
        "tree_sha256": tree_digest.hexdigest(),
    }


def git_untracked() -> list[str]:
    output = subprocess.check_output(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"], cwd=ROOT, text=True
    )
    paths = []
    for line in output.splitlines():
        if line.startswith("?? "):
            paths.append(line[3:])
    return sorted(paths)


def file_entry(relative: str) -> dict:
    path = ROOT / relative
    return {"path": relative, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def main() -> None:
    imported = []
    for path in git_untracked():
        if path.startswith("docs/shared_snapshot_20261220/"):
            continue
        if not (ROOT / path).is_file():
            continue
        if path == "src/ssim_compat.py":
            continue
        imported.append(file_entry(path))

    snapshot = tree_summary(ROOT / "docs/shared_snapshot_20261220")
    artifacts = {}
    for relative in ARTIFACT_TREES:
        path = ROOT / relative
        if path.exists():
            artifacts[relative] = tree_summary(path)

    manifest = {
        "schema": "shared-import-manifest-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_repository": "/DATA/DATANAS1/wangh/swirl-with-pam",
        "destination_repository": str(ROOT),
        "access_mode": "read-only source; no source file was created, modified, or deleted",
        "merge_policy": "rsync --ignore-existing; local pre-existing/newer files retained",
        "local_compatibility_additions": [file_entry(path) for path in LOCAL_TOP_LEVEL],
        "snapshot": snapshot,
        "artifact_trees": artifacts,
        "imported_repository_files": imported,
    }
    output = ROOT / "docs/shared_snapshot_20261220/IMPORT_MANIFEST.json"
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"wrote {output} ({len(imported)} repository files)")


if __name__ == "__main__":
    main()
