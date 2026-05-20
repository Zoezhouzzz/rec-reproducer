"""I/O helpers: JSON persistence, hashing, meta.json, checkpoint, dataset logging.

These helpers are deliberately dependency-free (stdlib only) so every skill can
import them without pulling heavy packages.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# --------------------------------------------------------------------------- #
# Path helpers
# --------------------------------------------------------------------------- #
def repo_root() -> Path:
    """Return the rec-reproducer repository root (parent of `common/`)."""
    return Path(__file__).resolve().parent.parent


def outputs_dir(paper_id: str, skill: str | None = None) -> Path:
    base = repo_root() / "outputs" / paper_id
    if skill:
        base = base / skill
    base.mkdir(parents=True, exist_ok=True)
    return base


def dataset_dir(paper_id: str) -> Path:
    base = repo_root() / "dataset" / paper_id
    base.mkdir(parents=True, exist_ok=True)
    return base


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #
def save_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    return path


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- #
# Hashing
# --------------------------------------------------------------------------- #
def hash_input(data: Any) -> str:
    """Stable short hash for arbitrary JSON-serialisable input (or a file path)."""
    if isinstance(data, (str, Path)) and Path(str(data)).exists():
        h = hashlib.sha256()
        with open(data, "rb") as fh:
            for chunk in iter(lambda: fh.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()[:8]
    blob = json.dumps(data, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:8]


# --------------------------------------------------------------------------- #
# meta.json  (spec §0.2)
# --------------------------------------------------------------------------- #
def write_meta(
    skill_dir: str | Path,
    *,
    skill: str,
    input_hash: str,
    output_hash: str,
    status: str,
    wall_time_seconds: float,
    extra: dict | None = None,
) -> Path:
    meta = {
        "skill": skill,
        "timestamp": utc_now(),
        "input_hash": input_hash,
        "output_hash": output_hash,
        "status": status,
        "wall_time_seconds": round(wall_time_seconds, 3),
    }
    if extra:
        meta.update(extra)
    return save_json(meta, Path(skill_dir) / "meta.json")


# --------------------------------------------------------------------------- #
# Checkpoint  (spec §0.3)
# --------------------------------------------------------------------------- #
def save_checkpoint(paper_id: str, skill: str) -> None:
    cp = outputs_dir(paper_id) / ".checkpoint"
    cp.write_text(skill, encoding="utf-8")


def read_checkpoint(paper_id: str) -> str | None:
    cp = repo_root() / "outputs" / paper_id / ".checkpoint"
    return cp.read_text(encoding="utf-8").strip() if cp.exists() else None


# --------------------------------------------------------------------------- #
# Dataset log  (spec §5)
# --------------------------------------------------------------------------- #
def log_to_dataset(paper_id: str, record: dict) -> None:
    """Append one experience record to dataset/{paper_id}/records.jsonl."""
    record.setdefault("paper_id", paper_id)
    record.setdefault("timestamp", utc_now())
    line = json.dumps(record, ensure_ascii=False, default=str)
    with open(dataset_dir(paper_id) / "records.jsonl", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# --------------------------------------------------------------------------- #
# Pipeline log
# --------------------------------------------------------------------------- #
def pipeline_log(paper_id: str, message: str) -> None:
    log_dir = repo_root() / "outputs" / paper_id / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = utc_now()
    with open(log_dir / "pipeline.log", "a", encoding="utf-8") as fh:
        fh.write(f"[{stamp}] {message}\n")
    print(f"[pipeline] {message}", flush=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Timer:
    """Context manager returning elapsed wall time in seconds."""

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc) -> None:
        self.elapsed = time.perf_counter() - self._t0

    @property
    def seconds(self) -> float:
        return getattr(self, "elapsed", time.perf_counter() - self._t0)
