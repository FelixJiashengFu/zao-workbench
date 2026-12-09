"""Durable run history for the workbench.

In-memory ``_jobs`` entries vanish when the server restarts, so every finished
task also writes one small JSON record under ``jobs/history/``. A record keeps
what you need to recognise a run later — kind, engine, parameters, headline
metrics, the files it produced — and deliberately not the payload itself
(embedding matrices and logs already live in ``outputs/`` and ``jobs/``).

Standard library only: importable without numpy, torch or RDKit.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

HISTORY_DIRNAME = "history"
DEFAULT_KEEP = 300
MAX_INLINE_REPLAY_ROWS = 500
JOB_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")

_BULK_REPLAY_KEYS = ("smiles", "names", "y", "mof_names")


def compact_replay(replay: dict[str, Any]) -> dict[str, Any]:
    """Keep replay payloads compact by capping inline molecule/MOF arrays.

    Batches up to ``MAX_INLINE_REPLAY_ROWS`` are stored inline so History can
    restore them immediately. Larger batches omit the inline sequences and
    rely on ``source_csv`` (when available) plus ``truncated`` / ``total_rows``.
    """
    out: dict[str, Any] = {}
    bulk_max = 0
    for key in _BULK_REPLAY_KEYS:
        val = replay.get(key)
        if isinstance(val, list):
            bulk_max = max(bulk_max, len(val))

    truncated = bulk_max > MAX_INLINE_REPLAY_ROWS
    for key, val in replay.items():
        if val is None:
            continue
        if truncated and key in _BULK_REPLAY_KEYS and isinstance(val, list):
            continue
        out[key] = val

    if truncated:
        out["truncated"] = True
        out["total_rows"] = bulk_max
    return out

KIND_LABELS = {
    "encode": "分子编码",
    "train": "模型训练",
    "predict": "性质预测",
    "scaffold": "骨架划分",
    "search": "相似性检索",
    "cluster": "聚类与挑选",
    "egmof_generate": "MOF 生成",
    "egmof_cif": "CIF 构建",
}


def history_dir(jobs_dir: Path) -> Path:
    path = jobs_dir / HISTORY_DIRNAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def _record_path(hist_dir: Path, job_id: str) -> Path:
    if not JOB_ID_RE.match(job_id or ""):
        raise ValueError(f"非法的任务 ID: {job_id!r}")
    return hist_dir / f"{job_id}.json"


def build_record(
    job_id: str,
    kind: str,
    status: str,
    *,
    engine: str = "local",
    params: dict[str, Any] | None = None,
    summary: dict[str, Any] | None = None,
    outputs: list[dict[str, str]] | None = None,
    replay: dict[str, Any] | None = None,
    error: str | None = None,
    started_at: float | None = None,
    finished_at: float | None = None,
) -> dict[str, Any]:
    """Assemble one history record. ``params`` and ``summary`` stay small and JSON-safe."""
    finished = finished_at if finished_at is not None else time.time()
    duration = None
    if started_at is not None:
        duration = round(max(finished - started_at, 0.0), 2)
    rec: dict[str, Any] = {
        "job_id": job_id,
        "kind": kind,
        "kind_label": KIND_LABELS.get(kind, kind),
        "status": status,
        "engine": engine,
        "params": params or {},
        "summary": summary or {},
        "outputs": outputs or [],
        "error": error,
        "started_at": round(started_at, 3) if started_at is not None else None,
        "finished_at": round(finished, 3),
        "finished_text": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(finished)),
        "duration_sec": duration,
    }
    if replay is not None:
        rec["replay"] = compact_replay(replay)
    return rec


def save_record(jobs_dir: Path, record: dict[str, Any]) -> Path:
    """Write one record, then prune the oldest ones. Never raises on disk trouble."""
    hist = history_dir(jobs_dir)
    path = _record_path(hist, str(record.get("job_id", "")))
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)
    prune_records(jobs_dir)
    return path


def _history_files(hist: Path) -> list[Path]:
    """Return history JSON files, skipping macOS ExFAT AppleDouble (``._*``) files."""
    return [p for p in hist.glob("*.json") if not p.name.startswith("._")]


def load_record(jobs_dir: Path, job_id: str) -> dict[str, Any] | None:
    path = _record_path(history_dir(jobs_dir), job_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        return None
    return data if isinstance(data, dict) else None


def list_records(
    jobs_dir: Path,
    limit: int = 50,
    kind: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """Records newest first, optionally filtered by kind and/or status."""
    hist = history_dir(jobs_dir)
    files = sorted(_history_files(hist), key=lambda p: p.stat().st_mtime, reverse=True)
    out: list[dict[str, Any]] = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            continue
        if not isinstance(data, dict):
            continue
        if kind and data.get("kind") != kind:
            continue
        if status and data.get("status") != status:
            continue
        out.append(data)
        if len(out) >= max(int(limit), 0):
            break
    return out


def delete_record(jobs_dir: Path, job_id: str) -> bool:
    path = _record_path(history_dir(jobs_dir), job_id)
    if not path.is_file():
        return False
    path.unlink()
    return True


def clear_records(jobs_dir: Path) -> int:
    hist = history_dir(jobs_dir)
    removed = 0
    for path in _history_files(hist):
        try:
            path.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def prune_records(jobs_dir: Path, keep: int = DEFAULT_KEEP) -> int:
    """Drop the oldest records beyond ``keep``. Returns how many were removed."""
    hist = history_dir(jobs_dir)
    files = sorted(_history_files(hist), key=lambda p: p.stat().st_mtime, reverse=True)
    removed = 0
    for path in files[max(int(keep), 0):]:
        try:
            path.unlink()
            removed += 1
        except OSError:
            continue
    return removed


def _compute_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate counts and runtime across a list of history records."""
    by_kind: dict[str, int] = {}
    by_status: dict[str, int] = {}
    total_sec = 0.0
    for rec in records:
        by_kind[rec.get("kind", "?")] = by_kind.get(rec.get("kind", "?"), 0) + 1
        by_status[rec.get("status", "?")] = by_status.get(rec.get("status", "?"), 0) + 1
        if isinstance(rec.get("duration_sec"), (int, float)):
            total_sec += float(rec["duration_sec"])
    return {
        "total": len(records),
        "by_kind": by_kind,
        "by_status": by_status,
        "total_runtime_sec": round(total_sec, 1),
    }


def stats(jobs_dir: Path) -> dict[str, Any]:
    """Counts by kind and status across the whole history."""
    return _compute_stats(list_records(jobs_dir, limit=DEFAULT_KEEP))


def list_records_with_stats(
    jobs_dir: Path,
    limit: int = 50,
    kind: str | None = None,
    status: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan history once to return both filtered records and overall stats."""
    all_records = list_records(jobs_dir, limit=DEFAULT_KEEP)
    summary = _compute_stats(all_records)
    cap = max(int(limit), 0)
    filtered = [
        rec
        for rec in all_records
        if (not kind or rec.get("kind") == kind)
        and (not status or rec.get("status") == status)
    ][:cap]
    return filtered, summary
