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
import math
import os
import re
import tempfile
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

_RECORD_CACHE_LOCK = threading.Lock()
_RECORD_CACHE: dict[Path, tuple[tuple[int, int, int, int], dict[str, Any] | None]] = {}
_RECORD_CACHE_MAX_ENTRIES = 1024


def clear_record_cache() -> None:
    """Clear all cached history JSON records."""
    with _RECORD_CACHE_LOCK:
        _RECORD_CACHE.clear()


def _evict_record_cache(path: Path) -> None:
    key = path.resolve()
    with _RECORD_CACHE_LOCK:
        _RECORD_CACHE.pop(key, None)

HISTORY_DIRNAME = "history"
DEFAULT_KEEP = 300
MAX_INLINE_REPLAY_ROWS = 500
JOB_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")

_BULK_REPLAY_KEYS = ("smiles", "names", "y", "mof_names", "targets")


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
    if not JOB_ID_RE.fullmatch(job_id or ""):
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
    """Atomically replace one record and prune the oldest ones."""
    hist = history_dir(jobs_dir)
    path = _record_path(hist, str(record.get("job_id", "")))
    fd, name = tempfile.mkstemp(dir=hist, prefix=f".{path.stem}-", suffix=".json.tmp")
    tmp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    _evict_record_cache(path)
    prune_records(jobs_dir)
    return path


def _history_files(hist: Path) -> list[Path]:
    """Return history JSON files, skipping macOS ExFAT AppleDouble (``._*``) files."""
    return [p for p in hist.glob("*.json") if not p.name.startswith("._")]


def _read_record_cached(path: Path, st: os.stat_result | None = None) -> dict[str, Any] | None:
    key = path.resolve()
    if st is None:
        try:
            st = path.stat()
        except OSError:
            _evict_record_cache(path)
            return None
    sig = (st.st_mtime_ns, st.st_ctime_ns, st.st_size, st.st_ino)
    with _RECORD_CACHE_LOCK:
        cached = _RECORD_CACHE.get(key)
    if cached is not None and cached[0] == sig:
        return deepcopy(cached[1])
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None)
        data = parsed if isinstance(parsed, dict) else None
    except (json.JSONDecodeError, UnicodeDecodeError, OSError):
        data = None
    with _RECORD_CACHE_LOCK:
        if len(_RECORD_CACHE) >= _RECORD_CACHE_MAX_ENTRIES:
            _RECORD_CACHE.clear()
        _RECORD_CACHE[key] = (sig, data)
    return deepcopy(data)


def _sorted_history_entries(hist: Path) -> list[tuple[Path, os.stat_result]]:
    entries: list[tuple[Path, os.stat_result]] = []
    for path in _history_files(hist):
        try:
            entries.append((path, path.stat()))
        except OSError:
            _evict_record_cache(path)
    entries.sort(key=lambda item: (item[1].st_mtime_ns, item[0].name), reverse=True)
    return entries


def load_record(jobs_dir: Path, job_id: str) -> dict[str, Any] | None:
    path = _record_path(history_dir(jobs_dir), job_id)
    if not path.is_file():
        _evict_record_cache(path)
        return None
    return _read_record_cached(path)


def list_records(
    jobs_dir: Path,
    limit: int = 50,
    kind: str | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """Records newest first, optionally filtered by kind and/or status."""
    hist = history_dir(jobs_dir)
    cap = max(int(limit), 0)
    if cap == 0:
        return []
    out: list[dict[str, Any]] = []
    for path, st in _sorted_history_entries(hist):
        data = _read_record_cached(path, st)
        if data is None:
            continue
        if kind and data.get("kind") != kind:
            continue
        if status and data.get("status") != status:
            continue
        out.append(data)
        if len(out) >= cap:
            break
    return out


def delete_record(jobs_dir: Path, job_id: str) -> bool:
    path = _record_path(history_dir(jobs_dir), job_id)
    try:
        path.unlink()
    except (FileNotFoundError, IsADirectoryError):
        _evict_record_cache(path)
        return False
    _evict_record_cache(path)
    return True


def clear_records(jobs_dir: Path) -> int:
    hist = history_dir(jobs_dir)
    removed = 0
    for path in _history_files(hist):
        try:
            path.unlink()
            _evict_record_cache(path)
            removed += 1
        except OSError:
            continue
    return removed


def prune_records(jobs_dir: Path, keep: int = DEFAULT_KEEP) -> int:
    """Drop the oldest records beyond ``keep``. Returns how many were removed."""
    hist = history_dir(jobs_dir)
    entries = _sorted_history_entries(hist)
    removed = 0
    for path, _st in entries[max(int(keep), 0):]:
        try:
            path.unlink()
            _evict_record_cache(path)
            removed += 1
        except OSError:
            continue
    return removed


def compute_stats(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Counts by kind and status across a list of history records."""
    by_kind: dict[str, int] = {}
    by_status: dict[str, int] = {}
    total_sec = 0.0
    for rec in records:
        kind = rec.get("kind")
        status = rec.get("status")
        kind = kind if isinstance(kind, str) else "?"
        status = status if isinstance(status, str) else "?"
        by_kind[kind] = by_kind.get(kind, 0) + 1
        by_status[status] = by_status.get(status, 0) + 1
        duration = rec.get("duration_sec")
        if isinstance(duration, (int, float)) and math.isfinite(duration):
            total_sec += duration
    return {
        "total": len(records),
        "by_kind": by_kind,
        "by_status": by_status,
        "total_runtime_sec": round(total_sec, 1),
    }


_compute_stats = compute_stats


def stats(jobs_dir: Path) -> dict[str, Any]:
    """Counts by kind and status across the whole history."""
    return compute_stats(list_records(jobs_dir, limit=DEFAULT_KEEP))


def list_records_with_stats(
    jobs_dir: Path,
    limit: int = 50,
    kind: str | None = None,
    status: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan history once to return both filtered records and overall stats."""
    cap = max(int(limit), 0)
    all_records = list_records(jobs_dir, limit=max(DEFAULT_KEEP, cap))
    summary = compute_stats(all_records[:DEFAULT_KEEP])
    filtered = [
        rec
        for rec in all_records
        if (not kind or rec.get("kind") == kind)
        and (not status or rec.get("status") == status)
    ][:cap]
    return filtered, summary
