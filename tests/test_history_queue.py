"""Unit tests for app/jobqueue.py and app/history.py (standard library only)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import history  # noqa: E402
from app.jobqueue import FifoJobLock  # noqa: E402


class FifoJobLockTests(unittest.TestCase):
    def test_jobs_run_in_submission_order(self):
        lock = FifoJobLock()
        order: list[int] = []
        gate = threading.Event()
        tickets = [lock.submit(f"j{i}", "encode") for i in range(6)]

        def work(i, ticket):
            gate.wait()
            with lock(ticket):
                order.append(i)
                time.sleep(0.005)

        # Start threads in reverse so the OS wake-up order is the opposite of FIFO.
        threads = [threading.Thread(target=work, args=(i, t)) for i, t in reversed(list(enumerate(tickets)))]
        for th in threads:
            th.start()
        gate.set()
        for th in threads:
            th.join(5)
        self.assertEqual(order, list(range(6)))

    def test_only_one_holder_at_a_time(self):
        lock = FifoJobLock()
        active = 0
        peak = 0
        guard = threading.Lock()

        def work(ticket):
            nonlocal active, peak
            with lock(ticket):
                with guard:
                    active += 1
                    peak = max(peak, active)
                time.sleep(0.003)
                with guard:
                    active -= 1

        threads = [threading.Thread(target=work, args=(lock.submit(f"j{i}", "x"),)) for i in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(5)
        self.assertEqual(peak, 1)

    def test_snapshot_reports_running_and_waiting(self):
        lock = FifoJobLock()
        a = lock.submit("a", "encode", "编码 8 个分子")
        b = lock.submit("b", "train")
        self.assertIsNone(lock.snapshot()["running"])  # submitted but nobody started yet
        with lock(a):
            snap = lock.snapshot()
            self.assertEqual(snap["running"]["job_id"], "a")
            self.assertEqual(snap["running"]["label"], "编码 8 个分子")
            self.assertEqual([q["job_id"] for q in snap["queued"]], ["b"])
            self.assertEqual(lock.position(b), 1)
        snap = lock.snapshot()
        self.assertEqual(snap["total"], 1)
        lock.drop(b)
        self.assertEqual(lock.snapshot()["total"], 0)

    def test_dropped_ticket_unblocks_the_next(self):
        lock = FifoJobLock()
        first = lock.submit("first", "x")
        second = lock.submit("second", "x")
        done = threading.Event()

        def run_second():
            with lock(second):
                done.set()

        th = threading.Thread(target=run_second)
        th.start()
        time.sleep(0.05)
        self.assertFalse(done.is_set())
        lock.drop(first)  # e.g. the request failed validation after submit()
        th.join(2)
        self.assertTrue(done.is_set())


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.jobs = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _save(self, job_id, kind="encode", status="done", **kw):
        rec = history.build_record(job_id, kind, status, **kw)
        history.save_record(self.jobs, rec)
        return rec

    def test_round_trip(self):
        t0 = time.time() - 3.0
        self._save("abc123", params={"分子数": 8}, summary={"耗时": "1.2 s"},
                   outputs=[{"folder": "outputs", "name": "x.npy"}], started_at=t0)
        rec = history.load_record(self.jobs, "abc123")
        self.assertEqual(rec["kind_label"], "分子编码")
        self.assertEqual(rec["params"], {"分子数": 8})
        self.assertGreaterEqual(rec["duration_sec"], 2.9)
        self.assertEqual(rec["outputs"][0]["name"], "x.npy")

    def test_list_is_newest_first_and_filterable(self):
        for i, kind in enumerate(["encode", "search", "cluster", "search"]):
            self._save(f"j{i}", kind=kind, status="error" if i == 2 else "done")
            path = history.history_dir(self.jobs) / f"j{i}.json"
            os.utime(path, (1_700_000_000 + i, 1_700_000_000 + i))
        self.assertEqual([r["job_id"] for r in history.list_records(self.jobs)], ["j3", "j2", "j1", "j0"])
        self.assertEqual([r["job_id"] for r in history.list_records(self.jobs, kind="search")], ["j3", "j1"])
        self.assertEqual([r["job_id"] for r in history.list_records(self.jobs, status="error")], ["j2"])
        self.assertEqual(len(history.list_records(self.jobs, limit=2)), 2)
        st = history.stats(self.jobs)
        self.assertEqual(st["by_kind"]["search"], 2)
        self.assertEqual(st["by_status"]["error"], 1)

    def test_prune_keeps_newest(self):
        for i in range(7):
            self._save(f"p{i}")
            os.utime(history.history_dir(self.jobs) / f"p{i}.json", (1_700_000_000 + i,) * 2)
        removed = history.prune_records(self.jobs, keep=3)
        self.assertEqual(removed, 4)
        self.assertEqual({r["job_id"] for r in history.list_records(self.jobs)}, {"p4", "p5", "p6"})

    def test_delete_and_clear(self):
        self._save("d1")
        self._save("d2")
        self.assertTrue(history.delete_record(self.jobs, "d1"))
        self.assertFalse(history.delete_record(self.jobs, "d1"))
        self.assertEqual(history.clear_records(self.jobs), 1)
        self.assertEqual(history.list_records(self.jobs), [])

    def test_path_traversal_ids_are_refused(self):
        for bad in ("../evil", "a/b", "", "x" * 65, "a.b"):
            with self.assertRaises(ValueError):
                history.load_record(self.jobs, bad)

    def test_corrupt_files_are_skipped(self):
        self._save("good")
        (history.history_dir(self.jobs) / "bad.json").write_text("{not json", encoding="utf-8")
        (history.history_dir(self.jobs) / "list.json").write_text(json.dumps([1, 2]), encoding="utf-8")
        self.assertEqual([r["job_id"] for r in history.list_records(self.jobs)], ["good"])
        self.assertIsNone(history.load_record(self.jobs, "bad"))

    def test_appledouble_files_are_ignored(self):
        self._save("good")
        appledouble = history.history_dir(self.jobs) / "._good.json"
        appledouble.write_bytes(b"\x00\x05\x16\x07\xff\xfe")
        self.assertEqual([r["job_id"] for r in history.list_records(self.jobs)], ["good"])
        self.assertEqual(history.prune_records(self.jobs, keep=1), 0)
        self.assertTrue(appledouble.is_file())
        self.assertEqual(history.clear_records(self.jobs), 1)
        self.assertEqual(history.list_records(self.jobs), [])
        self.assertTrue(appledouble.is_file())

    def test_list_records_with_stats_parses_each_file_once_and_caches(self):
        from unittest import mock

        history.clear_record_cache()
        for i, kind in enumerate(["encode", "search", "cluster"]):
            self._save(f"c{i}", kind=kind, status="error" if i == 1 else "done")
            path = history.history_dir(self.jobs) / f"c{i}.json"
            os.utime(path, (1_700_000_000 + i, 1_700_000_000 + i))

        with mock.patch.object(history.json, "loads", wraps=history.json.loads) as spy:
            records, st = history.list_records_with_stats(self.jobs, limit=2, kind="encode")
            self.assertEqual([r["job_id"] for r in records], ["c0"])
            self.assertEqual(st["total"], 3)
            self.assertEqual(st["by_kind"], {"encode": 1, "search": 1, "cluster": 1})
            self.assertEqual(st["by_status"], {"done": 2, "error": 1})
            self.assertEqual(spy.call_count, 3)

            # Second call with no file changes should hit the per-file cache (0 JSON parses).
            records2, st2 = history.list_records_with_stats(self.jobs, limit=50)
            self.assertEqual([r["job_id"] for r in records2], ["c2", "c1", "c0"])
            self.assertEqual(st2, st)
            self.assertEqual(spy.call_count, 3)

            # Saving an updated record invalidates its cache entry and parses only the changed file.
            self._save("c0", kind="encode", status="error")
            records3, st3 = history.list_records_with_stats(self.jobs, limit=50)
            self.assertEqual(spy.call_count, 4)
            self.assertEqual(st3["by_status"]["error"], 2)
            self.assertEqual(len(records3), 3)

            # Deleting and clearing immediately reflect in results.
            self.assertTrue(history.delete_record(self.jobs, "c1"))
            records4, st4 = history.list_records_with_stats(self.jobs, limit=50)
            self.assertEqual(st4["total"], 2)
            self.assertEqual(len(records4), 2)
            self.assertEqual(history.clear_records(self.jobs), 2)
            records5, st5 = history.list_records_with_stats(self.jobs, limit=50)
            self.assertEqual(records5, [])
            self.assertEqual(st5["total"], 0)


if __name__ == "__main__":
    unittest.main()
