"""Unit tests for app/jobqueue.py and app/history.py (standard library only)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import chdir
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import history  # noqa: E402
from app.jobqueue import FifoJobLock, QueueFullError  # noqa: E402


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

    def test_dropped_queued_ticket_is_not_acquired_or_reinserted(self):
        lock = FifoJobLock()
        first = lock.submit("first", "encode")
        second = lock.submit("second", "train")
        third = lock.submit("third", "predict")

        release_first = threading.Event()
        first_entered = threading.Event()
        second_exited = threading.Event()
        second_ran = False
        third_ran = threading.Event()

        def run_first():
            with lock(first):
                first_entered.set()
                release_first.wait(2)

        def run_second():
            nonlocal second_ran
            with lock(second) as t:
                if not t.dropped:
                    second_ran = True
            second_exited.set()

        def run_third():
            with lock(third) as t:
                if not t.dropped:
                    third_ran.set()

        t1 = threading.Thread(target=run_first)
        t2 = threading.Thread(target=run_second)
        t3 = threading.Thread(target=run_third)
        t1.start()
        self.assertTrue(first_entered.wait(2))
        t2.start()
        t3.start()
        time.sleep(0.05)

        # Drop the queued middle ticket while first is still running.
        lock.drop(second)
        snap = lock.snapshot()
        self.assertEqual([q["job_id"] for q in snap["queued"]], ["third"])
        self.assertTrue(second_exited.wait(2), "dropped ticket waiter should wake and exit immediately")
        self.assertFalse(second_ran)
        self.assertIsNone(second.started_at)

        release_first.set()
        t1.join(2)
        t2.join(2)
        t3.join(2)
        self.assertTrue(third_ran.is_set())
        self.assertEqual(lock.snapshot()["total"], 0)

    def test_dropped_ticket_before_acquire_never_enters_queue(self):
        lock = FifoJobLock()
        ticket = lock.submit("early", "encode")
        lock.drop(ticket)
        with lock(ticket) as t:
            self.assertTrue(t.dropped)
            self.assertIsNone(t.started_at)
            self.assertEqual(lock.snapshot()["total"], 0)

    def test_dropping_current_holder_leaves_slot_held_until_exit(self):
        lock = FifoJobLock()
        first = lock.submit("first", "encode")
        second = lock.submit("second", "train")
        with lock(first):
            lock.drop(first)
            snapshot = lock.snapshot()
            self.assertEqual(snapshot["running"]["job_id"], "first")
            self.assertEqual(lock.position(second), 1)
        with lock(second):
            self.assertEqual(lock.snapshot()["running"]["job_id"], "second")

    def test_max_queue_size_enforced_and_reclaimed(self):
        lock = FifoJobLock(max_queue_size=2)
        self.assertEqual(lock.max_queue_size, 2)
        t1 = lock.submit("j1", "encode")
        t2 = lock.submit("j2", "encode")
        with self.assertRaises(QueueFullError):
            lock.submit("j3", "encode")
        self.assertEqual(lock.snapshot()["total"], 2)

        # Finishing the running ticket frees a slot.
        with lock(t1):
            pass
        t3 = lock.submit("j3", "encode")
        self.assertEqual(lock.snapshot()["total"], 2)

        # Dropping a waiting ticket also frees a slot.
        lock.drop(t2)
        t4 = lock.submit("j4", "encode")
        self.assertEqual(lock.snapshot()["total"], 2)
        lock.drop(t3)
        lock.drop(t4)
        self.assertEqual(lock.snapshot()["total"], 0)

    def test_max_queue_size_validation_and_unbounded(self):
        with self.assertRaises(ValueError):
            FifoJobLock(max_queue_size=0)
        with self.assertRaises(ValueError):
            FifoJobLock(max_queue_size=-5)

        unbounded = FifoJobLock(max_queue_size=None)
        tickets = [unbounded.submit(f"u{i}", "encode") for i in range(40)]
        self.assertEqual(unbounded.snapshot()["total"], 40)
        for t in tickets:
            unbounded.drop(t)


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

    def test_cached_record_returns_independent_nested_values(self):
        self._save("cached", replay={"smiles": ["CC"]}, params={"count": 1})
        first = history.load_record(self.jobs, "cached")
        first["replay"]["smiles"].append("CO")
        first["params"]["count"] = 2
        again = history.load_record(self.jobs, "cached")
        self.assertEqual(again["replay"]["smiles"], ["CC"])
        self.assertEqual(again["params"]["count"], 1)

    def test_failed_history_replace_keeps_previous_record_and_removes_temp_file(self):
        self._save("stable", status="done")
        with mock.patch.object(Path, "replace", side_effect=PermissionError("busy")):
            with self.assertRaises(PermissionError):
                self._save("stable", status="error")
        self.assertEqual(history.load_record(self.jobs, "stable")["status"], "done")
        self.assertEqual([path.name for path in history.history_dir(self.jobs).iterdir()], ["stable.json"])

    def test_invalid_history_stats_values_do_not_break_summary(self):
        st = history.compute_stats([{"kind": [], "status": {}, "duration_sec": float("nan")}])
        self.assertEqual(st, {"total": 1, "by_kind": {"?": 1}, "by_status": {"?": 1}, "total_runtime_sec": 0.0})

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

    def test_replay_inline_and_legacy_omission(self):
        legacy = self._save("legacy1", kind="encode", params={"分子数": 2})
        self.assertNotIn("replay", legacy)
        loaded_legacy = history.load_record(self.jobs, "legacy1")
        self.assertNotIn("replay", loaded_legacy)

        smiles = ["CCO", "c1ccccc1"]
        names = ["Ethanol", "Benzene"]
        rec = self._save(
            "rep1",
            kind="encode",
            replay={
                "engine": "windows",
                "smiles": smiles,
                "names": names,
                "num_conformers": 10,
                "save_prefix": "demo",
                "source_csv": "demo_20260101.csv",
                "unused_none": None,
            },
        )
        loaded = history.load_record(self.jobs, "rep1")
        self.assertEqual(loaded["replay"]["smiles"], smiles)
        self.assertEqual(loaded["replay"]["names"], names)
        self.assertEqual(loaded["replay"]["num_conformers"], 10)
        self.assertEqual(loaded["replay"]["source_csv"], "demo_20260101.csv")
        self.assertNotIn("unused_none", loaded["replay"])
        self.assertNotIn("truncated", loaded["replay"])

    def test_replay_caps_large_batches_at_500_with_csv_fallback(self):
        n = history.MAX_INLINE_REPLAY_ROWS + 25
        smiles = ["CCO"] * n
        names = [f"M{i}" for i in range(n)]
        rec = self._save(
            "large1",
            kind="scaffold",
            replay={
                "smiles": smiles,
                "names": names,
                "scaffold_type": "generic",
                "split_mode": "kfold",
                "n_splits": 5,
                "source_csv": "scaffold_generic_20260101.csv",
            },
        )
        loaded = history.load_record(self.jobs, "large1")
        self.assertNotIn("smiles", loaded["replay"])
        self.assertNotIn("names", loaded["replay"])
        self.assertTrue(loaded["replay"]["truncated"])
        self.assertEqual(loaded["replay"]["total_rows"], n)
        self.assertEqual(loaded["replay"]["source_csv"], "scaffold_generic_20260101.csv")
        self.assertEqual(loaded["replay"]["scaffold_type"], "generic")
        self.assertEqual(rec["kind_label"], "骨架划分")

    def test_replay_exact_500_stays_inline(self):
        n = history.MAX_INLINE_REPLAY_ROWS
        smiles = ["CCO"] * n
        rec = self._save("exact500", kind="predict", replay={"model_name": "m1", "smiles": smiles})
        self.assertEqual(len(rec["replay"]["smiles"]), n)
        self.assertNotIn("truncated", rec["replay"])

    def test_list_records_with_stats_matches_list_and_stats(self):
        # Empty history directory
        records, st = history.list_records_with_stats(self.jobs)
        self.assertEqual(records, [])
        self.assertEqual(st, history.stats(self.jobs))
        self.assertEqual(st, {"total": 0, "by_kind": {}, "by_status": {}, "total_runtime_sec": 0.0})

        # Mixed kinds, statuses, durations, corrupt files, and AppleDouble files
        specs = [
            ("j0", "encode", "done", 1.5),
            ("j1", "search", "done", 2.25),
            ("j2", "cluster", "error", 0.75),
            ("j3", "search", "error", 3.0),
            ("j4", "search", "done", 4.5),
        ]
        for i, (job_id, kind, status, dur) in enumerate(specs):
            finished = 1_700_000_100.0 + i
            self._save(job_id, kind=kind, status=status, started_at=finished - dur, finished_at=finished)
            os.utime(history.history_dir(self.jobs) / f"{job_id}.json", (1_700_000_000 + i,) * 2)

        hist = history.history_dir(self.jobs)
        (hist / "bad.json").write_text("{not json", encoding="utf-8")
        (hist / "list.json").write_text(json.dumps([1, 2]), encoding="utf-8")
        (hist / "._j0.json").write_bytes(b"\x00\x05\x16\x07\xff\xfe")

        expected_stats = history.stats(self.jobs)
        cases = [
            {},
            {"kind": "search"},
            {"status": "error"},
            {"kind": "search", "status": "done"},
            {"limit": 2},
            {"kind": "search", "limit": 2},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                records, st = history.list_records_with_stats(self.jobs, **kwargs)
                self.assertEqual(records, history.list_records(self.jobs, **kwargs))
                self.assertEqual(st, expected_stats)

    def test_list_records_with_stats_scans_disk_once(self):
        for i in range(5):
            self._save(f"s{i}", kind="search" if i % 2 else "encode", status="done")
            os.utime(history.history_dir(self.jobs) / f"s{i}.json", (1_700_000_000 + i,) * 2)
        hist = history.history_dir(self.jobs)
        (hist / "bad.json").write_text("{broken", encoding="utf-8")
        (hist / "._s0.json").write_bytes(b"\x00\x05\x16\x07\xff\xfe")

        orig_read_text = Path.read_text
        read_paths: list[Path] = []

        def counting_read_text(path_self: Path, *args, **kwargs):
            if path_self.parent == hist:
                read_paths.append(path_self)
            return orig_read_text(path_self, *args, **kwargs)

        with mock.patch.object(Path, "read_text", counting_read_text), \
             mock.patch.object(history.os, "scandir", wraps=os.scandir) as scandir_spy:
            records, st = history.list_records_with_stats(self.jobs, limit=2, kind="search")

        self.assertEqual(scandir_spy.call_count, 1)
        # 5 valid files + 1 corrupt file read once each; AppleDouble file skipped.
        self.assertEqual(len(read_paths), 6)
        self.assertEqual(len(set(read_paths)), 6)
        self.assertEqual([r["job_id"] for r in records], ["s3", "s1"])
        self.assertEqual(st["total"], 5)

    def test_list_records_and_list_records_with_stats_return_independent_nested_values(self):
        history.clear_record_cache()
        self._save(
            "nested1",
            replay={"smiles": ["CC", "CO"], "meta": {"tags": ["a"]}},
            params={"count": 1, "nested": {"flag": True}},
            outputs=[{"folder": "outputs", "name": "a.npy"}],
        )

        listed = history.list_records(self.jobs, limit=10)
        listed[0]["replay"]["smiles"].append("CCC")
        listed[0]["replay"]["meta"]["tags"].append("b")
        listed[0]["params"]["nested"]["flag"] = False
        listed[0]["outputs"][0]["name"] = "mutated.npy"

        with_stats, st = history.list_records_with_stats(self.jobs, limit=10)
        self.assertEqual(st["total"], 1)
        self.assertEqual(with_stats[0]["replay"]["smiles"], ["CC", "CO"])
        self.assertEqual(with_stats[0]["replay"]["meta"]["tags"], ["a"])
        self.assertTrue(with_stats[0]["params"]["nested"]["flag"])
        self.assertEqual(with_stats[0]["outputs"][0]["name"], "a.npy")

        with_stats[0]["replay"]["smiles"].append("CCN")
        with_stats[0]["outputs"].append({"folder": "outputs", "name": "extra.npy"})

        again = history.load_record(self.jobs, "nested1")
        self.assertEqual(again["replay"]["smiles"], ["CC", "CO"])
        self.assertEqual(len(again["outputs"]), 1)

    def test_prune_records_fast_path_skips_stat_when_within_keep(self):
        for i in range(3):
            self._save(f"k{i}")
        (history.history_dir(self.jobs) / "._k0.json").write_bytes(b"\x00\x05")

        orig_scandir = os.scandir
        stat_calls = 0

        class CountingEntry:
            def __init__(self, entry):
                self._entry = entry
                self.name = entry.name
                self.path = entry.path

            def stat(self, *args, **kwargs):
                nonlocal stat_calls
                stat_calls += 1
                return self._entry.stat(*args, **kwargs)

        class CountingScandir:
            def __init__(self, path):
                self._ctx = orig_scandir(path)

            def __enter__(self):
                return (CountingEntry(e) for e in self._ctx.__enter__())

            def __exit__(self, *exc):
                return self._ctx.__exit__(*exc)

        with mock.patch.object(history.os, "scandir", side_effect=CountingScandir):
            self.assertEqual(history.prune_records(self.jobs, keep=3), 0)
            self.assertEqual(stat_calls, 0)
            self.assertEqual(history.prune_records(self.jobs, keep=10), 0)
            self.assertEqual(stat_calls, 0)

            # Pruning when count exceeds keep stats entries and removes oldest.
            removed = history.prune_records(self.jobs, keep=1)
            self.assertEqual(removed, 2)
            self.assertEqual(stat_calls, 3)

            # keep <= 0 removes all remaining records.
            self.assertEqual(history.prune_records(self.jobs, keep=0), 1)
            self.assertEqual(history.prune_records(self.jobs, keep=-5), 0)

    def test_limit_zero_and_above_default_keep(self):
        for i in range(4):
            self._save(f"e{i}", kind="encode", status="done")
            os.utime(history.history_dir(self.jobs) / f"e{i}.json", (1_700_000_000 + i,) * 2)

        records, st = history.list_records_with_stats(self.jobs, limit=0)
        self.assertEqual(records, [])
        self.assertEqual(st["total"], 4)
        self.assertEqual(history.list_records(self.jobs, limit=0), [])

        with mock.patch.object(history, "DEFAULT_KEEP", 2):
            records_over, st_over = history.list_records_with_stats(self.jobs, limit=4)
            self.assertEqual([r["job_id"] for r in records_over], ["e3", "e2", "e1", "e0"])
            self.assertEqual(st_over["total"], 2)

    def test_relative_and_symlinked_jobs_dir_share_cache_and_invalidation(self):
        history.clear_record_cache()
        self._save("sym1", status="done")
        symlink_jobs = Path(self.tmp.name).parent / f"{Path(self.tmp.name).name}_link"
        try:
            symlink_jobs.symlink_to(self.jobs, target_is_directory=True)
        except OSError:
            self.skipTest("symlinks not permitted in this environment")
        try:
            with mock.patch.object(history.json, "loads", wraps=history.json.loads) as spy:
                rec1 = history.load_record(self.jobs, "sym1")
                self.assertEqual(rec1["status"], "done")
                self.assertEqual(spy.call_count, 1)

                # Symlinked path should hit the exact same cache entry.
                rec2 = history.load_record(symlink_jobs, "sym1")
                self.assertEqual(rec2["status"], "done")
                self.assertEqual(spy.call_count, 1)

                # Relative path should also hit the same cache entry.
                with chdir(self.jobs.parent):
                    rec3 = history.load_record(Path(self.jobs.name), "sym1")
                self.assertEqual(rec3["status"], "done")
                self.assertEqual(spy.call_count, 1)

                # Updating via symlink evicts the canonical cache entry.
                updated = history.build_record("sym1", "encode", "error")
                history.save_record(symlink_jobs, updated)
                rec4 = history.load_record(self.jobs, "sym1")
                self.assertEqual(rec4["status"], "error")
                self.assertEqual(spy.call_count, 2)
        finally:
            symlink_jobs.unlink(missing_ok=True)

    @unittest.skipUnless(os.name == "nt", "Windows filename matching")
    def test_windows_list_and_lookup_share_cache_across_filename_case(self):
        history.clear_record_cache()
        self._save("CaseID")
        path = history.history_dir(self.jobs) / "CaseID.json"
        path.rename(path.with_suffix(".JSON"))
        with mock.patch.object(history.json, "loads", wraps=history.json.loads) as spy:
            self.assertEqual([r["job_id"] for r in history.list_records(self.jobs)], ["CaseID"])
            self.assertEqual(history.load_record(self.jobs, "caseid")["job_id"], "CaseID")
            self.assertEqual(spy.call_count, 1)


if __name__ == "__main__":
    unittest.main()
