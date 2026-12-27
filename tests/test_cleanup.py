"""TaskStore 过期清理单元测试：过期删、未过期留、非终态不删、损坏记录进 failures。"""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from backend.app.services.task_store import TaskRecord, TaskStore


def _save_record(store: TaskStore, status: str, retain_until: datetime) -> str:
    now = datetime.now(timezone.utc)
    task_id = str(uuid.uuid4())
    record = TaskRecord.new(task_id=task_id, upload_id="u1", now=now)
    record.set_status(status, now, note="测试")
    record.retain_until = retain_until
    store.save(record)
    return task_id


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.store = TaskStore(self.tmp / "tasks")
        self.now = datetime.now(timezone.utc)

    def test_expired_terminal_task_removed(self):
        task_id = _save_record(self.store, "succeeded", self.now - timedelta(days=1))
        # 给任务目录放点别的文件，确认整目录被清掉
        (self.store.task_dir(task_id) / "tiles").mkdir(parents=True, exist_ok=True)
        report = self.store.cleanup_expired(self.now)
        self.assertEqual(report.removed, [task_id])
        self.assertFalse(self.store.task_dir(task_id).exists())

    def test_unexpired_and_non_terminal_kept(self):
        fresh = _save_record(self.store, "succeeded", self.now + timedelta(days=1))
        running = _save_record(self.store, "ready", self.now - timedelta(days=1))
        report = self.store.cleanup_expired(self.now)
        self.assertEqual(report.removed, [])
        self.assertEqual(sorted(report.skipped), sorted([fresh, running]))
        self.assertTrue(self.store.task_dir(fresh).exists())
        self.assertTrue(self.store.task_dir(running).exists())  # 非终态即使过期也不删

    def test_corrupted_record_goes_to_failures(self):
        bad_dir = self.store.root / str(uuid.uuid4())
        bad_dir.mkdir(parents=True)
        (bad_dir / "task.json").write_text("{not json", encoding="utf-8")
        report = self.store.cleanup_expired(self.now)
        self.assertEqual(report.removed, [])
        self.assertEqual(len(report.failures), 1)
        self.assertEqual(report.failures[0]["taskId"], bad_dir.name)
        self.assertTrue(bad_dir.exists())  # 修不了的先留着，人工介入

    def test_delete_failure_goes_to_failures(self):
        task_id = _save_record(self.store, "failed", self.now - timedelta(days=1))
        with mock.patch.object(shutil, "rmtree", side_effect=OSError("文件被占用")):
            report = self.store.cleanup_expired(self.now)
        self.assertEqual(report.removed, [])
        self.assertEqual(len(report.failures), 1)
        self.assertIn("文件被占用", report.failures[0]["error"])
        self.assertTrue(self.store.task_dir(task_id).exists())
        # 下次再扫（不再失败）能正常删掉
        report2 = self.store.cleanup_expired(self.now)
        self.assertEqual(report2.removed, [task_id])

    def test_missing_root_returns_empty_report(self):
        store = TaskStore(self.tmp / "no_such_root")
        report = store.cleanup_expired(self.now)
        self.assertEqual((report.removed, report.skipped, report.failures), ([], [], []))

    def test_directory_without_task_json_ignored(self):
        (self.store.root).mkdir(parents=True, exist_ok=True)
        (self.store.root / "tmp_dir").mkdir()
        report = self.store.cleanup_expired(self.now)
        self.assertEqual((report.removed, report.skipped, report.failures), ([], [], []))

    def test_record_round_trip_keeps_fields(self):
        task_id = _save_record(self.store, "ready", self.now + timedelta(days=3))
        loaded = self.store.load(task_id)
        self.assertEqual(loaded.task_id, task_id)
        self.assertEqual(loaded.status, "ready")
        self.assertEqual(loaded.retain_until, self.store.load(task_id).retain_until)
        payload = json.loads((self.store.task_dir(task_id) / "task.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "ready")


if __name__ == "__main__":
    unittest.main()