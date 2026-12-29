"""清理相关单元测试：TaskStore 过期清理（unittest）与上传临时目录/cleaned 成品清理（pytest）。

合并说明：
    - `CleanupTests` 是调度/预处理侧 `TaskStore.cleanup_expired` 的用例（unittest）；
    - 后半段 `test_cleanup_*` 是上传/校验侧 `services.cleanup` 的用例（pytest，依赖 conftest 的 `config` fixture）。
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import unittest
import uuid
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pytest

from backend.app.core.config import UploadConfig
from backend.app.core.errors import UploadError
from backend.app.core.state import create_record, load_record, save_record
from backend.app.services.cleanup import cleanup_once, cleanup_tmp_dir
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
        self.assertEqual(
            (report.removed, report.skipped, report.failures), ([], [], [])
        )

    def test_directory_without_task_json_ignored(self):
        (self.store.root).mkdir(parents=True, exist_ok=True)
        (self.store.root / "tmp_dir").mkdir()
        report = self.store.cleanup_expired(self.now)
        self.assertEqual(
            (report.removed, report.skipped, report.failures), ([], [], [])
        )

    def test_record_round_trip_keeps_fields(self):
        task_id = _save_record(self.store, "ready", self.now + timedelta(days=3))
        loaded = self.store.load(task_id)
        self.assertEqual(loaded.task_id, task_id)
        self.assertEqual(loaded.status, "ready")
        self.assertEqual(loaded.retain_until, self.store.load(task_id).retain_until)
        payload = json.loads(
            (self.store.task_dir(task_id) / "task.json").read_text(encoding="utf-8")
        )
        self.assertEqual(payload["status"], "ready")


# ---------------------------------------------------------------------------
# 上传/校验侧（pytest）：临时目录会话 TTL 与 cleaned 成品 7 天 TTL 的兜底清理
# ---------------------------------------------------------------------------


def test_cleanup_expired_tmp_session(config: UploadConfig) -> None:
    """超过会话 TTL 的临时目录被清理并标记为 expired。"""
    upload_id = "a" * 32
    record = create_record(config, upload_id, "a.png", 10, None)
    old = time.time() - (config.session_ttl_hours * 3600 + 10)
    meta = config.tmp_dir_for(upload_id) / "meta.json"
    os.utime(meta, (old, old))
    # 直接回写 created_at 为过期时间
    save_record(config, replace(record, created_at=old))
    summary = cleanup_once(config)
    assert summary["tmp_removed"] == 1
    assert summary["errors"] == 0
    assert not config.tmp_dir_for(upload_id).exists()
    # 目录删除后 load_record 报 50006，属于预期结果
    with pytest.raises(UploadError) as exc:
        load_record(config, upload_id)
    assert exc.value.error_code == 50006


def test_cleanup_cleaned_uses_seven_day_ttl(config: UploadConfig) -> None:
    """cleaned 成品按 7 天 TTL 兜底清理，不依赖下游状态。"""
    config.clean_dir.mkdir(parents=True, exist_ok=True)
    fresh = config.clean_dir / "fresh.png"
    stale = config.clean_dir / "stale.png"
    fresh.write_bytes(b"fresh")
    stale.write_bytes(b"stale")
    now = time.time()
    os.utime(fresh, (now, now))
    old = now - (7 * 86400 + 60)
    os.utime(stale, (old, old))
    summary = cleanup_once(config, now=now)
    assert summary["clean_removed"] == 1
    assert fresh.exists() and not stale.exists()


def test_cleanup_tmp_dir_is_idempotent(config: UploadConfig) -> None:
    """重复清理同一临时目录不报错。"""
    cleanup_tmp_dir(config, "a" * 32)
    cleanup_tmp_dir(config, "a" * 32)
    assert not (config.tmp_dir_for("a" * 32) / "raw.part").exists()


def test_cleanup_errors_are_logged(
    config: UploadConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """清理过程中的 IO 失败写入 cleanup_errors.log，不静默吞错。"""
    config.clean_dir.mkdir(parents=True, exist_ok=True)
    stale = config.clean_dir / "stale.png"
    stale.write_bytes(b"data")
    old = time.time() - (10 * 86400)
    os.utime(stale, (old, old))

    def _fail_unlink(self: Path) -> None:
        raise OSError("模拟权限错误")

    monkeypatch.setattr(Path, "unlink", _fail_unlink)
    summary = cleanup_once(config, now=time.time())
    assert summary["errors"] >= 1
    log_path = config.upload_root / "cleanup_errors.log"
    assert log_path.is_file()
    assert "清理成品" in log_path.read_text(encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
