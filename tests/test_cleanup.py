"""临时目录与 cleaned 成品清理策略的单元测试。"""

from __future__ import annotations

import os
import time
from dataclasses import replace
from pathlib import Path

import pytest

from backend.app.core.config import UploadConfig
from backend.app.core.errors import UploadError
from backend.app.core.state import create_record, load_record, save_record
from backend.app.services.cleanup import cleanup_once, cleanup_tmp_dir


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
