"""上传记录状态机的单元测试。"""

from __future__ import annotations

import pytest

from backend.app.core.config import UploadConfig
from backend.app.core.errors import UploadError
from backend.app.core.state import (
    STATUS_EXPIRED,
    STATUS_REJECTED,
    STATUS_UPLOADED,
    STATUS_UPLOADING,
    STATUS_VALID,
    STATUS_VALIDATING,
    UploadRecord,
    create_record,
    load_record,
    save_record,
    transition,
)


def test_create_and_load_record(config: UploadConfig) -> None:
    """创建后能正确读回，周期字段完整。"""
    upload_id = "a" * 32
    record = create_record(config, upload_id, "a.png", 100, 20.0)
    assert record.status == "created"
    assert record.created_at > 0
    loaded = load_record(config, upload_id)
    assert loaded == record


def test_transition_happy_path(config: UploadConfig) -> None:
    """按生命周期顺序跃迁到 valid。"""
    record = create_record(config, "a" * 32, "a.png", 100, None)
    for status in (STATUS_UPLOADING, STATUS_UPLOADED, STATUS_VALIDATING, STATUS_VALID):
        transition(record, status)
        save_record(config, record)
    assert load_record(config, "a" * 32).status == STATUS_VALID


def test_illegal_transition_and_terminal(config: UploadConfig) -> None:
    """非法跃迁与终态再跃迁抛 50007。"""
    record = create_record(config, "a" * 32, "a.png", 100, None)
    with pytest.raises(UploadError) as exc:
        transition(record, STATUS_VALID)
    assert exc.value.error_code == 50007
    transition(record, STATUS_UPLOADING)
    transition(record, STATUS_UPLOADED)
    transition(record, STATUS_VALIDATING)
    transition(record, STATUS_REJECTED)
    with pytest.raises(UploadError) as exc:
        transition(record, STATUS_EXPIRED)
    assert exc.value.error_code == 50007


def test_load_missing_or_corrupt(config: UploadConfig) -> None:
    """记录缺失或 meta.json 损坏均抛 50006。"""
    with pytest.raises(UploadError) as exc:
        load_record(config, "b" * 32)
    assert exc.value.error_code == 50006
    config.tmp_dir_for("a" * 32).mkdir(parents=True, exist_ok=True)
    path = config.tmp_dir_for("a" * 32) / "meta.json"
    path.write_text("{bad json", encoding="utf-8")
    with pytest.raises(UploadError) as exc:
        load_record(config, "a" * 32)
    assert exc.value.error_code == 50006
    with pytest.raises(UploadError):
        UploadRecord.from_dict(
            {
                "upload_id": "x",
                "filename": "x.png",
                "filesize": "bad",
                "magnification": None,
                "created_at": 0,
            }
        )
