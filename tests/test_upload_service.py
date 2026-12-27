"""行 5 分片上传服务的单元测试。"""

from __future__ import annotations

import pytest

from backend.app.core.config import UploadConfig
from backend.app.core.errors import UploadError
from backend.app.schemas.upload import InitUploadRequest
from backend.app.services.upload_service import (
    complete_upload,
    create_upload,
    get_upload_status,
    write_chunk,
)


def test_create_write_resume_and_complete(config: UploadConfig) -> None:
    """分片追加、按偏移幂等重传、完成上传全链路。"""
    payload = bytes(range(256)) * 2 + b"tail"  # 516 字节，分 3 片
    created = create_upload(config, InitUploadRequest("a.png", len(payload), 20.0))
    upload_id = str(created["uploadId"])
    assert created["chunkSize"] == 256
    assert created["status"] == "uploading"

    first = write_chunk(config, upload_id, 0, payload[:256])
    assert first["uploadedOffset"] == 256
    # 重传首片：幂等覆盖，偏移不前进
    again = write_chunk(config, upload_id, 0, payload[:256])
    assert again["uploadedOffset"] == 256
    assert (
        write_chunk(config, upload_id, 256, payload[256:512])["uploadedOffset"] == 512
    )
    assert write_chunk(config, upload_id, 512, payload[512:])["uploadedOffset"] == len(
        payload
    )

    done = complete_upload(config, upload_id)
    assert done["status"] == "uploaded"
    temp_path = str(done["tempPath"])
    assert temp_path.endswith((f"{upload_id}\\raw.part", f"{upload_id}/raw.part"))
    assert done["magnification"] == 20.0
    assert get_upload_status(config, upload_id)["status"] == "uploaded"
    assert (config.tmp_dir_for(upload_id) / "raw.part").read_bytes() == payload


def test_offset_conflict_and_bad_request(config: UploadConfig) -> None:
    """跳片返回 50008，非法长度/偏移返回 50005。"""
    created = create_upload(config, InitUploadRequest("a.png", 600, None))
    upload_id = str(created["uploadId"])
    with pytest.raises(UploadError) as exc:
        write_chunk(config, upload_id, 256, b"x" * 10)
    assert exc.value.error_code == 50008
    with pytest.raises(UploadError) as exc:
        write_chunk(config, upload_id, 1, b"x")
    assert exc.value.error_code == 50005
    with pytest.raises(UploadError) as exc:
        write_chunk(config, upload_id, 0, b"x" * 300)
    assert exc.value.error_code == 50005


def test_complete_before_finish_rejected(config: UploadConfig) -> None:
    """未传完不允许 complete。"""
    created = create_upload(config, InitUploadRequest("a.png", 600, None))
    upload_id = str(created["uploadId"])
    write_chunk(config, upload_id, 0, b"x" * 256)
    with pytest.raises(UploadError) as exc:
        complete_upload(config, upload_id)
    assert exc.value.error_code == 50005


def test_complete_twice_rejected(config: UploadConfig) -> None:
    """状态机阻止重复 complete。"""
    created = create_upload(config, InitUploadRequest("a.png", 10, None))
    upload_id = str(created["uploadId"])
    write_chunk(config, upload_id, 0, b"0123456789")
    complete_upload(config, upload_id)
    with pytest.raises(UploadError) as exc:
        complete_upload(config, upload_id)
    assert exc.value.error_code == 50007
