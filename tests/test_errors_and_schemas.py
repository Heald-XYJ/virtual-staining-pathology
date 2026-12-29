"""错误码映射与入参校验模块的单元测试。"""

from __future__ import annotations

import math

import pytest

from backend.app.core.config import UploadConfig
from backend.app.core.errors import UploadError, error_response_for_reject
from backend.app.schemas.upload import (
    InitUploadRequest,
    validate_filename,
    validate_filesize,
    validate_magnification,
)


@pytest.mark.parametrize(
    ("reason", "code"),
    [
        ("格式不符", 50001),
        ("大小超限", 50002),
        ("文件损坏", 50003),
        ("含敏感信息", 50004),
    ],
)
def test_error_response_for_reject(reason: str, code: int) -> None:
    """四类拒绝理由与错误码一一对应。"""
    body = error_response_for_reject(reason, "u1", 1024)
    assert body["uploadId"] == "u1"
    assert body["valid"] is False
    assert body["rejectReason"] == reason
    assert body["errorCode"] == code
    assert isinstance(body["errorMsg"], str) and body["errorMsg"]


def test_error_response_for_reject_unknown() -> None:
    """未知拒绝理由抛 50005。"""
    with pytest.raises(UploadError) as exc:
        error_response_for_reject("未知", "u1")
    assert exc.value.error_code == 50005


def test_upload_error_to_response() -> None:
    """会话类错误不携带 rejectReason。"""
    body = UploadError(50008, "偏移断层").to_response("u1")
    assert body == {"uploadId": "u1", "errorCode": 50008, "errorMsg": "偏移断层"}


def test_init_upload_request_valid(config: UploadConfig) -> None:
    """合法请求体解析成功。"""
    req = InitUploadRequest.from_json(
        {"filename": "slide.svs", "filesize": 100, "magnification": 20}, config
    )
    assert req.filename == "slide.svs"
    assert req.filesize == 100
    assert req.magnification == 20.0


@pytest.mark.parametrize(
    "filename", ["../a.png", "a/b.png", "a\\b.png", "a.ndpi", "a.mrxs", "a.exe", ""]
)
def test_validate_filename_rejects(filename: str, config: UploadConfig) -> None:
    """路径穿越与白名单外扩展名一律拒绝。"""
    with pytest.raises(UploadError) as exc:
        validate_filename(filename, config)
    assert exc.value.error_code == 50005


def test_validate_filesize(config: UploadConfig) -> None:
    """超限给 50002，布尔值/负数/浮点给 50005。"""
    assert validate_filesize(1024, config) == 1024
    with pytest.raises(UploadError) as exc:
        validate_filesize(config.max_bytes + 1, config)
    assert exc.value.error_code == 50002
    for bad in (True, -1, 1.5, "10"):
        with pytest.raises(UploadError) as exc:
            validate_filesize(bad, config)
        assert exc.value.error_code == 50005


def test_validate_magnification() -> None:
    """倍率必须是有限正数或 None。"""
    assert validate_magnification(None) is None
    assert validate_magnification(40) == 40.0
    for bad in (0, -1, math.nan, math.inf, True, "20"):
        with pytest.raises(UploadError) as exc:
            validate_magnification(bad)
        assert exc.value.error_code == 50005
