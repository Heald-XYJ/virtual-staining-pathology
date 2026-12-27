"""行 6/行 7 校验与去标识化落盘的单元测试。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from backend.app.core.config import UploadConfig
from backend.app.core.errors import UploadError
from backend.app.core.state import load_record
from backend.app.schemas.upload import InitUploadRequest
from backend.app.services.upload_service import (
    complete_upload,
    create_upload,
    write_chunk,
)
from backend.app.services.validator import validate_upload
from tests.conftest import make_png, make_tiff


def _upload_bytes(config: UploadConfig, filename: str, data: bytes) -> str:
    """走完上传与 complete，返回 uploadId。"""
    created = create_upload(config, InitUploadRequest(filename, len(data), None))
    upload_id = str(created["uploadId"])
    for offset in range(0, len(data), config.chunk_size):
        write_chunk(
            config, upload_id, offset, data[offset : offset + config.chunk_size]
        )
    complete_upload(config, upload_id)
    return upload_id


def test_validate_png_success(config: UploadConfig, tmp_path: Path) -> None:
    """合法 PNG 通过校验：绝对路径、去标识化、MD5、状态与临时清理。"""
    raw = make_png(tmp_path / "raw.png")
    upload_id = _upload_bytes(config, "raw.png", raw.read_bytes())
    result = validate_upload(config, upload_id)
    assert result["valid"] is True
    cleaned = str(result["cleanedPath"])
    assert cleaned.startswith(str(config.clean_dir.resolve()))
    assert cleaned.endswith(f"{upload_id}.png")
    assert len(str(result["md5"])) == 32
    with Image.open(cleaned) as image:
        assert image.size == (16, 16)
        assert "PatientName" not in image.info
    assert load_record(config, upload_id).status == "valid"
    tmp_dir = config.tmp_dir_for(upload_id)
    assert not (tmp_dir / "raw.part").exists()
    assert not (tmp_dir / "clean.tmp").exists()
    assert (tmp_dir / "meta.json").exists()


def test_validate_svs_success(config: UploadConfig, tmp_path: Path) -> None:
    """合法 SVS 通过校验，Pillow 试开成功。"""
    raw = make_tiff(tmp_path / "raw.svs")
    upload_id = _upload_bytes(config, "raw.svs", raw.read_bytes())
    result = validate_upload(config, upload_id)
    assert result["valid"] is True
    with Image.open(str(result["cleanedPath"])) as image:
        assert image.size == (16, 16)


def test_validate_format_mismatch(config: UploadConfig, tmp_path: Path) -> None:
    """扩展名与魔数冲突判 50001，且不落盘 cleaned/。"""
    raw = make_png(tmp_path / "raw.png")
    upload_id = _upload_bytes(config, "fake.svs", raw.read_bytes())
    result = validate_upload(config, upload_id)
    assert result["valid"] is False
    assert result["rejectReason"] == "格式不符"
    assert result["errorCode"] == 50001
    assert not config.clean_dir.exists() or not list(config.clean_dir.iterdir())
    assert load_record(config, upload_id).status == "rejected"


def test_validate_svs_jpeg2000_rejected(config: UploadConfig, tmp_path: Path) -> None:
    """Aperio JPEG2000 压缩不在白名单内，判 50001。"""
    raw = make_tiff(tmp_path / "raw.svs", compression=34712)
    upload_id = _upload_bytes(config, "raw.svs", raw.read_bytes())
    result = validate_upload(config, upload_id)
    assert result["errorCode"] == 50001
    assert result["rejectReason"] == "格式不符"


def test_validate_size_exceeded(config: UploadConfig, tmp_path: Path) -> None:
    """超过上限判 50002。"""
    raw = make_png(tmp_path / "raw.png")
    upload_id = _upload_bytes(config, "raw.png", raw.read_bytes())
    strict_config = replace(config, max_bytes=10)
    result = validate_upload(strict_config, upload_id)
    assert result["errorCode"] == 50002
    assert result["rejectReason"] == "大小超限"


def test_validate_corrupted_png(config: UploadConfig, tmp_path: Path) -> None:
    """截断 PNG 判 50003。"""
    raw = make_png(tmp_path / "raw.png")
    upload_id = _upload_bytes(config, "raw.png", raw.read_bytes()[:-10])
    result = validate_upload(config, upload_id)
    assert result["errorCode"] == 50003
    assert result["rejectReason"] == "文件损坏"


def test_validate_pillow_probe_failure(config: UploadConfig, tmp_path: Path) -> None:
    """结构检查通过但 Pillow 试开失败时判 50003。"""
    raw = make_png(tmp_path / "raw.png")
    broken = bytearray(raw.read_bytes())
    broken[29] ^= 0xFF  # 破坏 IHDR 的 CRC，保留 PNG 魔数与 IEND
    upload_id = _upload_bytes(config, "raw.png", bytes(broken))
    result = validate_upload(config, upload_id)
    assert result["errorCode"] == 50003
    assert result["rejectReason"] == "文件损坏"
    assert not (config.tmp_dir_for(upload_id) / "raw.part").exists()
    assert not (config.tmp_dir_for(upload_id) / "clean.tmp").exists()


def test_validate_illegal_state(config: UploadConfig) -> None:
    """非 uploaded 状态调用 validate 抛 50007。"""
    created = create_upload(config, InitUploadRequest("a.png", 10, None))
    with pytest.raises(UploadError) as exc:
        validate_upload(config, str(created["uploadId"]))
    assert exc.value.error_code == 50007
