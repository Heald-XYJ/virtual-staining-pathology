"""去标识化模块的单元测试（全部使用自造假图）。"""

from __future__ import annotations

import struct
from pathlib import Path

from PIL import Image

from backend.app.core.config import UploadConfig
from backend.app.services.deidentify import deidentify_file
from tests.conftest import make_jpeg, make_png, make_tiff

_REQUIRED_TAGS = {
    254,
    256,
    257,
    258,
    259,
    262,
    273,
    277,
    278,
    279,
    284,
    317,
    320,
    322,
    323,
    324,
    325,
    330,
    338,
    339,
    347,
    530,
}


def _read_ifd0(path: Path) -> dict[int, tuple[int, int, bytes]]:
    """读取 classic TIFF 的 IFD0 条目，供测试断言。"""
    raw = path.read_bytes()
    endian = "<" if raw[:2] == b"II" else ">"
    first = struct.unpack(endian + "I", raw[4:8])[0]
    count = struct.unpack(endian + "H", raw[first : first + 2])[0]
    result: dict[int, tuple[int, int, bytes]] = {}
    for index in range(count):
        pos = first + 2 + index * 12
        tag, field_type, value_count = struct.unpack(endian + "HHI", raw[pos : pos + 8])
        field = raw[pos + 8 : pos + 12]
        type_size = (
            1 if field_type in (1, 2, 6, 7) else 2 if field_type in (3, 8) else 4
        )
        byte_length = value_count * type_size
        if byte_length <= 4:
            value = field[:byte_length]
        else:
            offset = struct.unpack(endian + "I", field)[0]
            value = raw[offset : offset + byte_length]
        result[tag] = (field_type, value_count, value)
    return result


def test_png_strips_text_metadata(config: UploadConfig, tmp_path: Path) -> None:
    """PNG 文本块被清除且图像可正常打开。"""
    src = make_png(tmp_path / "raw.png")
    dst = tmp_path / "clean.png"
    md5 = deidentify_file(config, src, dst, "raw.png")
    assert len(md5) == 32
    with Image.open(dst) as image:
        assert image.size == (16, 16)
        assert "PatientName" not in image.info
        assert "Barcode" not in image.info


def test_jpeg_strips_exif(config: UploadConfig, tmp_path: Path) -> None:
    """JPEG EXIF 段被清除且图像可正常打开。"""
    src = make_jpeg(tmp_path / "raw.jpg")
    dst = tmp_path / "clean.jpg"
    deidentify_file(config, src, dst, "raw.jpg")
    with Image.open(dst) as image:
        assert image.size == (16, 16)
        assert "exif" not in image.info


def test_tiff_in_place_scrub_preserves_required_tags(
    config: UploadConfig, tmp_path: Path
) -> None:
    """TIFF/SVS 原位清洗保留解码必需标签与 AppMag/MPP，清除 PHI 与未知私有标签。"""
    src = make_tiff(tmp_path / "raw.svs")
    dst = tmp_path / "clean.svs"
    before = _read_ifd0(src)
    deidentify_file(config, src, dst, "raw.svs")
    after = _read_ifd0(dst)

    for tag in _REQUIRED_TAGS & before.keys():
        assert after[tag] == before[tag], f"必需标签 {tag} 被改动"
    desc = after[270][2].decode("ascii", errors="ignore")
    assert "AppMag=20" in desc and "MPP=0.5" in desc
    assert "ZHANG SAN" not in desc and "PatientName" not in desc
    assert b"SECRET" not in after[305][2]
    assert b"PRIVATE-PHI" not in after[65001][2]
    assert after[273] == before[273]  # 条带偏移不变
    with Image.open(dst) as image:
        assert image.size == (16, 16)


def test_tiff_pixel_bytes_unchanged(config: UploadConfig, tmp_path: Path) -> None:
    """清洗后像素字节与原始文件逐字节一致（仅标签区变化）。"""
    src = make_tiff(tmp_path / "raw.tif")
    dst = tmp_path / "clean.tif"
    deidentify_file(config, src, dst, "raw.tif")
    before_ifd = _read_ifd0(src)
    assert _read_ifd0(dst)[273] == before_ifd[273]
    offset = struct.unpack("<I", before_ifd[273][2])[0]
    size = struct.unpack("<I", before_ifd[279][2])[0]
    assert (
        dst.read_bytes()[offset : offset + size]
        == src.read_bytes()[offset : offset + size]
    )
