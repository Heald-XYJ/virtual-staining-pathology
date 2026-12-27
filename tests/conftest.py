"""测试公共夹具与自造假图构造器（禁止使用真实患者影像）。"""

from __future__ import annotations

import struct
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, PngImagePlugin

from backend.app.core.config import UploadConfig


@pytest.fixture
def config(tmp_path: Path) -> UploadConfig:
    """返回隔离到临时目录的测试配置。"""
    root = tmp_path / "project"
    upload_root = root / "uploads"
    return UploadConfig(
        project_root=root,
        upload_root=upload_root,
        tmp_dir=upload_root / "tmp",
        clean_dir=upload_root / "cleaned",
        allowed_extensions=frozenset(
            {".svs", ".tif", ".tiff", ".png", ".jpg", ".jpeg"}
        ),
        max_bytes=1024 * 1024,
        chunk_size=256,
        session_ttl_hours=24,
        clean_ttl_days=7,
        cleanup_interval_minutes=60,
    )


def make_png(path: Path, *, with_text: bool = True) -> Path:
    """生成带/不带文本元数据的假 PNG 图。"""
    image = Image.new("RGB", (16, 16), (120, 80, 40))
    ImageDraw.Draw(image).rectangle((2, 2, 10, 10), fill=(10, 200, 30))
    info = PngImagePlugin.PngInfo()
    if with_text:
        info.add_text("PatientName", "ZHANG SAN")
        info.add_text("Barcode", "SLIDE-12345")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", pnginfo=info if with_text else None)
    return path


def make_jpeg(path: Path, *, with_exif: bool = True) -> Path:
    """生成带/不带 EXIF 的假 JPEG 图。"""
    image = Image.new("RGB", (16, 16), (90, 140, 200))
    exif = Image.Exif()
    if with_exif:
        exif[271] = "SECRET-MAKER"
        exif[305] = "PatientID-999"
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="JPEG", exif=exif if with_exif else None)
    return path


def make_tiff(
    path: Path,
    *,
    description: str = "Aperio Image Library v12;AppMag=20;MPP=0.5;PatientName=ZHANG SAN",
    compression: int = 1,
    with_phi: bool = True,
) -> Path:
    """构造带 PHI 标签的最小 classic TIFF，供原位清洗与 Pillow 试开测试。"""
    width, height = 16, 16
    pixels = bytes(
        (x * 13 + y * 7) % 256
        for y in range(height)
        for x in range(width)
        for _ in range(3)
    )
    entries: list[tuple[int, int, bytes]] = [
        (256, 3, struct.pack("<H", width)),
        (257, 3, struct.pack("<H", height)),
        (258, 3, struct.pack("<HHH", 8, 8, 8)),
        (259, 3, struct.pack("<H", compression)),
        (262, 3, struct.pack("<H", 2)),
        (270, 2, description.encode("ascii")),
        (273, 4, b""),  # StripOffsets 稍后回填
        (277, 3, struct.pack("<H", 3)),
        (278, 3, struct.pack("<H", height)),
        (279, 4, struct.pack("<I", len(pixels))),
        (284, 3, struct.pack("<H", 1)),
    ]
    if with_phi:
        entries.extend(
            [
                (305, 2, b"Aperio Scanner SN-99999"),
                (65001, 2, b"PRIVATE-PHI-DO-NOT-KEEP"),
            ]
        )
    entries.sort(key=lambda item: item[0])
    count = len(entries)
    ifd_offset = 8
    heap_offset = ifd_offset + 2 + count * 12 + 4
    heap = bytearray()
    encoded: list[tuple[int, int, int, bytes]] = []
    strip_offset_pos = -1
    for tag, field_type, value in entries:
        if tag == 273:
            encoded.append((tag, field_type, 1, b""))
            strip_offset_pos = len(encoded) - 1
            continue
        value_count = len(value) // (
            2 if field_type == 3 else 4 if field_type == 4 else 1
        )
        if len(value) <= 4:
            encoded.append((tag, field_type, value_count, value.ljust(4, b"\x00")))
        else:
            offset = heap_offset + len(heap)
            heap.extend(value)
            if len(heap) % 2:
                heap.append(0)
            encoded.append((tag, field_type, value_count, struct.pack("<I", offset)))
    pixel_offset = heap_offset + len(heap)
    encoded[strip_offset_pos] = (273, 4, 1, struct.pack("<I", pixel_offset))

    out = bytearray(b"II" + struct.pack("<HI", 42, ifd_offset))
    out.extend(struct.pack("<H", count))
    for tag, field_type, value_count, value_field in encoded:
        out.extend(struct.pack("<HHI", tag, field_type, value_count) + value_field)
    out.extend(struct.pack("<I", 0))  # 下一个 IFD 偏移
    out.extend(heap)
    out.extend(pixels)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path
