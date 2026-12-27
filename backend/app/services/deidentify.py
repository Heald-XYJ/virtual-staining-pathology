"""去标识化：TIFF/SVS 原位清洗与 PNG/JPEG 流式清洗。"""

from __future__ import annotations

import hashlib
import re
import struct
from dataclasses import dataclass
from pathlib import Path

from ..core.config import UploadConfig
from ..core.errors import CODE_FILE_CORRUPTED, CODE_STORAGE_FAILURE, UploadError

__all__ = ["deidentify_file"]

# Pillow/libtiff 解码 level 0 所必需，越轩明确要求一个别动
_REQUIRED_TIFF_TAGS = frozenset(
    {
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
)
_TYPE_SIZES = {
    1: 1,
    2: 1,
    3: 2,
    4: 4,
    5: 8,
    6: 1,
    7: 1,
    8: 2,
    9: 4,
    10: 8,
    11: 4,
    12: 8,
    13: 4,
}
_META_PATTERN = re.compile(
    r"(AppMag|MPP)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE
)
_PNG_DROP_CHUNKS = frozenset({b"tEXt", b"iTXt", b"zTXt", b"eXIf", b"tIME"})
_JPEG_DROP_MARKERS = frozenset({0xE1, 0xED, 0xFE})  # APP1 / APP13 / COM
_STREAM_BUFFER = 64 * 1024


@dataclass(frozen=True)
class _TagEntry:
    """单个 TIFF IFD 条目的位置信息。"""

    tag: int
    field_type: int
    count: int
    value_pos: int
    value_field: bytes
    value_offset: int | None
    value_bytes: int


def _read_exact(handle: object, size: int) -> bytes:
    """按字节数精确读取，不足即判文件损坏。"""
    data = handle.read(size)  # type: ignore[attr-defined]
    if len(data) != size:
        raise UploadError(CODE_FILE_CORRUPTED, "文件结构不完整")
    return data


def _skip_exact(handle: object, size: int) -> None:
    """流式跳过指定字节数，不载入内存。"""
    remaining = size
    while remaining > 0:
        block = handle.read(min(_STREAM_BUFFER, remaining))  # type: ignore[attr-defined]
        if not block:
            raise UploadError(CODE_FILE_CORRUPTED, "文件结构不完整")
        remaining -= len(block)


def _copy_exact(src: object, dst: object, size: int) -> None:
    """流式复制指定字节数。"""
    remaining = size
    while remaining > 0:
        block = src.read(min(_STREAM_BUFFER, remaining))  # type: ignore[attr-defined]
        if not block:
            raise UploadError(CODE_FILE_CORRUPTED, "文件结构不完整")
        dst.write(block)  # type: ignore[attr-defined]
        remaining -= len(block)


def _copy_stream(src: Path, dst: Path) -> None:
    """整文件流式复制（按 1 MiB 缓冲）。"""
    with src.open("rb") as reader, dst.open("wb") as writer:
        while True:
            block = reader.read(1024 * 1024)
            if not block:
                break
            writer.write(block)


def _md5_file(path: Path) -> str:
    """流式计算文件 MD5。"""
    digest = hashlib.md5()
    with path.open("rb") as reader:
        while True:
            block = reader.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _clean_png(src: Path, dst: Path) -> None:
    """流式清洗 PNG 的文本/时间/EXIF 块，保留图像块原字节。"""
    with src.open("rb") as reader, dst.open("wb") as writer:
        if _read_exact(reader, 8) != b"\x89PNG\r\n\x1a\n":
            raise UploadError(CODE_FILE_CORRUPTED, "PNG 文件头非法")
        writer.write(b"\x89PNG\r\n\x1a\n")
        saw_ihdr = False
        saw_idat = False
        saw_iend = False
        while True:
            head = reader.read(8)
            if not head:
                break
            if len(head) != 8:
                raise UploadError(CODE_FILE_CORRUPTED, "PNG 块头不完整")
            length = struct.unpack(">I", head[:4])[0]
            chunk_type = head[4:8]
            if chunk_type in _PNG_DROP_CHUNKS:
                _skip_exact(reader, length + 4)  # 数据区与 CRC 一并丢弃
                continue
            writer.write(head)
            _copy_exact(reader, writer, length)
            writer.write(_read_exact(reader, 4))
            if chunk_type == b"IHDR":
                saw_ihdr = True
            elif chunk_type == b"IDAT":
                saw_idat = True
            elif chunk_type == b"IEND":
                saw_iend = True
                break
    if not (saw_ihdr and saw_idat and saw_iend):
        raise UploadError(CODE_FILE_CORRUPTED, "PNG 缺少关键块")


def _clean_jpeg(src: Path, dst: Path) -> None:
    """流式清洗 JPEG 的 EXIF/IPTC/注释段，熵编码数据原样复制。"""
    with src.open("rb") as reader, dst.open("wb") as writer:
        if _read_exact(reader, 2) != b"\xff\xd8":
            raise UploadError(CODE_FILE_CORRUPTED, "JPEG 文件头非法")
        writer.write(b"\xff\xd8")
        saw_sos = False
        saw_eoi = False
        while not saw_sos:
            marker_byte = reader.read(1)
            if marker_byte != b"\xff":
                raise UploadError(CODE_FILE_CORRUPTED, "JPEG 段标记非法")
            while marker_byte == b"\xff":
                marker_byte = reader.read(1)
                if not marker_byte:
                    raise UploadError(CODE_FILE_CORRUPTED, "JPEG 文件意外结束")
            marker = marker_byte[0]
            if marker == 0xD9:  # EOI
                writer.write(b"\xff\xd9")
                saw_eoi = True
                break
            if marker == 0x01 or 0xD0 <= marker <= 0xD7:  # TEM / RSTn 独立标记
                writer.write(b"\xff" + marker_byte)
                continue
            length = struct.unpack(">H", _read_exact(reader, 2))[0]
            if length < 2:
                raise UploadError(CODE_FILE_CORRUPTED, "JPEG 段长度非法")
            payload_size = length - 2
            if marker in _JPEG_DROP_MARKERS:
                _skip_exact(reader, payload_size)
            else:
                writer.write(b"\xff" + marker_byte)
                writer.write(struct.pack(">H", length))
                _copy_exact(reader, writer, payload_size)
            if marker == 0xDA:  # SOS：其后为熵编码数据，整段流式复制避免误判 0xFF 序列
                while True:
                    block = reader.read(_STREAM_BUFFER)
                    if not block:
                        break
                    writer.write(block)
                saw_sos = True
                break
    if saw_sos and not saw_eoi:
        # 熵编码数据不逐字节解析，改在成品关闭后校验末尾 EOI
        with dst.open("rb") as check:
            check.seek(-2, 2)
            if _read_exact(check, 2) != b"\xff\xd9":
                raise UploadError(CODE_FILE_CORRUPTED, "JPEG 缺少结束标记")
    if not (saw_sos or saw_eoi):
        raise UploadError(CODE_FILE_CORRUPTED, "JPEG 缺少图像数据")


def _parse_ifd(
    handle: object,
    offset: int,
    wide: bool,
    endian: str,
    file_size: int,
) -> tuple[list[_TagEntry], int | None]:
    """解析一个 IFD，返回条目列表与下一个 IFD 偏移。"""
    count_fmt = endian + ("Q" if wide else "H")
    entry_size = 20 if wide else 12
    inline_size = 8 if wide else 4
    offset_size = 8 if wide else 4
    count_size = 8 if wide else 2

    if offset < 0 or offset + count_size > file_size:
        raise UploadError(CODE_FILE_CORRUPTED, "TIFF IFD 偏移越界")
    handle.seek(offset)  # type: ignore[attr-defined]
    count = struct.unpack(count_fmt, _read_exact(handle, count_size))[0]
    if count > (file_size - offset - count_size) // entry_size:
        raise UploadError(CODE_FILE_CORRUPTED, "TIFF IFD 条目数越界")

    entries: list[_TagEntry] = []
    for _ in range(count):
        tag, field_type, value_count = struct.unpack(
            endian + "HHI" if not wide else endian + "HHQ",
            _read_exact(handle, entry_size - offset_size),
        )
        value_pos = handle.tell()  # type: ignore[attr-defined]
        value_field = _read_exact(handle, offset_size)
        type_size = _TYPE_SIZES.get(field_type, 1)
        value_bytes = value_count * type_size
        value_offset = (
            int.from_bytes(value_field, "little" if endian == "<" else "big")
            if value_bytes > inline_size
            else None
        )
        entries.append(
            _TagEntry(
                tag,
                field_type,
                value_count,
                value_pos,
                value_field,
                value_offset,
                value_bytes,
            )
        )
    next_offset = struct.unpack(
        endian + ("Q" if wide else "I"), _read_exact(handle, offset_size)
    )[0]
    return entries, next_offset


def _minimal_description(raw: bytes) -> bytes:
    """从原始 Tag 270 中仅提取 AppMag / MPP 技术字段。"""
    text = raw.decode("ascii", errors="ignore")
    kept = [f"{key}={value}" for key, value in _META_PATTERN.findall(text)]
    return ";".join(kept).encode("ascii")


def _scrub_ifd(
    handle: object, entries: list[_TagEntry], wide: bool, endian: str, file_size: int
) -> list[int]:
    """原位清洗一个 IFD 的 PHI 标签值，返回需要继续清洗的 SubIFD 偏移。"""
    inline_size = 8 if wide else 4
    offset_size = 8 if wide else 4
    sub_offsets: list[int] = []
    for entry in entries:
        if entry.tag in _REQUIRED_TIFF_TAGS:
            # Tag 330（SubIFDs）必须保留，但仍需清洗其指向的子 IFD
            if entry.tag == 330 and entry.value_offset is not None:
                if entry.value_offset + entry.value_bytes > file_size:
                    raise UploadError(CODE_FILE_CORRUPTED, "TIFF SubIFD 偏移越界")
                handle.seek(entry.value_offset)  # type: ignore[attr-defined]
                raw = _read_exact(handle, entry.value_bytes)
                fmt = endian + ("Q" if wide else "I")
                step = 8 if wide else 4
                for pos in range(0, len(raw) - step + 1, step):
                    sub_offsets.append(struct.unpack(fmt, raw[pos : pos + step])[0])
            continue
        if entry.tag == 270 and entry.field_type == 2:
            if entry.value_offset is None:
                raw = entry.value_field[: min(entry.value_bytes, inline_size)]
                cleaned = _minimal_description(raw).ljust(inline_size, b"\x00")[
                    :inline_size
                ]
                handle.seek(entry.value_pos)  # type: ignore[attr-defined]
                handle.write(cleaned)  # type: ignore[attr-defined]
            else:
                if entry.value_offset + entry.value_bytes > file_size:
                    raise UploadError(CODE_FILE_CORRUPTED, "TIFF Tag 270 偏移越界")
                handle.seek(entry.value_offset)  # type: ignore[attr-defined]
                raw = _read_exact(handle, entry.value_bytes)
                cleaned = _minimal_description(raw).ljust(entry.value_bytes, b"\x00")[
                    : entry.value_bytes
                ]
                handle.seek(entry.value_offset)  # type: ignore[attr-defined]
                handle.write(cleaned)  # type: ignore[attr-defined]
            continue
        # 其余 PHI 与未知私有标签：仅把 IFD 条目内的值/偏移字段置 0，
        # 不删除条目、不搬移数据区，从而保证瓦片/条带绝对偏移完全不变。
        handle.seek(entry.value_pos)  # type: ignore[attr-defined]
        handle.write(b"\x00" * offset_size)  # type: ignore[attr-defined]
    return sub_offsets


def _clean_tiff_in_place(path: Path) -> None:
    """对 TIFF/SVS 文件执行 IFD 原位清洗（含 SubIFD 与后续 IFD）。"""
    with path.open("r+b") as handle:
        header = _read_exact(handle, 8)
        endian = "<" if header[:2] == b"II" else ">" if header[:2] == b"MM" else ""
        if not endian:
            raise UploadError(CODE_FILE_CORRUPTED, "TIFF 字节序非法")
        wide = header[2:4] == b"+"
        magic = struct.unpack(endian + "H", header[2:4])[0]
        if wide:
            if magic != 43 or struct.unpack(endian + "HH", header[4:8]) != (8, 0):
                raise UploadError(CODE_FILE_CORRUPTED, "BigTIFF 文件头非法")
        elif magic != 42:
            raise UploadError(CODE_FILE_CORRUPTED, "TIFF 魔数非法")
        file_size = path.stat().st_size
        # classic TIFF 的首个 IFD 偏移在 8 字节头内；BigTIFF 在其后的 8 字节
        first_offset = (
            struct.unpack(endian + "Q", _read_exact(handle, 8))[0]
            if wide
            else struct.unpack(endian + "I", header[4:8])[0]
        )

        queue = [first_offset]
        visited: set[int] = set()
        while queue and len(visited) < 64:
            offset = queue.pop(0)
            if offset in visited or offset == 0:
                continue
            visited.add(offset)
            entries, next_offset = _parse_ifd(handle, offset, wide, endian, file_size)
            queue.extend(_scrub_ifd(handle, entries, wide, endian, file_size))
            if next_offset:
                queue.append(next_offset)
        handle.flush()


def deidentify_file(
    config: UploadConfig, src_path: Path, dst_path: Path, filename: str
) -> str:
    """生成去标识化文件并返回其流式 MD5（公开 API）。

    用途：在文件落盘 `cleaned/` 之前清除切片标签与元数据中的患者信息。
    示例：
        >>> cfg = UploadConfig.from_env()  # doctest: +SKIP
        >>> md5 = deidentify_file(cfg, tmp_raw, tmp_clean, "slide.png")  # doctest: +SKIP
        >>> len(md5)  # doctest: +SKIP
        32

    注意事项：TIFF/SVS 采用 IFD 原位清洗，像素/瓦片字节与偏移不变；
    PNG/JPEG 按块/段流式清洗；全链路不把整图载入内存。
    """
    ext = Path(filename).suffix.lower()
    if ext not in config.allowed_extensions:
        raise UploadError(CODE_FILE_CORRUPTED, f"不支持去标识化的扩展名：{ext}")
    try:
        if ext == ".png":
            _clean_png(src_path, dst_path)
        elif ext in (".jpg", ".jpeg"):
            _clean_jpeg(src_path, dst_path)
        else:
            _copy_stream(src_path, dst_path)
            _clean_tiff_in_place(dst_path)
    except UploadError:
        raise
    except OSError as exc:
        raise UploadError(CODE_STORAGE_FAILURE, f"去标识化读写失败：{exc}") from exc
    return _md5_file(dst_path)
