"""行 6/行 7：格式/大小/完整性校验、去标识化、Pillow 试开与错误提示。"""

from __future__ import annotations

import logging
import os
import struct
from pathlib import Path

from PIL import Image

from ..core.config import UploadConfig
from ..core.errors import (
    CODE_FILE_CORRUPTED,
    CODE_FORMAT_MISMATCH,
    CODE_INTERNAL_ERROR,
    CODE_INVALID_STATE,
    CODE_SIZE_EXCEEDED,
    UploadError,
    error_response_for_reject,
)
from ..core.state import (
    STATUS_REJECTED,
    STATUS_UPLOADED,
    STATUS_VALID,
    STATUS_VALIDATING,
    load_record,
    save_record,
    transition,
)
from .cleanup import cleanup_tmp_dir
from .deidentify import deidentify_file

__all__ = ["validate_upload"]

_LOGGER = logging.getLogger(__name__)
_HEADER_LIMIT = 64 * 1024
# Pillow(libtiff) 可解码的 TIFF 压缩方式；Aperio JPEG2000 不支持
_TIFF_COMPRESSION_ALLOWED = frozenset({1, 7, 8, 32946})
_TIFF_TYPE_SIZES = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 13: 4}
_REASON_FORMAT = "格式不符"
_REASON_SIZE = "大小超限"
_REASON_CORRUPTED = "文件损坏"
_REASON_SENSITIVE = "含敏感信息"


def _reject(code: int, reason: str, message: str) -> UploadError:
    """构造带拒绝理由的校验异常。"""
    return UploadError(code, message, reason)


def _tiff_info(path: Path) -> tuple[int | None, str]:
    """有界读取 TIFF 文件头与 IFD0，返回 (压缩方式, 原始 Tag 270 文本)。"""
    with path.open("rb") as handle:
        header = handle.read(8)
        if len(header) < 8 or header[:2] not in (b"II", b"MM"):
            raise _reject(CODE_FORMAT_MISMATCH, _REASON_FORMAT, "TIFF 文件头非法")
        endian = "<" if header[:2] == b"II" else ">"
        wide = header[2:4] == b"+"
        magic = struct.unpack(endian + "H", header[2:4])[0]
        if wide:
            if magic != 43 or struct.unpack(endian + "HH", header[4:8]) != (8, 0):
                raise _reject(
                    CODE_FORMAT_MISMATCH, _REASON_FORMAT, "BigTIFF 文件头非法"
                )
        elif magic != 42:
            raise _reject(CODE_FORMAT_MISMATCH, _REASON_FORMAT, "TIFF 魔数非法")
        # classic TIFF 的首个 IFD 偏移在 8 字节头内；BigTIFF 在其后的 8 字节
        first_offset = (
            struct.unpack(endian + "Q", handle.read(8))[0]
            if wide
            else struct.unpack(endian + "I", header[4:8])[0]
        )
        file_size = path.stat().st_size
        offset_size = 8 if wide else 4
        count_size = 8 if wide else 2
        entry_size = 20 if wide else 12
        inline_size = 8 if wide else 4
        if first_offset + count_size > file_size:
            raise _reject(CODE_FILE_CORRUPTED, _REASON_CORRUPTED, "TIFF IFD 偏移越界")
        handle.seek(first_offset)
        count = struct.unpack(endian + ("Q" if wide else "H"), handle.read(count_size))[
            0
        ]
        if count > (file_size - first_offset - count_size) // entry_size:
            raise _reject(CODE_FILE_CORRUPTED, _REASON_CORRUPTED, "TIFF IFD 条目数越界")

        compression: int | None = None
        description = ""
        for _ in range(count):
            entry = handle.read(entry_size - offset_size)
            if len(entry) != entry_size - offset_size:
                raise _reject(
                    CODE_FILE_CORRUPTED, _REASON_CORRUPTED, "TIFF IFD 条目不完整"
                )
            tag, field_type, value_count = struct.unpack(
                endian + ("HHQ" if wide else "HHI"), entry
            )
            value_field = handle.read(offset_size)
            if tag == 259 and field_type in (3, 4):
                compression = struct.unpack(
                    endian + ("H" if field_type == 3 else "I"),
                    value_field[: 2 if field_type == 3 else 4],
                )[0]
            elif tag == 270 and field_type == 2:
                type_size = _TIFF_TYPE_SIZES.get(field_type, 1)
                value_bytes = value_count * type_size
                if value_bytes <= inline_size:
                    raw = value_field[:value_bytes]
                else:
                    offset = int.from_bytes(
                        value_field, "little" if endian == "<" else "big"
                    )
                    if offset + value_bytes > file_size:
                        raise _reject(
                            CODE_FILE_CORRUPTED,
                            _REASON_CORRUPTED,
                            "TIFF Tag 270 偏移越界",
                        )
                    pos = handle.tell()
                    handle.seek(offset)
                    raw = handle.read(value_bytes)
                    handle.seek(pos)
                description = raw.decode("ascii", errors="ignore")
        return compression, description


def _check_format(config: UploadConfig, path: Path, filename: str) -> None:
    """校验扩展名、魔数、SVS 厂商标识与压缩方式。"""
    ext = Path(filename).suffix.lower()
    if ext not in config.allowed_extensions:
        raise _reject(
            CODE_FORMAT_MISMATCH, _REASON_FORMAT, f"不支持的文件格式：{ext or '无'}"
        )
    with path.open("rb") as handle:
        header = handle.read(_HEADER_LIMIT)
    if not header:
        raise _reject(CODE_FILE_CORRUPTED, _REASON_CORRUPTED, "文件为空")
    if ext == ".png":
        if not header.startswith(b"\x89PNG\r\n\x1a\n"):
            raise _reject(CODE_FORMAT_MISMATCH, _REASON_FORMAT, "PNG 魔数不符")
        return
    if ext in (".jpg", ".jpeg"):
        if not header.startswith(b"\xff\xd8\xff"):
            raise _reject(CODE_FORMAT_MISMATCH, _REASON_FORMAT, "JPEG 魔数不符")
        return
    # TIFF 家族：.svs / .tif / .tiff
    if header[:2] not in (b"II", b"MM") or header[2:4] not in (b"*\x00", b"+\x00"):
        raise _reject(CODE_FORMAT_MISMATCH, _REASON_FORMAT, "TIFF 魔数不符")
    compression, description = _tiff_info(path)
    if compression is not None and compression not in _TIFF_COMPRESSION_ALLOWED:
        raise _reject(
            CODE_FORMAT_MISMATCH,
            _REASON_FORMAT,
            "不支持的 TIFF 压缩方式（如 JPEG2000）",
        )
    if (
        ext == ".svs"
        and "aperio" not in description.lower()
        and ".svs" not in description.lower()
    ):
        raise _reject(CODE_FORMAT_MISMATCH, _REASON_FORMAT, "SVS 厂商标识不符")


def _check_size(config: UploadConfig, path: Path, declared_size: int) -> None:
    """校验实际文件大小：先判超限，再判声明不一致。"""
    actual = path.stat().st_size
    if actual > config.max_bytes:
        raise _reject(CODE_SIZE_EXCEEDED, _REASON_SIZE, "文件超过大小上限")
    if actual != declared_size:
        raise _reject(CODE_FILE_CORRUPTED, _REASON_CORRUPTED, "文件大小与声明不符")


def _check_integrity(path: Path, filename: str) -> None:
    """容器结构快速检查；详细结构由去标识化过程进一步验证。"""
    ext = Path(filename).suffix.lower()
    if ext == ".png":
        with path.open("rb") as handle:
            handle.seek(max(0, path.stat().st_size - 12))
            if handle.read(12)[4:8] != b"IEND":
                raise _reject(
                    CODE_FILE_CORRUPTED, _REASON_CORRUPTED, "PNG 缺少 IEND 结束块"
                )
    elif ext in (".jpg", ".jpeg"):
        with path.open("rb") as handle:
            handle.seek(max(0, path.stat().st_size - 2))
            if handle.read(2) != b"\xff\xd9":
                raise _reject(
                    CODE_FILE_CORRUPTED, _REASON_CORRUPTED, "JPEG 缺少 EOI 结束标记"
                )


def _pillow_probe(path: Path) -> None:
    """用 Pillow 试开去标识化成品并读取 level 0 尺寸。"""
    try:
        with Image.open(path) as image:
            _ = image.size
    except Exception as exc:
        raise _reject(
            CODE_FILE_CORRUPTED, _REASON_CORRUPTED, "Pillow 无法打开去标识化后的文件"
        ) from exc


def validate_upload(config: UploadConfig, upload_id: str) -> dict[str, object]:
    """执行行 6 校验、去标识化落盘，失败时给出行 7 提示（公开 API）。

    用途：对 `complete` 后的临时文件做格式/大小/完整性判定，清洗后交出绝对路径。
    示例：
        >>> validate_upload(cfg, "a" * 32)  # doctest: +SKIP
        {'uploadId': '...', 'valid': True, 'cleanedPath': 'D:\\\\...\\\\a.png', 'md5': '...'}

    注意事项：顺序为格式 → 大小 → 完整性 → 去标识化 → Pillow 试开 → 落盘；
    失败时清理临时目录并返回 errorCode/errorMsg，不返回半成品路径。
    """
    record = load_record(config, upload_id)
    if record.status != STATUS_UPLOADED:
        raise UploadError(CODE_INVALID_STATE, f"当前状态 {record.status} 不允许校验")
    transition(record, STATUS_VALIDATING)
    save_record(config, record)

    temp_path = config.tmp_dir_for(upload_id) / "raw.part"
    clean_tmp = config.tmp_dir_for(upload_id) / "clean.tmp"
    try:
        _check_format(config, temp_path, record.filename)
        _check_size(config, temp_path, record.filesize)
        _check_integrity(temp_path, record.filename)
        md5 = deidentify_file(config, temp_path, clean_tmp, record.filename)
        _pillow_probe(clean_tmp)
        cleaned_path = config.cleaned_path(
            upload_id, Path(record.filename).suffix.lower()
        )
        config.clean_dir.mkdir(parents=True, exist_ok=True)
        os.replace(clean_tmp, cleaned_path)

        transition(record, STATUS_VALID)
        record.cleaned_path = cleaned_path
        record.md5 = md5
        save_record(config, record)
        cleanup_tmp_dir(config, upload_id)
        return {
            "uploadId": upload_id,
            "valid": True,
            "cleanedPath": cleaned_path,
            "md5": md5,
        }
    except Exception as exc:
        if isinstance(exc, UploadError):
            code = exc.error_code
            reason = exc.reject_reason
            message = exc.message
        else:
            code = CODE_INTERNAL_ERROR
            reason = None
            message = "内部处理失败，请稍后重试"
            _LOGGER.exception("校验过程出现未预期错误（uploadId=%s）", upload_id)
        if reason is None and CODE_FORMAT_MISMATCH <= code <= 50004:
            reason = {
                CODE_FORMAT_MISMATCH: _REASON_FORMAT,
                CODE_SIZE_EXCEEDED: _REASON_SIZE,
                CODE_FILE_CORRUPTED: _REASON_CORRUPTED,
                50004: _REASON_SENSITIVE,
            }[code]
        record.error_code = code
        record.error_msg = message
        record.reject_reason = reason
        transition(record, STATUS_REJECTED)
        save_record(config, record)
        cleanup_tmp_dir(config, upload_id)
        if reason is not None:
            return error_response_for_reject(reason, upload_id, config.max_bytes)
        return {
            "uploadId": upload_id,
            "valid": False,
            "errorCode": code,
            "errorMsg": message,
        }
