"""行 5：分片上传、断点续传与上传记录服务。"""

from __future__ import annotations

import uuid
from pathlib import Path

from ..core.config import UploadConfig
from ..core.errors import (
    CODE_BAD_REQUEST,
    CODE_FILE_CORRUPTED,
    CODE_INVALID_STATE,
    CODE_OFFSET_CONFLICT,
    CODE_STORAGE_FAILURE,
    UploadError,
)
from ..core.state import (
    STATUS_REJECTED,
    STATUS_UPLOADED,
    STATUS_UPLOADING,
    STATUS_VALID,
    create_record,
    load_record,
    save_record,
    transition,
)
from ..schemas.upload import InitUploadRequest

__all__ = ["complete_upload", "create_upload", "get_upload_status", "write_chunk"]


def _raw_part_path(config: UploadConfig, upload_id: str) -> Path:
    """返回原始上传字节文件的路径。"""
    return config.tmp_dir_for(upload_id) / "raw.part"


def create_upload(
    config: UploadConfig, request: InitUploadRequest
) -> dict[str, object]:
    """创建上传会话（公开 API，行 5 起点）。

    用途：生成 uploadId 并返回分片大小与当前偏移，供前端分片续传。
    示例：
        >>> req = InitUploadRequest("a.png", 10, None)
        >>> res = create_upload(UploadConfig.from_env(), req)  # doctest: +SKIP
        >>> res["status"]  # doctest: +SKIP
        'uploading'

    注意事项：不生成 taskId；外部参数已在 schemas 层校验一次。
    """
    upload_id = uuid.uuid4().hex
    record = create_record(
        config, upload_id, request.filename, request.filesize, request.magnification
    )
    transition(record, STATUS_UPLOADING)
    save_record(config, record)
    return {
        "uploadId": upload_id,
        "chunkSize": config.chunk_size,
        "uploadedOffset": 0,
        "status": STATUS_UPLOADING,
    }


def write_chunk(
    config: UploadConfig, upload_id: str, offset: int, data: bytes
) -> dict[str, object]:
    """写入一个分片并支持幂等重传（公开 API）。

    用途：流式追加或按偏移量覆盖重传分片，支撑断点续传与进度反馈。
    示例：
        >>> write_chunk(cfg, "a" * 32, 0, b"1234")  # doctest: +SKIP
        {'uploadId': 'aaaa...', 'uploadedOffset': 4, 'status': 'uploading'}

    注意事项：offset 超过已传偏移抛 50008；禁止一次写入超过 chunk_size。
    """
    record = load_record(config, upload_id)
    if record.status != STATUS_UPLOADING:
        raise UploadError(
            CODE_INVALID_STATE, f"当前状态 {record.status} 不允许写入分片"
        )
    if (
        isinstance(offset, bool)
        or not isinstance(offset, int)
        or offset < 0
        or offset % config.chunk_size != 0
        or not isinstance(data, (bytes, bytearray))
        or not (0 < len(data) <= config.chunk_size)
        or offset + len(data) > record.filesize
    ):
        raise UploadError(CODE_BAD_REQUEST, "分片偏移或长度非法")
    if offset > record.uploaded_offset:
        raise UploadError(
            CODE_OFFSET_CONFLICT, "分片偏移断层，请从服务端记录的偏移继续"
        )
    if offset < record.uploaded_offset and offset + len(data) > record.uploaded_offset:
        raise UploadError(CODE_BAD_REQUEST, "覆盖重传超出已上传区域")

    raw_path = _raw_part_path(config, upload_id)
    try:
        mode = "r+b" if raw_path.exists() else "wb"
        with raw_path.open(mode) as handle:
            handle.seek(offset)
            handle.write(data)
            handle.flush()
    except OSError as exc:
        raise UploadError(CODE_STORAGE_FAILURE, f"分片写入失败：{exc}") from exc

    record.uploaded_offset = max(record.uploaded_offset, offset + len(data))
    save_record(config, record)
    return {
        "uploadId": upload_id,
        "uploadedOffset": record.uploaded_offset,
        "status": record.status,
    }


def complete_upload(config: UploadConfig, upload_id: str) -> dict[str, object]:
    """结束分片上传并给出行 5 出口字段（公开 API）。

    用途：确认分片齐全后产出 `{uploadId, tempPath, status="uploaded"}` 交行 6。
    示例：
        >>> complete_upload(cfg, "a" * 32)  # doctest: +SKIP
        {'uploadId': '...', 'tempPath': 'D:\\\\...\\\\raw.part', 'status': 'uploaded', ...}

    注意事项：tempPath 为绝对路径；不接受未传满或实际字节数不符的文件。
    """
    record = load_record(config, upload_id)
    if record.status != STATUS_UPLOADING:
        raise UploadError(
            CODE_INVALID_STATE, f"当前状态 {record.status} 不允许完成上传"
        )
    raw_path = _raw_part_path(config, upload_id)
    if record.uploaded_offset != record.filesize:
        raise UploadError(CODE_BAD_REQUEST, "分片尚未传完，无法结束上传")
    if not raw_path.is_file() or raw_path.stat().st_size != record.filesize:
        raise UploadError(CODE_FILE_CORRUPTED, "临时文件大小与声明不符")

    transition(record, STATUS_UPLOADED)
    save_record(config, record)
    body: dict[str, object] = {
        "uploadId": upload_id,
        "tempPath": str(raw_path.resolve()),
        "status": record.status,
        "filename": record.filename,
        "filesize": record.filesize,
    }
    if record.magnification is not None:
        body["magnification"] = record.magnification
    return body


def get_upload_status(config: UploadConfig, upload_id: str) -> dict[str, object]:
    """查询上传进度或校验结果（公开 API）。

    用途：供前端进度条轮询与失败后重新查询行 7 提示。
    示例：
        >>> get_upload_status(cfg, "a" * 32)  # doctest: +SKIP
        {'uploadId': '...', 'status': 'uploading', 'uploadedOffset': 0, ...}

    注意事项：仅返回本模块持有的字段，不含 taskId。
    """
    record = load_record(config, upload_id)
    body: dict[str, object] = {
        "uploadId": upload_id,
        "status": record.status,
        "uploadedOffset": record.uploaded_offset,
        "filesize": record.filesize,
        "filename": record.filename,
    }
    if record.status == STATUS_UPLOADED:
        body["tempPath"] = str(_raw_part_path(config, upload_id).resolve())
    if record.status == STATUS_VALID:
        body["valid"] = True
        body["cleanedPath"] = record.cleaned_path
        body["md5"] = record.md5
    if record.status == STATUS_REJECTED:
        body["valid"] = False
        body["rejectReason"] = record.reject_reason
        body["errorCode"] = record.error_code
        body["errorMsg"] = record.error_msg
    return body
