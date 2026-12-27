"""上传记录与 uploadId 生命周期状态机（meta.json 持久化）。"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .config import UploadConfig
from .errors import (
    CODE_BAD_REQUEST,
    CODE_INVALID_STATE,
    CODE_UPLOAD_NOT_FOUND,
    UploadError,
)

__all__ = [
    "STATUS_CREATED",
    "STATUS_EXPIRED",
    "STATUS_REJECTED",
    "STATUS_UPLOADED",
    "STATUS_UPLOADING",
    "STATUS_VALID",
    "STATUS_VALIDATING",
    "UploadRecord",
    "create_record",
    "load_record",
    "save_record",
    "transition",
]

STATUS_CREATED = "created"
STATUS_UPLOADING = "uploading"
STATUS_UPLOADED = "uploaded"
STATUS_VALIDATING = "validating"
STATUS_VALID = "valid"
STATUS_REJECTED = "rejected"
STATUS_EXPIRED = "expired"

# 允许的状态跃迁；valid / rejected / expired 为终点状态
_ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    STATUS_CREATED: frozenset({STATUS_UPLOADING, STATUS_EXPIRED}),
    STATUS_UPLOADING: frozenset({STATUS_UPLOADED, STATUS_EXPIRED}),
    STATUS_UPLOADED: frozenset({STATUS_VALIDATING}),
    STATUS_VALIDATING: frozenset({STATUS_VALID, STATUS_REJECTED}),
    STATUS_VALID: frozenset(),
    STATUS_REJECTED: frozenset(),
    STATUS_EXPIRED: frozenset(),
}


def _as_int(value: object) -> int:
    """把 JSON 数字字段转为 int，非法类型抛 TypeError。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("字段不是数字")
    return int(value)


def _as_float(value: object) -> float:
    """把 JSON 数字字段转为 float，非法类型抛 TypeError。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("字段不是数字")
    return float(value)


def _as_dict(value: object) -> dict[str, object]:
    """校验 JSON 对象字段。"""
    if not isinstance(value, dict):
        raise TypeError("字段不是对象")
    return value


@dataclass
class UploadRecord:
    """一条上传记录（公开数据结构，持久化在 tmp/<uploadId>/meta.json）。

    用途：承载 uploadId 全生命周期的进度、状态与校验结果。
    示例：
        >>> rec = UploadRecord("a" * 32, "a.png", 100, None, 0.0)  # doctest: +SKIP
        >>> rec.status  # doctest: +SKIP
        'created'

    注意事项：本模块不生成也不保存 taskId；cleaned_path 为本机绝对路径。
    """

    upload_id: str
    filename: str
    filesize: int
    magnification: float | None
    created_at: float
    uploaded_offset: int = 0
    status: str = STATUS_CREATED
    reject_reason: str | None = None
    error_code: int | None = None
    error_msg: str | None = None
    cleaned_path: str | None = None
    md5: str | None = None
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """转为可 JSON 序列化的字典（公开 API）。"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> UploadRecord:
        """从 meta.json 内容还原记录（公开 API）。

        用途：读取上传记录时统一做字段类型检查，避免脏 JSON 污染状态机。
        示例：
            >>> UploadRecord.from_dict({"upload_id": "a", "filename": "a.png"})  # doctest: +SKIP

        注意事项：字段缺失或类型错误抛 UploadError(50006)。
        """
        required = ("upload_id", "filename", "filesize", "magnification", "created_at")
        if not isinstance(data, dict) or any(k not in data for k in required):
            raise UploadError(CODE_UPLOAD_NOT_FOUND, "上传记录不存在或已损坏")
        try:
            return cls(
                upload_id=str(data["upload_id"]),
                filename=str(data["filename"]),
                filesize=_as_int(data["filesize"]),
                magnification=(
                    None
                    if data["magnification"] is None
                    else _as_float(data["magnification"])
                ),
                created_at=_as_float(data["created_at"]),
                uploaded_offset=_as_int(data.get("uploaded_offset", 0)),
                status=str(data.get("status", STATUS_CREATED)),
                reject_reason=(
                    None
                    if data.get("reject_reason") is None
                    else str(data["reject_reason"])
                ),
                error_code=(
                    None
                    if data.get("error_code") is None
                    else _as_int(data["error_code"])
                ),
                error_msg=None
                if data.get("error_msg") is None
                else str(data["error_msg"]),
                cleaned_path=(
                    None
                    if data.get("cleaned_path") is None
                    else str(data["cleaned_path"])
                ),
                md5=None if data.get("md5") is None else str(data["md5"]),
                extra=dict(_as_dict(data.get("extra", {}))),
            )
        except (TypeError, ValueError) as exc:
            raise UploadError(CODE_UPLOAD_NOT_FOUND, "上传记录不存在或已损坏") from exc


def _meta_path(config: UploadConfig, upload_id: str) -> Path:
    """返回记录的 meta.json 路径。"""
    return config.tmp_dir_for(upload_id) / "meta.json"


def create_record(
    config: UploadConfig,
    upload_id: str,
    filename: str,
    filesize: int,
    magnification: float | None,
) -> UploadRecord:
    """创建上传会话并落盘 meta.json（公开 API）。

    用途：在 `POST /api/uploads` 时建立 uploadId 记录。
    示例：
        >>> cfg = UploadConfig.from_env()  # doctest: +SKIP
        >>> rec = create_record(cfg, "a" * 32, "a.png", 10, None)  # doctest: +SKIP
        >>> rec.status  # doctest: +SKIP
        'created'

    注意事项：会话目录已存在时视为参数冲突，不覆盖既有记录。
    """
    path = _meta_path(config, upload_id)
    if path.exists():
        raise UploadError(CODE_BAD_REQUEST, "上传会话已存在")
    record = UploadRecord(
        upload_id=upload_id,
        filename=filename,
        filesize=filesize,
        magnification=magnification,
        created_at=datetime.now(timezone.utc).timestamp(),
    )
    config.tmp_dir_for(upload_id).mkdir(parents=True, exist_ok=True)
    save_record(config, record)
    return record


def load_record(config: UploadConfig, upload_id: str) -> UploadRecord:
    """读取上传记录（公开 API）。

    用途：供上传、校验、进度查询与清理任务共用。
    示例：
        >>> rec = load_record(UploadConfig.from_env(), "a" * 32)  # doctest: +SKIP

    注意事项：uploadId 不存在或 meta.json 损坏时抛 UploadError(50006)。
    """
    path = _meta_path(config, upload_id)
    if not path.is_file():
        raise UploadError(CODE_UPLOAD_NOT_FOUND, "上传记录不存在或已过期")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UploadError(CODE_UPLOAD_NOT_FOUND, "上传记录不存在或已损坏") from exc
    return UploadRecord.from_dict(data)


def save_record(config: UploadConfig, record: UploadRecord) -> None:
    """原子写入 meta.json（公开 API）。

    用途：状态或偏移量变更后持久化，避免进程中断留下半截 JSON。
    示例：
        >>> save_record(UploadConfig.from_env(), rec)  # doctest: +SKIP

    注意事项：先写同目录临时文件再 os.replace，保证写入原子性。
    """
    path = _meta_path(config, record.upload_id)
    temp = path.with_name("meta.json.tmp")
    temp.write_text(json.dumps(record.to_dict(), ensure_ascii=False), encoding="utf-8")
    os.replace(temp, path)


def transition(record: UploadRecord, new_status: str) -> None:
    """校验并执行状态跃迁（公开 API）。

    用途：集中约束 uploadId 生命周期，拒绝非法跃迁。
    示例：
        >>> rec = UploadRecord("a" * 32, "a.png", 1, None, 0.0)
        >>> transition(rec, "uploading")
        >>> rec.status
        'uploading'

    注意事项：非法跃迁抛 UploadError(50007)，调用方须先同步状态。
    """
    allowed = _ALLOWED_TRANSITIONS.get(record.status, frozenset())
    if new_status not in allowed:
        raise UploadError(
            CODE_INVALID_STATE,
            f"当前状态 {record.status} 不允许跃迁到 {new_status}",
        )
    record.status = new_status
