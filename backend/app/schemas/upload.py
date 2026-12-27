"""上传接口的入参结构与黑盒校验（外部输入只在此处校验一次）。"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from ..core.config import UploadConfig
from ..core.errors import CODE_BAD_REQUEST, CODE_SIZE_EXCEEDED, UploadError

__all__ = [
    "InitUploadRequest",
    "validate_filename",
    "validate_filesize",
    "validate_magnification",
]

_FILENAME_PATTERN = re.compile(r"^[^\\/:*?\"<>|\x00]{1,255}$")


def validate_filename(filename: object, config: UploadConfig) -> str:
    """校验原始文件名（公开 API）。

    用途：拒绝路径穿越、非法字符与不在白名单内的扩展名。
    示例：
        >>> cfg = UploadConfig.from_env()
        >>> validate_filename("slide.svs", cfg)
        'slide.svs'

    注意事项：外部输入必须视为不可信，禁止直接拼进磁盘路径。
    """
    if not isinstance(filename, str) or not _FILENAME_PATTERN.fullmatch(filename):
        raise UploadError(CODE_BAD_REQUEST, "文件名非法")
    if ".." in filename:
        raise UploadError(CODE_BAD_REQUEST, "文件名不允许包含 ..")
    dot = filename.rfind(".")
    ext = filename[dot:].lower() if dot >= 0 else ""
    if ext not in config.allowed_extensions:
        raise UploadError(CODE_BAD_REQUEST, f"不支持的文件扩展名：{ext or '无'}")
    return filename


def validate_filesize(filesize: object, config: UploadConfig) -> int:
    """校验声明的文件字节数（公开 API）。

    用途：在创建上传会话时提前拒绝超限或非法大小。
    示例：
        >>> cfg = UploadConfig.from_env()
        >>> validate_filesize(1024, cfg)
        1024

    注意事项：bool 是 int 子类，须显式排除；超限抛 UploadError(50002)。
    """
    if isinstance(filesize, bool) or not isinstance(filesize, int) or filesize <= 0:
        raise UploadError(CODE_BAD_REQUEST, "filesize 必须为正整数")
    if filesize > config.max_bytes:
        raise UploadError(
            CODE_SIZE_EXCEEDED,
            f"文件超过大小上限（{config.max_bytes} 字节），请处理后重新选择",
            "大小超限",
        )
    return filesize


def validate_magnification(magnification: object) -> float | None:
    """校验可选的放大倍率（公开 API）。

    用途：保证倍率为有限正数或 None。
    示例：
        >>> validate_magnification(20.0)
        20.0
        >>> validate_magnification(None) is None
        True

    注意事项：NaN / 无穷大 / 负数 / 字符串均拒绝。
    """
    if magnification is None:
        return None
    if isinstance(magnification, bool) or not isinstance(magnification, (int, float)):
        raise UploadError(CODE_BAD_REQUEST, "magnification 必须为数字")
    value = float(magnification)
    if not math.isfinite(value) or value <= 0:
        raise UploadError(CODE_BAD_REQUEST, "magnification 必须为正的有限数")
    return value


@dataclass(frozen=True)
class InitUploadRequest:
    """`POST /api/uploads` 的请求体（公开数据结构）。

    用途：承载创建上传会话所需的外部参数并完成黑盒校验。
    示例：
        >>> cfg = UploadConfig.from_env()
        >>> req = InitUploadRequest.from_json(  # doctest: +SKIP
        ...     {"filename": "a.png", "filesize": 10}, cfg
        ... )
        >>> req.filename  # doctest: +SKIP
        'a.png'

    注意事项：扩展名白名单、大小上限由配置决定；不信任请求体中的魔数或路径。
    """

    filename: str
    filesize: int
    magnification: float | None = None

    @classmethod
    def from_json(cls, body: object, config: UploadConfig) -> InitUploadRequest:
        """从 JSON 字典解析并校验请求体（公开 API）。

        用途：API 边界唯一一次黑盒入参校验。
        示例：
            >>> InitUploadRequest.from_json({"filename": "a.png", "filesize": 5}, UploadConfig.from_env()).filesize
            5

        注意事项：非法字段抛 UploadError(50005/50002)，不返回部分构造对象。
        """
        if not isinstance(body, dict):
            raise UploadError(CODE_BAD_REQUEST, "请求体必须为 JSON 对象")
        filename = validate_filename(body.get("filename"), config)
        filesize = validate_filesize(body.get("filesize"), config)
        magnification = validate_magnification(body.get("magnification"))
        return cls(filename=filename, filesize=filesize, magnification=magnification)
