"""统一错误码与自定义异常。

本模块是「调度与预处理模块」所有错误的唯一出口：
可恢复错误用自定义异常向上抛到服务层/路由层统一转成 HTTP 响应；
不可恢复错误由 TaskService 捕获后写入任务状态（task.json 的 error 字段）。

示例:
    >>> from backend.app.core.errors import ErrorCode, ValidationError
    >>> err = ValidationError("tileSize 必须为正整数")
    >>> err.code is ErrorCode.INVALID_ARGUMENT
    True
    >>> err.http_status
    400

注意事项:
    - 新增错误码只往 ErrorCode 里加，并同步补 _HTTP_STATUS 与 _RETRYABLE 两张表。
    - 该文件内所有常量均为私有，只有 ErrorCode 与异常类对外公开。
"""

from __future__ import annotations

from enum import IntEnum


class ErrorCode(IntEnum):
    """平台调度与预处理模块的错误码（分段：1xxxx 入参/状态，2xxxx 影像，3xxxx 运行环境，4xxxx 存储，9xxxx 兜底）。"""

    # ---- 1xxxx：入参、上游交付与任务状态 ----
    INVALID_ARGUMENT = 10001
    CLEANED_PATH_INVALID = 10002
    MD5_MISMATCH = 10003
    TASK_NOT_FOUND = 10004
    STATE_CONFLICT = 10005
    CHOICE_INVALID = 10006
    TASK_EXPIRED = 10007
    RENDER_TIMEOUT = 10008

    # ---- 2xxxx：影像读取 ----
    IMAGE_UNREADABLE = 20001
    UNSUPPORTED_PYRAMID_LEVEL = 20002

    # ---- 3xxxx：运行环境（只写进 task.error，不直接作为 HTTP 错误返回） ----
    NETWORK_UNAVAILABLE = 30001
    GPU_DRIVER_ERROR = 30002

    # ---- 4xxxx：存储与切块 ----
    STORAGE_IO_FAILED = 40001
    STORAGE_FULL = 40002
    TILE_IO_FAILED = 40003

    # ---- 9xxxx：兜底 ----
    INTERNAL_ERROR = 90001


# HTTP 状态码映射：错误码 -> 对外 HTTP 状态码
_HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.INVALID_ARGUMENT: 400,
    ErrorCode.CLEANED_PATH_INVALID: 400,
    ErrorCode.MD5_MISMATCH: 422,
    ErrorCode.TASK_NOT_FOUND: 404,
    ErrorCode.STATE_CONFLICT: 409,
    ErrorCode.CHOICE_INVALID: 400,
    ErrorCode.TASK_EXPIRED: 410,
    ErrorCode.RENDER_TIMEOUT: 504,
    ErrorCode.IMAGE_UNREADABLE: 422,
    ErrorCode.UNSUPPORTED_PYRAMID_LEVEL: 400,
    ErrorCode.NETWORK_UNAVAILABLE: 503,
    ErrorCode.GPU_DRIVER_ERROR: 503,
    ErrorCode.STORAGE_IO_FAILED: 500,
    ErrorCode.STORAGE_FULL: 507,
    ErrorCode.TILE_IO_FAILED: 500,
    ErrorCode.INTERNAL_ERROR: 500,
}

# 可重试标记：只有「重来一次可能成功」的错误才标 True
_RETRYABLE: frozenset[ErrorCode] = frozenset(
    {
        ErrorCode.MD5_MISMATCH,
        ErrorCode.STORAGE_IO_FAILED,
        ErrorCode.NETWORK_UNAVAILABLE,
        ErrorCode.GPU_DRIVER_ERROR,
        ErrorCode.TILE_IO_FAILED,
        ErrorCode.RENDER_TIMEOUT,
    }
)


class VirtualStainingError(Exception):
    """平台自定义异常基类。

    属性:
        code: ErrorCode，错误码。
        message: 面向调用方的中文说明。
        http_status: 对外 HTTP 状态码。
        retryable: 是否可重试。

    示例:
        >>> err = VirtualStainingError("boom", code=ErrorCode.INTERNAL_ERROR)
        >>> err.to_dict()["code"]
        90001
    """

    default_code: ErrorCode = ErrorCode.INTERNAL_ERROR

    def __init__(self, message: str, code: ErrorCode | None = None) -> None:
        # 子类不传 code 时落到各自的默认错误码
        self.code = code if code is not None else self.default_code
        self.message = message
        super().__init__(f"[{int(self.code)}] {message}")

    @property
    def http_status(self) -> int:
        """对外 HTTP 状态码。"""
        return _HTTP_STATUS.get(self.code, 500)

    @property
    def retryable(self) -> bool:
        """是否可重试。"""
        return self.code in _RETRYABLE

    def to_dict(self) -> dict:
        """转成统一错误响应体。"""
        return {
            "code": int(self.code),
            "message": self.message,
            "retryable": self.retryable,
        }


class ValidationError(VirtualStainingError):
    """入参校验失败（HTTP 400）。"""

    default_code = ErrorCode.INVALID_ARGUMENT


class ArtifactError(VirtualStainingError):
    """上游交付物（cleanedPath / md5）不可用。"""

    default_code = ErrorCode.CLEANED_PATH_INVALID


class MediaError(VirtualStainingError):
    """影像无法读取或格式不支持。"""

    default_code = ErrorCode.IMAGE_UNREADABLE


class StorageError(VirtualStainingError):
    """存储 IO 失败或磁盘空间不足。"""

    default_code = ErrorCode.STORAGE_IO_FAILED


class TileError(VirtualStainingError):
    """切块阶段失败。"""

    default_code = ErrorCode.TILE_IO_FAILED


class TaskNotFoundError(VirtualStainingError):
    """任务不存在。"""

    default_code = ErrorCode.TASK_NOT_FOUND


class StateConflictError(VirtualStainingError):
    """任务当前状态不允许该操作。"""

    default_code = ErrorCode.STATE_CONFLICT


class TaskExpiredError(VirtualStainingError):
    """任务已过保留期。"""

    default_code = ErrorCode.TASK_EXPIRED
