"""统一错误码与自定义异常（两段号段：调度/预处理 1xxxx–9xxxx，上传/校验 5xxxx）。

本模块是平台所有业务错误的唯一出口；合并前分属两个模块：
    - 调度与预处理（1xxxx–9xxxx）：`ErrorCode` + `VirtualStainingError` 家族。
      可恢复错误抛到服务层/路由层转 HTTP；不可恢复错误写进 task.json 的 error 字段。
    - 上传与校验（5xxxx，50001–50099）：`UploadError` + `CODE_*` 常量。
      错误码与 `{uploadId, errorCode, errorMsg, valid?, rejectReason?}` 响应字段
      由功能设计表行 6/行 7 定死，不能挪号。

两段号段互不重叠，且**不**把 50001 塞进 `ErrorCode` 枚举：上传接口的响应体形状
（errorCode/errorMsg）与调度接口（code/message/retryable）不同，各自在 HTTP 层映射，
由同一个 handler 收口（见 api/server.py）。

示例:
    >>> from backend.app.core.errors import ErrorCode, ValidationError
    >>> err = ValidationError("tileSize 必须为正整数")
    >>> err.code is ErrorCode.INVALID_ARGUMENT
    True
    >>> err.http_status
    400

注意事项:
    - 新增 1xxxx–9xxxx 错误码只往 ErrorCode 里加，并同步补 _HTTP_STATUS 与 _RETRYABLE 两张表。
    - 新增 5xxxx 错误码只往 CODE_* 常量与 REJECT_REASON_MAP 里加。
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


# ---------------------------------------------------------------------------
# 以下为「上传与校验」模块（5xxxx 号段 + UploadError），与上面的调度/预处理体系并存
# ---------------------------------------------------------------------------

CODE_FORMAT_MISMATCH = 50001
CODE_SIZE_EXCEEDED = 50002
CODE_FILE_CORRUPTED = 50003
CODE_SENSITIVE_INFO = 50004
CODE_BAD_REQUEST = 50005
CODE_UPLOAD_NOT_FOUND = 50006
CODE_INVALID_STATE = 50007
CODE_OFFSET_CONFLICT = 50008
CODE_STORAGE_FAILURE = 50009
CODE_DEIDENTIFY_FAILURE = 50010
CODE_INTERNAL_ERROR = 50099

# 四类拒绝理由与错误码、提示文案的对应关系（与功能设计表行 7 一致）
REJECT_REASON_MAP: dict[str, tuple[int, str]] = {
    "格式不符": (
        CODE_FORMAT_MISMATCH,
        "文件格式不支持或与实际内容不符，请上传允许的切片/图像格式后重试",
    ),
    "大小超限": (
        CODE_SIZE_EXCEEDED,
        "文件超过大小上限（{max_bytes} 字节），请处理后重新选择",
    ),
    "文件损坏": (
        CODE_FILE_CORRUPTED,
        "文件内容不完整或已损坏，请重新选择文件",
    ),
    "含敏感信息": (
        CODE_SENSITIVE_INFO,
        "文件标签/元数据中检出患者敏感信息且无法自动清除，请先去标识化后重新上传",
    ),
}


class UploadError(Exception):
    """上传与校验模块的可恢复错误（公开异常类型）。

    用途：在服务层统一转为行 7 的错误响应，避免各层直接拼装 HTTP 文案。
    示例：
        >>> err = UploadError(50001, "格式不符", "格式不符")
        >>> err.to_response("abc")["errorCode"]
        50001

    注意事项：拒绝类错误必须同时给出 `reject_reason`；会话与传输类错误为 None。
    """

    def __init__(
        self,
        error_code: int,
        message: str,
        reject_reason: str | None = None,
    ) -> None:
        """初始化错误对象。"""
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.reject_reason = reject_reason

    def to_response(self, upload_id: str) -> dict[str, object]:
        """转换为行 7 的响应字段（公开 API）。

        用途：供 API 层统一返回 `{uploadId, errorCode, errorMsg}`。
        示例：
            >>> UploadError(50008, "偏移断层").to_response("u1")
            {'uploadId': 'u1', 'errorCode': 50008, 'errorMsg': '偏移断层'}

        注意事项：拒绝类错误额外带 `valid=false` 与 `rejectReason`。
        """
        body: dict[str, object] = {
            "uploadId": upload_id,
            "errorCode": self.error_code,
            "errorMsg": self.message,
        }
        if self.reject_reason is not None:
            body["valid"] = False
            body["rejectReason"] = self.reject_reason
        return body


def error_response_for_reject(
    reject_reason: str,
    upload_id: str,
    max_bytes: int | None = None,
) -> dict[str, object]:
    """把拒绝理由映射为行 6/行 7 的失败响应（公开 API）。

    用途：行 7 的纯函数式映射，供校验失败与服务边界复用。
    示例：
        >>> error_response_for_reject("文件损坏", "u1")["errorCode"]
        50003

    注意事项：`reject_reason` 必须是四类中文枚举之一，否则抛 UploadError(50005)。
    """
    if reject_reason not in REJECT_REASON_MAP:
        raise UploadError(CODE_BAD_REQUEST, f"未知的拒绝理由：{reject_reason}")
    code, template = REJECT_REASON_MAP[reject_reason]
    message = (
        template.format(max_bytes=max_bytes) if "{max_bytes}" in template else template
    )
    return {
        "uploadId": upload_id,
        "valid": False,
        "rejectReason": reject_reason,
        "errorCode": code,
        "errorMsg": message,
    }
