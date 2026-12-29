"""HTTP 请求解析与统一错误响应（纯函数，不依赖 Web 框架，便于单测）。

示例:
    >>> from backend.app.api.routes import parse_submit_request
    >>> req = parse_submit_request({"uploadId": "u1", "cleanedPath": "a.tif", "modelVersion": "v1"})
    >>> req.upload_id
    'u1'

注意事项:
    - 这里是 HTTP 边界的黑盒校验：JSON 结构/类型不合法统一抛 ValidationError(10001)。
    - 业务语义校验（overlap 区间、cleanedPath 是否在目录内等）交给 TaskService 做一次。
"""

from __future__ import annotations

from typing import Any

from backend.app.core.errors import ErrorCode, ValidationError, VirtualStainingError
from backend.app.schemas.tasks import CHOICES, SubmitTaskRequest


def parse_submit_request(payload: Any) -> SubmitTaskRequest:
    """把 `POST /api/tasks` 的 JSON body 解析成 SubmitTaskRequest。

    示例:
        >>> parse_submit_request({"uploadId": "u1", "cleanedPath": "a.tif", "modelVersion": "v1"})

    注意事项:
        - 必填 uploadId / cleanedPath（非空字符串）；modelVersion 选填，不传走 MODEL_VERSION_DEFAULT。
        - 选填字段给 null 等价于不传；数值字段必须是 JSON 整数（不接受 "512" 或 true）。
    """
    if not isinstance(payload, dict):
        raise ValidationError("请求体必须是 JSON 对象")
    upload_id = _require_str(payload, "uploadId")
    cleaned_path = _require_str(payload, "cleanedPath")
    model_version = _optional_str(payload, "modelVersion")
    render_params = payload.get("renderParams")
    if render_params is None:
        render_params = {}
    if not isinstance(render_params, dict):
        raise ValidationError("renderParams 必须是 JSON 对象")
    md5 = _optional_str(payload, "md5")
    return SubmitTaskRequest(
        upload_id=upload_id,
        cleaned_path=cleaned_path,
        model_version=model_version,
        render_params=dict(render_params),
        md5=md5.lower() if md5 is not None else None,
        tile_size=_optional_int(payload, "tileSize"),
        overlap=_optional_int(payload, "overlap"),
        pyramid_level=_optional_int(payload, "pyramidLevel"),
    )


def parse_choice(payload: Any) -> str:
    """把 `POST /api/tasks/{taskId}/choice` 的 JSON body 解析成 choice 字符串。

    示例:
        >>> parse_choice({"choice": "queue"})
        'queue'

    注意事项:
        - choice 只接受 CHOICES 的四个取值（queue / switch_cpu / repair_driver / recheck），
          其它值抛 CHOICE_INVALID(10006)；「该取值配不配当前状态」由 TaskService 判（409）。
        - 注意这里返回的是已校验的字符串，后续再交给 TaskService.choose。
    """
    if not isinstance(payload, dict):
        raise ValidationError("请求体必须是 JSON 对象")
    choice = payload.get("choice")
    if not isinstance(choice, str) or choice not in CHOICES:
        raise VirtualStainingError(
            f"choice 只能是 {' / '.join(CHOICES)}，当前值: {choice!r}",
            code=ErrorCode.CHOICE_INVALID,
        )
    return choice


def error_response(exc: BaseException) -> tuple[int, dict]:
    """把异常映射成 (HTTP 状态码, 统一错误响应体)。

    示例:
        >>> error_response(ValidationError("bad"))[0]
        400

    注意事项:
        - 自定义异常按其错误码映射；未预期异常统一 500 + INTERNAL_ERROR，不外泄细节
          （调用方应先用 logger.exception 把堆栈记到日志）。
    """
    if isinstance(exc, VirtualStainingError):
        return exc.http_status, exc.to_dict()
    return 500, {
        "code": int(ErrorCode.INTERNAL_ERROR),
        "message": "服务内部错误",
        "retryable": False,
    }


def _require_str(payload: dict, key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{key} 必须是非空字符串")
    return value.strip()


def _optional_str(payload: dict, key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{key} 必须是非空字符串或 null")
    return value.strip()


def _optional_int(payload: dict, key: str) -> int | None:
    value = payload.get(key)
    if value is None:
        return None
    # bool 是 int 的子类，要单独拦掉 true/false
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{key} 必须是整数或 null，当前值: {value!r}")
    return value
