"""上传与校验的路由分发（纯函数式，由 api/server.py 的统一 handler 调用）。

合并说明：本模块原先自带 http.server 的 handler 与 create_server（上传侧独立起服务）；
合并后只保留「方法 + 路径 → 调服务层 → (HTTP 状态码, JSON 响应体)」这一段分发逻辑，
HTTP 监听统一由 `backend.app.api.server.create_server` 提供（同一进程同一端口跑 9 条路由）。

示例:
    >>> from backend.app.api.upload_api import handle_upload_request  # doctest: +SKIP

注意事项:
    - 只处理 `/api/uploads` 前缀下的 5 条路由：POST /api/uploads、GET /api/uploads/{id}、
      PUT /api/uploads/{id}/chunks?offset=、POST /api/uploads/{id}/complete、
      POST /api/uploads/{id}/validate。
    - `/api/uploads` 前缀下不认识的方法/路径一律 404 + errorCode 50005（保持原单服务时的行为）。
    - 出错（UploadError / 未预期异常）一律转成行 6/行 7 的上传错误体，不向调用方抛异常。
"""

from __future__ import annotations

import json
import logging
import re
from io import BufferedIOBase
from typing import IO, Any
from urllib.parse import parse_qs

# http.server 的 self.rfile 在 typeshed 里标成 BufferedIOBase，测试里传 BytesIO（IO[bytes]）
_RequestStream = IO[bytes] | BufferedIOBase

from ..core.config import UploadConfig
from ..core.errors import (
    CODE_BAD_REQUEST,
    CODE_INTERNAL_ERROR,
    CODE_INVALID_STATE,
    CODE_OFFSET_CONFLICT,
    CODE_STORAGE_FAILURE,
    CODE_UPLOAD_NOT_FOUND,
    UploadError,
)
from ..schemas.upload import InitUploadRequest
from ..services.upload_service import (
    complete_upload,
    create_upload,
    get_upload_status,
    write_chunk,
)
from ..services.validator import validate_upload

__all__ = ["handle_upload_request"]

_LOGGER = logging.getLogger(__name__)
_ROUTE_UPLOADS = re.compile(r"^/api/uploads$")
_ROUTE_ITEM = re.compile(r"^/api/uploads/([^/]+)(?:/(chunks|complete|validate))?$")
_UPLOAD_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_JSON_BODY_LIMIT = 64 * 1024
_READ_BUFFER = 64 * 1024


def _http_status_for(code: int) -> int:
    """把上传模块的业务错误码映射为 HTTP 状态码。"""
    if code in (CODE_UPLOAD_NOT_FOUND,):
        return 404
    if code in (CODE_BAD_REQUEST, CODE_OFFSET_CONFLICT):
        return 400
    if code == CODE_INVALID_STATE:
        return 409
    if code in (CODE_STORAGE_FAILURE, CODE_INTERNAL_ERROR):
        return 500
    return 200


def _read_json_body(headers: Any, rfile: _RequestStream) -> dict[str, object]:
    """有界读取 JSON 请求体（上限 64KB）。"""
    raw_length = headers.get("Content-Length", "0")
    try:
        length = int(raw_length)
    except ValueError as exc:
        raise UploadError(CODE_BAD_REQUEST, "Content-Length 非法") from exc
    if length < 0 or length > _JSON_BODY_LIMIT:
        raise UploadError(CODE_BAD_REQUEST, "请求体过大或长度非法")
    raw = rfile.read(length) if length else b"{}"
    if len(raw) != length:
        raise UploadError(CODE_BAD_REQUEST, "请求体不完整")
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UploadError(CODE_BAD_REQUEST, "请求体不是合法 JSON") from exc
    if not isinstance(body, dict):
        raise UploadError(CODE_BAD_REQUEST, "请求体必须为 JSON 对象")
    return body


def _handle_chunk(
    config: UploadConfig,
    upload_id: str,
    query: str,
    headers: Any,
    rfile: _RequestStream,
) -> tuple[int, dict[str, object]]:
    """流式读取单个分片并写入服务层（不整包载入内存）。"""
    params = parse_qs(query)
    raw_offset = params.get("offset", [""])[0]
    try:
        offset = int(raw_offset)
    except ValueError as exc:
        raise UploadError(CODE_BAD_REQUEST, "offset 必须为非负整数") from exc
    try:
        length = int(headers.get("Content-Length", "0"))
    except ValueError as exc:
        raise UploadError(CODE_BAD_REQUEST, "Content-Length 非法") from exc
    if length <= 0 or length > config.chunk_size:
        raise UploadError(CODE_BAD_REQUEST, "分片长度非法或超过 chunk_size")
    buffer = bytearray()
    remaining = length
    while remaining > 0:
        block = rfile.read(min(_READ_BUFFER, remaining))
        if not block:
            raise UploadError(CODE_BAD_REQUEST, "分片请求体不完整")
        buffer.extend(block)
        remaining -= len(block)
    return 200, write_chunk(config, upload_id, offset, bytes(buffer))


def handle_upload_request(
    config: UploadConfig,
    method: str,
    path: str,
    query: str,
    headers: Any,
    rfile: _RequestStream,
) -> tuple[int, dict[str, object]]:
    """把一条 `/api/uploads` 请求分发到服务层，返回 (HTTP 状态码, JSON 响应体)。

    用途：api/server.py 的统一 handler 只做「路由前缀判断 + 调本函数 + 写 JSON」。
    示例:
        >>> handle_upload_request(cfg, "GET", "/api/uploads", "", headers, rfile)  # doctest: +SKIP

    注意事项:
        - 出错一律转成行 6/行 7 的上传错误体（uploadId/errorCode/errorMsg/...），不抛异常。
        - rfile 是 http.server 的请求体流；分片最多按 64KB 缓冲读，防止大包打爆内存。
    """
    upload_id = ""
    try:
        if method == "POST" and _ROUTE_UPLOADS.fullmatch(path):
            payload = _read_json_body(headers, rfile)
            request = InitUploadRequest.from_json(payload, config)
            return 200, create_upload(config, request)

        match = _ROUTE_ITEM.fullmatch(path)
        if match is None:
            return 404, {"errorCode": CODE_BAD_REQUEST, "errorMsg": "接口不存在"}
        upload_id = match.group(1)
        action = match.group(2)
        if not _UPLOAD_ID_PATTERN.fullmatch(upload_id):
            raise UploadError(CODE_UPLOAD_NOT_FOUND, "上传记录不存在或已过期")

        if action is None and method == "GET":
            return 200, get_upload_status(config, upload_id)
        if action == "complete" and method == "POST":
            return 200, complete_upload(config, upload_id)
        if action == "validate" and method == "POST":
            return 200, validate_upload(config, upload_id)
        if action == "chunks" and method == "PUT":
            return _handle_chunk(config, upload_id, query, headers, rfile)
        return 404, {"errorCode": CODE_BAD_REQUEST, "errorMsg": "接口不存在"}
    except UploadError as exc:
        return _http_status_for(exc.error_code), exc.to_response(upload_id)
    except Exception:
        _LOGGER.exception("处理上传请求失败：%s %s", method, path)
        return 500, {
            "uploadId": upload_id,
            "errorCode": CODE_INTERNAL_ERROR,
            "errorMsg": "内部处理失败，请稍后重试",
        }
