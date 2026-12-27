"""HTTP 接口层：标准库 http.server 薄适配，不做框架堆叠。"""

from __future__ import annotations

import json
import logging
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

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

__all__ = ["create_server"]

_LOGGER = logging.getLogger(__name__)
_ROUTE_UPLOADS = re.compile(r"^/api/uploads$")
_ROUTE_ITEM = re.compile(r"^/api/uploads/([^/]+)(?:/(chunks|complete|validate))?$")
_UPLOAD_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_JSON_BODY_LIMIT = 64 * 1024
_READ_BUFFER = 64 * 1024


def _http_status_for(code: int) -> int:
    """把业务错误码映射为 HTTP 状态码。"""
    if code in (CODE_UPLOAD_NOT_FOUND,):
        return 404
    if code in (CODE_BAD_REQUEST, CODE_OFFSET_CONFLICT):
        return 400
    if code == CODE_INVALID_STATE:
        return 409
    if code in (CODE_STORAGE_FAILURE, CODE_INTERNAL_ERROR):
        return 500
    return 200


class _UploadHandler(BaseHTTPRequestHandler):
    """上传与校验 HTTP 请求处理器（内部实现）。"""

    server: _UploadServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: object) -> None:
        """把访问日志接入 logging，避免直接写 stderr。"""
        _LOGGER.info("%s - %s", self.address_string(), format % args)

    def do_GET(self) -> None:
        """处理 GET 请求。"""
        self._dispatch("GET")

    def do_POST(self) -> None:
        """处理 POST 请求。"""
        self._dispatch("POST")

    def do_PUT(self) -> None:
        """处理 PUT 请求。"""
        self._dispatch("PUT")

    def _read_json_body(self) -> dict[str, object]:
        """有界读取 JSON 请求体。"""
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise UploadError(CODE_BAD_REQUEST, "Content-Length 非法") from exc
        if length < 0 or length > _JSON_BODY_LIMIT:
            raise UploadError(CODE_BAD_REQUEST, "请求体过大或长度非法")
        raw = self.rfile.read(length) if length else b"{}"
        if len(raw) != length:
            raise UploadError(CODE_BAD_REQUEST, "请求体不完整")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UploadError(CODE_BAD_REQUEST, "请求体不是合法 JSON") from exc
        if not isinstance(body, dict):
            raise UploadError(CODE_BAD_REQUEST, "请求体必须为 JSON 对象")
        return body

    def _send_json(self, status: int, body: dict[str, object]) -> None:
        """统一输出 UTF-8 JSON 响应。"""
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _dispatch(self, method: str) -> None:
        """按路由分发到服务层，统一处理异常。"""
        parsed = urlparse(self.path)
        config = self.server.config
        upload_id = ""
        try:
            if method == "POST" and _ROUTE_UPLOADS.fullmatch(parsed.path):
                request = InitUploadRequest.from_json(self._read_json_body(), config)
                self._send_json(200, create_upload(config, request))
                return

            match = _ROUTE_ITEM.fullmatch(parsed.path)
            if match is None:
                self._send_json(
                    404, {"errorCode": CODE_BAD_REQUEST, "errorMsg": "接口不存在"}
                )
                return
            upload_id = match.group(1)
            action = match.group(2)
            if not _UPLOAD_ID_PATTERN.fullmatch(upload_id):
                raise UploadError(CODE_UPLOAD_NOT_FOUND, "上传记录不存在或已过期")

            if action is None and method == "GET":
                self._send_json(200, get_upload_status(config, upload_id))
                return
            if action == "complete" and method == "POST":
                self._send_json(200, complete_upload(config, upload_id))
                return
            if action == "validate" and method == "POST":
                self._send_json(200, validate_upload(config, upload_id))
                return
            if action == "chunks" and method == "PUT":
                self._handle_chunk(config, upload_id, parsed.query)
                return
            self._send_json(
                404, {"errorCode": CODE_BAD_REQUEST, "errorMsg": "接口不存在"}
            )
        except UploadError as exc:
            self._send_json(
                _http_status_for(exc.error_code), exc.to_response(upload_id)
            )
        except Exception:
            _LOGGER.exception("处理请求失败：%s %s", method, parsed.path)
            self._send_json(
                500,
                {
                    "uploadId": upload_id,
                    "errorCode": CODE_INTERNAL_ERROR,
                    "errorMsg": "内部处理失败，请稍后重试",
                },
            )

    def _handle_chunk(self, config: UploadConfig, upload_id: str, query: str) -> None:
        """流式读取单个分片并写入服务层。"""
        params = parse_qs(query)
        raw_offset = params.get("offset", [""])[0]
        try:
            offset = int(raw_offset)
        except ValueError as exc:
            raise UploadError(CODE_BAD_REQUEST, "offset 必须为非负整数") from exc
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise UploadError(CODE_BAD_REQUEST, "Content-Length 非法") from exc
        if length <= 0 or length > config.chunk_size:
            raise UploadError(CODE_BAD_REQUEST, "分片长度非法或超过 chunk_size")
        buffer = bytearray()
        remaining = length
        while remaining > 0:
            block = self.rfile.read(min(_READ_BUFFER, remaining))
            if not block:
                raise UploadError(CODE_BAD_REQUEST, "分片请求体不完整")
            buffer.extend(block)
            remaining -= len(block)
        self._send_json(200, write_chunk(config, upload_id, offset, bytes(buffer)))


class _UploadServer(ThreadingHTTPServer):
    """持有配置的多线程 HTTP 服务（内部实现）。"""

    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], config: UploadConfig) -> None:
        """初始化服务并绑定配置。"""
        self.config = config
        super().__init__(server_address, _UploadHandler)


def create_server(
    config: UploadConfig, host: str = "127.0.0.1", port: int = 8000
) -> _UploadServer:
    """创建上传与校验 HTTP 服务（公开 API）。

    用途：供启动入口创建单进程服务，也便于单元测试在随机端口起服务。
    示例：
        >>> server = create_server(UploadConfig.from_env(), "127.0.0.1", 0)  # doctest: +SKIP
        >>> server.server_address[1] > 0  # doctest: +SKIP
        True

    注意事项：仅监听局域网所需地址；不包含模型调用与任务调度接口。
    """
    return _UploadServer((host, port), config)
