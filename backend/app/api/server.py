r"""标准库 ThreadingHTTPServer 适配：把 4 个业务路由挂到 HTTP 上（单机 B/S 的最小 HTTP 层）。

示例:
    >>> service = TaskService(load_settings())
    >>> server = create_server("127.0.0.1", 8000, service)
    >>> server.serve_forever()   # 阻塞；Ctrl+C 后记得 server_close() + service.close()

命令行启动:
    $env:PYTHONPATH='D:\AIGC\.pylibs'
    python -m backend.app.api.server

注意事项:
    - 只为屏蔽 Web 框架依赖：本模块只做「路由 → 解析 → 调 TaskService → 写 JSON」。
    - 控制面请求体上限 1MB；影像本体通过 cleanedPath 走文件系统，不进 HTTP body。
"""

from __future__ import annotations

import json
import logging
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from backend.app.api.routes import error_response, parse_choice, parse_submit_request
from backend.app.core.config import load_settings
from backend.app.core.errors import ErrorCode, ValidationError, VirtualStainingError
from backend.app.services.task_service import TaskService

_logger = logging.getLogger(__name__)

# 路由正则：taskId 段先按「非斜杠字符串」接住，UUID 合法性由 TaskService/TaskStore 校验
_TASK_DETAIL_RE = re.compile(r"^/api/tasks/([^/]+)$")
_TASK_CHOICE_RE = re.compile(r"^/api/tasks/([^/]+)/choice$")
# 控制面请求体上限（1MB）
_MAX_BODY_BYTES = 1024 * 1024


class _TaskRequestHandler(BaseHTTPRequestHandler):
    """处理 4 个业务路由；service 由 create_server 动态注入子类属性。"""

    server_version = "VirtualStaining/0.1"
    service: TaskService

    def do_GET(self) -> None:  # noqa: N802 - 标准库约定的方法名
        self._handle("GET")

    def do_POST(self) -> None:  # noqa: N802 - 标准库约定的方法名
        self._handle("POST")

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - 标准库签名
        _logger.info("%s - %s", self.address_string(), format % args)

    def _handle(self, method: str) -> None:
        path = urlsplit(self.path).path
        try:
            status, body = self._route(method, path)
        except VirtualStainingError as exc:
            status, body = error_response(exc)
        except Exception as exc:  # noqa: BLE001 - 处理线程兜底：不能把异常直接抛给 http.server
            _logger.exception("请求处理异常: %s %s", method, path)
            status, body = error_response(exc)
        self._send_json(status, body)

    def _route(self, method: str, path: str) -> tuple[int, dict]:
        if method == "GET" and path == "/api/runtime/environment":
            return 200, self.service.get_environment()
        if method == "POST" and path == "/api/tasks":
            request = parse_submit_request(self._read_json_body())
            return 201, self.service.submit_task(request)
        match = _TASK_CHOICE_RE.match(path)
        if method == "POST" and match:
            choice = parse_choice(self._read_json_body())
            return 200, self.service.choose(match.group(1), choice)
        match = _TASK_DETAIL_RE.match(path)
        if method == "GET" and match:
            return 200, self.service.get_task(match.group(1))
        return 404, {
            "code": int(ErrorCode.INVALID_ARGUMENT),
            "message": f"接口不存在: {method} {path}",
            "retryable": False,
        }

    def _read_json_body(self) -> dict:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ValidationError("缺少 Content-Length 请求头")
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ValidationError(f"Content-Length 非法: {raw_length!r}") from exc
        if length <= 0:
            raise ValidationError("请求体不能为空")
        if length > _MAX_BODY_BYTES:
            raise ValidationError(f"请求体过大（上限 {_MAX_BODY_BYTES} 字节）")
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError(f"请求体不是合法 JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValidationError("请求体必须是 JSON 对象")
        return payload

    def _send_json(self, status: int, body: dict) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def create_server(host: str, port: int, service: TaskService) -> ThreadingHTTPServer:
    """绑定地址并返回 HTTP server；调用方负责 serve_forever() / shutdown() / server_close()。

    示例:
        >>> server = create_server("127.0.0.1", 0, service)   # 0 = 随机端口（测试用）
        >>> port = server.server_address[1]

    注意事项:
        - port 允许 0（由系统分配空闲端口），测试里读 server.server_address[1] 拿实际端口。
        - 每个请求在独立线程里处理，service 自身保证线程安全。
    """
    if not isinstance(host, str) or not host.strip():
        raise ValueError("host 必须是非空字符串")
    if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
        raise ValueError(f"port 必须是 0~65535 的整数，当前值: {port!r}")
    if not isinstance(service, TaskService):
        raise TypeError("service 必须是 TaskService")
    # 用子类把 service 绑到 handler 类属性上（BaseHTTPRequestHandler 由 server 实例化）
    handler_cls = type("_BoundTaskRequestHandler", (_TaskRequestHandler,), {"service": service})
    server = ThreadingHTTPServer((host, port), handler_cls)
    server.daemon_threads = True
    return server


def main() -> None:
    """命令行入口：读环境变量起服务（默认 127.0.0.1:8000；局域网访问请设 APP_HOST=0.0.0.0）。"""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = load_settings()
    host = (os.environ.get("APP_HOST") or "127.0.0.1").strip()
    port_raw = (os.environ.get("APP_PORT") or "8000").strip()
    try:
        port = int(port_raw)
    except ValueError as exc:
        raise SystemExit(f"APP_PORT 必须是整数，当前值: {port_raw!r}") from exc
    service = TaskService(settings)
    server = create_server(host, port, service)
    _logger.info("调度与预处理服务已启动: http://%s:%s", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        _logger.info("收到 Ctrl+C，正在退出")
    finally:
        server.server_close()
        service.close()


if __name__ == "__main__":
    main()