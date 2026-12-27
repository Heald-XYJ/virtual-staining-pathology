r"""标准库 ThreadingHTTPServer 适配：把 9 条业务路由挂到 HTTP 上（单机 B/S 的最小 HTTP 层）。

合并后的路由表（同一进程、同一端口）：
    - 调度与预处理 4 条：GET /api/runtime/environment、POST /api/tasks、
      POST /api/tasks/{taskId}/choice、GET /api/tasks/{taskId}（本模块直接分发）。
    - 上传与校验 5 条：POST /api/uploads、GET /api/uploads/{id}、
      PUT /api/uploads/{id}/chunks?offset=、POST /api/uploads/{id}/complete、
      POST /api/uploads/{id}/validate（交给 api/upload_api.handle_upload_request）。

示例:
    >>> service = TaskService(load_settings())
    >>> server = create_server("127.0.0.1", 8000, service)
    >>> server.serve_forever()   # 阻塞；Ctrl+C 后记得 server_close() + service.close()

命令行启动（统一入口）:
    $env:PYTHONPATH='D:\AIGC\.pylibs'
    python -m backend.app --host 127.0.0.1 --port 8000

注意事项:
    - 只为屏蔽 Web 框架依赖：本模块只做「路由 → 解析 → 调服务层 → 写 JSON」。
    - 两套错误体：调度侧 {code, message, retryable}；上传侧 {uploadId, errorCode, errorMsg, ...}，
      各由自己的映射函数产出（见 core/errors.py 顶部说明），在本 handler 收口写出。
    - 控制面请求体上限 1MB；影像本体通过 cleanedPath 走文件系统，不进 HTTP body。
"""

from __future__ import annotations

import json
import logging
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from backend.app.api.routes import error_response, parse_choice, parse_submit_request
from backend.app.api.upload_api import handle_upload_request
from backend.app.core.config import UploadConfig
from backend.app.core.errors import ErrorCode, ValidationError, VirtualStainingError
from backend.app.services.task_service import TaskService

_logger = logging.getLogger(__name__)

# 路由正则：taskId 段先按「非斜杠字符串」接住，UUID 合法性由 TaskService/TaskStore 校验
_TASK_DETAIL_RE = re.compile(r"^/api/tasks/([^/]+)$")
_TASK_CHOICE_RE = re.compile(r"^/api/tasks/([^/]+)/choice$")
# 控制面请求体上限（1MB）
_MAX_BODY_BYTES = 1024 * 1024


class _TaskRequestHandler(BaseHTTPRequestHandler):
    """处理 9 条业务路由；service 与 upload_config 由 create_server 动态注入子类属性。"""

    server_version = "VirtualStaining/0.1"
    service: TaskService
    upload_config: UploadConfig

    def do_GET(self) -> None:  # 标准库约定的方法名
        self._handle("GET")

    def do_POST(self) -> None:  # 标准库约定的方法名
        self._handle("POST")

    def do_PUT(self) -> None:
        self._handle("PUT")

    def log_message(self, format: str, *args) -> None:  # 标准库签名
        _logger.info("%s - %s", self.address_string(), format % args)

    def _handle(self, method: str) -> None:
        parsed = urlsplit(self.path)
        path = parsed.path
        try:
            if path == "/api/uploads" or path.startswith("/api/uploads/"):
                # 上传/校验 5 条路由：分发函数自己把 UploadError 转成行 6/行 7 的上传错误体
                status, body = handle_upload_request(
                    self.upload_config,
                    method,
                    path,
                    parsed.query,
                    self.headers,
                    self.rfile,
                )
            else:
                status, body = self._route(method, path)
        except VirtualStainingError as exc:
            status, body = error_response(exc)
        except Exception as exc:  # 处理线程兜底：不能把异常直接抛给 http.server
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


def create_server(
    host: str,
    port: int,
    service: TaskService,
    upload_config: UploadConfig | None = None,
) -> ThreadingHTTPServer:
    """绑定地址并返回统一 HTTP server（9 条路由）；调用方负责 serve_forever() / shutdown() / server_close()。

    示例:
        >>> server = create_server("127.0.0.1", 0, service)   # 0 = 随机端口（测试用）
        >>> port = server.server_address[1]

    注意事项:
        - port 允许 0（由系统分配空闲端口），测试里读 server.server_address[1] 拿实际端口。
        - upload_config 不传时取 UploadConfig.from_env()（只读环境变量，不建目录）。
        - 每个请求在独立线程里处理，service 自身保证线程安全。
    """
    if not isinstance(host, str) or not host.strip():
        raise ValueError("host 必须是非空字符串")
    if isinstance(port, bool) or not isinstance(port, int) or not (0 <= port <= 65535):
        raise ValueError(f"port 必须是 0~65535 的整数，当前值: {port!r}")
    if not isinstance(service, TaskService):
        raise TypeError("service 必须是 TaskService")
    if upload_config is None:
        upload_config = UploadConfig.from_env()
    if not isinstance(upload_config, UploadConfig):
        raise TypeError("upload_config 必须是 UploadConfig")
    # 用子类把依赖绑到 handler 类属性上（BaseHTTPRequestHandler 由 server 实例化）
    handler_cls = type(
        "_BoundTaskRequestHandler",
        (_TaskRequestHandler,),
        {"service": service, "upload_config": upload_config},
    )
    server = ThreadingHTTPServer((host, port), handler_cls)
    server.daemon_threads = True
    return server


def main() -> None:
    """命令行入口（兼容旧用法）：等价于 `python -m backend.app`，统一入口在 backend/app/__main__.py。"""
    # 延迟导入：__main__ 顶层 import 了本模块的 create_server，顶层互引会成环
    from backend.app.__main__ import main as _unified_main

    _unified_main()


if __name__ == "__main__":
    main()
