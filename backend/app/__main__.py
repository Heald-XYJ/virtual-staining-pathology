"""虚拟染色平台后端统一入口：python -m backend.app --host 127.0.0.1 --port 8000。

同一进程同一端口提供 9 条路由（上传校验 5 条 + 调度预处理 4 条），并启动两条后台线程：
    - 调度侧 TaskService 自带的清理/超时巡检线程（data/tasks 保留 7 天）；
    - 上传侧 TTL 清理线程（uploads/tmp 过期会话 + uploads/cleaned 7 天兜底）。

示例:
    $env:PYTHONPATH='D:\\AIGC\\.pylibs'
    python -m backend.app --host 0.0.0.0 --port 8000     # 局域网访问用 0.0.0.0

注意事项:
    - 默认监听 127.0.0.1:8000；--host/--port 优先，其次 APP_HOST/APP_PORT 环境变量。
    - 启动时确保上传目录（upload_root / tmp_dir / clean_dir）存在。
    - 合并前上传侧入口也是 backend/app/__main__.py（只监听上传路由），现在统一到这一处。
"""

from __future__ import annotations

import argparse
import logging
import os
import threading

from .api.server import create_server
from .core.config import UploadConfig, load_settings
from .services.cleanup import cleanup_once
from .services.task_service import TaskService

__all__ = ["main"]

_LOGGER = logging.getLogger(__name__)


def _cleanup_loop(config: UploadConfig, stop_event: threading.Event) -> None:
    """定时执行上传侧清理（过期会话 + cleaned 7 天 TTL），异常记日志不中断线程。"""
    while not stop_event.wait(config.cleanup_interval_minutes * 60):
        try:
            cleanup_once(config)
        except Exception:
            _LOGGER.exception("上传侧定时清理执行失败")


def main() -> None:
    """启动统一后端服务（公开入口）。

    用途：一个进程提供 `/api/uploads/*` 5 条与 `/api/tasks*`、`/api/runtime/environment` 4 条接口。
    示例:
        >>> main()  # doctest: +SKIP

    注意事项：不含模型调用与渲染实现（渲染入口由 TaskService(render_fn=...) 注入）。
    """
    parser = argparse.ArgumentParser(
        description="虚拟染色平台后端服务（上传校验 + 调度预处理）"
    )
    parser.add_argument(
        "--host", default=None, help="监听地址（默认取 APP_HOST，未设则 127.0.0.1）"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="监听端口（默认取 APP_PORT，未设则 8000）",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    host = (args.host or os.environ.get("APP_HOST") or "127.0.0.1").strip()
    if args.port is not None:
        port = args.port
    else:
        raw_port = (os.environ.get("APP_PORT") or "8000").strip()
        try:
            port = int(raw_port)
        except ValueError as exc:
            raise SystemExit(f"APP_PORT 必须是整数，当前值: {raw_port!r}") from exc

    settings = load_settings()
    upload_config = UploadConfig.from_env()
    upload_config.upload_root.mkdir(parents=True, exist_ok=True)
    upload_config.tmp_dir.mkdir(parents=True, exist_ok=True)
    upload_config.clean_dir.mkdir(parents=True, exist_ok=True)

    service = TaskService(settings)
    server = create_server(host, port, service, upload_config)

    stop_event = threading.Event()
    threading.Thread(
        target=_cleanup_loop, args=(upload_config, stop_event), daemon=True
    ).start()

    _LOGGER.info("虚拟染色平台后端服务已启动：http://%s:%d", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        _LOGGER.info("收到中断，正在关闭服务")
    finally:
        stop_event.set()
        server.server_close()
        service.close()


if __name__ == "__main__":
    main()
