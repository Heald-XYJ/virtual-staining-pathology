"""上传与校验模块服务入口：python -m backend.app --host 127.0.0.1 --port 8000。"""

from __future__ import annotations

import argparse
import logging
import threading

from .api.upload_api import create_server
from .core.config import UploadConfig
from .services.cleanup import cleanup_once

__all__ = ["main"]

_LOGGER = logging.getLogger(__name__)


def _cleanup_loop(config: UploadConfig, stop_event: threading.Event) -> None:
    """定时执行清理任务，异常记录日志而不中断线程。"""
    while not stop_event.wait(config.cleanup_interval_minutes * 60):
        try:
            cleanup_once(config)
        except Exception:
            _LOGGER.exception("定时清理执行失败")


def main() -> None:
    """启动上传与校验服务（公开入口）。

    用途：以单进程方式提供 `/api/uploads` 系列接口，并启动 TTL 清理线程。
    示例：
        >>> main()  # doctest: +SKIP

    注意事项：不含任务调度与模型推理；上层串联调用下游 `POST /api/tasks`。
    """
    parser = argparse.ArgumentParser(description="虚拟染色平台上传与校验服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="监听端口")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    config = UploadConfig.from_env()
    config.upload_root.mkdir(parents=True, exist_ok=True)
    config.tmp_dir.mkdir(parents=True, exist_ok=True)
    config.clean_dir.mkdir(parents=True, exist_ok=True)

    server = create_server(config, args.host, args.port)
    stop_event = threading.Event()
    threading.Thread(
        target=_cleanup_loop, args=(config, stop_event), daemon=True
    ).start()
    _LOGGER.info("上传与校验服务已启动：http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        _LOGGER.info("收到中断，正在关闭服务")
    finally:
        stop_event.set()
        server.server_close()


if __name__ == "__main__":
    main()
