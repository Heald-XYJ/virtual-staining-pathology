"""端到端冒烟：同一进程同一端口（9 条路由）跑通「上传 → 校验 → 建任务 → 切块就绪」。

用途:
    把 2026-12-27 的手工联调固化成回归用例——临时联调脚本删掉后，这条链路
    （上传侧 5 条路由 + 调度侧 4 条路由 + 磁盘产物 + cleaned 清理）仍然有人看着。

注意事项:
    - 只造合成小图（1200×900 纯色），不碰真实患者影像；运行环境用假快照，不依赖 GPU。
    - 上传侧 UploadConfig.clean_dir 与调度侧 Settings.upload_clean_dir 共用同一目录，
      就是「目录默认值统一」那条约定；这里从 HTTP 一路用到磁盘，正好一并守住。
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pytest
from PIL import Image

from backend.app.api.server import create_server
from backend.app.core.config import Settings, UploadConfig
from backend.app.services.task_service import TaskService
from tests.helpers import make_env, make_settings, write_png

# 不走系统代理：127.0.0.1 的请求必须直达测试 server
_OPENER = build_opener(ProxyHandler({}))


def _request(
    url: str,
    method: str,
    json_body: dict[str, Any] | None = None,
    raw_body: bytes | None = None,
) -> tuple[int, dict[str, Any]]:
    """发一次 HTTP 请求并解析 JSON 响应（4xx/5xx 也解析错误体，便于断言错误码）。"""
    data = raw_body
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
    request = Request(url, data=data, method=method)
    if json_body is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with _OPENER.open(request, timeout=10) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        try:
            return exc.code, json.loads(exc.read().decode("utf-8"))
        finally:
            exc.close()


@pytest.fixture
def unified_server(
    tmp_path: Path, config: UploadConfig
) -> Iterator[tuple[str, Settings]]:
    """起一个合并后的统一 HTTP 服务（9 条路由），返回 (基地址, 调度侧配置)。"""
    # 两侧共用同一个 cleaned 目录，与生产默认一致
    settings = make_settings(tmp_path / "svc", upload_clean_dir=config.clean_dir)
    service = TaskService(settings, env=make_env())
    server = create_server("127.0.0.1", 0, service, config)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", settings
    finally:
        server.shutdown()
        server.server_close()
        service.close()
        thread.join(timeout=5)


def test_upload_validate_submit_tile_ready(
    config: UploadConfig,
    unified_server: tuple[str, Settings],
    tmp_path: Path,
) -> None:
    """上传 → 校验 → POST /api/tasks → 轮询到 ready，并核对磁盘产物。"""
    base_url, settings = unified_server
    raw = write_png(tmp_path / "raw.png", size=(1200, 900)).read_bytes()

    # 1) 上传侧 4 步：创建会话 → 分片 → 完成 → 校验
    status, created = _request(
        f"{base_url}/api/uploads",
        "POST",
        json_body={"filename": "raw.png", "filesize": len(raw), "magnification": 20},
    )
    assert status == 200, created
    upload_id = created["uploadId"]
    for offset in range(0, len(raw), config.chunk_size):
        chunk = raw[offset : offset + config.chunk_size]
        status, progress = _request(
            f"{base_url}/api/uploads/{upload_id}/chunks?offset={offset}",
            "PUT",
            raw_body=chunk,
        )
        assert status == 200, progress
    status, done = _request(f"{base_url}/api/uploads/{upload_id}/complete", "POST")
    assert status == 200 and done["status"] == "uploaded", done
    status, validated = _request(f"{base_url}/api/uploads/{upload_id}/validate", "POST")
    assert status == 200 and validated["valid"] is True, validated
    cleaned_path = Path(validated["cleanedPath"])
    assert cleaned_path.is_absolute() and cleaned_path.is_file()

    # 2) 调度侧：带 md5 提交任务；不传 modelVersion → 回落默认 v1（D-10）
    status, accepted = _request(
        f"{base_url}/api/tasks",
        "POST",
        json_body={
            "uploadId": upload_id,
            "cleanedPath": str(cleaned_path),
            "md5": validated["md5"],
        },
    )
    assert status == 201, accepted
    assert (
        accepted["status"],
        accepted["decision"],
        accepted["device"],
    ) == ("storing", "run", "gpu")
    task_id = accepted["taskId"]

    # 3) 前端轮询到 ready（渲染侧不轮询；未注入 render_fn，所以停在 ready）
    deadline = time.monotonic() + 20
    view = accepted
    while view["status"] not in {"ready", "failed"} and time.monotonic() < deadline:
        time.sleep(0.02)
        status, view = _request(f"{base_url}/api/tasks/{task_id}", "GET")
        assert status == 200, view
    assert view["status"] == "ready", view
    assert (view["width"], view["height"]) == (1200, 900)
    assert view["modelVersion"] == "v1"
    assert view["tiles"] == {"total": 6, "skipped": 0, "failed": 0}

    # 4) 磁盘产物：slide 已落盘 + tiles/manifest.json + L0 切块图
    task_dir = settings.storage_root / task_id
    assert Path(view["storagePath"]).is_file()
    manifest = json.loads(
        (task_dir / "tiles" / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["taskId"] == task_id
    assert (manifest["imageWidth"], manifest["imageHeight"]) == (1200, 900)
    assert manifest["tileSpec"] == {
        "tileSize": 512,
        "overlap": 64,
        "pyramidLevel": 0,
        "channels": 1,
    }
    assert manifest["grid"] == {"rows": 2, "cols": 3}
    assert (
        manifest["tilesTotal"],
        manifest["tilesSkipped"],
        manifest["tilesFailed"],
    ) == (
        6,
        0,
        0,
    )
    for tile in manifest["tiles"]:
        assert tile["tilePath"] is not None and tile["error"] is None, tile
        with Image.open(task_dir / tile["tilePath"]) as image:
            assert image.size == (512, 512)

    # 5) D-11：落盘成功后上游 cleaned 源文件已被删（省一份大图副本）
    assert not cleaned_path.exists()

    # 6) 名额快照：任务还在 ready（没注入渲染入口），GPU 名额仍被它占着
    status, env = _request(f"{base_url}/api/runtime/environment", "GET")
    assert status == 200 and env["slots"]["gpuRunning"] == 1, env
