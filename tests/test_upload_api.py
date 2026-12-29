"""HTTP 接口层的单元测试（在随机端口起真实服务）。"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from PIL import Image

from backend.app.api.server import create_server
from backend.app.core.config import UploadConfig
from backend.app.services.task_service import TaskService
from tests.conftest import make_png
from tests.helpers import make_env, make_settings


@pytest.fixture
def base_url(config: UploadConfig, tmp_path: Path) -> Any:
    """启动合并后的统一 HTTP 服务（9 条路由）并返回基地址。"""
    service = TaskService(make_settings(tmp_path / "svc"), env=make_env())
    server = create_server("127.0.0.1", 0, service, config)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    service.close()
    thread.join(timeout=5)


def _request(
    url: str, method: str, body: bytes | None = None
) -> tuple[int, dict[str, Any]]:
    """发送一次 HTTP 请求并解析 JSON 响应。"""
    request = Request(url, data=body, method=method)
    if body is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_end_to_end_upload_and_validate(
    config: UploadConfig, base_url: str, tmp_path: Path
) -> None:
    """创建 → 分片 → 完成 → 校验成功全链路。"""
    raw = make_png(tmp_path / "raw.png").read_bytes()
    status, created = _request(
        f"{base_url}/api/uploads",
        "POST",
        json.dumps(
            {"filename": "raw.png", "filesize": len(raw), "magnification": 20}
        ).encode("utf-8"),
    )
    assert status == 200
    upload_id = created["uploadId"]
    assert created["chunkSize"] == config.chunk_size

    for offset in range(0, len(raw), config.chunk_size):
        chunk = raw[offset : offset + config.chunk_size]
        status, progress = _request(
            f"{base_url}/api/uploads/{upload_id}/chunks?offset={offset}", "PUT", chunk
        )
        assert status == 200
        assert progress["uploadedOffset"] == offset + len(chunk)

    status, done = _request(f"{base_url}/api/uploads/{upload_id}/complete", "POST")
    assert status == 200
    assert done["status"] == "uploaded"
    assert done["magnification"] == 20.0

    status, result = _request(f"{base_url}/api/uploads/{upload_id}/validate", "POST")
    assert status == 200
    assert result["valid"] is True
    assert str(result["cleanedPath"]).startswith(str(config.clean_dir.resolve()))
    with Image.open(str(result["cleanedPath"])) as image:
        assert image.size == (16, 16)

    status, state = _request(f"{base_url}/api/uploads/{upload_id}", "GET")
    assert status == 200
    assert state["status"] == "valid"


def test_validation_failure_returns_row7(base_url: str, tmp_path: Path) -> None:
    """校验失败返回 200 + valid=false + errorCode/rejectReason。"""
    raw = make_png(tmp_path / "raw.png").read_bytes()
    _, created = _request(
        f"{base_url}/api/uploads",
        "POST",
        json.dumps({"filename": "fake.svs", "filesize": len(raw)}).encode("utf-8"),
    )
    upload_id = created["uploadId"]
    _request(f"{base_url}/api/uploads/{upload_id}/chunks?offset=0", "PUT", raw)
    _request(f"{base_url}/api/uploads/{upload_id}/complete", "POST")
    status, result = _request(f"{base_url}/api/uploads/{upload_id}/validate", "POST")
    assert status == 200
    assert result["valid"] is False
    assert result["rejectReason"] == "格式不符"
    assert result["errorCode"] == 50001
    assert isinstance(result["errorMsg"], str) and result["errorMsg"]


def test_api_error_codes(base_url: str) -> None:
    """白名单外格式 50005、跳片 50008、未知会话 50006、未知路由 404。"""
    status, body = _request(
        f"{base_url}/api/uploads",
        "POST",
        json.dumps({"filename": "a.ndpi", "filesize": 10}).encode("utf-8"),
    )
    assert status == 400 and body["errorCode"] == 50005

    status, body = _request(
        f"{base_url}/api/uploads",
        "POST",
        json.dumps({"filename": "a.png", "filesize": 600}).encode("utf-8"),
    )
    assert status == 200
    upload_id = body["uploadId"]
    status, body = _request(
        f"{base_url}/api/uploads/{upload_id}/chunks?offset=256", "PUT", b"x"
    )
    assert status == 400 and body["errorCode"] == 50008

    status, body = _request(f"{base_url}/api/uploads", "GET")
    assert status == 404 and body["errorCode"] == 50005
    status, body = _request(f"{base_url}/api/uploads/{'b' * 32}", "GET")
    assert status == 404 and body["errorCode"] == 50006
