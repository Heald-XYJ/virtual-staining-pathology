"""测试公用小工具：造假运行环境、合成小图、轮询等待（不碰真实数据、不依赖 GPU）。"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from backend.app.core.config import Settings
from backend.app.services.env_detect import (
    CpuInfo,
    GpuDevice,
    GpuInfo,
    NetworkInfo,
    RuntimeEnvironment,
)
from backend.app.services.task_service import TaskService


def make_env(
    has_gpu: bool = True,
    detect_error: str | None = None,
    gpu_count: int = 1,
    error_kind: str | None = None,
    network_ok: bool | None = True,
    network_detail: str | None = None,
    checked_at: str | None = None,
) -> RuntimeEnvironment:
    """构造假的运行环境快照，避免测试触发真实 nvidia-smi / 网络探测。

    error_kind: GPU 失败分类（no_gpu / driver_error）；network_ok=False 造网络失败；
    checked_at: 指定快照时间，用于断言「重新检测」后环境缓存确实被刷新。
    """
    gpus = tuple(
        GpuDevice(index=index, model="Fake GPU", vram_total_mb=24576)
        for index in range(gpu_count if has_gpu else 0)
    )
    checked = checked_at or datetime(2026, 1, 1, tzinfo=timezone.utc).isoformat()
    return RuntimeEnvironment(
        checked_at=checked,
        cpu=CpuInfo(model="Fake CPU", count=8, mem_total_mb=16384),
        gpu=GpuInfo(
            has_gpu=has_gpu,
            gpus=gpus,
            cuda_version="12.4" if has_gpu else None,
            detect_error=detect_error,
            error_kind=error_kind,
        ),
        network=NetworkInfo(
            ok=network_ok,
            interfaces=("192.168.1.10",),
            probe=None,
            checked_at=checked,
            detail=network_detail,
        ),
    )


def make_settings(tmp: Path, **overrides) -> Settings:
    """以临时目录为根的测试配置（默认关闭「选择超时」，需要时用 overrides 打开）。"""
    (tmp / "clean").mkdir(parents=True, exist_ok=True)
    fields: dict = {
        "storage_root": tmp / "tasks",
        "upload_clean_dir": tmp / "clean",
        "choice_timeout_s": 0,
    }
    fields.update(overrides)
    return Settings(**fields)


def write_png(
    path: Path,
    size: tuple[int, int] = (600, 520),
    color: tuple[int, int, int] = (128, 128, 128),
) -> Path:
    """写一张合成 PNG（默认灰度 128，不会被判成背景块）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path)
    return path


def wait_status(
    service: TaskService, task_id: str, expected: set[str], timeout: float = 10.0
) -> dict:
    """轮询 get_task 直到状态进入 expected；超时抛 AssertionError（附 error 字段便于定位）。"""
    deadline = time.monotonic() + timeout
    view = service.get_task(task_id)
    while view["status"] not in expected and time.monotonic() < deadline:
        time.sleep(0.01)
        view = service.get_task(task_id)
    if view["status"] not in expected:
        raise AssertionError(
            f"等待状态 {sorted(expected)} 超时，当前: {view['status']}，error={view.get('error')}"
        )
    return view
