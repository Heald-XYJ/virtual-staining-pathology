"""全局配置（全部从环境变量读取，带默认值）。

示例:
    >>> from backend.app.core.config import load_settings
    >>> s = load_settings({"TILE_SIZE": "512", "GPU_CONCURRENT_LIMIT": "1"})
    >>> s.tile_size, s.gpu_concurrent_limit
    (512, 1)

注意事项:
    - 配置对象是不可变（frozen）的，改配置 = 改环境变量后重新 load_settings。
    - 与仓库历史提交中的 `.env.example` 变量名保持一致（DEVICE/TILE_SIZE/TILE_OVERLAP 等）。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(frozen=True)
class Settings:
    """调度与预处理模块的全部配置项。"""

    storage_root: Path = Path("./data/tasks")
    upload_clean_dir: Path = Path("./uploads/cleaned")
    device_policy: str = "auto"  # auto | gpu | cpu
    tile_size: int = 512
    tile_overlap: int = 64
    tile_channels: int = 1  # 1=灰度 L，3=RGB
    bg_skip_enabled: bool = True
    bg_min_foreground: float = 0.02
    gpu_concurrent_limit: int = 1
    cpu_concurrent_limit: int = 1
    retain_days: int = 7
    cleanup_interval_min: int = 60
    render_timeout_min: int = 120
    choice_timeout_s: int = 60  # 0 表示关闭「超时自动转排队」
    network_probe_target: str | None = None
    network_probe_timeout_s: float = 3.0
    # 网络检测失败是否阻断任务：True = 阻断（默认，§14-6）；False = 只记录不阻断
    network_required: bool = True
    # POST /api/tasks 不传 modelVersion 时的兜底版本号（D-10）
    model_version_default: str = "v1"
    # 落盘成功后是否顺手删掉上游 cleaned 文件（省一份 GB 级副本，D-11）
    delete_cleaned_after_store: bool = True


def _env_int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"环境变量 {key} 必须为整数，当前值: {raw!r}") from exc


def _env_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"环境变量 {key} 必须为数字，当前值: {raw!r}") from exc


def _env_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    # 只认常见真值写法，避免 bool("false") == True 的坑
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"环境变量 {key} 必须为布尔值（true/false），当前值: {raw!r}")


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """从环境变量装载配置。

    参数:
        env: 环境变量映射，默认读 os.environ（测试可传 dict）。

    示例:
        >>> load_settings({}).tile_size
        512

    注意事项:
        - 数值型变量写错会直接抛 ValueError（配置错误不允许静默忽略）。
        - device_policy 只接受 auto / gpu / cpu。
        - MODEL_VERSION_DEFAULT 留空回退 v1；DELETE_CLEANED_AFTER_STORE 只认 true/false。
    """
    source: Mapping[str, str] = os.environ if env is None else env
    device_policy = source.get("DEVICE", "auto").strip().lower() or "auto"
    if device_policy not in {"auto", "gpu", "cpu"}:
        raise ValueError(f"DEVICE 只能是 auto/gpu/cpu，当前值: {device_policy!r}")
    probe_target = (source.get("NETWORK_PROBE_TARGET") or "").strip() or None
    return Settings(
        storage_root=Path(source.get("STORAGE_ROOT") or "./data/tasks"),
        upload_clean_dir=Path(source.get("UPLOAD_CLEAN_DIR") or "./uploads/cleaned"),
        device_policy=device_policy,
        tile_size=_env_int(source, "TILE_SIZE", 512),
        tile_overlap=_env_int(source, "TILE_OVERLAP", 64),
        tile_channels=_env_int(source, "TILE_CHANNELS", 1),
        bg_skip_enabled=_env_bool(source, "BG_SKIP_ENABLED", True),
        bg_min_foreground=_env_float(source, "BG_MIN_FOREGROUND", 0.02),
        gpu_concurrent_limit=_env_int(source, "GPU_CONCURRENT_LIMIT", 1),
        cpu_concurrent_limit=_env_int(source, "CPU_CONCURRENT_LIMIT", 1),
        retain_days=_env_int(source, "RETAIN_DAYS", 7),
        cleanup_interval_min=_env_int(source, "CLEANUP_INTERVAL_MIN", 60),
        render_timeout_min=_env_int(source, "RENDER_TIMEOUT_MIN", 120),
        choice_timeout_s=_env_int(source, "CHOICE_TIMEOUT_S", 60),
        network_probe_target=probe_target,
        network_probe_timeout_s=_env_float(source, "NETWORK_PROBE_TIMEOUT_S", 3.0),
        network_required=_env_bool(source, "NETWORK_REQUIRED", True),
        model_version_default=(source.get("MODEL_VERSION_DEFAULT") or "").strip() or "v1",
        delete_cleaned_after_store=_env_bool(source, "DELETE_CLEANED_AFTER_STORE", True),
    )
