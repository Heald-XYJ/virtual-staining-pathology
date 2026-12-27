"""全局配置：从环境变量读取（调度/预处理 `Settings` 与上传校验 `UploadConfig` 两套）。

示例:
    >>> from backend.app.core.config import load_settings
    >>> s = load_settings({"TILE_SIZE": "512", "GPU_CONCURRENT_LIMIT": "1"})
    >>> s.tile_size, s.gpu_concurrent_limit
    (512, 1)

注意事项:
    - 两套配置类各管一摊：`Settings` 归调度/预处理（`load_settings` 装载），
      `UploadConfig` 归上传/校验（`UploadConfig.from_env` 装载）——合并前分属两个模块。
    - 两边共用环境变量 `UPLOAD_CLEAN_DIR`（上游 cleaned 落盘目录），取值必须一致。
    - 目录类变量（`STORAGE_ROOT` / `UPLOAD_CLEAN_DIR`）写相对路径时一律按**项目根**解析，
      不看启动时的工作目录（cwd）；两套配置因此得到同一个绝对路径。
    - 配置对象都是不可变（frozen）的，改配置 = 改环境变量后重新装载。
    - 与仓库历史提交中的 `.env.example` 变量名保持一致（DEVICE/TILE_SIZE/TILE_OVERLAP 等）。
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .errors import CODE_BAD_REQUEST, UploadError

__all__ = ["Settings", "UploadConfig", "load_settings"]

# 上传会话 ID 的形状（32 位小写十六进制），用于防路径穿越
_UPLOAD_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
# 允许上传的扩展名默认值（逗号分隔，可被 UPLOAD_ALLOWED_EXTENSIONS 覆盖）
_DEFAULT_EXTENSIONS = ".svs,.tif,.tiff,.png,.jpg,.jpeg"
# 项目根（backend/app/core/config.py 往上三级）：目录类配置的相对路径一律挂到它下面。
# 两套配置各算各的 cwd 会让同一个 UPLOAD_CLEAN_DIR 解析成两个目录，这里是唯一的基准。
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
# 两个目录的默认相对位置（Settings 与 UploadConfig 共用，避免默认值各写一份）
_STORAGE_ROOT_DEFAULT = "data/tasks"
_CLEAN_DIR_DEFAULT = "uploads/cleaned"


@dataclass(frozen=True)
class Settings:
    """调度与预处理模块的全部配置项。"""

    storage_root: Path = _PROJECT_ROOT / _STORAGE_ROOT_DEFAULT
    upload_clean_dir: Path = _PROJECT_ROOT / _CLEAN_DIR_DEFAULT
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


def _project_dir(raw: str | None, default: str) -> Path:
    """把目录类环境变量解析成绝对路径：相对路径按项目根解析，空值回退默认值。"""
    text = (raw or "").strip() or default
    candidate = Path(text)
    # 绝对路径原样保留（目录可能被挪到别的盘），相对路径一律挂到项目根下
    return (
        candidate if candidate.is_absolute() else _PROJECT_ROOT / candidate
    ).resolve()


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
        - STORAGE_ROOT / UPLOAD_CLEAN_DIR 的相对路径按项目根解析（不是 cwd），与 UploadConfig 一致。
    """
    source: Mapping[str, str] = os.environ if env is None else env
    device_policy = source.get("DEVICE", "auto").strip().lower() or "auto"
    if device_policy not in {"auto", "gpu", "cpu"}:
        raise ValueError(f"DEVICE 只能是 auto/gpu/cpu，当前值: {device_policy!r}")
    probe_target = (source.get("NETWORK_PROBE_TARGET") or "").strip() or None
    return Settings(
        storage_root=_project_dir(source.get("STORAGE_ROOT"), _STORAGE_ROOT_DEFAULT),
        upload_clean_dir=_project_dir(
            source.get("UPLOAD_CLEAN_DIR"), _CLEAN_DIR_DEFAULT
        ),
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
        model_version_default=(source.get("MODEL_VERSION_DEFAULT") or "").strip()
        or "v1",
        delete_cleaned_after_store=_env_bool(
            source, "DELETE_CLEANED_AFTER_STORE", True
        ),
    )


def _resolve_under(root: Path, raw: str) -> Path:
    """把目录字符串解析为项目根下的绝对路径，越界即报错。"""
    candidate = Path(raw)
    path = (candidate if candidate.is_absolute() else root / candidate).resolve()
    if not path.is_relative_to(root):
        raise UploadError(CODE_BAD_REQUEST, f"目录不允许位于项目根之外：{raw}")
    return path


def _env_pos_int(name: str, default: int, minimum: int = 1) -> int:
    """读取正整数环境变量；非法值快速失败，不静默回退。"""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise UploadError(CODE_BAD_REQUEST, f"环境变量 {name} 必须为整数") from exc
    if value < minimum:
        raise UploadError(CODE_BAD_REQUEST, f"环境变量 {name} 不得小于 {minimum}")
    return value


@dataclass(frozen=True)
class UploadConfig:
    """上传与校验模块配置（公开数据结构）。

    用途：集中承载环境变量与默认值，供各层共享。
    示例：
        >>> cfg = UploadConfig.from_env()
        >>> cfg.chunk_size > 0 and cfg.clean_ttl_days == 7
        True

    注意事项：`clean_dir` 为下游契约固定目录 `uploads/cleaned`，不得配到项目根之外；
    `cleaned_path()` 返回的是本机绝对路径，禁止返回相对路径（下游会二次拼接基目录）。
    """

    project_root: Path
    upload_root: Path
    tmp_dir: Path
    clean_dir: Path
    allowed_extensions: frozenset[str]
    max_bytes: int
    chunk_size: int
    session_ttl_hours: int
    clean_ttl_days: int
    cleanup_interval_minutes: int

    @classmethod
    def from_env(cls) -> UploadConfig:
        """从环境变量加载配置（公开 API）。

        用途：服务启动时读取一次配置，避免运行期反复解析环境变量。
        示例：
            >>> cfg = UploadConfig.from_env()  # doctest: +SKIP
            >>> cfg.clean_dir.name  # doctest: +SKIP
            'cleaned'

        注意事项：非法数值或越界目录直接抛 UploadError(50005)，不回退默认值。
        """
        root = _PROJECT_ROOT
        # 空字符串也按「没配」处理，回退默认值（否则 Path("") 会解析成项目根本身）
        upload_root = _resolve_under(root, os.environ.get("UPLOAD_ROOT") or "uploads")
        tmp_dir = _resolve_under(
            root, os.environ.get("UPLOAD_TMP_DIR") or "uploads/tmp"
        )
        clean_dir = _resolve_under(
            root, os.environ.get("UPLOAD_CLEAN_DIR") or _CLEAN_DIR_DEFAULT
        )
        raw_exts = os.environ.get("UPLOAD_ALLOWED_EXTENSIONS", _DEFAULT_EXTENSIONS)
        extensions = frozenset(
            "." + item.strip().lower().lstrip(".")
            for item in raw_exts.split(",")
            if item.strip()
        )
        return cls(
            project_root=root,
            upload_root=upload_root,
            tmp_dir=tmp_dir,
            clean_dir=clean_dir,
            allowed_extensions=extensions,
            max_bytes=_env_pos_int("UPLOAD_MAX_BYTES", 4294967296),
            chunk_size=_env_pos_int("UPLOAD_CHUNK_SIZE", 8388608),
            session_ttl_hours=_env_pos_int("UPLOAD_SESSION_TTL_HOURS", 24),
            clean_ttl_days=_env_pos_int("UPLOAD_CLEAN_TTL_DAYS", 7),
            cleanup_interval_minutes=_env_pos_int(
                "UPLOAD_CLEANUP_INTERVAL_MINUTES", 60
            ),
        )

    def tmp_dir_for(self, upload_id: str) -> Path:
        """返回某个上传会话的临时目录（公开 API）。

        用途：统一定位 `raw.part` / `meta.json` / `clean.tmp`。
        示例：
            >>> cfg = UploadConfig.from_env()
            >>> (cfg.tmp_dir_for("a" * 32)).name
            'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'

        注意事项：upload_id 必须是 32 位小写十六进制，防止路径穿越。
        """
        if not _UPLOAD_ID_PATTERN.fullmatch(upload_id):
            raise UploadError(CODE_BAD_REQUEST, "uploadId 格式非法")
        return self.tmp_dir / upload_id

    def cleaned_path(self, upload_id: str, extension: str) -> str:
        """返回去标识化成品的本机绝对路径（公开 API）。

        用途：生成与下游约定的 `cleanedPath` 字段。
        示例：
            >>> cfg = UploadConfig.from_env()
            >>> cfg.cleaned_path("a" * 32, ".png").endswith("a" * 32 + ".png")
            True

        注意事项：必须返回绝对路径；extension 须在白名单内且为小写带点形式。
        """
        if not _UPLOAD_ID_PATTERN.fullmatch(upload_id):
            raise UploadError(CODE_BAD_REQUEST, "uploadId 格式非法")
        ext = extension.lower()
        if ext not in self.allowed_extensions:
            raise UploadError(CODE_BAD_REQUEST, f"不允许的扩展名：{extension}")
        return str((self.clean_dir / f"{upload_id}{ext}").resolve())
