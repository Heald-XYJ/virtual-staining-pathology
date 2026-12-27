"""配置加载：从环境变量读取上传与校验参数。"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from .errors import CODE_BAD_REQUEST, UploadError

__all__ = ["UploadConfig"]

_UPLOAD_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_DEFAULT_EXTENSIONS = ".svs,.tif,.tiff,.png,.jpg,.jpeg"


def _resolve_under(root: Path, raw: str) -> Path:
    """把目录字符串解析为项目根下的绝对路径，越界即报错。"""
    candidate = Path(raw)
    path = (candidate if candidate.is_absolute() else root / candidate).resolve()
    if not path.is_relative_to(root):
        raise UploadError(CODE_BAD_REQUEST, f"目录不允许位于项目根之外：{raw}")
    return path


def _env_int(name: str, default: int, minimum: int = 1) -> int:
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
        root = Path(__file__).resolve().parents[3]
        upload_root = _resolve_under(root, os.environ.get("UPLOAD_ROOT", "uploads"))
        tmp_dir = _resolve_under(root, os.environ.get("UPLOAD_TMP_DIR", "uploads/tmp"))
        clean_dir = _resolve_under(
            root, os.environ.get("UPLOAD_CLEAN_DIR", "uploads/cleaned")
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
            max_bytes=_env_int("UPLOAD_MAX_BYTES", 4294967296),
            chunk_size=_env_int("UPLOAD_CHUNK_SIZE", 8388608),
            session_ttl_hours=_env_int("UPLOAD_SESSION_TTL_HOURS", 24),
            clean_ttl_days=_env_int("UPLOAD_CLEAN_TTL_DAYS", 7),
            cleanup_interval_minutes=_env_int("UPLOAD_CLEANUP_INTERVAL_MINUTES", 60),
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
