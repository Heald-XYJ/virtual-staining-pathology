"""配置模块的单元测试。"""

from __future__ import annotations

import pytest

from backend.app.core.config import UploadConfig, load_settings
from backend.app.core.errors import UploadError


def test_from_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """默认参数与越轩确认的契约一致。"""
    for key in (
        "UPLOAD_ROOT",
        "UPLOAD_TMP_DIR",
        "UPLOAD_CLEAN_DIR",
        "UPLOAD_ALLOWED_EXTENSIONS",
        "UPLOAD_MAX_BYTES",
        "UPLOAD_CHUNK_SIZE",
        "UPLOAD_SESSION_TTL_HOURS",
        "UPLOAD_CLEAN_TTL_DAYS",
        "UPLOAD_CLEANUP_INTERVAL_MINUTES",
    ):
        monkeypatch.delenv(key, raising=False)
    cfg = UploadConfig.from_env()
    assert cfg.clean_dir.name == "cleaned"
    assert cfg.tmp_dir.name == "tmp"
    assert cfg.clean_ttl_days == 7
    assert cfg.max_bytes == 4294967296
    assert cfg.chunk_size == 8388608
    assert cfg.allowed_extensions == frozenset(
        {".svs", ".tif", ".tiff", ".png", ".jpg", ".jpeg"}
    )


def test_from_env_rejects_bad_int(monkeypatch: pytest.MonkeyPatch) -> None:
    """非法环境变量快速失败，不静默回退。"""
    monkeypatch.setenv("UPLOAD_CHUNK_SIZE", "not-a-number")
    with pytest.raises(UploadError) as exc:
        UploadConfig.from_env()
    assert exc.value.error_code == 50005


def test_cleaned_path_is_absolute(config: UploadConfig) -> None:
    """cleanedPath 必须为本机绝对路径，且落在 clean_dir 内。"""
    upload_id = "a" * 32
    path = config.cleaned_path(upload_id, ".PNG")
    assert path.startswith(str(config.clean_dir.resolve()))
    assert path.endswith(upload_id + ".png")
    assert path == str((config.clean_dir / f"{upload_id}.png").resolve())


def test_path_helpers_reject_traversal(config: UploadConfig) -> None:
    """uploadId 与扩展名含路径字符时拒绝，防止路径穿越。"""
    with pytest.raises(UploadError) as exc:
        config.tmp_dir_for("..\\evil")
    assert exc.value.error_code == 50005
    with pytest.raises(UploadError):
        config.cleaned_path("a" * 32, ".ndpi")


def test_settings_and_upload_config_agree_on_clean_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同一个 UPLOAD_CLEAN_DIR 在两套配置里必须解析成同一个绝对目录（默认与相对路径都一样）。"""
    monkeypatch.delenv("UPLOAD_CLEAN_DIR", raising=False)
    assert load_settings({}).upload_clean_dir == UploadConfig.from_env().clean_dir

    monkeypatch.setenv("UPLOAD_CLEAN_DIR", "uploads/custom_clean")
    settings = load_settings({"UPLOAD_CLEAN_DIR": "uploads/custom_clean"})
    assert settings.upload_clean_dir == UploadConfig.from_env().clean_dir
    assert (
        settings.upload_clean_dir
        == (UploadConfig.from_env().project_root / "uploads" / "custom_clean").resolve()
    )
