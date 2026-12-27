"""临时目录与 cleaned 成品的限期清理。"""

from __future__ import annotations

import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ..core.config import UploadConfig
from ..core.errors import CODE_STORAGE_FAILURE, UploadError
from ..core.state import (
    STATUS_EXPIRED,
    STATUS_REJECTED,
    STATUS_VALID,
    load_record,
    save_record,
    transition,
)

__all__ = ["cleanup_once", "cleanup_tmp_dir"]

_LOGGER = logging.getLogger(__name__)


def _log_cleanup_error(config: UploadConfig, message: str) -> None:
    """把清理失败追加到独立日志文件，禁止静默吞错。"""
    config.upload_root.mkdir(parents=True, exist_ok=True)
    path = config.upload_root / "cleanup_errors.log"
    stamp = datetime.now(timezone.utc).isoformat()
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{stamp} {message}\n")


def _remove_tree(target: Path) -> None:
    """递归删除会话目录，已不存在视为幂等成功。"""
    try:
        shutil.rmtree(target)
    except FileNotFoundError:
        # 下游或上一轮清理可能已删除该目录，属于可接受的幂等结果
        return
    except OSError as exc:
        raise UploadError(CODE_STORAGE_FAILURE, f"临时目录清理失败：{exc}") from exc


def cleanup_tmp_dir(config: UploadConfig, upload_id: str) -> None:
    """删除单个会话的原始数据文件（公开 API）。

    用途：校验结束/失败后立即清理未去标识化的 `raw.part` 与 `clean.tmp`，
    保留 `meta.json` 供 `GET /api/uploads/{uploadId}` 查询最终状态。
    示例：
        >>> cleanup_tmp_dir(UploadConfig.from_env(), "a" * 32)  # doctest: +SKIP

    注意事项：文件已被清理属正常状态；其余写入失败抛 UploadError(50009)。
    """
    target = config.tmp_dir_for(upload_id)
    for name in ("raw.part", "clean.tmp"):
        path = target / name
        try:
            path.unlink()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise UploadError(CODE_STORAGE_FAILURE, f"临时文件清理失败：{exc}") from exc


def cleanup_once(config: UploadConfig, now: float | None = None) -> dict[str, int]:
    """执行一轮定时清理（公开 API）。

    用途：清理过期上传会话与超过 7 天保留期的 cleaned 成品。
    示例：
        >>> result = cleanup_once(UploadConfig.from_env())  # doctest: +SKIP
        >>> result["errors"]  # doctest: +SKIP
        0

    注意事项：cleaned 成品不得以下游受理或下游状态为触发条件删除；
    若已被下游顺手删除视为正常状态，其他错误写入 cleanup_errors.log 并计数。
    """
    current = datetime.now(timezone.utc).timestamp() if now is None else now
    tmp_expire_seconds = config.session_ttl_hours * 3600
    clean_expire_seconds = config.clean_ttl_days * 86400
    summary = {"tmp_removed": 0, "clean_removed": 0, "errors": 0}

    if config.tmp_dir.is_dir():
        for entry in list(config.tmp_dir.iterdir()):
            if not entry.is_dir():
                continue
            try:
                created_at: float | None = None
                try:
                    record = load_record(config, entry.name)
                    created_at = record.created_at
                    if record.status not in (
                        STATUS_VALID,
                        STATUS_REJECTED,
                        STATUS_EXPIRED,
                    ):
                        transition(record, STATUS_EXPIRED)
                        save_record(config, record)
                except UploadError as exc:
                    # 记录损坏时也按目录修改时间兜底清理，避免残留未去标识化文件
                    if exc.error_code != 50006:
                        raise
                if created_at is None:
                    created_at = entry.stat().st_mtime
                if current - created_at >= tmp_expire_seconds:
                    _remove_tree(entry)
                    summary["tmp_removed"] += 1
            except (OSError, UploadError) as exc:
                summary["errors"] += 1
                _log_cleanup_error(config, f"清理临时目录 {entry.name} 失败：{exc}")
                _LOGGER.warning("清理临时目录 %s 失败：%s", entry.name, exc)

    if config.clean_dir.is_dir():
        for entry in list(config.clean_dir.iterdir()):
            if not entry.is_file():
                continue
            try:
                if current - entry.stat().st_mtime >= clean_expire_seconds:
                    entry.unlink()
                    summary["clean_removed"] += 1
            except FileNotFoundError:
                # 下游落盘成功后可能顺手删除，视为正常状态
                continue
            except OSError as exc:
                summary["errors"] += 1
                _log_cleanup_error(config, f"清理成品 {entry.name} 失败：{exc}")
                _LOGGER.warning("清理成品 %s 失败：%s", entry.name, exc)

    return summary
