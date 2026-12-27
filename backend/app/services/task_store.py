"""任务记录（task.json）的持久化与过期清理。

示例:
    >>> from pathlib import Path
    >>> import tempfile
    >>> from backend.app.services.task_store import TaskRecord, TaskStore
    >>> store = TaskStore(Path(tempfile.mkdtemp()))
    >>> rec = TaskRecord.new(task_id="0f8fad5b-d9cb-469f-a165-70867728950e", upload_id="u1")
    >>> store.save(rec)
    >>> store.load(rec.task_id).status
    'accepted'

注意事项:
    - 写盘一律「临时文件 + os.replace」原子替换，避免读到半截 JSON。
    - task_id 必须是 UUID 形态，防目录穿越。
    - 过期清理只删终态（succeeded/failed）且已过 retainUntil 的任务目录；
      单个删除失败写进 CleanupReport.failures，由调用方重试，不静默吞掉。
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from backend.app.core.errors import TaskNotFoundError, ValidationError

# 终态集合：清理与恢复逻辑都只关心这两个
TERMINAL_STATUSES: frozenset[str] = frozenset({"succeeded", "failed"})
# 全部合法状态（与设计文档 §5 一致）
ALL_STATUSES: frozenset[str] = frozenset(
    {
        "accepted",
        "awaiting_network",
        "awaiting_driver",
        "storing",
        "awaiting_choice",
        "queued",
        "tiling",
        "ready",
        "rendering",
        "succeeded",
        "failed",
    }
)
_TASK_ID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)


@dataclass
class TaskRecord:
    """一个任务的全部持久化字段（对应 task.json）。"""

    task_id: str
    upload_id: str
    created_at: datetime
    updated_at: datetime
    status: str = "accepted"
    cleaned_path: str | None = None
    expected_md5: str | None = None
    device: str | None = None
    degrade_reason: str | None = None
    choice: str | None = None
    choice_source: str | None = None
    choice_deadline_at: datetime | None = None
    storage_path: str | None = None
    md5: str | None = None
    size_bytes: int | None = None
    width: int | None = None
    height: int | None = None
    retain_until: datetime | None = None
    model_version: str | None = None
    render_params: dict = field(default_factory=dict)
    tile_size: int = 512
    overlap: int = 64
    pyramid_level: int = 0
    tiles_total: int = 0
    tiles_skipped: int = 0
    tiles_failed: int = 0
    queue_position: int | None = None
    # 下游调 start_rendering 的时刻（渲染超时从这一刻起算）
    render_started_at: datetime | None = None
    error: dict | None = None
    status_history: list[dict] = field(default_factory=list)

    @classmethod
    def new(cls, task_id: str, upload_id: str, now: datetime) -> TaskRecord:
        """新建一条状态为 accepted 的任务记录。"""
        return cls(task_id=task_id, upload_id=upload_id, created_at=now, updated_at=now)

    def set_status(self, status: str, at: datetime, note: str | None = None) -> None:
        """迁移状态并追加一条 statusHistory（非法状态名直接抛错）。"""
        if status not in ALL_STATUSES:
            raise ValidationError(f"未知任务状态: {status!r}")
        self.status = status
        self.updated_at = at
        entry: dict = {"ts": at.isoformat(), "status": status}
        if note:
            entry["note"] = note
        self.status_history.append(entry)

    def to_dict(self) -> dict:
        """序列化成 camelCase JSON 结构（与接口出参字段一致）。"""
        return {
            "taskId": self.task_id,
            "uploadId": self.upload_id,
            "createdAt": self.created_at.isoformat(),
            "updatedAt": self.updated_at.isoformat(),
            "status": self.status,
            "cleanedPath": self.cleaned_path,
            "expectedMd5": self.expected_md5,
            "device": self.device,
            "degradeReason": self.degrade_reason,
            "choice": self.choice,
            "choiceSource": self.choice_source,
            "choiceDeadlineAt": self.choice_deadline_at.isoformat()
            if self.choice_deadline_at
            else None,
            "storagePath": self.storage_path,
            "md5": self.md5,
            "sizeBytes": self.size_bytes,
            "width": self.width,
            "height": self.height,
            "retainUntil": self.retain_until.isoformat() if self.retain_until else None,
            "modelVersion": self.model_version,
            "renderParams": dict(self.render_params),
            "tileSpec": {
                "tileSize": self.tile_size,
                "overlap": self.overlap,
                "pyramidLevel": self.pyramid_level,
            },
            "tiles": {
                "total": self.tiles_total,
                "skipped": self.tiles_skipped,
                "failed": self.tiles_failed,
            },
            "queuePosition": self.queue_position,
            "renderStartedAt": self.render_started_at.isoformat()
            if self.render_started_at
            else None,
            "error": dict(self.error) if self.error else None,
            "statusHistory": [dict(item) for item in self.status_history],
        }

    @classmethod
    def from_dict(cls, data: dict) -> TaskRecord:
        """从 task.json 反序列化。"""
        tiles = data.get("tiles") or {}
        tile_spec = data.get("tileSpec") or {}
        return cls(
            task_id=data["taskId"],
            upload_id=data["uploadId"],
            created_at=datetime.fromisoformat(data["createdAt"]),
            updated_at=datetime.fromisoformat(data["updatedAt"]),
            status=data["status"],
            cleaned_path=data.get("cleanedPath"),
            expected_md5=data.get("expectedMd5"),
            device=data.get("device"),
            degrade_reason=data.get("degradeReason"),
            choice=data.get("choice"),
            choice_source=data.get("choiceSource"),
            choice_deadline_at=_parse_dt(data.get("choiceDeadlineAt")),
            storage_path=data.get("storagePath"),
            md5=data.get("md5"),
            size_bytes=data.get("sizeBytes"),
            width=data.get("width"),
            height=data.get("height"),
            retain_until=_parse_dt(data.get("retainUntil")),
            model_version=data.get("modelVersion"),
            render_params=dict(data.get("renderParams") or {}),
            tile_size=int(tile_spec.get("tileSize", 512)),
            overlap=int(tile_spec.get("overlap", 64)),
            pyramid_level=int(tile_spec.get("pyramidLevel", 0)),
            tiles_total=int(tiles.get("total", 0)),
            tiles_skipped=int(tiles.get("skipped", 0)),
            tiles_failed=int(tiles.get("failed", 0)),
            queue_position=data.get("queuePosition"),
            render_started_at=_parse_dt(data.get("renderStartedAt")),
            error=data.get("error"),
            status_history=list(data.get("statusHistory") or []),
        )


@dataclass(frozen=True)
class CleanupReport:
    """一次过期清理的结果。"""

    removed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)


class TaskStore:
    """任务目录（<root>/<taskId>/task.json）的读写与清理。"""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    @property
    def root(self) -> Path:
        """任务数据根目录。"""
        return self._root

    def task_dir(self, task_id: str) -> Path:
        """任务目录路径；task_id 不是合法 UUID 时抛 ValidationError（防目录穿越）。"""
        if not isinstance(task_id, str) or not _TASK_ID_RE.match(task_id):
            raise ValidationError(f"taskId 不是合法的 UUID: {task_id!r}")
        return self._root / task_id

    def save(self, record: TaskRecord) -> None:
        """原子写 task.json。"""
        task_dir = self.task_dir(record.task_id)
        task_dir.mkdir(parents=True, exist_ok=True)
        target = task_dir / "task.json"
        tmp = task_dir / "task.json.tmp"
        with open(tmp, "w", encoding="utf-8") as fp:
            json.dump(record.to_dict(), fp, ensure_ascii=False, indent=2)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp, target)

    def load(self, task_id: str) -> TaskRecord:
        """读任务记录；不存在抛 TaskNotFoundError。"""
        path = self.task_dir(task_id) / "task.json"
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError as exc:
            raise TaskNotFoundError(f"任务不存在: {task_id}") from exc
        return TaskRecord.from_dict(json.loads(raw))

    def exists(self, task_id: str) -> bool:
        """任务记录是否存在。"""
        return (self.task_dir(task_id) / "task.json").exists()

    def list_all(self) -> list[TaskRecord]:
        """按目录名排序列出全部任务记录（用于启动恢复与超时扫描）。"""
        if not self._root.exists():
            return []
        records: list[TaskRecord] = []
        for child in sorted(self._root.iterdir()):
            if not child.is_dir():
                continue
            task_json = child / "task.json"
            if not task_json.exists():
                continue
            records.append(
                TaskRecord.from_dict(json.loads(task_json.read_text(encoding="utf-8")))
            )
        return records

    def cleanup_expired(self, now: datetime) -> CleanupReport:
        """删除已过保留期的终态任务目录。

        规则：只删 status 属于 succeeded/failed 且 now >= retainUntil 的任务；
        未到期或非终态记入 skipped；单个目录删除失败记入 failures（调用方下次重试）。
        """
        report = CleanupReport()
        if not self._root.exists():
            return report
        for child in sorted(self._root.iterdir()):
            if not child.is_dir():
                continue
            task_json = child / "task.json"
            if not task_json.exists():
                continue
            task_id = child.name
            try:
                record = TaskRecord.from_dict(
                    json.loads(task_json.read_text(encoding="utf-8"))
                )
            except (OSError, ValueError, KeyError) as exc:
                # 记录损坏不能静默：写进 failures，由调用方上报/重试
                report.failures.append({"taskId": task_id, "error": str(exc)})
                continue
            if record.status not in TERMINAL_STATUSES:
                report.skipped.append(task_id)
                continue
            if record.retain_until is None or now < record.retain_until:
                report.skipped.append(task_id)
                continue
            try:
                shutil.rmtree(child)
            except OSError as exc:
                report.failures.append({"taskId": task_id, "error": str(exc)})
                continue
            report.removed.append(task_id)
        return report


def _parse_dt(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None
