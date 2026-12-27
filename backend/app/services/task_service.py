"""任务编排服务：受理 → 落盘 → 排队 / 切块 → 交付下游；含超时自动排队与重启恢复。

示例:
    >>> from backend.app.core.config import load_settings
    >>> service = TaskService(load_settings())
    >>> view = service.submit_task(SubmitTaskRequest(upload_id="u1", cleaned_path=p, model_version="v1"))
    >>> view["taskId"]

注意事项:
    - 受理（submit_task）立即返回，落盘与切块在后台线程进行，进度用 get_task 轮询。
    - 受理先过运行环境：网络失败 → awaiting_network；有卡但驱动异常 → awaiting_driver；
      两种阻断都不占名额、不落盘，等客户选「重新检测 / 修复驱动 / 降级 CPU」（§14-6/7）。
    - 名额（GPU/CPU）在进程内由 Scheduler 维护；掉线重启后按设计文档 §13 恢复。
    - 锁只用一把可重入锁：记录读写都短，切块/落盘等慢操作一律在锁外做。
    - 下游渲染（模型侧确认同进程直调、不加 HTTP）：start_rendering 起 RENDER_TIMEOUT_MIN 定时器，
      release_device 回写终态并释放名额；到点没回写由 sweep_render_timeouts 判 failed(10008)。
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

from backend.app.core.config import Settings
from backend.app.core.errors import (
    ErrorCode,
    StateConflictError,
    StorageError,
    TaskNotFoundError,
    ValidationError,
    VirtualStainingError,
)
from backend.app.core.ids import new_task_id
from backend.app.pipeline.slide_store import store_slide, validate_cleaned_path
from backend.app.pipeline.tiler import TileManifest, TileSpec, extract_tiles, plan_tiles
from backend.app.schemas.tasks import (
    CHOICE_QUEUE,
    CHOICE_RECHECK,
    CHOICE_REPAIR_DRIVER,
    CHOICE_SWITCH_CPU,
    CHOICES,
    SubmitTaskRequest,
)
from backend.app.services.env_detect import (
    GPU_ERROR_DRIVER,
    RuntimeEnvironment,
    detect_runtime_environment,
)
from backend.app.services.scheduler import Scheduler
from backend.app.services.task_store import TaskRecord, TaskStore

_logger = logging.getLogger(__name__)

# 对前端的固定提示文案（前端直接展示，不自行拼接）
_NO_GPU_MESSAGE = "当前无空闲 GPU"
_CPU_SLOW_NOTICE = "CPU 模式速度较慢"
_OPTION_QUEUE_LABEL = "排队等待"
_OPTION_CPU_LABEL = "切换 CPU"
_OPTION_RECHECK_LABEL = "重新检测"
_OPTION_REPAIR_LABEL = "修复驱动后使用 GPU"
_OPTION_DEGRADE_LABEL = "降级使用 CPU"
_NETWORK_BLOCK_PREFIX = "网络检测失败，任务已阻断"
_DRIVER_BLOCK_PREFIX = "检测到 GPU 但驱动异常"
# 同进程直调下游渲染入口时传的清单相对路径与渲染输出子目录（§17.2）
_MANIFEST_REL_PATH = "tiles/manifest.json"
_RENDER_OUTPUT_DIRNAME = "rendered"

# 各等待状态下允许提交的 choice（不匹配一律 409）；不在等待状态时不允许再选
_ALLOWED_CHOICES: dict[str, tuple[str, ...]] = {
    "awaiting_choice": (CHOICE_QUEUE, CHOICE_SWITCH_CPU),
    "awaiting_driver": (CHOICE_REPAIR_DRIVER, CHOICE_SWITCH_CPU),
    "awaiting_network": (CHOICE_RECHECK,),
}


class TaskService:
    """调度与预处理模块的编排入口（进程内单例）。

    示例:
        >>> service = TaskService(settings, env=fake_env)
        >>> service.get_environment()["slots"]["gpuSlots"]
        1
        >>> service.close()

    注意事项:
        - env 不传时才做环境检测，启动时只检测一次；运行期仅客户点「重新检测」时再检。
        - 构造时会跑一遍启动恢复（_recover），不要在同一目录上同时起多个实例。
        - render_fn 是下游渲染入口（签名见 §17.1 的 render_tiles）：注入后切块完成即同进程直调；
          不注入（None）就停在 ready，等外部调 start_rendering。
        - 退出前调用 close() 取消定时器。
    """

    def __init__(
        self,
        settings: Settings,
        env: RuntimeEnvironment | None = None,
        scheduler: Scheduler | None = None,
        store: TaskStore | None = None,
        render_fn: Callable[..., object] | None = None,
    ) -> None:
        self._settings = settings
        # 下游渲染入口（同进程直调）：不注入就停在 ready，不自动推进（§17.2）
        self._render_fn = render_fn
        self._env = env if env is not None else detect_runtime_environment(settings)
        if scheduler is None:
            # 名额 = 卡数 × 每卡并发；没有可用 GPU 时 GPU 名额为 0
            scheduler = Scheduler(
                gpu_slots=_gpu_slots_for(self._env, settings),
                cpu_slots=settings.cpu_concurrent_limit,
            )
        self._scheduler = scheduler
        self._store = store if store is not None else TaskStore(settings.storage_root)
        # 可重入锁：sweep_timeouts 会调用内部同样加锁的辅助方法
        self._lock = threading.RLock()
        self._timers: list[tuple[str, threading.Timer]] = []
        self._closed = False
        self._recover()

    # ------------------------------------------------------------------ 公开接口

    def submit_task(self, request: SubmitTaskRequest) -> dict:
        """受理一个虚拟染色任务（异步：校验 + 判定环境与设备后立即返回）。

        参数:
            request: SubmitTaskRequest（uploadId / cleanedPath 必填；modelVersion 选填，
                不传取 Settings.model_version_default）。

        返回:
            决策视图：含 taskId、status、available、decision、device、
            degradeReason、message、notice、options、choiceDeadlineAt。

        示例:
            >>> resp = service.submit_task(SubmitTaskRequest("u1", str(p), "v1"))
            >>> resp["decision"] in {"run", "queue", "switch_cpu", "blocked"}
            True

        注意事项:
            - 网络检测失败（network_required 且 network.ok 为 False）→ decision="blocked"、
              status="awaiting_network"，只记录不落盘；options 只给「重新检测」。
            - 有卡但驱动异常 → decision="blocked"、status="awaiting_driver"；options 给
              「修复驱动后使用 GPU」与「降级使用 CPU」。
            - 无空闲 GPU 时返回 decision="queue"、status="awaiting_choice"，等客户选择；
              choice_timeout_s > 0 时到期由 sweep_timeouts 自动按 queue 推进。
            - 落盘与切块在后台线程进行，进度用 get_task 轮询。
            - 入参不合法抛 ValidationError；cleanedPath 不可用抛 ArtifactError；金字塔层非 0 抛 20002。
        """
        self._validate_submit_request(request)
        tile_size = (
            request.tile_size
            if request.tile_size is not None
            else self._settings.tile_size
        )
        overlap = (
            request.overlap
            if request.overlap is not None
            else self._settings.tile_overlap
        )
        pyramid_level = (
            request.pyramid_level if request.pyramid_level is not None else 0
        )
        _validate_tile_spec(tile_size, overlap, pyramid_level)
        # 交付路径先快速校验一次：明显不可用的路径直接 400，不留一个注定失败的任务
        validate_cleaned_path(request.cleaned_path, self._settings)

        task_id = new_task_id()
        now = _now()
        with self._lock:
            if self._closed:
                raise StateConflictError("服务已关闭，不再受理新任务")
            record = TaskRecord.new(
                task_id=task_id, upload_id=request.upload_id.strip(), now=now
            )
            record.cleaned_path = request.cleaned_path.strip()
            record.expected_md5 = request.md5.strip().lower() if request.md5 else None
            # modelVersion 没传就走配置默认值（D-10），回填进 task.json 便于追溯
            record.model_version = (
                request.model_version.strip()
                if request.model_version is not None
                else self._settings.model_version_default
            )
            record.render_params = dict(request.render_params)
            record.tile_size = tile_size
            record.overlap = overlap
            record.pyramid_level = pyramid_level
            record.set_status("accepted", now, note="受理")
            view, has_slot = self._advance(record, now)
        # 后台线程放到锁外启动，避免与持锁中的调用互相等待
        if has_slot is not None:
            self._start_storage_thread(task_id, has_slot)
        return view

    def choose(self, task_id: str, choice: str) -> dict:
        """提交客户选择或「重新检测」，返回任务视图（同 get_task 的 task.json 投影）。

        参数:
            task_id: 任务 ID。
            choice: 必须与任务当前状态匹配，否则 409：
                awaiting_choice  → queue / switch_cpu
                awaiting_driver  → repair_driver / switch_cpu
                awaiting_network → recheck

        示例:
            >>> service.choose(task_id, "queue")["status"]
            'storing'

        注意事项:
            - 幂等：重复提交同一选择（含超时已自动排队后再提交 queue）返回当前视图。
            - 状态冲突（choice 合法但与当前状态不匹配）抛 StateConflictError(409)。
            - choice 不在四个取值内抛 CHOICE_INVALID(10006)；任务不存在抛 TaskNotFoundError(404)。
            - recheck / repair_driver 是「重新检测」动作：每提交一次都重跑一次全量环境检测，
              检测通过就自动继续原任务（不新建任务）；仍不通过则留在原状态并刷新 error.message。
        """
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValidationError("taskId 必须是非空字符串")
        if choice not in CHOICES:
            raise VirtualStainingError(
                f"choice 只能是 {' / '.join(CHOICES)}，当前值: {choice!r}",
                code=ErrorCode.CHOICE_INVALID,
            )
        now = _now()
        with self._lock:
            record = self._store.load(task_id)
            allowed = _ALLOWED_CHOICES.get(record.status, ())
            if choice not in allowed:
                if not allowed and record.choice == choice:
                    # 幂等：已离开等待状态，重复提交同一个选择（含超时自动排队后提交 queue）
                    return record.to_dict()
                if allowed:
                    raise StateConflictError(
                        f"任务当前状态为 {record.status}，只能选择 {' / '.join(allowed)}，收到 {choice}"
                    )
                raise StateConflictError(
                    f"任务当前状态为 {record.status}，不能再选择 {choice}（已选择 {record.choice or '无'}）"
                )
            has_slot = self._apply_choice(record, choice, now)
            view = record.to_dict()
        if has_slot is not None:
            self._start_storage_thread(task_id, has_slot)
        return view

    def get_task(self, task_id: str) -> dict:
        """按 taskId 查任务全链视图（直接投影 task.json；排队中会刷新 queuePosition）。

        示例:
            >>> service.get_task(task_id)["status"]
            'ready'

        注意事项:
            - taskId 不是合法 UUID 抛 ValidationError(400)；不存在抛 TaskNotFoundError(404)。
        """
        with self._lock:
            record = self._store.load(task_id)
            if record.status == "queued":
                position = self._scheduler.queue_position(task_id)
                if position != record.queue_position:
                    record.queue_position = position
                    self._store.save(record)
            return record.to_dict()

    def get_environment(self) -> dict:
        """返回启动时缓存的运行环境检测结果 + 当前名额/队列快照（只读，不重新检测）。"""
        data = self._env.to_dict()
        snap = self._scheduler.snapshot()
        data["slots"] = {
            "gpuSlots": snap.gpu_slots,
            "gpuRunning": snap.gpu_running,
            "gpuQueued": snap.gpu_queued,
            "cpuSlots": snap.cpu_slots,
            "cpuRunning": snap.cpu_running,
            "cpuQueued": snap.cpu_queued,
        }
        return data

    def sweep_timeouts(self, now: datetime | None = None) -> list[str]:
        """把已到 choiceDeadlineAt 的 awaiting_choice 任务自动按 queue 推进。

        参数:
            now: 判定用的当前时间（测试注入；默认取实时 UTC 时间，必须带时区）。

        返回:
            本次被推进的 taskId 列表。

        示例:
            >>> service.sweep_timeouts(datetime.now(timezone.utc) + timedelta(seconds=61))

        注意事项:
            - 定时器到期就是调用它；测试直接传时间调用，确定性可复现。
        """
        if now is not None and (not isinstance(now, datetime) or now.tzinfo is None):
            raise ValidationError("now 必须是带时区的 datetime")
        current = now if now is not None else _now()
        transitioned: list[str] = []
        starts: list[tuple[str, bool]] = []
        with self._lock:
            if self._closed:
                return transitioned
            for record in self._store.list_all():
                if (
                    record.status != "awaiting_choice"
                    or record.choice_deadline_at is None
                ):
                    continue
                if current < record.choice_deadline_at:
                    continue
                self._cancel_timer(record.task_id)
                record.choice = CHOICE_QUEUE
                record.choice_source = "timeout"
                record.device = "gpu"
                record.set_status(
                    "storing", current, note="超时未选择，自动转入 GPU 排队"
                )
                self._store.save(record)
                transitioned.append(record.task_id)
                starts.append(
                    (record.task_id, self._scheduler.try_acquire(record.task_id, "gpu"))
                )
        for task_id, has_slot in starts:
            self._start_storage_thread(task_id, has_slot)
        return transitioned

    def sweep_render_timeouts(self, now: datetime | None = None) -> list[str]:
        """把渲染超时（now ≥ renderStartedAt + RENDER_TIMEOUT_MIN）的 rendering 任务判 failed 并释放名额。

        参数:
            now: 判定用的当前时间（测试注入；默认取实时 UTC 时间，必须带时区）。

        返回:
            本次被判超时的 taskId 列表。

        示例:
            >>> service.sweep_render_timeouts(datetime.now(timezone.utc) + timedelta(minutes=121))

        注意事项:
            - RENDER_TIMEOUT_MIN <= 0 视为关闭超时回收，直接返回空列表。
            - 定时器到期就是调用它；测试直接传时间调用，确定性可复现。
            - 判超时后写 error(10008, stage="rendering")、释放设备名额并唤醒同设备队首；
              模型侧迟到的 release_device 走幂等分支，直接返回当前视图。
        """
        if now is not None and (not isinstance(now, datetime) or now.tzinfo is None):
            raise ValidationError("now 必须是带时区的 datetime")
        timed_out: list[str] = []
        timeout_s = self._settings.render_timeout_min * 60
        if timeout_s <= 0:
            return timed_out
        current = now if now is not None else _now()
        woken_list: list[str] = []
        with self._lock:
            if self._closed:
                return timed_out
            for record in self._store.list_all():
                if record.status != "rendering":
                    continue
                # 老记录没写 renderStartedAt 时退回 updatedAt（进入 rendering 的那一刻）
                started = record.render_started_at or record.updated_at
                if (current - started).total_seconds() < timeout_s:
                    continue
                self._cancel_timer(record.task_id)
                record.error = {
                    "code": int(ErrorCode.RENDER_TIMEOUT),
                    "message": f"渲染超过 {self._settings.render_timeout_min} 分钟未完成，已按超时回收",
                    "retryable": True,
                    "stage": "rendering",
                }
                if record.retain_until is None:
                    record.retain_until = current + timedelta(
                        days=self._settings.retain_days
                    )
                record.set_status("failed", current, note="渲染超时，自动释放设备名额")
                self._store.save(record)
                timed_out.append(record.task_id)
                woken = self._scheduler.release(record.task_id)
                if woken is not None:
                    woken_list.append(woken)
        for task_id in woken_list:
            self._start_woken(task_id)
        return timed_out

    def start_rendering(self, task_id: str) -> dict:
        """下游开始推理：把 ready 任务推进到 rendering（幂等），并按 RENDER_TIMEOUT_MIN 起超时兜底。

        注意事项:
            - 同进程直调（模型侧已确认，不加 HTTP 路由）。
            - 超时从本次 ready → rendering 起算（renderStartedAt）；render_timeout_min <= 0 关闭。
            - 模型侧无论成功失败都要在 finally 里调 release_device；被超时判 failed 后迟到的回调幂等返回。
        """
        with self._lock:
            record = self._store.load(task_id)
            if record.status == "rendering":
                return record.to_dict()
            if record.status != "ready":
                raise StateConflictError(
                    f"任务当前状态为 {record.status}，只有 ready 才能进入 rendering"
                )
            now = _now()
            record.render_started_at = now
            record.set_status("rendering", now, note="下游开始渲染")
            self._store.save(record)
            timeout_s = self._settings.render_timeout_min * 60
            if timeout_s > 0:
                self._arm_render_timer(task_id, timeout_s)
            return record.to_dict()

    def release_device(
        self, task_id: str, succeeded: bool, error: dict | None = None
    ) -> dict:
        """下游渲染结束后回写终态（succeeded / failed）并释放设备名额、唤醒队首。

        参数:
            task_id: 任务 ID。
            succeeded: True = 渲染成功；False = 失败（error 记进 task.json）。
            error: 失败时的 {code?, message?, retryable?}；成功时忽略。

        示例:
            >>> service.release_device(task_id, succeeded=True)

        注意事项:
            - 只允许从 rendering 回写；重复回写（已是终态）直接返回当前视图（幂等）。
            - 释放出的名额由 Scheduler 直接移交给同设备队首，并启动其切块线程。
        """
        if not isinstance(succeeded, bool):
            raise ValidationError("succeeded 必须是布尔值")
        if error is not None and not isinstance(error, dict):
            raise ValidationError("error 必须是 dict 或 None")
        now = _now()
        with self._lock:
            record = self._store.load(task_id)
            if record.status in ("succeeded", "failed"):
                return record.to_dict()
            if record.status != "rendering":
                raise StateConflictError(
                    f"任务当前状态为 {record.status}，只有 rendering 才能回写终态"
                )
            if succeeded:
                record.set_status("succeeded", now, note="渲染完成")
            else:
                record.error = _normalize_render_error(error)
                record.set_status(
                    "failed", now, note=f"渲染失败: {record.error['message']}"
                )
            self._store.save(record)
            view = record.to_dict()
            # 渲染已正常回写：撤掉渲染超时兜底定时器
            self._cancel_timer(task_id)
            woken = self._scheduler.release(task_id)
        if woken is not None:
            self._start_woken(woken)
        return view

    def get_tile_manifest(self, task_id: str) -> TileManifest:
        """读取任务的切块清单 tiles/manifest.json（切块未完成抛 StateConflictError）。"""
        with self._lock:
            self._store.load(task_id)  # 任务不存在 → TaskNotFoundError
        path = self._store.task_dir(task_id) / "tiles" / "manifest.json"
        if not path.is_file():
            raise StateConflictError(f"任务尚未生成切块清单: {task_id}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return TileManifest.from_dict(data)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise VirtualStainingError(f"切块清单不可读: {exc}") from exc

    def close(self) -> None:
        """取消所有定时器并拒绝新受理（服务优雅退出时调用）。"""
        with self._lock:
            self._closed = True
            for _, timer in self._timers:
                timer.cancel()
            self._timers.clear()

    # ------------------------------------------------------------------ 内部实现

    def _validate_submit_request(self, request: SubmitTaskRequest) -> None:
        if not isinstance(request, SubmitTaskRequest):
            raise ValidationError("request 必须是 SubmitTaskRequest")
        for name, value in (
            ("uploadId", request.upload_id),
            ("cleanedPath", request.cleaned_path),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValidationError(f"{name} 必须是非空字符串")
        # modelVersion 选填：None 走 MODEL_VERSION_DEFAULT；传了就必须是非空字符串
        if request.model_version is not None and (
            not isinstance(request.model_version, str)
            or not request.model_version.strip()
        ):
            raise ValidationError("modelVersion 必须是非空字符串或 null")
        if not isinstance(request.render_params, dict):
            raise ValidationError("renderParams 必须是 JSON 对象")
        if request.md5 is not None and (
            not isinstance(request.md5, str) or not request.md5.strip()
        ):
            raise ValidationError("md5 必须是非空字符串或 null")
        for field_name, int_value in (
            ("tileSize", request.tile_size),
            ("overlap", request.overlap),
            ("pyramidLevel", request.pyramid_level),
        ):
            if int_value is not None and (
                isinstance(int_value, bool) or not isinstance(int_value, int)
            ):
                raise ValidationError(
                    f"{field_name} 必须是整数或 null，当前值: {int_value!r}"
                )

    def _decide_device(self) -> tuple[str, str | None, str | None]:
        """按策略 + 环境 + 当前名额给出 (decision, device, degradeReason)。

        decision 四种：run / queue / switch_cpu / awaiting_driver（有卡但驱动异常，交给客户选）。
        """
        if self._settings.device_policy == "cpu":
            # 运维强制 CPU 模式：驱动好坏都无所谓，直接走 CPU
            return "switch_cpu", "cpu", "user_choice"
        if not self._env.gpu.has_gpu:
            if self._env.gpu.error_kind == GPU_ERROR_DRIVER:
                # 有卡但驱动异常：不自动降级，弹「修复驱动 / 降级 CPU」让客户选（§14-7）
                return "awaiting_driver", None, None
            # 没装 nvidia-smi 或一张卡都没报：当作没有 GPU，自动降级 CPU
            return "switch_cpu", "cpu", "no_gpu"
        if self._scheduler.decide(True) == "run":
            return "run", "gpu", None
        return "queue", None, None

    def _advance(self, record: TaskRecord, now: datetime) -> tuple[dict, bool | None]:
        """在锁内把「刚受理 / 被阻断」的任务推进到下一步，返回 (决策视图, 落盘标记)。

        落盘标记: None = 被阻断或在等客户选择（不占名额、不落盘）；bool = 要起落盘线程，
        值为「是否已占到名额」。

        注意事项:
            - 判定顺序：网络 → 设备（策略 / 驱动 / 名额），与流程图一致。
            - 调用方已持锁；能往下走时会清掉上次阻断留下的 error。
        """
        if self._settings.network_required and self._env.network.ok is False:
            # 网络检测失败：记录原因并阻断，不占名额也不落盘，等客户点「重新检测」（§14-6）
            record.error = _block_error(
                ErrorCode.NETWORK_UNAVAILABLE,
                self._env.network.detail or "网络检测未通过",
                "network",
            )
            record.set_status("awaiting_network", now, note="网络检测失败，任务已阻断")
            self._store.save(record)
            return self._network_prompt(record), None

        decision, device, degrade_reason = self._decide_device()
        if decision == "awaiting_driver":
            record.error = _block_error(
                ErrorCode.GPU_DRIVER_ERROR,
                self._env.gpu.detect_error or "GPU 驱动异常",
                "gpu",
            )
            record.set_status(
                "awaiting_driver", now, note="检测到 GPU 但驱动异常，等待客户选择"
            )
            self._store.save(record)
            return self._driver_prompt(record), None

        # 能往下走了：清掉上次阻断留下的 error（重新检测后恢复的路径会走到这里）
        record.error = None
        has_slot = False
        if decision == "run":
            # 试占 GPU 名额；刚被并发抢走就退化成「无空闲 GPU」让客户选
            if self._scheduler.try_acquire(record.task_id, "gpu"):
                has_slot = True
            else:
                decision, device, degrade_reason = "queue", None, None
        elif decision == "switch_cpu":
            has_slot = self._scheduler.try_acquire(record.task_id, "cpu")

        if decision == "queue":
            record.choice_deadline_at = (
                now + timedelta(seconds=self._settings.choice_timeout_s)
                if self._settings.choice_timeout_s > 0
                else None
            )
            record.set_status("awaiting_choice", now, note="无空闲 GPU，等待客户选择")
            self._store.save(record)
            if self._settings.choice_timeout_s > 0:
                self._arm_choice_timer(record.task_id, self._settings.choice_timeout_s)
            return self._choice_prompt(record), None

        if device is None:
            # 到不了这里：_decide_device 只有 awaiting_driver 分支返回 None，而它已提前返回
            raise VirtualStainingError("设备判定结果缺失")
        record.device = device
        record.degrade_reason = degrade_reason
        record.set_status("storing", now, note=_storing_note(device, degrade_reason))
        self._store.save(record)
        return {
            "taskId": record.task_id,
            "status": record.status,
            "available": decision == "run",
            "decision": decision,
            "device": device,
            "degradeReason": degrade_reason,
            "message": None,
            "notice": _CPU_SLOW_NOTICE if device == "cpu" else None,
            "options": None,
            "choiceDeadlineAt": None,
        }, has_slot

    def _apply_choice(
        self, record: TaskRecord, choice: str, now: datetime
    ) -> bool | None:
        """锁内：执行一个已通过状态校验的 choice，返回落盘标记（None = 不落盘）。"""
        if choice in (CHOICE_REPAIR_DRIVER, CHOICE_RECHECK):
            # 这两项都是「重新检测」动作：记下客户选择 → 重检环境 → 按最新环境重新判定
            record.choice = choice
            record.choice_source = "user"
            self._recheck_environment()
            _, has_slot = self._advance(record, now)
            return has_slot

        # 已离开阻断 / 等待态：清掉上次阻断留下的 error（为什么降级由 degradeReason 记）
        record.error = None
        self._cancel_timer(record.task_id)
        record.choice = choice
        record.choice_source = "user"
        record.choice_deadline_at = None
        if choice == CHOICE_QUEUE:
            record.device = "gpu"
            record.set_status("storing", now, note="客户选择：排队等待 GPU")
            has_slot = self._scheduler.try_acquire(record.task_id, "gpu")
        else:
            record.device = "cpu"
            record.degrade_reason = "user_choice"
            record.set_status("storing", now, note="客户选择：切换 CPU 模式")
            has_slot = self._scheduler.try_acquire(record.task_id, "cpu")
        self._store.save(record)
        return has_slot

    def _recheck_environment(self) -> None:
        """锁内：重跑一次全量环境检测（CPU/GPU/网络），刷新缓存并同步 GPU 名额。

        注意事项:
            - 同步执行：最坏耗时 = nvidia-smi 超时 5s + 网络探针 3s，期间其它请求等锁；
              单机单用户部署下可接受，不为此引入后台探测线程。
            - 驱动修好后 GPU 从「不可用」变「可用」：名额从 0 调成 卡数×每卡并发。
        """
        env = detect_runtime_environment(self._settings)
        self._scheduler.set_gpu_slots(_gpu_slots_for(env, self._settings))
        self._env = env

    def _network_prompt(self, record: TaskRecord) -> dict:
        """组装「网络检测失败，任务已阻断」的视图（调用方已持锁）。"""
        detail = self._env.network.detail or "网络检测未通过"
        return {
            "taskId": record.task_id,
            "status": record.status,
            "available": False,
            "decision": "blocked",
            "device": None,
            "degradeReason": None,
            "notice": None,
            "message": f"{_NETWORK_BLOCK_PREFIX}：{detail}",
            "options": [{"choice": CHOICE_RECHECK, "label": _OPTION_RECHECK_LABEL}],
            "choiceDeadlineAt": None,
        }

    def _driver_prompt(self, record: TaskRecord) -> dict:
        """组装「有卡但驱动异常」的两个选项（调用方已持锁）。"""
        detail = self._env.gpu.detect_error or "驱动异常"
        return {
            "taskId": record.task_id,
            "status": record.status,
            "available": False,
            "decision": "blocked",
            "device": None,
            "degradeReason": None,
            "notice": None,
            "message": f"{_DRIVER_BLOCK_PREFIX}：{detail}",
            "options": [
                {
                    "choice": CHOICE_REPAIR_DRIVER,
                    "label": _OPTION_REPAIR_LABEL,
                    "hint": "修好驱动后点此重新检测，通过就继续用 GPU",
                },
                {
                    "choice": CHOICE_SWITCH_CPU,
                    "label": _OPTION_DEGRADE_LABEL,
                    "hint": _CPU_SLOW_NOTICE,
                },
            ],
            "choiceDeadlineAt": None,
        }

    def _choice_prompt(self, record: TaskRecord) -> dict:
        """组装「无空闲 GPU」的两种选择提示（调用方已持锁）。"""
        snap = self._scheduler.snapshot()
        return {
            "taskId": record.task_id,
            "status": record.status,
            "available": False,
            "decision": "queue",
            "device": None,
            "degradeReason": None,
            "notice": None,
            "message": _NO_GPU_MESSAGE,
            "options": [
                # queuePosition 是「若选排队」的预计位置：当前排队人数 + 1
                {
                    "choice": CHOICE_QUEUE,
                    "label": _OPTION_QUEUE_LABEL,
                    "queuePosition": snap.gpu_queued + 1,
                },
                {
                    "choice": CHOICE_SWITCH_CPU,
                    "label": _OPTION_CPU_LABEL,
                    "hint": _CPU_SLOW_NOTICE,
                },
            ],
            "choiceDeadlineAt": (
                record.choice_deadline_at.isoformat()
                if record.choice_deadline_at
                else None
            ),
        }

    def _arm_choice_timer(self, task_id: str, delay_s: float) -> None:
        self._arm_timer(task_id, delay_s, self._on_choice_timer)

    def _arm_render_timer(self, task_id: str, delay_s: float) -> None:
        self._arm_timer(task_id, delay_s, self._on_render_timer)

    def _arm_timer(
        self, task_id: str, delay_s: float, callback: Callable[[str], None]
    ) -> None:
        if delay_s <= 0:
            return
        # 顺手清掉已经结束的定时器，避免列表无限增长
        self._timers = [(tid, timer) for tid, timer in self._timers if timer.is_alive()]
        timer = threading.Timer(delay_s, callback, args=(task_id,))
        timer.daemon = True
        self._timers.append((task_id, timer))
        timer.start()

    def _cancel_timer(self, task_id: str) -> None:
        keep: list[tuple[str, threading.Timer]] = []
        for tid, timer in self._timers:
            if tid == task_id:
                timer.cancel()
            else:
                keep.append((tid, timer))
        self._timers = keep

    def _on_choice_timer(self, task_id: str) -> None:
        # 定时器线程里不能把异常抛丢：记录日志后由下一次扫描或重启恢复兜底
        try:
            self.sweep_timeouts()
        except Exception:  # 线程入口必须兜底记录
            _logger.exception("选择超时扫描失败: taskId=%s", task_id)

    def _on_render_timer(self, task_id: str) -> None:
        # 定时器线程里不能把异常抛丢：记录日志后由下一次扫描或重启恢复兜底
        try:
            self.sweep_render_timeouts()
        except Exception:  # 线程入口必须兜底记录
            _logger.exception("渲染超时扫描失败: taskId=%s", task_id)

    def _start_storage_thread(self, task_id: str, has_slot: bool) -> None:
        thread = threading.Thread(
            target=self._run_storage,
            args=(task_id, has_slot),
            name=f"task-store-{task_id[:8]}",
            daemon=True,
        )
        thread.start()

    def _start_woken(self, task_id: str) -> None:
        thread = threading.Thread(
            target=self._resume_tiling,
            args=(task_id,),
            name=f"task-tile-{task_id[:8]}",
            daemon=True,
        )
        thread.start()

    def _run_storage(self, task_id: str, has_slot: bool) -> None:
        """后台线程：落盘 + MD5 → 有名额就切块，没名额就入队。"""
        try:
            record = self._store.load(task_id)
            stored = store_slide(
                task_id=task_id,
                cleaned_path=record.cleaned_path or "",
                expected_md5=record.expected_md5,
                settings=self._settings,
                now=_now(),
            )
        except VirtualStainingError as exc:
            self._fail_task(task_id, exc, stage="storing")
            return
        except OSError as exc:
            self._fail_task(task_id, StorageError(f"落盘失败: {exc}"), stage="storing")
            return
        except Exception as exc:  # 线程入口：任何意外都要落 failed 并归还名额
            _logger.exception("落盘阶段未预期异常: taskId=%s", task_id)
            self._fail_task(
                task_id,
                VirtualStainingError(f"落盘阶段内部错误: {exc}"),
                stage="storing",
            )
            return

        with self._lock:
            record = self._store.load(task_id)
            record.storage_path = stored.storage_path
            record.md5 = stored.md5
            record.size_bytes = stored.size_bytes
            record.width = stored.width
            record.height = stored.height
            record.retain_until = stored.retain_until
            record.updated_at = _now()
            self._store.save(record)
            device = record.device or "cpu"

        if not has_slot:
            has_slot = self._scheduler.try_acquire(task_id, device)
        if not has_slot:
            self._enqueue_after_storage(task_id, device)
            return
        self._tile_task(task_id)

    def _enqueue_after_storage(self, task_id: str, device: str) -> None:
        with self._lock:
            record = self._store.load(task_id)
            position = self._scheduler.enqueue(task_id, device)
            record.queue_position = position
            record.set_status(
                "queued", _now(), note=f"进入 {device} 队列，第 {position} 位"
            )
            self._store.save(record)
        # 入队后补位一次：若刚才那一瞬间名额被释放，这里立刻顶上，避免「名额空着、任务卡在队里」
        woken = self._scheduler.acquire_from_queue(device)
        if woken is not None:
            self._start_woken(woken)

    def _resume_tiling(self, task_id: str) -> None:
        """名额已由调度器移交给本任务：把 queued 任务推进到 tiling。"""
        try:
            record = self._store.load(task_id)
        except TaskNotFoundError:
            # 记录已不存在（被清理）：归还名额并继续唤醒下一个，避免名额悬空
            woken = self._scheduler.release(task_id)
            if woken is not None:
                self._start_woken(woken)
            return
        if record.status != "queued":
            # 状态不符（例如已被其它路径终结）：归还名额，继续喂下一个
            _logger.warning(
                "被唤醒的任务状态异常，跳过: taskId=%s status=%s",
                task_id,
                record.status,
            )
            woken = self._scheduler.release(task_id)
            if woken is not None:
                self._start_woken(woken)
            return
        self._tile_task(task_id)

    def _tile_task(self, task_id: str) -> None:
        """前置：本任务已占住设备名额；执行切块并写 manifest，成功后置 ready。"""
        try:
            with self._lock:
                record = self._store.load(task_id)
                record.queue_position = None
                record.set_status("tiling", _now(), note="开始图片预处理与切割")
                self._store.save(record)
                width = int(record.width or 0)
                height = int(record.height or 0)
                tile_size = record.tile_size
                overlap = record.overlap
                level = record.pyramid_level
                storage_path = record.storage_path or ""
            # 慢操作（规划 + 逐块裁剪写盘）在锁外做
            plans = plan_tiles(width, height, tile_size, overlap, level)
            manifest = extract_tiles(
                task_id,
                storage_path,
                plans,
                self._store.task_dir(task_id),
                self._settings,
            )
            with self._lock:
                record = self._store.load(task_id)
                record.tiles_total = manifest.tiles_total
                record.tiles_skipped = manifest.tiles_skipped
                record.tiles_failed = manifest.tiles_failed
                note = (
                    f"切块完成：共 {manifest.tiles_total} 块，"
                    f"跳过背景 {manifest.tiles_skipped}，失败 {manifest.tiles_failed}"
                )
                record.set_status("ready", _now(), note=note)
                self._store.save(record)
        except VirtualStainingError as exc:
            self._fail_task(task_id, exc, stage="tiling")
            return
        except Exception as exc:  # 线程入口：任何意外都要落 failed 并归还名额
            _logger.exception("切块阶段未预期异常: taskId=%s", task_id)
            self._fail_task(
                task_id,
                VirtualStainingError(f"切块阶段内部错误: {exc}"),
                stage="tiling",
            )
            return
        # 切块完成 → ready：接着由本模块同进程直调下游渲染入口（§17.2）
        self._invoke_render(task_id)

    def _invoke_render(self, task_id: str) -> None:
        """切块完成后本模块自己触发渲染：ready → rendering → 同进程直调 render_tiles。

        注意事项:
            - 没注入 render_fn 时直接返回，任务停在 ready（单测与渲染模块未接入时的默认行为）。
            - 推进 rendering 由本方法自己调 start_rendering（顺手起 RENDER_TIMEOUT_MIN 超时定时器）。
            - 渲染侧按约定在 finally 里调 release_device；这里再兜一层——入口抛异常、或返回后仍是
              rendering（忘了回写），都由本方法代它回写终态，免得任务卡在 rendering 占着名额。
        """
        render_fn = self._render_fn
        if render_fn is None:
            return
        try:
            view = self.start_rendering(task_id)
        except (StateConflictError, TaskNotFoundError) as exc:
            # 状态不对或记录已被清理：不硬调下游，免得拿不到 manifest 与 device
            _logger.warning(
                "任务未能进入 rendering，跳过渲染入口: taskId=%s err=%s", task_id, exc
            )
            return
        with self._lock:
            record = self._store.load(task_id)
            tile_spec = TileSpec(
                tile_size=record.tile_size,
                overlap=record.overlap,
                pyramid_level=record.pyramid_level,
                channels=self._settings.tile_channels,
            )
            output_dir = self._store.task_dir(task_id) / _RENDER_OUTPUT_DIRNAME
        try:
            # 慢操作（分钟~小时级）：在锁外调，别把整台服务锁死
            result = render_fn(
                task_id=task_id,
                manifest_path=_MANIFEST_REL_PATH,
                device=view.get("device") or "cpu",
                tile_spec=tile_spec,
                output_dir=str(output_dir),
            )
        except Exception as exc:  # 线程入口：渲染入口任何异常都要落 failed 并归还名额
            _logger.exception("渲染入口抛出未预期异常: taskId=%s", task_id)
            self.release_device(
                task_id, succeeded=False, error={"message": f"渲染入口异常: {exc}"}
            )
            return
        with self._lock:
            still_rendering = self._store.load(task_id).status == "rendering"
        if still_rendering:
            succeeded, error = _read_render_result(result)
            _logger.warning(
                "渲染入口返回后未回写 release_device，按返回值兜底: taskId=%s succeeded=%s",
                task_id,
                succeeded,
            )
            self.release_device(task_id, succeeded=succeeded, error=error)

    def _dispatch_ready(self, task_id: str) -> None:
        """重启后把停在 ready 的任务重新派给渲染入口（名额已随重启清零，先抢名额）。"""
        if self._render_fn is None:
            return
        with self._lock:
            record = self._store.load(task_id)
            device = record.device or "cpu"
        if self._scheduler.try_acquire(task_id, device):
            thread = threading.Thread(
                target=self._invoke_render,
                args=(task_id,),
                name=f"task-render-{task_id[:8]}",
                daemon=True,
            )
            thread.start()
            return
        with self._lock:
            record = self._store.load(task_id)
            record.queue_position = self._scheduler.enqueue(task_id, device)
            record.set_status(
                "queued", _now(), note=f"重启恢复：等 {device} 名额，重新派发渲染"
            )
            self._store.save(record)

    def _fail_task(self, task_id: str, exc: VirtualStainingError, stage: str) -> None:
        """把任务置 failed（写 error），释放已占名额并唤醒同设备队首。"""
        now = _now()
        with self._lock:
            try:
                record: TaskRecord | None = self._store.load(task_id)
            except TaskNotFoundError:
                record = None
            if record is not None and record.status not in ("succeeded", "failed"):
                record.error = {
                    "code": int(exc.code),
                    "message": exc.message,
                    "retryable": exc.retryable,
                    "stage": stage,
                }
                record.queue_position = None
                if record.retain_until is None:
                    # 未走到落盘也要设保留期，否则清理器会永远跳过该失败任务
                    record.retain_until = now + timedelta(
                        days=self._settings.retain_days
                    )
                record.set_status(
                    "failed", now, note=f"{stage} 阶段失败: {exc.message}"
                )
                try:
                    self._store.save(record)
                except OSError:
                    _logger.exception("写失败状态时出错: taskId=%s", task_id)
        woken = self._scheduler.release(task_id)
        if woken is not None:
            self._start_woken(woken)

    def _recover(self) -> None:
        """启动恢复（设计文档 §13）：按上次落盘的状态把任务收敛到可继续推进的状态。"""
        now = _now()
        arms: list[tuple[str, float]] = []
        requeues: list[tuple[datetime, str, str]] = []
        woken: list[str] = []
        blocked: list[str] = []
        resumed: list[tuple[str, bool]] = []
        ready: list[str] = []
        with self._lock:
            for record in self._store.list_all():
                if record.status in ("storing", "tiling", "rendering"):
                    record.error = {
                        "code": int(ErrorCode.INTERNAL_ERROR),
                        "message": f"服务重启时任务处于 {record.status}，已被中断，可重新提交",
                        "retryable": True,
                        "stage": record.status,
                    }
                    record.queue_position = None
                    if record.retain_until is None:
                        record.retain_until = now + timedelta(
                            days=self._settings.retain_days
                        )
                    record.set_status("failed", now, note="服务重启中断")
                    self._store.save(record)
                elif (
                    record.status == "awaiting_choice"
                    and record.choice_deadline_at is not None
                ):
                    remaining = (record.choice_deadline_at - now).total_seconds()
                    if remaining > 0:
                        arms.append((record.task_id, remaining))
                    # 已到期的交给下面的 sweep_timeouts 统一处理
                elif record.status == "queued":
                    if record.device in ("gpu", "cpu"):
                        requeues.append(
                            (record.created_at, record.task_id, record.device)
                        )
                    else:
                        record.error = {
                            "code": int(ErrorCode.INTERNAL_ERROR),
                            "message": "排队记录缺少 device，无法恢复",
                            "retryable": False,
                            "stage": "queued",
                        }
                        if record.retain_until is None:
                            record.retain_until = now + timedelta(
                                days=self._settings.retain_days
                            )
                        record.set_status("failed", now, note="重启恢复：排队记录损坏")
                        self._store.save(record)
                elif record.status in ("awaiting_network", "awaiting_driver"):
                    # 启动时已按最新环境重检过：障碍还在就继续等，障碍没了就接着往下走
                    blocked.append(record.task_id)
                elif record.status == "ready":
                    # 切块已完成、还没进渲染就重启了：等下面重新派发（未注入 render_fn 时保持不动）
                    ready.append(record.task_id)
            # 排队任务按 createdAt 重新入队（FIFO），再尝试补进空闲名额
            for _, task_id, device in sorted(requeues, key=lambda item: item[0]):
                record = self._store.load(task_id)
                record.queue_position = self._scheduler.enqueue(task_id, device)
                self._store.save(record)
            for device in ("gpu", "cpu"):
                while True:
                    queued_id = self._scheduler.acquire_from_queue(device)
                    if queued_id is None:
                        break
                    woken.append(queued_id)
            # 被环境阻断过的任务：按刚检出的环境重判一次（_advance 内部会存盘）
            for task_id in blocked:
                _, has_slot = self._advance(self._store.load(task_id), now)
                if has_slot is not None:
                    resumed.append((task_id, has_slot))
        for task_id, delay in arms:
            self._arm_choice_timer(task_id, delay)
        for task_id in woken:
            self._start_woken(task_id)
        for task_id, has_slot in resumed:
            self._start_storage_thread(task_id, has_slot)
        for task_id in ready:
            self._dispatch_ready(task_id)
        # 上次进程里已经过期的选择：立即按超时自动排队（内部会启动落盘线程）
        self.sweep_timeouts(now)


def _validate_tile_spec(tile_size: int, overlap: int, pyramid_level: int) -> None:
    if isinstance(tile_size, bool) or not isinstance(tile_size, int) or tile_size <= 0:
        raise ValidationError(f"tileSize 必须是正整数，当前值: {tile_size!r}")
    if pyramid_level != 0:
        raise VirtualStainingError(
            f"本期只支持金字塔 level=0，收到 pyramidLevel={pyramid_level}",
            code=ErrorCode.UNSUPPORTED_PYRAMID_LEVEL,
        )
    min_overlap = (tile_size * 10 + 99) // 100
    max_overlap = (tile_size * 20) // 100
    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, int)
        or not (min_overlap <= overlap <= max_overlap)
    ):
        raise ValidationError(
            f"overlap 必须在 {min_overlap}~{max_overlap}（tileSize 的 10%~20%），当前值: {overlap!r}"
        )


def _normalize_render_error(error: dict | None) -> dict:
    payload = dict(error or {})
    try:
        code = int(payload.get("code", int(ErrorCode.INTERNAL_ERROR)))
    except (TypeError, ValueError):
        code = int(ErrorCode.INTERNAL_ERROR)
    return {
        "code": code,
        "message": str(payload.get("message") or "下游渲染失败"),
        "retryable": bool(payload.get("retryable", False)),
        "stage": "rendering",
    }


def _read_render_result(result: object) -> tuple[bool, dict | None]:
    """读渲染入口返回值里的 succeeded / error（兼容 dict 与带同名属性的对象）。"""
    if isinstance(result, dict):
        succeeded = result.get("succeeded")
        error = result.get("error")
    else:
        succeeded = getattr(result, "succeeded", None)
        error = getattr(result, "error", None)
    if error is None or isinstance(error, dict):
        return bool(succeeded), error
    return bool(succeeded), {"message": str(error)}


def _block_error(code: ErrorCode, message: str, stage: str) -> dict:
    """环境阻断写进 task.error 的结构（可重试：客户处理后「重新检测」即可恢复）。"""
    return {"code": int(code), "message": message, "retryable": True, "stage": stage}


def _gpu_slots_for(env: RuntimeEnvironment, settings: Settings) -> int:
    """GPU 名额 = 卡数 × 每卡并发；没有可用 GPU 时为 0。"""
    if not env.gpu.has_gpu:
        return 0
    return len(env.gpu.gpus) * settings.gpu_concurrent_limit


def _storing_note(device: str, degrade_reason: str | None) -> str:
    if degrade_reason == "user_choice":
        return "按配置强制 CPU 模式，开始落盘"
    if degrade_reason:
        return f"无可用 GPU（{degrade_reason}），自动降级 CPU，开始落盘"
    return "已占 GPU 名额，开始落盘"


def _now() -> datetime:
    return datetime.now(timezone.utc)
