"""GPU / CPU 并发名额与 FIFO 队列（进程内，线程安全）。

示例:
    >>> from backend.app.services.scheduler import Scheduler
    >>> s = Scheduler(gpu_slots=1, cpu_slots=1)
    >>> s.decide(has_gpu=True)
    'run'
    >>> s.try_acquire("t1", "gpu")
    True
    >>> s.decide(has_gpu=True)
    'queue'

注意事项:
    - 单进程部署假设：名额和队列都在进程内存里，重启后由 TaskService 恢复（见设计文档 §13）。
    - 名额不变式：任意时刻 running <= slots（全部在锁内维护）。
    - 队列严格 FIFO，不读 priority（不插队 = 不饥饿）。
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

from backend.app.core.errors import ValidationError

_DEVICES: tuple[str, ...] = ("gpu", "cpu")


@dataclass(frozen=True)
class SchedulerSnapshot:
    """调度器只读快照，供 `/api/runtime/environment` 展示。"""

    gpu_slots: int
    gpu_running: int
    gpu_queued: int
    cpu_slots: int
    cpu_running: int
    cpu_queued: int


class Scheduler:
    """并发名额计数器 + 两条独立 FIFO 队列（gpu / cpu）。"""

    def __init__(self, gpu_slots: int = 1, cpu_slots: int = 1) -> None:
        if gpu_slots < 0 or cpu_slots < 0:
            raise ValidationError("并发上限不能为负数")
        self._lock = threading.Lock()
        self._slots: dict[str, int] = {"gpu": gpu_slots, "cpu": cpu_slots}
        # task_id -> device：当前占着名额的任务
        self._running: dict[str, str] = {}
        self._queues: dict[str, deque[str]] = {"gpu": deque(), "cpu": deque()}

    def decide(self, has_gpu: bool) -> str:
        """只看当前快照给调度决策，不占名额。

        返回:
            "run"（GPU 名额有空）| "queue"（有 GPU 但名额已满）| "switch_cpu"（没有可用 GPU）
        """
        if not isinstance(has_gpu, bool):
            raise ValidationError("has_gpu 必须是布尔值")
        with self._lock:
            if not has_gpu:
                return "switch_cpu"
            if self._running_count("gpu") < self._slots["gpu"]:
                return "run"
            return "queue"

    def try_acquire(self, task_id: str, device: str) -> bool:
        """原子占一个名额；对同一任务+同一设备幂等。

        参数:
            task_id: 任务 ID（非空字符串）。
            device: "gpu" | "cpu"。

        返回:
            True 占位成功（或该任务本来就占着）；False 名额已满。
        """
        _validate_task_device(task_id, device)
        with self._lock:
            held = self._running.get(task_id)
            if held == device:
                # 同一个任务重复占位视为成功，避免「落盘前占一次、落盘后再占一次」把自己挡在门外
                return True
            if held is not None:
                return False
            if self._running_count(device) >= self._slots[device]:
                return False
            self._running[task_id] = device
            return True

    def enqueue(self, task_id: str, device: str) -> int:
        """入 FIFO 队尾，返回 1 起的排队位置；已在队列里则返回现有位置。"""
        _validate_task_device(task_id, device)
        with self._lock:
            queue = self._queues[device]
            if task_id in queue:
                return queue.index(task_id) + 1
            queue.append(task_id)
            return len(queue)

    def release(self, task_id: str) -> str | None:
        """释放该任务占的名额，并把名额直接移交给该设备队列的队首。

        返回:
            被唤醒的 task_id（队列为空或该任务没占名额时返回 None）。重复调用安全。
        """
        if not isinstance(task_id, str) or not task_id:
            raise ValidationError("task_id 必须是非空字符串")
        with self._lock:
            device = self._running.pop(task_id, None)
            if device is None:
                return None
            queue = self._queues[device]
            if not queue:
                return None
            woken = queue.popleft()
            # 名额直接移交：先把名额给队首，调用方随后把该任务推进到 tiling
            self._running[woken] = device
            return woken

    def acquire_from_queue(self, device: str) -> str | None:
        """若该设备有空闲名额且队列非空：出队队首并直接占用名额。

        返回:
            被分配名额的 task_id；无名额或队列为空时返回 None。

        注意事项:
            用于「入队后补位」和「启动恢复」：避免出现名额空着、队里还压着任务的窗口。
        """
        if device not in _DEVICES:
            raise ValidationError(f"device 只能是 gpu/cpu，当前值: {device!r}")
        with self._lock:
            queue = self._queues[device]
            if not queue:
                return None
            if self._running_count(device) >= self._slots[device]:
                return None
            task_id = queue.popleft()
            # 出队即占位：调用方随后把该任务推进到 tiling
            self._running[task_id] = device
            return task_id

    def queue_position(self, task_id: str) -> int | None:
        """任务在队列里的 1 起位置；不在队列中返回 None。"""
        if not isinstance(task_id, str) or not task_id:
            raise ValidationError("task_id 必须是非空字符串")
        with self._lock:
            for queue in self._queues.values():
                if task_id in queue:
                    return queue.index(task_id) + 1
            return None

    def snapshot(self) -> SchedulerSnapshot:
        """当前名额与队列长度快照。"""
        with self._lock:
            return SchedulerSnapshot(
                gpu_slots=self._slots["gpu"],
                gpu_running=self._running_count("gpu"),
                gpu_queued=len(self._queues["gpu"]),
                cpu_slots=self._slots["cpu"],
                cpu_running=self._running_count("cpu"),
                cpu_queued=len(self._queues["cpu"]),
            )

    def set_gpu_slots(self, gpu_slots: int) -> None:
        """调整 GPU 名额上限（唯一用途：驱动修好后「重新检测」通过，把 0 调成 卡数×并发）。

        参数:
            gpu_slots: 新的 GPU 并发上限（非负整数）。

        注意事项:
            - 只改上限，不打断已在跑的任务；缩到低于当前在跑数时只是不再放新任务进来，
              等旧任务自然结束（正常路径是驱动修好后 0 → 卡数×并发）。
        """
        if (
            isinstance(gpu_slots, bool)
            or not isinstance(gpu_slots, int)
            or gpu_slots < 0
        ):
            raise ValidationError(f"gpu_slots 必须是非负整数，当前值: {gpu_slots!r}")
        with self._lock:
            self._slots["gpu"] = gpu_slots

    def _running_count(self, device: str) -> int:
        # 调用方已持锁，这里只做计数
        return sum(1 for d in self._running.values() if d == device)


def _validate_task_device(task_id: str, device: str) -> None:
    if not isinstance(task_id, str) or not task_id:
        raise ValidationError("task_id 必须是非空字符串")
    if device not in _DEVICES:
        raise ValidationError(f"device 只能是 gpu/cpu，当前值: {device!r}")
