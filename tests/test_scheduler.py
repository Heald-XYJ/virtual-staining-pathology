"""Scheduler 单元测试：decide 三态、名额上限、FIFO、release 移交、幂等。"""

from __future__ import annotations

import unittest

from backend.app.core.errors import ValidationError
from backend.app.services.scheduler import Scheduler


class DecideTests(unittest.TestCase):
    def test_decide_three_states(self):
        """无 GPU → switch_cpu；有空位 → run；占满 → queue。"""
        s = Scheduler(gpu_slots=1, cpu_slots=1)
        self.assertEqual(s.decide(has_gpu=False), "switch_cpu")
        self.assertEqual(s.decide(has_gpu=True), "run")
        self.assertTrue(s.try_acquire("t1", "gpu"))
        self.assertEqual(s.decide(has_gpu=True), "queue")

    def test_decide_requires_bool(self):
        s = Scheduler()
        with self.assertRaises(ValidationError):
            s.decide(1)  # type: ignore[arg-type]


class AcquireTests(unittest.TestCase):
    def test_slots_never_exceeded(self):
        """并发上限不被突破，且 gpu / cpu 名额互不影响。"""
        s = Scheduler(gpu_slots=2, cpu_slots=1)
        self.assertTrue(s.try_acquire("t1", "gpu"))
        self.assertTrue(s.try_acquire("t2", "gpu"))
        self.assertFalse(s.try_acquire("t3", "gpu"))
        self.assertTrue(s.try_acquire("t4", "cpu"))
        self.assertFalse(s.try_acquire("t5", "cpu"))

    def test_acquire_is_idempotent(self):
        s = Scheduler(gpu_slots=1, cpu_slots=1)
        self.assertTrue(s.try_acquire("t1", "gpu"))
        self.assertTrue(s.try_acquire("t1", "gpu"))
        self.assertEqual(s.snapshot().gpu_running, 1)

    def test_one_task_cannot_hold_two_devices(self):
        s = Scheduler(gpu_slots=1, cpu_slots=1)
        self.assertTrue(s.try_acquire("t1", "gpu"))
        self.assertFalse(s.try_acquire("t1", "cpu"))

    def test_invalid_device_rejected(self):
        s = Scheduler()
        with self.assertRaises(ValidationError):
            s.try_acquire("t1", "tpu")


class QueueTests(unittest.TestCase):
    def test_enqueue_fifo_positions(self):
        s = Scheduler(gpu_slots=1, cpu_slots=1)
        self.assertEqual(s.enqueue("t1", "gpu"), 1)
        self.assertEqual(s.enqueue("t2", "gpu"), 2)
        self.assertEqual(
            s.enqueue("t1", "gpu"), 1
        )  # 已在队列里 → 返回原位置，不重复入队
        self.assertEqual(s.queue_position("t2"), 2)
        self.assertIsNone(s.queue_position("t9"))
        self.assertEqual(s.snapshot().gpu_queued, 2)

    def test_gpu_and_cpu_queues_are_independent(self):
        s = Scheduler(gpu_slots=1, cpu_slots=1)
        s.enqueue("g1", "gpu")
        s.enqueue("c1", "cpu")
        self.assertEqual(s.snapshot().gpu_queued, 1)
        self.assertEqual(s.snapshot().cpu_queued, 1)
        self.assertEqual(s.queue_position("c1"), 1)

    def test_release_hands_slot_to_queue_head(self):
        s = Scheduler(gpu_slots=1, cpu_slots=1)
        self.assertTrue(s.try_acquire("t1", "gpu"))
        s.enqueue("t2", "gpu")
        s.enqueue("t3", "gpu")
        self.assertEqual(s.release("t1"), "t2")
        snap = s.snapshot()
        self.assertEqual(snap.gpu_running, 1)
        self.assertEqual(snap.gpu_queued, 1)
        self.assertIsNone(s.queue_position("t2"))
        self.assertEqual(s.queue_position("t3"), 1)
        # 名额已移交给 t2：它自己再 acquire 是幂等的
        self.assertTrue(s.try_acquire("t2", "gpu"))

    def test_release_without_queue_frees_slot(self):
        s = Scheduler(gpu_slots=1, cpu_slots=1)
        self.assertTrue(s.try_acquire("t1", "gpu"))
        self.assertIsNone(s.release("t1"))
        self.assertEqual(s.snapshot().gpu_running, 0)

    def test_release_is_idempotent(self):
        s = Scheduler(gpu_slots=1, cpu_slots=1)
        self.assertTrue(s.try_acquire("t1", "gpu"))
        self.assertIsNone(s.release("t1"))
        self.assertIsNone(s.release("t1"))

    def test_acquire_from_queue_fills_free_slot(self):
        s = Scheduler(gpu_slots=1, cpu_slots=1)
        s.enqueue("t1", "gpu")
        s.enqueue("t2", "gpu")
        self.assertEqual(s.acquire_from_queue("gpu"), "t1")
        self.assertIsNone(s.acquire_from_queue("gpu"))  # 名额已满
        self.assertEqual(s.queue_position("t2"), 1)
        self.assertEqual(s.snapshot().gpu_running, 1)

    def test_acquire_from_queue_when_empty(self):
        s = Scheduler(gpu_slots=1, cpu_slots=1)
        self.assertIsNone(s.acquire_from_queue("gpu"))


class SetGpuSlotsTests(unittest.TestCase):
    def test_set_gpu_slots_raises_limit_for_recheck(self):
        """驱动修好后重检：GPU 名额从 0 调到卡数×并发，之后才能放进新任务。"""
        s = Scheduler(gpu_slots=0, cpu_slots=1)
        self.assertEqual(s.decide(has_gpu=True), "queue")
        s.set_gpu_slots(2)
        self.assertEqual(s.snapshot().gpu_slots, 2)
        self.assertEqual(s.decide(has_gpu=True), "run")
        self.assertTrue(s.try_acquire("t1", "gpu"))
        self.assertTrue(s.try_acquire("t2", "gpu"))
        self.assertFalse(s.try_acquire("t3", "gpu"))

    def test_set_gpu_slots_validates(self):
        s = Scheduler()
        for bad in (-1, True, 1.5, "1"):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                s.set_gpu_slots(bad)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
