"""TaskService 单元测试：受理三分支、选择幂等/冲突、超时自动排队、名额释放、重启恢复。"""

from __future__ import annotations

import hashlib
import tempfile
import unittest
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from backend.app.core.errors import (
    ArtifactError,
    ErrorCode,
    StateConflictError,
    TaskNotFoundError,
    ValidationError,
    VirtualStainingError,
)
from backend.app.schemas.tasks import SubmitTaskRequest
from backend.app.services.env_detect import GPU_ERROR_DRIVER, GPU_ERROR_NO_GPU
from backend.app.services.task_service import TaskService
from backend.app.services.task_store import TaskRecord, TaskStore
from tests.helpers import make_env, make_settings, wait_status, write_png


class ServiceTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.settings = make_settings(self.tmp)
        self.src = write_png(self.settings.upload_clean_dir / "a.png", size=(600, 520))
        self._src_seq = 0
        self.service = TaskService(self.settings, env=make_env(has_gpu=True))
        self.addCleanup(self.service.close)

    def _new_src(
        self, name: str | None = None, size: tuple[int, int] = (600, 520)
    ) -> Path:
        """造一份全新的 cleaned 源文件：落盘成功后它会被删（D-11），不能跨任务复用。"""
        self._src_seq += 1
        return write_png(
            self.settings.upload_clean_dir / (name or f"src_{self._src_seq}.png"),
            size=size,
        )

    def _submit(
        self, service: TaskService | None = None, src: Path | None = None, **kwargs
    ) -> dict:
        source = src if src is not None else self._new_src()
        fields = {"upload_id": "u1", "cleaned_path": str(source), "model_version": "v1"}
        fields.update(kwargs)
        return (service or self.service).submit_task(SubmitTaskRequest(**fields))


class SubmitTests(ServiceTestBase):
    def test_submit_run_when_gpu_free(self):
        """有空闲 GPU：立即返回 storing，后台落盘 → 切块 → ready。"""
        src = self._new_src("run.png")
        expected_md5 = hashlib.md5(src.read_bytes()).hexdigest()
        resp = self._submit(src=src)
        self.assertTrue(resp["available"])
        self.assertEqual(resp["decision"], "run")
        self.assertEqual(resp["device"], "gpu")
        self.assertEqual(resp["status"], "storing")
        self.assertIsNone(resp["degradeReason"])
        view = wait_status(self.service, resp["taskId"], {"ready", "failed"})
        self.assertEqual(view["status"], "ready")
        self.assertEqual((view["width"], view["height"]), (600, 520))
        self.assertEqual(view["md5"], expected_md5)
        self.assertFalse(src.exists())  # 落盘成功后 cleaned 文件已删（D-11）
        self.assertEqual(view["tiles"], {"total": 4, "skipped": 0, "failed": 0})
        self.assertEqual(
            view["tileSpec"], {"tileSize": 512, "overlap": 64, "pyramidLevel": 0}
        )
        self.assertEqual(
            [item["status"] for item in view["statusHistory"]],
            ["accepted", "storing", "tiling", "ready"],
        )
        manifest = self.service.get_tile_manifest(resp["taskId"])
        self.assertEqual(manifest.tiles_total, 4)
        # 占着 GPU 名额（直到下游释放）
        slots = self.service.get_environment()["slots"]
        self.assertEqual(slots["gpuRunning"], 1)
        self.assertEqual(slots["gpuSlots"], 1)

    def test_submit_queue_when_gpu_busy_then_choose_cpu(self):
        """无空闲 GPU：awaiting_choice，不占名额；客户选 switch_cpu 后走 CPU。"""
        first = self._submit()
        wait_status(self.service, first["taskId"], {"ready"})

        second = self._submit()
        self.assertFalse(second["available"])
        self.assertEqual(second["decision"], "queue")
        self.assertEqual(second["status"], "awaiting_choice")
        self.assertIsNone(second["device"])
        self.assertEqual(second["message"], "当前无空闲 GPU")
        self.assertEqual(
            [o["choice"] for o in second["options"]], ["queue", "switch_cpu"]
        )
        self.assertEqual(second["options"][0]["queuePosition"], 1)
        self.assertEqual(second["options"][1]["hint"], "CPU 模式速度较慢")
        self.assertIsNone(
            second["choiceDeadlineAt"]
        )  # choice_timeout_s=0：不自动转排队

        chosen = self.service.choose(second["taskId"], "switch_cpu")
        self.assertEqual(chosen["status"], "storing")
        self.assertEqual(chosen["device"], "cpu")
        self.assertEqual(chosen["degradeReason"], "user_choice")
        self.assertEqual(chosen["choice"], "switch_cpu")
        self.assertEqual(chosen["choiceSource"], "user")
        self.assertIsNone(chosen["choiceDeadlineAt"])

        view = wait_status(self.service, second["taskId"], {"ready", "failed"})
        self.assertEqual(view["status"], "ready")
        self.assertEqual(view["device"], "cpu")

    def test_model_version_defaults_when_omitted(self):
        """modelVersion 不传 → 用 MODEL_VERSION_DEFAULT 兜底（默认 v1），并回填进 task.json（D-10）。"""
        resp = self._submit(model_version=None)
        view = wait_status(self.service, resp["taskId"], {"ready", "failed"})
        self.assertEqual(view["status"], "ready")
        self.assertEqual(view["modelVersion"], "v1")

        settings = make_settings(
            self.tmp / "svc_mv_default", model_version_default="v9.9"
        )
        src = write_png(settings.upload_clean_dir / "a.png")
        service = TaskService(settings, env=make_env(has_gpu=True))
        self.addCleanup(service.close)
        resp2 = self._submit(service=service, src=src, model_version=None)
        view2 = wait_status(service, resp2["taskId"], {"ready", "failed"})
        self.assertEqual(view2["modelVersion"], "v9.9")

    def test_blank_model_version_rejected(self):
        with self.assertRaises(ValidationError):
            self._submit(model_version="   ")

    def test_cleaned_file_deleted_after_store_and_cannot_be_resubmitted(self):
        """同一 cleanedPath 提交两次：第一次落盘成功后文件被删，第二次 10002（D-11）。"""
        src = self._new_src("once.png")
        first = self._submit(src=src)
        wait_status(self.service, first["taskId"], {"ready"})
        self.assertFalse(src.exists())
        with self.assertRaises(ArtifactError) as ctx:
            self._submit(src=src)
        self.assertEqual(ctx.exception.code, ErrorCode.CLEANED_PATH_INVALID)

    def test_validation_errors_at_submit(self):
        with self.assertRaises(ValidationError):
            self._submit(upload_id="  ")
        with self.assertRaises(ValidationError):
            self._submit(tile_size=0)
        with self.assertRaises(ValidationError):
            self._submit(overlap=51)
        with self.assertRaises(VirtualStainingError) as ctx:
            self._submit(pyramid_level=1)
        self.assertEqual(ctx.exception.code, ErrorCode.UNSUPPORTED_PYRAMID_LEVEL)
        outside = write_png(self.tmp / "outside.png")
        with self.assertRaises(ArtifactError) as ctx2:
            self._submit(cleaned_path=str(outside))
        self.assertEqual(ctx2.exception.code, ErrorCode.CLEANED_PATH_INVALID)


class ChoiceTests(ServiceTestBase):
    def test_choose_queue_then_wake_on_release(self):
        """排队：落盘后进 GPU 队列；前一个任务释放名额时自动唤醒并切块。"""
        first = self._submit()
        wait_status(self.service, first["taskId"], {"ready"})
        second = self._submit()

        self.service.choose(second["taskId"], "queue")
        queued = wait_status(
            self.service, second["taskId"], {"queued", "ready", "failed"}
        )
        self.assertEqual(queued["status"], "queued")
        self.assertEqual(queued["queuePosition"], 1)
        self.assertEqual(queued["device"], "gpu")
        # 排队中还没有 manifest
        with self.assertRaises(StateConflictError):
            self.service.get_tile_manifest(second["taskId"])

        rendering = self.service.start_rendering(first["taskId"])
        self.assertEqual(rendering["status"], "rendering")
        done = self.service.release_device(first["taskId"], succeeded=True)
        self.assertEqual(done["status"], "succeeded")

        woken = wait_status(self.service, second["taskId"], {"ready", "failed"})
        self.assertEqual(woken["status"], "ready")
        self.assertIsNone(woken["queuePosition"])
        self.assertEqual(self.service.get_environment()["slots"]["gpuQueued"], 0)

        # 重复回写终态是幂等的（不再报错、不再重复释放）
        self.assertEqual(
            self.service.release_device(first["taskId"], succeeded=True)["status"],
            "succeeded",
        )

    def test_choose_is_idempotent_and_conflicts(self):
        first = self._submit()
        wait_status(self.service, first["taskId"], {"ready"})
        second = self._submit()

        v1 = self.service.choose(second["taskId"], "queue")
        # 等后台落盘完成再断言，避免测试结束时临时目录仍有线程在写
        queued = wait_status(
            self.service, second["taskId"], {"queued", "ready", "failed"}
        )
        self.assertEqual(queued["status"], "queued")
        v2 = self.service.choose(second["taskId"], "queue")
        self.assertEqual(v1["choice"], "queue")
        self.assertEqual(v2["choice"], "queue")
        self.assertEqual(v1["taskId"], v2["taskId"])

        with self.assertRaises(StateConflictError) as ctx:
            self.service.choose(second["taskId"], "switch_cpu")
        self.assertEqual(ctx.exception.code, ErrorCode.STATE_CONFLICT)
        self.assertEqual(ctx.exception.http_status, 409)

    def test_choose_invalid_choice_and_missing_task(self):
        with self.assertRaises(VirtualStainingError) as ctx:
            self.service.choose(str(uuid.uuid4()), "gpu")
        self.assertEqual(ctx.exception.code, ErrorCode.CHOICE_INVALID)
        with self.assertRaises(TaskNotFoundError):
            self.service.choose(str(uuid.uuid4()), "queue")

    def test_release_device_requires_rendering(self):
        first = self._submit()
        wait_status(self.service, first["taskId"], {"ready"})
        with self.assertRaises(StateConflictError):
            self.service.release_device(first["taskId"], succeeded=True)
        self.service.start_rendering(first["taskId"])
        # start_rendering 幂等
        self.assertEqual(
            self.service.start_rendering(first["taskId"])["status"], "rendering"
        )
        failed = self.service.release_device(
            first["taskId"],
            succeeded=False,
            error={"code": 90001, "message": "显存不足", "retryable": True},
        )
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["error"]["code"], 90001)
        self.assertEqual(failed["error"]["message"], "显存不足")
        self.assertEqual(failed["error"]["stage"], "rendering")
        self.assertEqual(self.service.get_environment()["slots"]["gpuRunning"], 0)


class TimeoutTests(ServiceTestBase):
    def _make_service(self, name: str, **overrides) -> tuple[TaskService, Path]:
        """返回 (service, upload_clean_dir)：源文件每次现造（落盘成功后会被删，D-11）。"""
        sub = self.tmp / name
        settings = make_settings(sub, **overrides)
        service = TaskService(settings, env=make_env(has_gpu=True))
        self.addCleanup(service.close)
        return service, settings.upload_clean_dir

    def test_sweep_timeouts_auto_queues(self):
        service, clean_dir = self._make_service("svc_timeout", choice_timeout_s=60)
        first = self._submit(
            service=service, src=write_png(clean_dir / "b1.png", size=(600, 520))
        )
        wait_status(service, first["taskId"], {"ready"})

        second = self._submit(
            service=service, src=write_png(clean_dir / "b2.png", size=(600, 520))
        )
        self.assertEqual(second["status"], "awaiting_choice")
        self.assertIsNotNone(second["choiceDeadlineAt"])
        deadline = datetime.fromisoformat(second["choiceDeadlineAt"])

        # 未到期：不推进
        self.assertEqual(service.sweep_timeouts(deadline - timedelta(seconds=1)), [])
        self.assertEqual(
            service.get_task(second["taskId"])["status"], "awaiting_choice"
        )

        # 到期：自动按 queue 推进
        self.assertEqual(service.sweep_timeouts(deadline), [second["taskId"]])
        view = wait_status(service, second["taskId"], {"queued", "ready", "failed"})
        self.assertEqual(view["status"], "queued")
        self.assertEqual(view["choice"], "queue")
        self.assertEqual(view["choiceSource"], "timeout")
        self.assertEqual(view["device"], "gpu")

        # 超时自动排队后：提交 queue 幂等，提交 switch_cpu 冲突
        self.assertEqual(service.choose(second["taskId"], "queue")["choice"], "queue")
        with self.assertRaises(StateConflictError):
            service.choose(second["taskId"], "switch_cpu")

        # 扫描是幂等的：同一时间再扫一次不会重复推进
        self.assertEqual(service.sweep_timeouts(deadline), [])

    def test_sweep_timeouts_rejects_naive_datetime(self):
        with self.assertRaises(ValidationError):
            self.service.sweep_timeouts(datetime(2026, 1, 1))


class RenderTimeoutTests(ServiceTestBase):
    """渲染超时自动回收（RENDER_TIMEOUT_MIN）：判 failed(10008)、释放名额、唤醒队首。"""

    def _make_service(self, name: str, **overrides) -> tuple[TaskService, Path]:
        sub = self.tmp / name
        settings = make_settings(sub, **overrides)
        service = TaskService(settings, env=make_env(has_gpu=True))
        self.addCleanup(service.close)
        return service, settings.upload_clean_dir

    def test_start_rendering_records_start_time_and_arms_timer(self):
        first = self._submit()
        wait_status(self.service, first["taskId"], {"ready"})
        self.assertIsNone(self.service.get_task(first["taskId"])["renderStartedAt"])
        with mock.patch.object(self.service, "_arm_render_timer") as arm:
            rendering = self.service.start_rendering(first["taskId"])
        self.assertEqual(rendering["status"], "rendering")
        self.assertIsNotNone(rendering["renderStartedAt"])
        arm.assert_called_once_with(first["taskId"], 120 * 60)

    def test_release_device_cancels_render_timer(self):
        first = self._submit()
        wait_status(self.service, first["taskId"], {"ready"})
        self.service.start_rendering(first["taskId"])
        with mock.patch.object(self.service, "_cancel_timer") as cancel:
            done = self.service.release_device(first["taskId"], succeeded=True)
        self.assertEqual(done["status"], "succeeded")
        cancel.assert_called_once_with(first["taskId"])

    def test_render_timeout_fails_task_and_wakes_queue_head(self):
        first = self._submit()
        wait_status(self.service, first["taskId"], {"ready"})
        second = self._submit()
        self.service.choose(second["taskId"], "queue")
        queued = wait_status(
            self.service, second["taskId"], {"queued", "ready", "failed"}
        )
        self.assertEqual(queued["status"], "queued")

        self.service.start_rendering(first["taskId"])
        # 未到 120 分钟：不回收
        before = datetime.now(timezone.utc) + timedelta(minutes=119)
        self.assertEqual(self.service.sweep_render_timeouts(before), [])
        self.assertEqual(self.service.get_task(first["taskId"])["status"], "rendering")

        # 到点：判 failed(10008) → 名额释放 → 队首被唤醒切块
        after = datetime.now(timezone.utc) + timedelta(minutes=121)
        self.assertEqual(self.service.sweep_render_timeouts(after), [first["taskId"]])
        view = self.service.get_task(first["taskId"])
        self.assertEqual(view["status"], "failed")
        self.assertEqual(view["error"]["code"], int(ErrorCode.RENDER_TIMEOUT))
        self.assertTrue(view["error"]["retryable"])
        self.assertEqual(view["error"]["stage"], "rendering")
        self.assertEqual(self.service.get_environment()["slots"]["gpuQueued"], 0)

        woken = wait_status(self.service, second["taskId"], {"ready", "failed"})
        self.assertEqual(woken["status"], "ready")

        # 幂等：再扫不重复回收；迟到的 release_device 直接返回当前视图（仍是 failed）
        self.assertEqual(
            self.service.sweep_render_timeouts(after + timedelta(minutes=80)), []
        )
        self.assertEqual(
            self.service.release_device(first["taskId"], succeeded=True)["status"],
            "failed",
        )

    def test_render_timeout_releases_device_when_queue_empty(self):
        first = self._submit()
        wait_status(self.service, first["taskId"], {"ready"})
        self.assertEqual(self.service.get_environment()["slots"]["gpuRunning"], 1)
        self.service.start_rendering(first["taskId"])
        self.assertEqual(
            self.service.sweep_render_timeouts(
                datetime.now(timezone.utc) + timedelta(minutes=121)
            ),
            [first["taskId"]],
        )
        self.assertEqual(self.service.get_environment()["slots"]["gpuRunning"], 0)

    def test_render_timeout_disabled_when_zero(self):
        service, clean_dir = self._make_service(
            "svc_no_render_timeout", render_timeout_min=0
        )
        first = self._submit(service=service, src=write_png(clean_dir / "a.png"))
        wait_status(service, first["taskId"], {"ready"})
        service.start_rendering(first["taskId"])
        self.assertEqual(
            service.sweep_render_timeouts(
                datetime.now(timezone.utc) + timedelta(days=30)
            ),
            [],
        )
        self.assertEqual(service.get_task(first["taskId"])["status"], "rendering")

    def test_sweep_render_timeouts_rejects_naive_datetime(self):
        with self.assertRaises(ValidationError):
            self.service.sweep_render_timeouts(datetime(2026, 1, 1))


class RenderDispatchTests(ServiceTestBase):
    """切块完成 → TaskService 同进程直调渲染入口 render_tiles（§17.2 已确认）。"""

    def _service_with_render(
        self, name: str, render_fn, **overrides
    ) -> tuple[TaskService, Path]:
        settings = make_settings(self.tmp / name, **overrides)
        service = TaskService(settings, env=make_env(has_gpu=True), render_fn=render_fn)
        self.addCleanup(service.close)
        return service, settings.upload_clean_dir

    def test_render_entry_invoked_after_tiling_with_contract_args(self):
        """切块完成即自动调 render_tiles：清单相对路径、device、tileSpec、输出目录按约定传。"""
        calls: list[dict] = []
        holder: dict = {}

        def render_fn(**kwargs):
            calls.append(kwargs)
            # 模拟渲染侧在 finally 里回写终态
            holder["service"].release_device(kwargs["task_id"], succeeded=True)
            return {"succeeded": True, "status": "succeeded", "renderedTilePaths": []}

        service, clean_dir = self._service_with_render("svc_render_ok", render_fn)
        holder["service"] = service
        resp = self._submit(service=service, src=write_png(clean_dir / "a.png"))
        view = wait_status(service, resp["taskId"], {"succeeded", "failed"})
        self.assertEqual(view["status"], "succeeded")
        self.assertEqual(len(calls), 1)
        call = calls[0]
        self.assertEqual(call["task_id"], resp["taskId"])
        self.assertEqual(call["manifest_path"], "tiles/manifest.json")
        self.assertEqual(call["device"], "gpu")
        self.assertEqual(call["tile_spec"].tile_size, 512)
        self.assertEqual(call["tile_spec"].overlap, 64)
        self.assertEqual(call["tile_spec"].channels, 1)
        out_dir = Path(call["output_dir"])
        self.assertEqual(out_dir.name, "rendered")
        self.assertEqual(out_dir.parent.name, resp["taskId"])
        self.assertTrue(out_dir.parent.is_dir())
        # 进了渲染就有 renderStartedAt；正常回写后名额放开
        self.assertIsNotNone(view["renderStartedAt"])
        self.assertEqual(service.get_environment()["slots"]["gpuRunning"], 0)

    def test_render_entry_exception_marks_failed_and_releases_slot(self):
        """渲染入口抛异常（没来得及回写）：本模块兜底判 failed(stage=rendering) 并归还名额。"""

        def boom(**kwargs):
            raise RuntimeError("显卡炸了")

        service, clean_dir = self._service_with_render("svc_render_boom", boom)
        resp = self._submit(service=service, src=write_png(clean_dir / "a.png"))
        view = wait_status(service, resp["taskId"], {"succeeded", "failed"})
        self.assertEqual(view["status"], "failed")
        self.assertEqual(view["error"]["stage"], "rendering")
        self.assertIn("渲染入口异常", view["error"]["message"])
        self.assertEqual(service.get_environment()["slots"]["gpuRunning"], 0)

    def test_render_entry_forgetting_release_device_falls_back_to_result(self):
        """渲染入口返回了但忘了调 release_device：按返回值兜底回写（dict 与对象两种形态都认）。"""

        class _Result:
            succeeded = True
            error = None

        cases = [
            ({"succeeded": True}, "succeeded", None),
            (
                {"succeeded": False, "error": {"message": "显存不足"}},
                "failed",
                "显存不足",
            ),
            (_Result(), "succeeded", None),
        ]
        for idx, (result, expected, message) in enumerate(cases):
            with self.subTest(expected=expected, message=message):

                def render_fn(_result=result, **kwargs):
                    return _result

                service, clean_dir = self._service_with_render(
                    f"svc_render_fallback_{idx}", render_fn
                )
                resp = self._submit(
                    service=service, src=write_png(clean_dir / f"a{idx}.png")
                )
                view = wait_status(service, resp["taskId"], {"succeeded", "failed"})
                self.assertEqual(view["status"], expected)
                if message is not None:
                    self.assertEqual(view["error"]["message"], message)
                self.assertEqual(service.get_environment()["slots"]["gpuRunning"], 0)

    def test_without_render_fn_task_stops_at_ready(self):
        """没注入 render_fn：切块完成停在 ready，不自动进渲染（保持原行为，由外部调 start_rendering）。"""
        first = self._submit()
        view = wait_status(self.service, first["taskId"], {"ready", "failed"})
        self.assertEqual(view["status"], "ready")
        self.assertIsNone(view["renderStartedAt"])

    def test_ready_task_is_redispatched_to_render_after_restart(self):
        """重启时停在 ready（切块完了、还没进渲染）：注入 render_fn 后自动重新派发。"""
        first = self._submit()
        self.assertEqual(
            wait_status(self.service, first["taskId"], {"ready", "failed"})["status"],
            "ready",
        )
        self.service.close()

        holder: dict = {}

        def render_fn(**kwargs):
            holder["service"].release_device(kwargs["task_id"], succeeded=True)
            return {"succeeded": True}

        restarted = TaskService(
            self.settings, env=make_env(has_gpu=True), render_fn=render_fn
        )
        self.addCleanup(restarted.close)
        holder["service"] = restarted
        done = wait_status(restarted, first["taskId"], {"succeeded", "failed"})
        self.assertEqual(done["status"], "succeeded")


class FailureAndEnvTests(ServiceTestBase):
    def test_storage_failure_releases_slot_without_leak(self):
        broken = self.settings.upload_clean_dir / "broken.png"
        broken.write_bytes(b"not an image")
        resp = self._submit(cleaned_path=str(broken))
        view = wait_status(self.service, resp["taskId"], {"ready", "failed"})
        self.assertEqual(view["status"], "failed")
        self.assertEqual(view["error"]["code"], int(ErrorCode.IMAGE_UNREADABLE))
        self.assertEqual(view["error"]["stage"], "storing")
        self.assertIsNotNone(view["retainUntil"])
        self.assertEqual(self.service.get_environment()["slots"]["gpuRunning"], 0)

        # 名额没泄漏：下一单仍能直接跑
        again = self._submit()
        self.assertEqual(again["decision"], "run")
        wait_status(self.service, again["taskId"], {"ready"})

    def test_md5_mismatch_fails_task(self):
        resp = self._submit(md5="0" * 32)
        view = wait_status(self.service, resp["taskId"], {"ready", "failed"})
        self.assertEqual(view["status"], "failed")
        self.assertEqual(view["error"]["code"], int(ErrorCode.MD5_MISMATCH))
        self.assertTrue(view["error"]["retryable"])
        self.assertEqual(self.service.get_environment()["slots"]["gpuRunning"], 0)

    def test_no_gpu_auto_degrades_to_cpu(self):
        """没有 GPU（未装 nvidia-smi / 一张卡都没报）：不弹选择，自动降级 CPU。"""
        for index, error_kind in enumerate((GPU_ERROR_NO_GPU, None)):
            with self.subTest(error_kind=error_kind):
                sub = self.tmp / f"svc_nogpu_{index}"
                settings = make_settings(sub)
                src = write_png(settings.upload_clean_dir / "a.png")
                service = TaskService(
                    settings, env=make_env(has_gpu=False, error_kind=error_kind)
                )
                self.addCleanup(service.close)
                resp = self._submit(service=service, src=src)
                self.assertEqual(resp["decision"], "switch_cpu")
                self.assertEqual(resp["device"], "cpu")
                self.assertEqual(resp["degradeReason"], "no_gpu")
                self.assertFalse(resp["available"])
                self.assertIn("CPU", resp["notice"])
                view = wait_status(service, resp["taskId"], {"ready", "failed"})
                self.assertEqual(view["status"], "ready")
                self.assertEqual(view["device"], "cpu")
                self.assertEqual(service.get_environment()["slots"]["gpuSlots"], 0)

    def test_driver_error_blocks_and_switch_cpu_degrades(self):
        """有卡但驱动异常：awaiting_driver，不占名额不落盘；选「降级使用 CPU」后走 CPU 链路。"""
        settings = make_settings(self.tmp / "svc_driver")
        src = write_png(settings.upload_clean_dir / "a.png")
        env = make_env(
            has_gpu=False,
            detect_error="nvidia-smi 查询超时",
            error_kind=GPU_ERROR_DRIVER,
        )
        service = TaskService(settings, env=env)
        self.addCleanup(service.close)

        resp = self._submit(service=service, src=src)
        self.assertEqual(resp["status"], "awaiting_driver")
        self.assertEqual(resp["decision"], "blocked")
        self.assertFalse(resp["available"])
        self.assertIsNone(resp["device"])
        self.assertIsNone(resp["choiceDeadlineAt"])
        self.assertEqual(
            [o["choice"] for o in resp["options"]], ["repair_driver", "switch_cpu"]
        )
        self.assertEqual(resp["options"][0]["label"], "修复驱动后使用 GPU")
        self.assertEqual(resp["options"][1]["label"], "降级使用 CPU")
        self.assertEqual(resp["options"][1]["hint"], "CPU 模式速度较慢")
        self.assertEqual(resp["message"], "检测到 GPU 但驱动异常：nvidia-smi 查询超时")
        view = service.get_task(resp["taskId"])
        self.assertEqual(view["error"]["code"], int(ErrorCode.GPU_DRIVER_ERROR))
        self.assertEqual(view["error"]["message"], "nvidia-smi 查询超时")
        self.assertTrue(view["error"]["retryable"])
        self.assertEqual(view["error"]["stage"], "gpu")
        # 阻断期：不占名额、不落盘
        slots = service.get_environment()["slots"]
        self.assertEqual(
            (slots["gpuSlots"], slots["gpuRunning"], slots["gpuQueued"]), (0, 0, 0)
        )
        self.assertFalse((settings.storage_root / resp["taskId"] / "slide").exists())

        # 状态不匹配的 choice → 409（文案列出该状态允许的取值）
        with self.assertRaises(StateConflictError) as ctx:
            service.choose(resp["taskId"], "queue")
        self.assertEqual(ctx.exception.code, ErrorCode.STATE_CONFLICT)
        self.assertIn("repair_driver", ctx.exception.message)
        self.assertIn("switch_cpu", ctx.exception.message)

        # 选「降级使用 CPU」：走原 CPU 链路，阻断 error 清空
        chosen = service.choose(resp["taskId"], "switch_cpu")
        self.assertEqual(chosen["status"], "storing")
        self.assertEqual(chosen["device"], "cpu")
        self.assertEqual(chosen["degradeReason"], "user_choice")
        self.assertEqual(chosen["choice"], "switch_cpu")
        self.assertIsNone(chosen["error"])
        done = wait_status(service, resp["taskId"], {"ready", "failed"})
        self.assertEqual(done["status"], "ready")
        self.assertEqual(done["device"], "cpu")

    def test_device_policy_cpu_forces_cpu(self):
        sub = self.tmp / "svc_policy"
        settings = make_settings(sub, device_policy="cpu")
        src = write_png(settings.upload_clean_dir / "a.png")
        service = TaskService(settings, env=make_env(has_gpu=True))
        self.addCleanup(service.close)
        resp = self._submit(service=service, src=src)
        self.assertEqual(resp["decision"], "switch_cpu")
        self.assertEqual(resp["device"], "cpu")
        self.assertEqual(resp["degradeReason"], "user_choice")
        wait_status(service, resp["taskId"], {"ready"})

    def test_environment_detected_once(self):
        fake_env = make_env(has_gpu=True)
        sub = self.tmp / "svc_env"
        settings = make_settings(sub)
        with mock.patch(
            "backend.app.services.task_service.detect_runtime_environment",
            return_value=fake_env,
        ) as detector:
            service = TaskService(settings)
            self.addCleanup(service.close)
            self.assertEqual(detector.call_count, 1)
            env_view = service.get_environment()
            service.get_environment()
            self.assertEqual(detector.call_count, 1)  # 检测只做一次，不再触发
        self.assertTrue(env_view["gpu"]["hasGpu"])
        self.assertEqual(env_view["slots"]["gpuSlots"], 1)
        self.assertEqual(env_view["slots"]["cpuSlots"], 1)
        self.assertIn("checkedAt", env_view)

    def test_close_rejects_new_submissions(self):
        self.service.close()
        with self.assertRaises(StateConflictError) as ctx:
            self._submit()
        self.assertEqual(ctx.exception.code, ErrorCode.STATE_CONFLICT)

    def test_unknown_and_malformed_task_id(self):
        with self.assertRaises(TaskNotFoundError):
            self.service.get_task(str(uuid.uuid4()))
        with self.assertRaises(ValidationError):
            self.service.get_task("not-a-uuid")


class DriverRecheckTests(ServiceTestBase):
    """§14-7：有卡但驱动异常 → awaiting_driver，客户可「修复驱动后重新检测」或「降级使用 CPU」。"""

    def _blocked_task(self, name: str) -> tuple[TaskService, Path, str]:
        settings = make_settings(self.tmp / name)
        src = write_png(settings.upload_clean_dir / "a.png")
        env = make_env(
            has_gpu=False,
            detect_error="NVIDIA-SMI has failed",
            error_kind=GPU_ERROR_DRIVER,
        )
        service = TaskService(settings, env=env)
        self.addCleanup(service.close)
        resp = self._submit(service=service, src=src)
        self.assertEqual(resp["status"], "awaiting_driver")
        self.assertFalse((settings.storage_root / resp["taskId"] / "slide").exists())
        self.assertEqual(service.get_environment()["slots"]["gpuRunning"], 0)
        return service, settings, resp["taskId"]

    def test_repair_driver_recheck_success_runs_on_gpu(self):
        """重检通过：原任务原地继续（不新建任务），GPU 名额 0 → 卡数×并发。"""
        service, _settings, task_id = self._blocked_task("svc_repair_ok")
        fresh = make_env(has_gpu=True, checked_at="2026-01-02T00:00:00+00:00")
        with mock.patch(
            "backend.app.services.task_service.detect_runtime_environment",
            return_value=fresh,
        ) as detector:
            view = service.choose(task_id, "repair_driver")
        self.assertEqual(detector.call_count, 1)
        self.assertEqual(view["taskId"], task_id)
        self.assertEqual(view["status"], "storing")
        self.assertEqual(view["device"], "gpu")
        self.assertEqual(view["choice"], "repair_driver")
        self.assertEqual(view["choiceSource"], "user")
        self.assertIsNone(view["error"])
        env_view = service.get_environment()
        self.assertEqual(env_view["checkedAt"], "2026-01-02T00:00:00+00:00")
        self.assertTrue(env_view["gpu"]["hasGpu"])
        self.assertEqual(env_view["slots"]["gpuSlots"], 1)
        done = wait_status(service, task_id, {"ready", "failed"})
        self.assertEqual(done["status"], "ready")
        self.assertEqual(done["device"], "gpu")
        self.assertEqual(service.get_environment()["slots"]["gpuRunning"], 1)

    def test_repair_driver_still_failing_stays_blocked_and_can_retry(self):
        service, settings, task_id = self._blocked_task("svc_repair_bad")
        still = make_env(
            has_gpu=False,
            detect_error="NVIDIA-SMI has failed because it could not communicate with the driver.",
            error_kind=GPU_ERROR_DRIVER,
        )
        with mock.patch(
            "backend.app.services.task_service.detect_runtime_environment",
            return_value=still,
        ) as det:
            view = service.choose(task_id, "repair_driver")
            again = service.choose(task_id, "repair_driver")
        self.assertEqual(det.call_count, 2)  # 每点一次「修复驱动」都重跑一次检测
        self.assertEqual(view["status"], "awaiting_driver")
        self.assertEqual(again["status"], "awaiting_driver")
        self.assertEqual(view["error"]["code"], int(ErrorCode.GPU_DRIVER_ERROR))
        self.assertIn("could not communicate", view["error"]["message"])
        self.assertFalse((settings.storage_root / task_id / "slide").exists())

        # 修不好也能改选「降级使用 CPU」，走原 CPU 链路
        chosen = service.choose(task_id, "switch_cpu")
        self.assertEqual(chosen["status"], "storing")
        self.assertEqual(chosen["device"], "cpu")
        self.assertEqual(chosen["degradeReason"], "user_choice")
        self.assertIsNone(chosen["error"])
        done = wait_status(service, task_id, {"ready", "failed"})
        self.assertEqual(done["status"], "ready")
        self.assertEqual(done["device"], "cpu")


class NetworkBlockTests(ServiceTestBase):
    """§14-6：网络检测失败 → awaiting_network 阻断（不占名额、不落盘、不设超时），等客户点「重新检测」。"""

    _DETAIL = "连接 example.com:443 失败: timed out"

    def _blocked_task(self, name: str, **overrides) -> tuple[TaskService, Path, str]:
        settings = make_settings(self.tmp / name, **overrides)
        src = write_png(settings.upload_clean_dir / "n.png")
        env = make_env(has_gpu=True, network_ok=False, network_detail=self._DETAIL)
        service = TaskService(settings, env=env)
        self.addCleanup(service.close)
        resp = self._submit(service=service, src=src)
        self.assertEqual(resp["status"], "awaiting_network")
        return service, settings, resp["taskId"]

    def test_network_failure_blocks_task_without_slot_or_storage(self):
        settings = make_settings(self.tmp / "svc_net_block")
        src = write_png(settings.upload_clean_dir / "n.png")
        env = make_env(has_gpu=True, network_ok=False, network_detail=self._DETAIL)
        service = TaskService(settings, env=env)
        self.addCleanup(service.close)

        resp = self._submit(service=service, src=src)
        self.assertEqual(resp["status"], "awaiting_network")
        self.assertEqual(resp["decision"], "blocked")
        self.assertFalse(resp["available"])
        self.assertIsNone(resp["device"])
        self.assertIsNone(resp["choiceDeadlineAt"])
        self.assertEqual(resp["message"], f"网络检测失败，任务已阻断：{self._DETAIL}")
        self.assertEqual(resp["options"], [{"choice": "recheck", "label": "重新检测"}])
        view = service.get_task(resp["taskId"])
        self.assertEqual(view["error"]["code"], int(ErrorCode.NETWORK_UNAVAILABLE))
        self.assertEqual(view["error"]["message"], self._DETAIL)
        self.assertTrue(view["error"]["retryable"])
        self.assertEqual(view["error"]["stage"], "network")
        # 阻断期：不占名额、不落盘
        slots = service.get_environment()["slots"]
        self.assertEqual(
            (slots["gpuSlots"], slots["gpuRunning"], slots["gpuQueued"]), (1, 0, 0)
        )
        self.assertFalse((settings.storage_root / resp["taskId"] / "slide").exists())

        # 不设超时：时间过去很久也不会自己往下走
        later = datetime.now(timezone.utc) + timedelta(hours=1)
        self.assertEqual(service.sweep_timeouts(later), [])
        self.assertEqual(service.get_task(resp["taskId"])["status"], "awaiting_network")

        # choice 合法但与状态不匹配 → 409（文案列出该状态允许的取值）；不在四个取值内 → 10006
        for wrong in ("queue", "switch_cpu"):
            with self.subTest(wrong=wrong):
                with self.assertRaises(StateConflictError) as ctx:
                    service.choose(resp["taskId"], wrong)
                self.assertEqual(ctx.exception.http_status, 409)
                self.assertIn("recheck", ctx.exception.message)
        with self.assertRaises(VirtualStainingError) as ctx2:
            service.choose(resp["taskId"], "degrade_cpu")
        self.assertEqual(ctx2.exception.code, ErrorCode.CHOICE_INVALID)
        self.assertEqual(ctx2.exception.http_status, 400)

    def test_recheck_passes_and_continues_same_task(self):
        service, _settings, task_id = self._blocked_task("svc_net_recheck_ok")
        fresh = make_env(has_gpu=True, checked_at="2026-01-02T00:00:00+00:00")
        with mock.patch(
            "backend.app.services.task_service.detect_runtime_environment",
            return_value=fresh,
        ) as detector:
            view = service.choose(task_id, "recheck")
        self.assertEqual(detector.call_count, 1)
        self.assertEqual(view["taskId"], task_id)  # 不新建任务
        self.assertEqual(view["status"], "storing")
        self.assertEqual(view["device"], "gpu")
        self.assertEqual(view["choice"], "recheck")
        self.assertEqual(view["choiceSource"], "user")
        self.assertIsNone(view["error"])
        env_view = service.get_environment()
        self.assertEqual(env_view["checkedAt"], "2026-01-02T00:00:00+00:00")
        self.assertTrue(env_view["network"]["ok"])
        self.assertIsNone(env_view["network"]["detail"])
        done = wait_status(service, task_id, {"ready", "failed"})
        self.assertEqual(done["status"], "ready")
        self.assertEqual(done["device"], "gpu")

    def test_recheck_still_failing_refreshes_error_and_can_repeat(self):
        service, settings, task_id = self._blocked_task("svc_net_recheck_bad")
        still_bad = make_env(
            has_gpu=True, network_ok=False, network_detail="仍未发现非回环 IPv4 地址"
        )
        with mock.patch(
            "backend.app.services.task_service.detect_runtime_environment",
            return_value=still_bad,
        ) as detector:
            view = service.choose(task_id, "recheck")
        self.assertEqual(detector.call_count, 1)
        self.assertEqual(view["status"], "awaiting_network")
        self.assertEqual(view["error"]["code"], int(ErrorCode.NETWORK_UNAVAILABLE))
        self.assertEqual(view["error"]["message"], "仍未发现非回环 IPv4 地址")
        self.assertEqual(
            service.get_environment()["network"]["detail"], "仍未发现非回环 IPv4 地址"
        )
        self.assertFalse((settings.storage_root / task_id / "slide").exists())
        self.assertEqual(service.get_environment()["slots"]["gpuRunning"], 0)

        # 可以反复点「重新检测」；环境恢复后原任务继续
        with mock.patch(
            "backend.app.services.task_service.detect_runtime_environment",
            return_value=make_env(has_gpu=True),
        ):
            view2 = service.choose(task_id, "recheck")
        self.assertEqual(view2["status"], "storing")
        self.assertEqual(view2["device"], "gpu")
        done = wait_status(service, task_id, {"ready", "failed"})
        self.assertEqual(done["status"], "ready")

    def test_network_required_false_only_records(self):
        """NETWORK_REQUIRED=false：退回旧行为——网络失败只记录（environment 里能看到），不阻断任务。"""
        settings = make_settings(self.tmp / "svc_net_off", network_required=False)
        src = write_png(settings.upload_clean_dir / "n.png")
        env = make_env(has_gpu=True, network_ok=False, network_detail=self._DETAIL)
        service = TaskService(settings, env=env)
        self.addCleanup(service.close)
        resp = self._submit(service=service, src=src)
        self.assertEqual(resp["status"], "storing")
        self.assertEqual(resp["decision"], "run")
        self.assertTrue(resp["available"])
        self.assertFalse(service.get_environment()["network"]["ok"])
        done = wait_status(service, resp["taskId"], {"ready", "failed"})
        self.assertEqual(done["status"], "ready")
        self.assertIsNone(done["error"])

    def test_network_block_takes_precedence_over_policy_and_driver(self):
        """受理顺序：先网络，再设备策略 / 驱动，最后名额。"""
        for index, (policy, driver_broken) in enumerate(
            (("cpu", False), ("auto", True))
        ):
            with self.subTest(policy=policy, driver_broken=driver_broken):
                settings = make_settings(
                    self.tmp / f"svc_net_order_{index}", device_policy=policy
                )
                src = write_png(settings.upload_clean_dir / "n.png")
                env = make_env(
                    has_gpu=False,
                    detect_error="driver broken" if driver_broken else None,
                    error_kind=GPU_ERROR_DRIVER if driver_broken else None,
                    network_ok=False,
                    network_detail=self._DETAIL,
                )
                service = TaskService(settings, env=env)
                self.addCleanup(service.close)
                resp = self._submit(service=service, src=src)
                self.assertEqual(resp["status"], "awaiting_network")
                self.assertEqual(resp["decision"], "blocked")


class RecoveryTests(ServiceTestBase):
    def test_interrupted_task_becomes_failed(self):
        now = datetime.now(timezone.utc)
        store = TaskStore(self.settings.storage_root)
        task_id = str(uuid.uuid4())
        rec = TaskRecord.new(task_id=task_id, upload_id="u1", now=now)
        rec.device = "gpu"
        rec.set_status("tiling", now, note="中途（模拟进程被杀）")
        store.save(rec)

        service = TaskService(self.settings, env=make_env(has_gpu=True), store=store)
        self.addCleanup(service.close)
        view = service.get_task(task_id)
        self.assertEqual(view["status"], "failed")
        self.assertEqual(view["error"]["code"], int(ErrorCode.INTERNAL_ERROR))
        self.assertEqual(view["error"]["stage"], "tiling")
        self.assertTrue(view["error"]["retryable"])
        self.assertIsNotNone(view["retainUntil"])

    def test_overdue_choice_auto_queues_on_startup(self):
        now = datetime.now(timezone.utc)
        store = TaskStore(self.settings.storage_root)
        task_id = str(uuid.uuid4())
        rec = TaskRecord.new(task_id=task_id, upload_id="u1", now=now)
        rec.cleaned_path = str(self.src)
        rec.model_version = "v1"
        rec.tile_size, rec.overlap, rec.pyramid_level = 512, 64, 0
        rec.choice_deadline_at = now - timedelta(seconds=5)
        rec.set_status("awaiting_choice", now, note="")
        store.save(rec)

        service = TaskService(self.settings, env=make_env(has_gpu=True), store=store)
        self.addCleanup(service.close)
        view = wait_status(service, task_id, {"ready", "failed"})
        self.assertEqual(view["status"], "ready")
        self.assertEqual(view["choice"], "queue")
        self.assertEqual(view["choiceSource"], "timeout")

    def test_queued_task_resumes_after_restart(self):
        first = self._submit()
        wait_status(self.service, first["taskId"], {"ready"})
        second = self._submit()
        self.service.choose(second["taskId"], "queue")
        wait_status(self.service, second["taskId"], {"queued"})
        self.service.close()

        # 「重启」：同一目录上起新实例，排队任务应被重新入队并跑完
        service2 = TaskService(self.settings, env=make_env(has_gpu=True))
        self.addCleanup(service2.close)
        view = wait_status(service2, second["taskId"], {"ready", "failed"})
        self.assertEqual(view["status"], "ready")
        self.assertEqual(service2.get_task(first["taskId"])["status"], "ready")

    def _save_blocked_record(self, status: str, code: ErrorCode, stage: str) -> str:
        now = datetime.now(timezone.utc)
        store = TaskStore(self.settings.storage_root)
        task_id = str(uuid.uuid4())
        rec = TaskRecord.new(task_id=task_id, upload_id="u1", now=now)
        rec.cleaned_path = str(self.src)
        rec.model_version = "v1"
        rec.tile_size, rec.overlap, rec.pyramid_level = 512, 64, 0
        rec.error = {
            "code": int(code),
            "message": "阻断中",
            "retryable": True,
            "stage": stage,
        }
        rec.set_status(status, now, note="阻断中（模拟进程被杀）")
        store.save(rec)
        return task_id

    def test_network_blocked_task_resumes_when_environment_ok_on_restart(self):
        """重启时环境已恢复：被网络阻断的任务自动继续跑完（不新建任务）。"""
        task_id = self._save_blocked_record(
            "awaiting_network", ErrorCode.NETWORK_UNAVAILABLE, "network"
        )
        store = TaskStore(self.settings.storage_root)
        service = TaskService(self.settings, env=make_env(has_gpu=True), store=store)
        self.addCleanup(service.close)
        view = wait_status(service, task_id, {"ready", "failed"})
        self.assertEqual(view["status"], "ready")
        self.assertIsNone(view["error"])
        self.assertEqual(view["device"], "gpu")

    def test_driver_blocked_task_stays_blocked_when_environment_still_bad_on_restart(
        self,
    ):
        """重启时驱动仍异常：保持 awaiting_driver，不落盘、不占名额、不会因超时自己走掉。"""
        task_id = self._save_blocked_record(
            "awaiting_driver", ErrorCode.GPU_DRIVER_ERROR, "gpu"
        )
        store = TaskStore(self.settings.storage_root)
        env = make_env(
            has_gpu=False,
            detect_error="NVIDIA-SMI has failed",
            error_kind=GPU_ERROR_DRIVER,
        )
        service = TaskService(self.settings, env=env, store=store)
        self.addCleanup(service.close)
        view = service.get_task(task_id)
        self.assertEqual(view["status"], "awaiting_driver")
        self.assertEqual(view["error"]["code"], int(ErrorCode.GPU_DRIVER_ERROR))
        self.assertEqual(view["error"]["message"], "NVIDIA-SMI has failed")
        self.assertFalse((self.settings.storage_root / task_id / "slide").exists())
        self.assertEqual(service.get_environment()["slots"]["gpuRunning"], 0)
        later = datetime.now(timezone.utc) + timedelta(hours=1)
        self.assertEqual(service.sweep_timeouts(later), [])
        self.assertEqual(service.get_task(task_id)["status"], "awaiting_driver")


if __name__ == "__main__":
    unittest.main()
