"""HTTP 边界测试：请求解析、错误映射、参数校验，以及 4 个路由的端到端异步流程。"""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from backend.app.api.routes import error_response, parse_choice, parse_submit_request
from backend.app.api.server import create_server
from backend.app.core.errors import (
    ArtifactError,
    ErrorCode,
    StateConflictError,
    TaskNotFoundError,
    ValidationError,
    VirtualStainingError,
)
from backend.app.services.task_service import TaskService
from tests.helpers import make_env, make_settings, write_png


class ParseSubmitRequestTests(unittest.TestCase):
    def setUp(self):
        self.base = {
            "uploadId": "u1",
            "cleanedPath": "clean/a.tif",
            "modelVersion": "v1",
        }

    def test_parse_full_payload_normalizes_md5_and_copies_params(self):
        params = {"seed": 1}
        req = parse_submit_request(
            {
                **self.base,
                "renderParams": params,
                "md5": " ABCDEF ",
                "tileSize": 512,
                "overlap": 64,
                "pyramidLevel": 0,
            }
        )
        self.assertEqual(req.upload_id, "u1")
        self.assertEqual(req.cleaned_path, "clean/a.tif")
        self.assertEqual(req.model_version, "v1")
        self.assertEqual(req.md5, "abcdef")
        self.assertEqual(req.render_params, {"seed": 1})
        self.assertIsNot(req.render_params, params)
        self.assertEqual((req.tile_size, req.overlap, req.pyramid_level), (512, 64, 0))

    def test_model_version_may_be_omitted_or_null(self):
        without = {
            key: value for key, value in self.base.items() if key != "modelVersion"
        }
        self.assertIsNone(parse_submit_request(without).model_version)
        self.assertIsNone(
            parse_submit_request({**self.base, "modelVersion": None}).model_version
        )
        self.assertEqual(
            parse_submit_request({**self.base, "modelVersion": " v2 "}).model_version,
            "v2",
        )

    def test_parse_optional_fields_may_be_omitted_or_null(self):
        req = parse_submit_request(
            {**self.base, "renderParams": None, "md5": None, "tileSize": None}
        )
        self.assertEqual(req.render_params, {})
        self.assertIsNone(req.md5)
        self.assertIsNone(req.tile_size)
        self.assertIsNone(req.overlap)
        self.assertIsNone(req.pyramid_level)

    def test_parse_requires_non_empty_strings(self):
        for payload in (
            [],
            None,
            "not-an-object",
            {},
            {**self.base, "uploadId": "   "},
            {**self.base, "cleanedPath": None},
            {**self.base, "modelVersion": 1},
            {**self.base, "modelVersion": "   "},
        ):
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                parse_submit_request(payload)

    def test_parse_rejects_invalid_render_params_and_md5(self):
        for render_params in ([], "x", 1):
            with (
                self.subTest(render_params=render_params),
                self.assertRaises(ValidationError),
            ):
                parse_submit_request({**self.base, "renderParams": render_params})
        for md5 in ("", "   ", 123):
            with self.subTest(md5=md5), self.assertRaises(ValidationError):
                parse_submit_request({**self.base, "md5": md5})

    def test_parse_rejects_non_integer_optional_numbers_including_bool(self):
        for key in ("tileSize", "overlap", "pyramidLevel"):
            for bad in (True, False, "512", 1.5):
                with self.subTest(key=key, bad=bad), self.assertRaises(ValidationError):
                    parse_submit_request({**self.base, key: bad})


class ParseChoiceTests(unittest.TestCase):
    def test_accepts_only_documented_choices(self):
        self.assertEqual(parse_choice({"choice": "queue"}), "queue")
        self.assertEqual(parse_choice({"choice": "switch_cpu"}), "switch_cpu")
        self.assertEqual(parse_choice({"choice": "repair_driver"}), "repair_driver")
        self.assertEqual(parse_choice({"choice": "recheck"}), "recheck")

    def test_invalid_choice_maps_to_10006(self):
        for payload in (
            {"choice": "gpu"},
            {"choice": None},
            {},
            {"choice": 1},
            {"choice": ""},
        ):
            with self.subTest(payload=payload):
                with self.assertRaises(VirtualStainingError) as ctx:
                    parse_choice(payload)
                self.assertEqual(ctx.exception.code, ErrorCode.CHOICE_INVALID)
                self.assertEqual(ctx.exception.http_status, 400)

    def test_non_object_payload_is_validation_error(self):
        for payload in ([], None, "queue"):
            with self.subTest(payload=payload), self.assertRaises(ValidationError):
                parse_choice(payload)


class ErrorResponseTests(unittest.TestCase):
    def test_custom_errors_use_their_code_and_http_status(self):
        cases = [
            (ValidationError("bad arg"), 400, ErrorCode.INVALID_ARGUMENT, False),
            (ArtifactError("missing file"), 400, ErrorCode.CLEANED_PATH_INVALID, False),
            (StateConflictError("bad state"), 409, ErrorCode.STATE_CONFLICT, False),
            (TaskNotFoundError("no task"), 404, ErrorCode.TASK_NOT_FOUND, False),
            (
                VirtualStainingError("md5 differs", code=ErrorCode.MD5_MISMATCH),
                422,
                ErrorCode.MD5_MISMATCH,
                True,
            ),
            (
                VirtualStainingError("disk full", code=ErrorCode.STORAGE_FULL),
                507,
                ErrorCode.STORAGE_FULL,
                False,
            ),
        ]
        for exc, expected_status, expected_code, expected_retryable in cases:
            with self.subTest(code=expected_code):
                status, body = error_response(exc)
                self.assertEqual(status, expected_status)
                self.assertEqual(body["code"], int(expected_code))
                self.assertEqual(body["retryable"], expected_retryable)
                self.assertEqual(body["message"], exc.message)

    def test_unexpected_error_hides_details(self):
        status, body = error_response(RuntimeError("secret stack detail"))
        self.assertEqual(status, 500)
        self.assertEqual(
            body,
            {
                "code": int(ErrorCode.INTERNAL_ERROR),
                "message": "服务内部错误",
                "retryable": False,
            },
        )


class CreateServerValidationTests(unittest.TestCase):
    def test_invalid_host_and_port_rejected_before_binding(self):
        for host in ("", "   ", 1, None):
            with self.subTest(host=host), self.assertRaises(ValueError):
                create_server(host, 0, object())
        for port in (-1, 65536, True, "8000", None):
            with self.subTest(port=port), self.assertRaises(ValueError):
                create_server("127.0.0.1", port, object())

    def test_service_must_be_task_service(self):
        with self.assertRaises(TypeError):
            create_server("127.0.0.1", 0, object())


class HttpApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)
        self.settings = make_settings(self.tmp)
        self.src = write_png(
            self.settings.upload_clean_dir / "http.png", size=(600, 520)
        )
        self._src_seq = 0
        self.service = TaskService(self.settings, env=make_env(has_gpu=True))
        self.addCleanup(self.service.close)

        self.server = create_server("127.0.0.1", 0, self.service)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
        )
        self.thread.start()
        self.addCleanup(self._stop_server)
        # 不走系统代理，保证 127.0.0.1 请求直达测试 server
        self.opener = build_opener(ProxyHandler({}))

    def _stop_server(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def _request(
        self,
        method: str,
        path: str,
        payload: dict | None = None,
        raw_body: bytes | None = None,
        port: int | None = None,
    ) -> tuple[int, dict]:
        if raw_body is not None:
            data = raw_body
        elif payload is not None:
            data = json.dumps(payload).encode("utf-8")
        else:
            data = None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = Request(
            f"http://127.0.0.1:{port or self.port}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with self.opener.open(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read().decode("utf-8"))
            finally:
                exc.close()

    def _wait_task(
        self, task_id: str, expected: set[str], port: int | None = None
    ) -> dict:
        deadline = time.monotonic() + 10
        while True:
            status, body = self._request("GET", f"/api/tasks/{task_id}", port=port)
            self.assertEqual(status, 200, body)
            if body["status"] in expected:
                return body
            if time.monotonic() >= deadline:
                self.fail(f"等待任务状态 {sorted(expected)} 超时，当前响应: {body}")
            time.sleep(0.01)

    def _submit(self, model_version: str | None = "v1") -> tuple[int, dict]:
        # 落盘成功后 cleaned 源文件会被删（D-11），所以每次提交现造一份源文件
        self._src_seq += 1
        src = write_png(
            self.settings.upload_clean_dir / f"http_{self._src_seq}.png",
            size=(600, 520),
        )
        payload: dict = {"uploadId": "u1", "cleanedPath": str(src)}
        if model_version is not None:
            payload["modelVersion"] = model_version
        return self._request("POST", "/api/tasks", payload)

    def test_environment_and_async_submit_poll_to_ready(self):
        status, env = self._request("GET", "/api/runtime/environment")
        self.assertEqual(status, 200)
        self.assertTrue(env["gpu"]["hasGpu"])
        self.assertEqual(
            env["slots"],
            {
                "gpuSlots": 1,
                "gpuRunning": 0,
                "gpuQueued": 0,
                "cpuSlots": 1,
                "cpuRunning": 0,
                "cpuQueued": 0,
            },
        )

        status, accepted = self._submit()
        self.assertEqual(status, 201)
        self.assertEqual(accepted["status"], "storing")
        self.assertEqual(accepted["decision"], "run")
        self.assertEqual(accepted["device"], "gpu")
        self.assertTrue(accepted["available"])

        ready = self._wait_task(accepted["taskId"], {"ready", "failed"})
        self.assertEqual(ready["status"], "ready")
        self.assertEqual((ready["width"], ready["height"]), (600, 520))
        self.assertEqual(ready["tiles"], {"total": 4, "skipped": 0, "failed": 0})
        self.assertEqual(
            [item["status"] for item in ready["statusHistory"]],
            ["accepted", "storing", "tiling", "ready"],
        )

    def test_submit_without_model_version_falls_back_to_default(self):
        """不传 modelVersion：201 受理，task.json 回填 MODEL_VERSION_DEFAULT（默认 v1，D-10）。"""
        status, accepted = self._submit(model_version=None)
        self.assertEqual(status, 201)
        ready = self._wait_task(accepted["taskId"], {"ready", "failed"})
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["modelVersion"], "v1")

    def test_second_task_awaits_choice_then_switches_to_cpu(self):
        first_status, first = self._submit()
        self.assertEqual(first_status, 201)
        self._wait_task(first["taskId"], {"ready"})

        second_status, second = self._submit()
        self.assertEqual(second_status, 201)
        self.assertNotEqual(second["taskId"], first["taskId"])
        self.assertEqual(second["status"], "awaiting_choice")
        self.assertEqual(second["decision"], "queue")
        self.assertEqual(second["message"], "当前无空闲 GPU")
        self.assertEqual(
            [option["choice"] for option in second["options"]], ["queue", "switch_cpu"]
        )

        choice_status, chosen = self._request(
            "POST",
            f"/api/tasks/{second['taskId']}/choice",
            {"choice": "switch_cpu"},
        )
        self.assertEqual(choice_status, 200)
        self.assertEqual(chosen["status"], "storing")
        self.assertEqual(chosen["device"], "cpu")
        self.assertEqual(chosen["degradeReason"], "user_choice")

        ready = self._wait_task(second["taskId"], {"ready", "failed"})
        self.assertEqual(ready["status"], "ready")
        self.assertEqual(ready["device"], "cpu")

        _, env = self._request("GET", "/api/runtime/environment")
        self.assertEqual(env["slots"]["gpuRunning"], 1)
        self.assertEqual(env["slots"]["cpuRunning"], 1)

    def test_invalid_requests_and_unknown_routes_return_unified_errors(self):
        status, body = self._request(
            "POST",
            "/api/tasks",
            {"uploadId": "u1"},  # 缺必填的 cleanedPath（modelVersion 已改为选填）
        )
        self.assertEqual(status, 400)
        self.assertEqual(body["code"], int(ErrorCode.INVALID_ARGUMENT))

        status, body = self._request("POST", "/api/tasks", raw_body=b"{not json")
        self.assertEqual(status, 400)
        self.assertEqual(body["code"], int(ErrorCode.INVALID_ARGUMENT))
        self.assertIn("合法 JSON", body["message"])

        status, body = self._request("GET", "/api/unknown")
        self.assertEqual(status, 404)
        self.assertEqual(body["code"], int(ErrorCode.INVALID_ARGUMENT))

        status, body = self._request("GET", f"/api/tasks/{uuid.uuid4()}")
        self.assertEqual(status, 404)
        self.assertEqual(body["code"], int(ErrorCode.TASK_NOT_FOUND))

        status, body = self._request("GET", "/api/tasks/not-a-uuid")
        self.assertEqual(status, 400)
        self.assertEqual(body["code"], int(ErrorCode.INVALID_ARGUMENT))

        status, body = self._request(
            "POST",
            f"/api/tasks/{uuid.uuid4()}/choice",
            {"choice": "gpu"},
        )
        self.assertEqual(status, 400)
        self.assertEqual(body["code"], int(ErrorCode.CHOICE_INVALID))

        status, body = self._request(
            "POST",
            f"/api/tasks/{uuid.uuid4()}/choice",
            {"choice": "queue"},
        )
        self.assertEqual(status, 404)
        self.assertEqual(body["code"], int(ErrorCode.TASK_NOT_FOUND))

    def test_network_block_then_recheck_via_http(self):
        """§14-6 端到端：网络失败 201 阻断 → choice=recheck（先失败后成功）→ 跑到 ready。"""
        settings = make_settings(self.tmp / "http_net")
        src = write_png(settings.upload_clean_dir / "net.png")
        env = make_env(
            has_gpu=True, network_ok=False, network_detail="连接 example.com:443 失败"
        )
        service = TaskService(settings, env=env)
        self.addCleanup(service.close)
        server = create_server("127.0.0.1", 0, service)
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        # addCleanup 是 LIFO：先 shutdown（等 serve_forever 退出）→ 再 close → 最后 join
        self.addCleanup(thread.join, 5)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port = server.server_address[1]

        status, accepted = self._request(
            "POST",
            "/api/tasks",
            {"uploadId": "u1", "cleanedPath": str(src), "modelVersion": "v1"},
            port=port,
        )
        self.assertEqual(status, 201)
        self.assertEqual(accepted["status"], "awaiting_network")
        self.assertEqual(accepted["decision"], "blocked")
        self.assertEqual([o["choice"] for o in accepted["options"]], ["recheck"])
        task_id = accepted["taskId"]

        still_bad = make_env(
            has_gpu=True, network_ok=False, network_detail="仍未发现非回环 IPv4 地址"
        )
        with mock.patch(
            "backend.app.services.task_service.detect_runtime_environment",
            return_value=still_bad,
        ):
            status, body = self._request(
                "POST", f"/api/tasks/{task_id}/choice", {"choice": "recheck"}, port=port
            )
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "awaiting_network")
        self.assertEqual(body["error"]["message"], "仍未发现非回环 IPv4 地址")

        with mock.patch(
            "backend.app.services.task_service.detect_runtime_environment",
            return_value=make_env(has_gpu=True),
        ):
            status, body = self._request(
                "POST", f"/api/tasks/{task_id}/choice", {"choice": "recheck"}, port=port
            )
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "storing")
        ready = self._wait_task(task_id, {"ready", "failed"}, port=port)
        self.assertEqual(ready["status"], "ready")

        # 状态不匹配的 choice → 409 统一错误体
        status, err = self._request(
            "POST", f"/api/tasks/{task_id}/choice", {"choice": "switch_cpu"}, port=port
        )
        self.assertEqual(status, 409)
        self.assertEqual(err["code"], int(ErrorCode.STATE_CONFLICT))


if __name__ == "__main__":
    unittest.main()
