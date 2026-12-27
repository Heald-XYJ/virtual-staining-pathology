"""运行环境检测单元测试：nvidia-smi 三态、CPU/网络探针、快照序列化（全部 mock，不碰真实硬件）。"""

from __future__ import annotations

import subprocess
import sys
import unittest
from datetime import datetime, timezone
from unittest import mock

from backend.app.core.config import Settings
from backend.app.services.env_detect import (
    GPU_ERROR_DRIVER,
    GPU_ERROR_NO_GPU,
    CpuInfo,
    GpuDevice,
    GpuInfo,
    NetworkInfo,
    NetworkProbe,
    RuntimeEnvironment,
    _detect_cpu,
    _detect_gpu,
    _detect_network,
    _local_ipv4_addresses,
    _parse_cuda_version,
    _parse_nvidia_smi_gpus,
    _probe_target,
    detect_runtime_environment,
)


def _completed(
    args: list[str], returncode: int = 0, stdout: str = "", stderr: str = ""
) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=args, returncode=returncode, stdout=stdout, stderr=stderr
    )


class GpuParsingTests(unittest.TestCase):
    def test_parse_multi_gpu_and_skip_bad_lines(self):
        text = (
            "NVIDIA GeForce RTX 4090, 24564\n"
            "NVIDIA A100-SXM4-80GB, 81920\n"
            "\n"
            "BROKEN\n"
            "NoMemory, N/A\n"
        )
        self.assertEqual(
            _parse_nvidia_smi_gpus(text),
            (
                GpuDevice(
                    index=0, model="NVIDIA GeForce RTX 4090", vram_total_mb=24564
                ),
                GpuDevice(index=1, model="NVIDIA A100-SXM4-80GB", vram_total_mb=81920),
            ),
        )

    def test_parse_cuda_version_success_and_timeout(self):
        proc = _completed(
            ["nvidia-smi"], stdout="| NVIDIA-SMI 550.54  CUDA Version: 12.4 |\n"
        )
        with mock.patch(
            "backend.app.services.env_detect.subprocess.run", return_value=proc
        ):
            self.assertEqual(_parse_cuda_version(), "12.4")
        with mock.patch(
            "backend.app.services.env_detect.subprocess.run",
            side_effect=subprocess.TimeoutExpired(["nvidia-smi"], 5.0),
        ):
            self.assertIsNone(_parse_cuda_version())


class DetectGpuTests(unittest.TestCase):
    def test_detect_gpu_success_reads_query_and_cuda_version(self):
        def fake_run(args: list[str], **_kwargs: object) -> subprocess.CompletedProcess:
            if "--query-gpu=name,memory.total" in args:
                return _completed(args, stdout="NVIDIA GeForce RTX 4090, 24564\n")
            return _completed(
                args, stdout="| NVIDIA-SMI 550.54  CUDA Version: 12.4 |\n"
            )

        with mock.patch(
            "backend.app.services.env_detect.subprocess.run", side_effect=fake_run
        ) as run:
            info = _detect_gpu()
        self.assertTrue(info.has_gpu)
        self.assertEqual(
            info.gpus,
            (GpuDevice(index=0, model="NVIDIA GeForce RTX 4090", vram_total_mb=24564),),
        )
        self.assertEqual(info.cuda_version, "12.4")
        self.assertIsNone(info.detect_error)
        self.assertIsNone(info.error_kind)
        self.assertEqual(run.call_count, 2)

    def test_detect_gpu_missing_binary(self):
        with mock.patch(
            "backend.app.services.env_detect.subprocess.run",
            side_effect=FileNotFoundError("nvidia-smi"),
        ):
            info = _detect_gpu()
        self.assertFalse(info.has_gpu)
        self.assertEqual(info.gpus, ())
        self.assertIsNotNone(info.detect_error)
        self.assertIn("nvidia-smi", info.detect_error or "")
        self.assertEqual(info.error_kind, GPU_ERROR_NO_GPU)

    def test_detect_gpu_timeout(self):
        with mock.patch(
            "backend.app.services.env_detect.subprocess.run",
            side_effect=subprocess.TimeoutExpired(["nvidia-smi"], 5.0),
        ):
            info = _detect_gpu()
        self.assertFalse(info.has_gpu)
        self.assertEqual(info.detect_error, "nvidia-smi 查询超时")
        self.assertEqual(info.error_kind, GPU_ERROR_DRIVER)

    def test_detect_gpu_nonzero_returncode_uses_first_stderr_line(self):
        proc = _completed(
            ["nvidia-smi"],
            returncode=9,
            stderr="\nNVIDIA-SMI has failed because it could not communicate with the driver.\n第二行\n",
        )
        with mock.patch(
            "backend.app.services.env_detect.subprocess.run", return_value=proc
        ):
            info = _detect_gpu()
        self.assertFalse(info.has_gpu)
        self.assertEqual(
            info.detect_error,
            "NVIDIA-SMI has failed because it could not communicate with the driver.",
        )
        self.assertEqual(info.error_kind, GPU_ERROR_DRIVER)

    def test_detect_gpu_empty_output(self):
        proc = _completed(["nvidia-smi"], stdout="")
        with mock.patch(
            "backend.app.services.env_detect.subprocess.run", return_value=proc
        ):
            info = _detect_gpu()
        self.assertFalse(info.has_gpu)
        self.assertEqual(info.detect_error, "nvidia-smi 未报告任何 GPU")
        self.assertEqual(info.error_kind, GPU_ERROR_NO_GPU)


class DetectCpuTests(unittest.TestCase):
    def test_detect_cpu_without_psutil(self):
        with (
            mock.patch(
                "backend.app.services.env_detect.platform.processor", return_value=""
            ),
            mock.patch(
                "backend.app.services.env_detect.platform.machine", return_value="AMD64"
            ),
            mock.patch(
                "backend.app.services.env_detect.os.cpu_count", return_value=None
            ),
            mock.patch(
                "backend.app.services.env_detect.importlib.util.find_spec",
                return_value=None,
            ),
        ):
            info = _detect_cpu()
        self.assertEqual(info, CpuInfo(model="AMD64", count=0, mem_total_mb=None))

    def test_detect_cpu_with_psutil(self):
        fake_psutil = mock.MagicMock()
        fake_psutil.virtual_memory.return_value.total = 8 * 1024**3
        with (
            mock.patch(
                "backend.app.services.env_detect.platform.processor",
                return_value="x86_64",
            ),
            mock.patch("backend.app.services.env_detect.os.cpu_count", return_value=4),
            mock.patch(
                "backend.app.services.env_detect.importlib.util.find_spec",
                return_value=object(),
            ),
            mock.patch.dict(sys.modules, {"psutil": fake_psutil}),
        ):
            info = _detect_cpu()
        self.assertEqual(
            (info.model, info.count, info.mem_total_mb), ("x86_64", 4, 8192)
        )


class NetworkProbeTests(unittest.TestCase):
    def test_local_ipv4_filters_loopback_and_deduplicates(self):
        with mock.patch(
            "backend.app.services.env_detect.socket.gethostbyname_ex",
            return_value=(
                "host",
                [],
                ["127.0.0.1", "10.0.0.2", "10.0.0.1", "10.0.0.2"],
            ),
        ):
            self.assertEqual(_local_ipv4_addresses(), ("10.0.0.1", "10.0.0.2"))

    def test_local_ipv4_returns_empty_on_os_error(self):
        with mock.patch(
            "backend.app.services.env_detect.socket.gethostbyname_ex",
            side_effect=OSError("name resolution failed"),
        ):
            self.assertEqual(_local_ipv4_addresses(), ())

    def test_probe_target_success_measures_rtt(self):
        conn = mock.MagicMock()
        with (
            mock.patch(
                "backend.app.services.env_detect.socket.create_connection",
                return_value=conn,
            ) as create,
            mock.patch(
                "backend.app.services.env_detect.time.monotonic",
                side_effect=[10.0, 10.012],
            ),
        ):
            probe = _probe_target("example.com:443", 1.5)
        create.assert_called_once_with(("example.com", 443), timeout=1.5)
        self.assertTrue(probe.ok)
        self.assertEqual(probe.rtt_ms, 12.0)
        self.assertIsNone(probe.error)

    def test_probe_target_defaults_to_port_80(self):
        with mock.patch(
            "backend.app.services.env_detect.socket.create_connection",
            return_value=mock.MagicMock(),
        ) as create:
            probe = _probe_target("example.com", 2.0)
        create.assert_called_once_with(("example.com", 80), timeout=2.0)
        self.assertTrue(probe.ok)

    def test_probe_target_rejects_invalid_port_without_connecting(self):
        with mock.patch(
            "backend.app.services.env_detect.socket.create_connection"
        ) as create:
            probe = _probe_target("example.com:abc", 1.0)
        create.assert_not_called()
        self.assertFalse(probe.ok)
        self.assertIsNone(probe.rtt_ms)
        self.assertIn("端口非法", probe.error or "")

    def test_probe_target_reports_connection_failure(self):
        with mock.patch(
            "backend.app.services.env_detect.socket.create_connection",
            side_effect=ConnectionRefusedError("refused"),
        ):
            probe = _probe_target("example.com:443", 1.0)
        self.assertFalse(probe.ok)
        self.assertIsNone(probe.rtt_ms)
        self.assertIn("example.com:443", probe.error or "")


class DetectNetworkTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def test_detect_network_success_with_probe(self):
        settings = Settings(
            network_probe_target="10.0.0.1:443", network_probe_timeout_s=1.5
        )
        probe = NetworkProbe(target="10.0.0.1:443", ok=True, rtt_ms=3.2)
        with (
            mock.patch(
                "backend.app.services.env_detect._local_ipv4_addresses",
                return_value=("10.0.0.2",),
            ),
            mock.patch(
                "backend.app.services.env_detect._probe_target", return_value=probe
            ) as probe_fn,
        ):
            info = _detect_network(settings, self.now)
        probe_fn.assert_called_once_with("10.0.0.1:443", 1.5)
        self.assertTrue(info.ok)
        self.assertEqual(info.interfaces, ("10.0.0.2",))
        self.assertIs(info.probe, probe)
        self.assertIsNone(info.detail)
        self.assertEqual(info.checked_at, self.now.isoformat())

    def test_detect_network_probe_failure_sets_detail(self):
        settings = Settings(network_probe_target="10.0.0.1:443")
        failed = NetworkProbe(target="10.0.0.1:443", ok=False, error="连接失败")
        with (
            mock.patch(
                "backend.app.services.env_detect._local_ipv4_addresses",
                return_value=("10.0.0.2",),
            ),
            mock.patch(
                "backend.app.services.env_detect._probe_target", return_value=failed
            ),
        ):
            info = _detect_network(settings, self.now)
        self.assertFalse(info.ok)
        self.assertEqual(info.detail, "连接失败")

    def test_detect_network_without_interface_skips_probe(self):
        settings = Settings(network_probe_target=None)
        with (
            mock.patch(
                "backend.app.services.env_detect._local_ipv4_addresses", return_value=()
            ),
            mock.patch("backend.app.services.env_detect._probe_target") as probe_fn,
        ):
            info = _detect_network(settings, self.now)
        probe_fn.assert_not_called()
        self.assertFalse(info.ok)
        self.assertIsNone(info.probe)
        self.assertEqual(info.detail, "未发现非回环 IPv4 地址")


class RuntimeEnvironmentTests(unittest.TestCase):
    def test_detect_environment_builds_snapshot_and_camel_case_dict(self):
        cpu = CpuInfo(model="Fake CPU", count=8, mem_total_mb=16384)
        gpu = GpuInfo(
            has_gpu=True,
            gpus=(GpuDevice(index=0, model="Fake GPU", vram_total_mb=24576),),
            cuda_version="12.4",
            detect_error=None,
        )
        network = NetworkInfo(
            ok=True,
            interfaces=("192.168.1.10",),
            probe=NetworkProbe(target="example.com:443", ok=True, rtt_ms=12.5),
            checked_at="2026-01-01T00:00:00+00:00",
            detail=None,
        )
        with (
            mock.patch("backend.app.services.env_detect._detect_cpu", return_value=cpu),
            mock.patch("backend.app.services.env_detect._detect_gpu", return_value=gpu),
            mock.patch(
                "backend.app.services.env_detect._detect_network", return_value=network
            ),
        ):
            env = detect_runtime_environment(Settings())
        self.assertIsInstance(env, RuntimeEnvironment)
        self.assertIsNotNone(datetime.fromisoformat(env.checked_at).tzinfo)
        self.assertIs(env.cpu, cpu)
        self.assertIs(env.gpu, gpu)
        self.assertIs(env.network, network)

        data = env.to_dict()
        self.assertEqual(set(data), {"checkedAt", "cpu", "gpu", "network"})
        self.assertEqual(
            data["cpu"], {"model": "Fake CPU", "count": 8, "memTotalMB": 16384}
        )
        self.assertEqual(
            data["gpu"],
            {
                "hasGpu": True,
                "gpus": [{"index": 0, "model": "Fake GPU", "vramTotalMB": 24576}],
                "cudaVersion": "12.4",
                "detectError": None,
                "errorKind": None,
            },
        )
        self.assertEqual(
            data["network"],
            {
                "ok": True,
                "interfaces": ["192.168.1.10"],
                "probe": {
                    "target": "example.com:443",
                    "ok": True,
                    "rttMs": 12.5,
                    "error": None,
                },
                "checkedAt": "2026-01-01T00:00:00+00:00",
                "detail": None,
            },
        )


if __name__ == "__main__":
    unittest.main()
