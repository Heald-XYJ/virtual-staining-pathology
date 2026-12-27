"""运行环境检测（CPU / GPU / 网络）—— 服务启动时只调用一次。

示例:
    >>> from backend.app.core.config import Settings
    >>> env = detect_runtime_environment(Settings())
    >>> isinstance(env.gpu.has_gpu, bool)
    True

注意事项:
    - 只在服务启动时调用一次，结果缓存在 TaskService 里，运行期不再重复检测。
    - 本机没有 nvidia-smi 不代表出错：hasGpu=False 且 detectError 写原因，上层走 CPU 降级。
    - 网络检测失败是否阻断任务由 Settings.network_required 决定（默认阻断：任务进
      awaiting_network，等客户点「重新检测」）；运行期只在客户点「重新检测」时再跑一次本模块。
"""

from __future__ import annotations

import importlib.util
import os
import platform
import re
import socket
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone

from backend.app.core.config import Settings

# nvidia-smi 查询参数：只要 GPU 型号与显存总量（MB）
_NVIDIA_SMI_QUERY_ARGS: list[str] = [
    "nvidia-smi",
    "--query-gpu=name,memory.total",
    "--format=csv,noheader,nounits",
]
# nvidia-smi 头部输出形如 "CUDA Version: 12.4"，用正则尽力抽取
_CUDA_VERSION_RE = re.compile(r"CUDA Version:\s*([0-9.]+)")
_SUBPROCESS_TIMEOUT_S = 5.0

# GPU 检测的失败分类：决定上层是「自动降级 CPU」还是「弹 修复驱动 / 降级 CPU 选择」
#   no_gpu       —— 找不到 nvidia-smi，或 nvidia-smi 一张卡都没报（当作没有 GPU，自动降级 CPU）
#   driver_error —— nvidia-smi 在，但报错 / 超时（有卡但驱动异常，交给客户选）
GPU_ERROR_NO_GPU = "no_gpu"
GPU_ERROR_DRIVER = "driver_error"


@dataclass(frozen=True)
class CpuInfo:
    """CPU 静态信息。"""

    model: str
    count: int
    mem_total_mb: int | None


@dataclass(frozen=True)
class GpuDevice:
    """单张 GPU 的静态信息。"""

    index: int
    model: str
    vram_total_mb: int


@dataclass(frozen=True)
class GpuInfo:
    """GPU 静态能力汇总；gpus 为空即 has_gpu=False。

    error_kind 区分两种「没拿到 GPU」的原因（GPU_ERROR_NO_GPU / GPU_ERROR_DRIVER），
    上层据此决定是自动降级 CPU 还是弹「修复驱动 / 降级 CPU」选择。
    """

    has_gpu: bool
    gpus: tuple[GpuDevice, ...] = ()
    cuda_version: str | None = None
    detect_error: str | None = None
    error_kind: str | None = None


@dataclass(frozen=True)
class NetworkProbe:
    """对指定目标的一次 TCP 探针结果。"""

    target: str
    ok: bool
    rtt_ms: float | None = None
    error: str | None = None


@dataclass(frozen=True)
class NetworkInfo:
    """网络检测结果。ok 为 None 表示未判定。"""

    ok: bool | None
    interfaces: tuple[str, ...]
    probe: NetworkProbe | None
    checked_at: str
    detail: str | None = None


@dataclass(frozen=True)
class RuntimeEnvironment:
    """运行环境检测结果（CPU / GPU / 网络）。"""

    checked_at: str
    cpu: CpuInfo
    gpu: GpuInfo
    network: NetworkInfo

    def to_dict(self) -> dict:
        """转成 `GET /api/runtime/environment` 的 JSON 结构（不含 slots）。"""
        return {
            "checkedAt": self.checked_at,
            "cpu": {
                "model": self.cpu.model,
                "count": self.cpu.count,
                "memTotalMB": self.cpu.mem_total_mb,
            },
            "gpu": {
                "hasGpu": self.gpu.has_gpu,
                "gpus": [
                    {"index": g.index, "model": g.model, "vramTotalMB": g.vram_total_mb}
                    for g in self.gpu.gpus
                ],
                "cudaVersion": self.gpu.cuda_version,
                "detectError": self.gpu.detect_error,
                "errorKind": self.gpu.error_kind,
            },
            "network": {
                "ok": self.network.ok,
                "interfaces": list(self.network.interfaces),
                "probe": (
                    {
                        "target": self.network.probe.target,
                        "ok": self.network.probe.ok,
                        "rttMs": self.network.probe.rtt_ms,
                        "error": self.network.probe.error,
                    }
                    if self.network.probe is not None
                    else None
                ),
                "checkedAt": self.network.checked_at,
                "detail": self.network.detail,
            },
        }


def detect_runtime_environment(settings: Settings) -> RuntimeEnvironment:
    """检测本机 CPU / GPU / 网络，返回不可变快照。

    示例:
        >>> from backend.app.core.config import Settings
        >>> detect_runtime_environment(Settings()).cpu.count >= 0
        True

    注意事项:
        - 服务启动时调用一次；运行期只在客户点「重新检测」时再调，不做成每单一次（验收：检测只做一次）。
        - 任何一项探测失败都不会抛异常，只会把原因写进对应的 error/detail 字段。
    """
    now = datetime.now(timezone.utc)
    return RuntimeEnvironment(
        checked_at=now.isoformat(),
        cpu=_detect_cpu(),
        gpu=_detect_gpu(),
        network=_detect_network(settings, now),
    )


def _detect_cpu() -> CpuInfo:
    model = platform.processor() or platform.machine() or "unknown"
    count = os.cpu_count() or 0
    mem_total_mb: int | None = None
    # psutil 是可选依赖：装了就读总内存，没装就记 None，不为它引入硬依赖
    if importlib.util.find_spec("psutil") is not None:
        import psutil  # type: ignore[import-untyped, import-not-found]

        mem_total_mb = int(psutil.virtual_memory().total // (1024 * 1024))
    return CpuInfo(model=model, count=count, mem_total_mb=mem_total_mb)


def _detect_gpu() -> GpuInfo:
    try:
        proc = subprocess.run(
            _NVIDIA_SMI_QUERY_ARGS,
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_S,
            check=False,
        )
    except FileNotFoundError:
        return GpuInfo(
            has_gpu=False,
            detect_error="未找到 nvidia-smi（未安装驱动或无 GPU）",
            error_kind=GPU_ERROR_NO_GPU,
        )
    except subprocess.TimeoutExpired:
        return GpuInfo(
            has_gpu=False,
            detect_error="nvidia-smi 查询超时",
            error_kind=GPU_ERROR_DRIVER,
        )
    if proc.returncode != 0:
        lines = (proc.stderr or proc.stdout or "").strip().splitlines()
        msg = lines[0].strip() if lines else f"nvidia-smi 返回码 {proc.returncode}"
        # nvidia-smi 存在却报错：说明装了驱动但驱动/卡有问题 → 交给客户选，不自动降级
        return GpuInfo(has_gpu=False, detect_error=msg, error_kind=GPU_ERROR_DRIVER)
    gpus = _parse_nvidia_smi_gpus(proc.stdout or "")
    if not gpus:
        return GpuInfo(
            has_gpu=False,
            detect_error="nvidia-smi 未报告任何 GPU",
            error_kind=GPU_ERROR_NO_GPU,
        )
    return GpuInfo(
        has_gpu=True,
        gpus=gpus,
        cuda_version=_parse_cuda_version(),
        detect_error=None,
    )


def _parse_nvidia_smi_gpus(text: str) -> tuple[GpuDevice, ...]:
    """解析 `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits` 输出。"""
    devices: list[GpuDevice] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.rsplit(",", 1)]
        if len(parts) != 2:
            continue
        name, mem_raw = parts
        try:
            vram = int(float(mem_raw))
        except ValueError:
            continue
        devices.append(GpuDevice(index=len(devices), model=name, vram_total_mb=vram))
    return tuple(devices)


def _parse_cuda_version() -> str | None:
    """从 `nvidia-smi` 头部输出里尽力抽取 CUDA Version；拿不到返回 None。"""
    try:
        proc = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=_SUBPROCESS_TIMEOUT_S,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        # CUDA 版本只是附加信息，拿不到不影响 has_gpu 的结论
        return None
    match = _CUDA_VERSION_RE.search(proc.stdout or "")
    return match.group(1) if match else None


def _detect_network(settings: Settings, now: datetime) -> NetworkInfo:
    interfaces = _local_ipv4_addresses()
    probe: NetworkProbe | None = None
    detail: str | None = None
    if settings.network_probe_target:
        probe = _probe_target(
            settings.network_probe_target, settings.network_probe_timeout_s
        )
    ok = bool(interfaces) and (probe.ok if probe is not None else True)
    if not interfaces:
        detail = "未发现非回环 IPv4 地址"
    elif probe is not None and not probe.ok:
        detail = probe.error
    return NetworkInfo(
        ok=ok,
        interfaces=interfaces,
        probe=probe,
        checked_at=now.isoformat(),
        detail=detail,
    )


def _local_ipv4_addresses() -> tuple[str, ...]:
    """本机非回环 IPv4 地址列表（拿不到返回空元组）。"""
    try:
        _, _, addrs = socket.gethostbyname_ex(socket.gethostname())
    except OSError:
        return ()
    return tuple(
        sorted({a for a in addrs if isinstance(a, str) and not a.startswith("127.")})
    )


def _probe_target(target: str, timeout: float) -> NetworkProbe:
    """对 host:port 做一次 TCP 连接探针（未写端口时按 80）。"""
    host, _, port_raw = target.rpartition(":")
    if not host:
        host, port_raw = target, "80"
    try:
        port = int(port_raw)
    except ValueError:
        return NetworkProbe(
            target=target, ok=False, error=f"探测目标端口非法: {target}"
        )
    started = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            pass
    except OSError as exc:
        return NetworkProbe(
            target=target, ok=False, error=f"连接 {host}:{port} 失败: {exc}"
        )
    rtt_ms = round((time.monotonic() - started) * 1000, 2)
    return NetworkProbe(target=target, ok=True, rtt_ms=rtt_ms)
