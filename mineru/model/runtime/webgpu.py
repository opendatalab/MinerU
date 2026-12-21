# Copyright (c) Opendatalab. All rights reserved.
"""Lazy native WebGPU registration and process-wide session serialization."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, field, replace
import os
import sys
from tempfile import TemporaryFile
import threading
from typing import TYPE_CHECKING

from .intel_gpu import supports_webgpu_architecture
from .gpu import (
    GpuClassification,
    GpuIdentity,
    gpu_identities_match,
    gpu_kind_rank,
    is_discrete_gpu,
    match_gpu_identities,
    minimum_gpu_memory_bytes,
    with_gpu_classification,
)

if TYPE_CHECKING:
    import onnxruntime as ort
    from .windows_gpu import GpuAdapter

WEBGPU_PROVIDER = "WebGpuExecutionProvider"
WEBGPU_OPTIONS: dict[str, str] = {
    "preferredLayout": "NHWC",
    "enableGraphCapture": "0",
    # macOS 由 Dawn 自动选择 Metal，插件不接受显式的 Metal 参数。
    **({} if sys.platform == "darwin" else {"dawnBackendType": "Vulkan"}),
    "powerPreference": "high-performance",
}


@dataclass(frozen=True)
class WebGPUDevice(GpuClassification):
    """Serializable EP registration identity, NOT a Dawn physical-adapter selector."""

    vendor_id: int
    device_id: int
    metadata: tuple[tuple[str, str], ...] = ()
    # 物理设备约束用于多卡选型及独显免校准；只传递身份，不保存原生句柄。
    vulkan_device: tuple[int, int] | None = None
    # 容量属于选型证据，不参与 EP 注册句柄的身份比较。
    dedicated_memory_bytes: int | None = field(default=None, compare=False)

    @property
    def identity(self) -> GpuIdentity:
        """复用 EP 已提供的身份元数据，不额外查询 UUID 或 PCI 地址。"""
        return GpuIdentity(self.vendor_id, self.device_id, bus_id=dict(self.metadata).get("pci_bus_id"))


_lock = threading.RLock()
_registered_pid: int | None = None
_runtime_pid: int | None = None
_runtime_device: tuple[int, int, str | None] | None = None


def execution_lock() -> threading.RLock:
    """All WebGPU sessions share Dawn state; never run two sessions concurrently."""
    return _lock


@contextmanager
def _filter_macos_registration_warning() -> Iterator[None]:
    """仅在首次注册期间过滤 ORT 和 WebGPU 共同链接的遥测类重名提示，保留其他原生诊断。"""
    if sys.platform != "darwin" or os.environ.get("OBJC_DEBUG_DUPLICATE_CLASSES") == "YES":
        yield
        return

    # Objective-C 直接写入进程的 fd 2。仅在 WebGPU 锁内短暂收集，注册结束立即恢复。
    with ExitStack() as stack:
        try:
            inheritable = os.get_inheritable(2)
            saved_stderr = os.dup(2)
            stack.callback(os.close, saved_stderr)
            captured = stack.enter_context(TemporaryFile())
            os.dup2(captured.fileno(), 2, inheritable=inheritable)
        except OSError:
            # 宿主关闭了 stderr 或没有可写临时目录时，照常注册插件。
            yield
            return
        try:
            yield
        finally:
            os.dup2(saved_stderr, 2, inheritable=inheritable)
            # 管道读端可能已关闭，回放失败不能覆盖插件的注册结果或原始异常。
            with suppress(OSError), os.fdopen(saved_stderr, "wb", closefd=False) as stderr:
                captured.seek(0)
                for line in captured:
                    if (
                        line.startswith(b"objc[")
                        and b"]: Class MATStreamingSessionDelegate is implemented in both " in line
                        and b"onnxruntime_pybind11_state.so" in line
                        and b"libonnxruntime_providers_webgpu.dylib" in line
                    ):
                        continue
                    stderr.write(line)


def _devices() -> list[ort.OrtEpDevice]:
    """Register once in this process; keep native EP handles local to this call."""
    import onnxruntime as ort
    import onnxruntime_ep_webgpu as plugin

    global _registered_pid
    if _registered_pid != os.getpid():
        library = plugin.get_library_path()
        with _filter_macos_registration_warning():
            ort.register_execution_provider_library(WEBGPU_PROVIDER, library)
        _registered_pid = os.getpid()
    return [
        ep
        for ep in ort.get_ep_devices()
        if ep.ep_name == WEBGPU_PROVIDER and ep.device.type == ort.OrtHardwareDeviceType.GPU and ep.device.vendor_id != 0
    ]


def _describe(ep: ort.OrtEpDevice) -> WebGPUDevice:
    device = ep.device
    return WebGPUDevice(device.vendor_id, device.device_id, tuple(sorted(device.metadata.items())))


def discover_webgpu_devices() -> tuple[WebGPUDevice, ...]:
    """Return hashable hardware identities without starting a model or writing config."""
    with execution_lock():
        return tuple(_describe(ep) for ep in _devices())


def _webgpu_luid(luid: str) -> str:
    """将 DXGI 和 Vulkan 共用的十六进制 high:low 转成 WebGPU 注册项的十进制 LUID。"""
    return str(int(luid.replace(":", ""), 16))


def windows_webgpu_device(adapter: GpuAdapter) -> WebGPUDevice:
    """按完整 DXGI LUID 匹配注册项，并对 Dawn 应用与主选显卡相同的 Vulkan 型号约束。"""
    luid = _webgpu_luid(adapter.luid)
    identity = (adapter.vendor_id, adapter.device_id)
    matches = [
        device
        for device in discover_webgpu_devices()
        if (device.vendor_id, device.device_id) == identity and dict(device.metadata).get("LUID") == luid
    ]
    if len(matches) != 1:
        raise RuntimeError(f"No unique WebGPU device for DXGI adapter {adapter.luid}")
    return replace(matches[0], vulkan_device=identity)


def select_webgpu_device(devices: tuple[WebGPUDevice, ...], *, check_memory: bool = False) -> WebGPUDevice | None:
    """优先选择可见独显；自动模式读取同型号最小容量，显式模式沿用既有选型。"""
    if not devices:
        return None
    if sys.platform != "linux":
        return devices[0]
    allowed = tuple(d for d in devices if supports_webgpu_architecture(d.vendor_id, d.device_id))
    if not allowed:
        return None
    from .vulkan import enumerate_vulkan_devices, vulkan_environment_lock

    # ORT 库存可能包含 ICD 已隐藏的设备；分类必须来自 Vulkan 实际可见的物理设备。
    try:
        with execution_lock(), vulkan_environment_lock():
            visible = enumerate_vulkan_devices(include_memory=True) if check_memory else enumerate_vulkan_devices()
    except (OSError, RuntimeError):
        if check_memory or len(allowed) != len(devices):
            raise  # 有受限架构时无法确认物理绑定，不允许继续默认选卡。
        return with_gpu_classification(devices[0], GpuClassification())
    matches = match_gpu_identities([d.identity for d in allowed], [d.identity for d in visible])
    candidates: list[tuple[int, WebGPUDevice]] = []
    for descriptor, matched in zip(allowed, matches):
        physical_indices = [
            i for i, physical in enumerate(visible) if gpu_identities_match(descriptor.identity, physical.identity)
        ]
        if not physical_indices:
            continue
        candidate = with_gpu_classification(descriptor, visible[matched] if matched is not None else GpuClassification())
        if check_memory and all(is_discrete_gpu(visible[i]) for i in physical_indices):
            # 同型号均为独显即可按组确认；运行时允许在这一组内选择，不必定位某一张卡。
            candidate = with_gpu_classification(descriptor, visible[physical_indices[0]])
            candidate = replace(
                candidate,
                dedicated_memory_bytes=minimum_gpu_memory_bytes([visible[i].dedicated_memory_bytes for i in physical_indices]),
            )
        bind = is_discrete_gpu(candidate) or len(visible) > 1 or len(allowed) != len(devices)
        identity = (candidate.vendor_id, candidate.device_id)
        candidates.append((physical_indices[0], replace(candidate, vulkan_device=identity if bind else None)))
    candidates.sort(key=lambda item: (gpu_kind_rank(item[1].kind), item[0]))
    return candidates[0][1] if candidates else None


@contextmanager
def webgpu_session_scope(device: WebGPUDevice) -> Iterator[None]:
    """Serialize initialization and enforce the same GPU restriction in every process."""
    global _runtime_pid, _runtime_device

    if sys.platform == "linux" and not supports_webgpu_architecture(device.vendor_id, device.device_id):
        raise RuntimeError("Linux WebGPU requires Intel Xe-LPG/Xe-HPG or a recognized later architecture")
    if device.vulkan_device is not None and device.vulkan_device != (device.vendor_id, device.device_id):
        raise ValueError("WebGPU registration identity and Vulkan restriction differ")
    luid = dict(device.metadata).get("LUID") if sys.platform == "win32" else None
    binding = (*device.vulkan_device, luid) if device.vulkan_device is not None else None
    with execution_lock():
        if _runtime_pid == os.getpid():
            if _runtime_device != binding:
                raise RuntimeError("WebGPU physical adapter cannot change after initialization; use a new process")
        if device.vulkan_device is None:
            _runtime_pid, _runtime_device = os.getpid(), None
            yield
            return
        from .vulkan import restrict_vulkan_device

        # Reapply on every creation: the EP can release its context after the
        # last session is destroyed, even though our process identity is cached.
        with restrict_vulkan_device(*device.vulkan_device) as visible:
            # Dawn 按型号过滤后仍可能看见同款的另一张卡，Windows 需再核对物理身份。
            if sys.platform == "win32":
                physical = visible[0].luid if len(visible) == 1 else None
                if physical is None or _webgpu_luid(physical) != luid:
                    raise RuntimeError("Vulkan could not isolate the selected DXGI adapter")
            # Keep this identity even after a failed session creation: native
            # context initialization may have partially completed already.
            _runtime_pid, _runtime_device = os.getpid(), binding
            yield


def attach_webgpu_provider(options: ort.SessionOptions, device: WebGPUDevice) -> None:
    """Resolve a fresh native handle and attach the production provider parameters."""
    with execution_lock():
        identity = with_gpu_classification(replace(device, vulkan_device=None), GpuClassification())
        ep = next((ep for ep in _devices() if _describe(ep) == identity), None)
        if ep is None:
            raise RuntimeError("WebGPU hardware registration device is no longer available")
        # 物理约束由调用方 webgpu_session_scope 验证；EP 注册句柄本身不绑定显卡。
        options.add_provider_for_devices([ep], WEBGPU_OPTIONS)


__all__ = [
    "WEBGPU_OPTIONS",
    "WEBGPU_PROVIDER",
    "WebGPUDevice",
    "attach_webgpu_provider",
    "discover_webgpu_devices",
    "execution_lock",
    "select_webgpu_device",
    "webgpu_session_scope",
    "windows_webgpu_device",
]
