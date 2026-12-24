"""第二窗内存预算不启动实际推理引擎。"""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest

from mineru.model.runtime import vulkan, window_memory
from mineru.model.runtime.device_types import OnnxSelection, RuntimeDevice, TorchDeviceSelection
from mineru.model.runtime.windows_gpu import GpuAdapter

_GIB = 1024**3


def test_torch_memory_pressure(monkeypatch: pytest.MonkeyPatch) -> None:
    """MPS 低内存、系统压力或驱动空间不足与 CUDA 指定卡显存不足均拒绝第二窗。"""
    host = SimpleNamespace(total=24 * _GIB, available=8 * _GIB)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: host)
    pressure = Mock(return_value=b"1")
    monkeypatch.setattr(window_memory.subprocess, "check_output", pressure)
    mps = SimpleNamespace(recommended_max_memory=lambda: 16 * _GIB, driver_allocated_memory=Mock(return_value=6 * _GIB))
    cuda = SimpleNamespace(mem_get_info=Mock(return_value=(_GIB, 8 * _GIB)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(mps=mps, cuda=cuda))
    apple = RuntimeDevice(TorchDeviceSelection("mps:0"))
    assert window_memory.has_window_headroom(apple, 2 * _GIB)
    assert not window_memory.has_window_headroom(apple, 4 * _GIB)
    host.total = 8 * _GIB
    assert not window_memory.has_window_headroom(apple, 1)
    host.total = 24 * _GIB
    pressure.return_value = b"2"
    assert not window_memory.has_window_headroom(apple, 1)
    pressure.return_value = b"1"
    mps.driver_allocated_memory.return_value = 15 * _GIB
    assert not window_memory.has_window_headroom(apple, 1)
    gpu = RuntimeDevice(TorchDeviceSelection("cuda:1"))
    assert not window_memory.has_window_headroom(gpu, 1)
    cuda.mem_get_info.assert_called_once_with("cuda:1")
    cuda.mem_get_info.return_value = (4 * _GIB, 8 * _GIB)
    assert window_memory.has_window_headroom(gpu, 1)
    cuda.mem_get_info.side_effect = RuntimeError("unavailable")
    assert not window_memory.has_window_headroom(gpu, 1)


def test_discrete_gpu_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """显存只认已选物理卡，缺失预算、只剩共享堆或另一张同型号卡都不放行。"""
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(available=16 * _GIB))
    adapter = GpuAdapter(0, "selected", "gpu", 1, 2, 0)
    gpu = RuntimeDevice(OnnxSelection("gpu", adapter, backend="dml"))
    devices = [vulkan.VulkanDevice(1, 2, "gpu", kind="discrete", luid="other", available_memory_bytes=8 * _GIB)]
    monkeypatch.setattr(vulkan, "enumerate_vulkan_devices", lambda **_: devices)
    assert not window_memory.has_window_headroom(gpu, 1)
    for capacity, allowed in ((None, False), (_GIB, False), (4 * _GIB, True)):
        devices[:] = [vulkan.VulkanDevice(1, 2, "gpu", kind="discrete", luid="selected", available_memory_bytes=capacity)]
        assert window_memory.has_window_headroom(gpu, 1) is allowed
    devices[:] = [vulkan.VulkanDevice(1, 2, "gpu", kind="integrated", luid="selected")]
    assert window_memory.has_window_headroom(gpu, 1)


def test_vulkan_budget_reads_only_local_heap() -> None:
    """按原生结构写回本地和共享堆，预算扣除用量且不跨堆求和。"""

    def query(_handle: object, output: object) -> None:
        """模拟驱动沿 pNext 写入预算和用量。"""
        info = ctypes.cast(output, ctypes.POINTER(vulkan._MemoryProperties2)).contents
        budget = ctypes.cast(info.pNext, ctypes.POINTER(vulkan._MemoryBudget)).contents
        info.memory.heap_count = 2
        info.memory.heaps[0].flags = 1
        budget.budget[0], budget.usage[0] = 6 * _GIB, 5 * _GIB
        budget.budget[1] = 16 * _GIB

    library = SimpleNamespace(vkGetPhysicalDeviceMemoryProperties2=Mock(side_effect=query))
    assert vulkan._available_device_memory(library, ctypes.c_void_p()) == _GIB
