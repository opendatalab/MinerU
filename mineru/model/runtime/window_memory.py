# Copyright (c) Opendatalab. All rights reserved.
"""Basic OCR 第二窗口的内存预算，只影响并发度，不切换后端或改变分窗。"""

from __future__ import annotations

import subprocess

from loguru import logger

from .device_types import OnnxSelection, RuntimeDevice

_GIB = 1024**3


def _onnx_headroom(selection: OnnxSelection) -> bool:
    """用已选适配器匹配 Vulkan 物理卡，集显共享主存，独显另查本地堆余量。"""
    from .gpu import gpu_identities_match
    from .vulkan import enumerate_vulkan_devices, vulkan_environment_lock
    from .webgpu import execution_lock

    adapter = selection.adapter
    if adapter is None:
        return False
    if adapter.kind == "integrated":
        return True
    with execution_lock(), vulkan_environment_lock():
        devices = enumerate_vulkan_devices(include_budget=True)
    matches = [d for d in devices if gpu_identities_match(adapter.identity, d.identity)]
    return bool(matches) and all(
        d.kind == "integrated" or (d.kind == "discrete" and (d.available_memory_bytes or 0) >= 2 * _GIB) for d in matches
    )


def _torch_headroom(device: str) -> bool:
    """CUDA 查询指定卡的空闲显存，MPS 同时检查系统压力和驱动建议上限。"""
    import torch

    if device.startswith("cuda"):
        free, _total = torch.cuda.mem_get_info(device)
        return free >= 2 * _GIB
    pressure = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"], timeout=1, stderr=subprocess.DEVNULL
    )
    return pressure.strip() == b"1" and torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory() >= 2 * _GIB


def has_window_headroom(decision: RuntimeDevice, image_bytes: int) -> bool:
    """按 PIL 与 NumPy 两份页图预留空间，另留临时张量和系统余量，统一内存不重复求和。"""
    import psutil

    try:
        memory = psutil.virtual_memory()
        if memory.available < 2 * image_bytes + 2 * _GIB:
            return False
        if isinstance(decision.selection, OnnxSelection):
            return _onnx_headroom(decision.selection)
        if decision.model_device.startswith("mps") and memory.total < 16 * _GIB:
            return False
        return _torch_headroom(decision.model_device)
    except (OSError, RuntimeError, AttributeError, subprocess.SubprocessError, psutil.Error) as error:
        logger.debug("Basic OCR window memory probe failed: {}", error)
        return False


__all__ = ["has_window_headroom"]
