# Copyright (c) Opendatalab. All rights reserved.
"""模型推理显存探测与缓存释放。"""

from __future__ import annotations

import gc
import os
import sys
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from loguru import logger

from .device import PROBE_TORCH_DEVICE_APIS


@lru_cache(maxsize=1)
def _get_malloc_trim() -> Callable[[int], int] | None:
    """首次启用时解析并缓存 libc 回收函数，缺失能力时缓存空结果。"""
    try:
        import ctypes

        malloc_trim = ctypes.CDLL(None).malloc_trim
        malloc_trim.argtypes = [ctypes.c_size_t]
        malloc_trim.restype = ctypes.c_int
        return malloc_trim
    except Exception:
        return None


def trim_process_heap() -> bool:
    """按显式开关尽力归还当前 Linux 进程的空闲堆页，不加载模型或执行垃圾回收。"""
    if os.getenv("MINERU_MALLOC_TRIM", "").strip().lower() not in {"1", "true", "yes", "on"}:
        return False
    if not sys.platform.startswith("linux"):
        return False
    try:
        malloc_trim = _get_malloc_trim()
        return bool(malloc_trim(0)) if malloc_trim is not None else False
    except Exception:
        # 可选回收失败不得覆盖解析或资源关闭阶段的原始异常。
        return False


def _optional_torch() -> tuple[Any | None, Any | None]:
    """惰性加载 torch 与可选 NPU 扩展，避免公共门面触发重依赖。"""
    try:
        import torch
    except ImportError:
        return None, None
    try:
        import torch_npu
    except ImportError:
        torch_npu = None
    return torch, torch_npu


def _empty_torch_cache(device: str, *, allow_import: bool = True) -> None:
    """按设备名清空 PyTorch 加速器缓存；禁用导入时仅在进程已加载 torch 时执行。"""
    device_name = str(device)
    if device_name.startswith("cpu"):
        return
    if not allow_import and "torch" not in sys.modules:
        return
    torch, torch_npu = _optional_torch()
    if torch is None:
        return

    if device_name.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device_name.startswith("npu") and torch_npu is not None and torch_npu.npu.is_available():
        torch_npu.npu.empty_cache()
    elif device_name.startswith("mps"):
        torch.mps.empty_cache()
    else:
        for accelerator_name in PROBE_TORCH_DEVICE_APIS:
            if not device_name.startswith(accelerator_name):
                continue
            accelerator = getattr(torch, accelerator_name, None)
            if accelerator is not None and accelerator.is_available():
                accelerator.empty_cache()
            break


def clean_memory(device: str = "cuda") -> None:
    """释放指定模型设备的框架缓存并执行 Python 垃圾回收。"""
    _empty_torch_cache(device, allow_import=True)
    gc.collect()


def reclaim_device_cache() -> None:
    """卸载缓存模型后尽力回收已加载设备的框架缓存，并按需归还进程空闲堆页。"""
    from .device_state import cached_runtime_device

    if "torch" in sys.modules:
        decision = cached_runtime_device()
        device = decision.model_device if decision is not None else "cpu"
        if str(device).startswith("cpu"):
            # 小模型使用 ONNX 时 model_device 固定为 cpu，但同进程可能运行 Torch/vLLM 加速设备。
            from .device import get_device

            device = get_device()
        _empty_torch_cache(device, allow_import=False)
    trim_process_heap()


def get_vram(device: str) -> int:
    """返回指定设备的整数 GB 显存，无法探测时保守返回一。"""
    configured_vram = os.getenv("MINERU_VIRTUAL_VRAM_SIZE")
    if configured_vram is not None:
        try:
            total_memory = int(configured_vram)
            if total_memory > 0:
                return total_memory
            logger.warning(
                f"MINERU_VIRTUAL_VRAM_SIZE value '{configured_vram}' is not positive, falling back to auto-detection"
            )
        except ValueError:
            logger.warning(
                f"MINERU_VIRTUAL_VRAM_SIZE value '{configured_vram}' is not a valid integer, falling back to auto-detection"
            )

    if str(device).startswith("cpu"):
        return 1
    torch, torch_npu = _optional_torch()
    if torch is None:
        return 1

    device_name = str(device)
    if device_name.startswith("cuda") and torch.cuda.is_available():
        return round(torch.cuda.get_device_properties(device).total_memory / (1024**3))
    if device_name.startswith("npu") and torch_npu is not None and torch_npu.npu.is_available():
        return round(torch_npu.npu.get_device_properties(device).total_memory / (1024**3))
    for accelerator_name in PROBE_TORCH_DEVICE_APIS:
        if not device_name.startswith(accelerator_name):
            continue
        accelerator = getattr(torch, accelerator_name, None)
        if accelerator is not None and accelerator.is_available():
            return round(accelerator.get_device_properties(device).total_memory / (1024**3))
    return 1


__all__ = ["clean_memory", "get_vram", "reclaim_device_cache", "trim_process_heap"]
