# Copyright (c) Opendatalab. All rights reserved.
"""共享设备的文档租约、本地模型互斥和 Basic OCR 窗口准入。"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal

from loguru import logger

from ...utils.timing import stage_timer
from .device_types import OnnxSelection, RuntimeDevice


@dataclass(eq=False)
class _Request:
    """同一文档的窗口共用停止信号，排队和归还按窗口身份区分。"""

    stop: threading.Event
    image_bytes: int


@dataclass
class _DeviceExecution:
    """原本的本地阶段独占设备，只有 Basic 窗口可以彼此交错。"""

    device: str
    lock: threading.Condition = field(default_factory=threading.Condition)
    documents: int = 0
    exclusive_waiters: int = 0
    exclusive_owner: int | None = None
    exclusive_depth: int = 0
    cleaning: bool = False
    waiting: list[_Request] = field(default_factory=list)
    active: list[_Request] = field(default_factory=list)
    models: dict[str, threading.RLock] = field(default_factory=dict)

    def next_request(self) -> _Request | None:
        """优先唤醒尚未取得名额的文档，同等条件下按申请顺序执行。"""
        if self.exclusive_waiters or self.exclusive_owner is not None or self.cleaning or len(self.active) >= 2:
            return None
        if self.active:
            for request in self.waiting:
                if request.stop is not self.active[0].stop:
                    return request
        return self.waiting[0]


_devices: dict[tuple[int, str], _DeviceExecution] = {}
_basic_slot: ContextVar[_DeviceExecution | None] = ContextVar("mineru_basic_slot", default=None)


def _device_execution(device: str) -> _DeviceExecution:
    """复用文档租约的设备键；进程只选定一个 ONNX 适配器，包装层统一使用 cpu。"""
    key = (os.getpid(), {"mps:0": "mps", "cuda": "cuda:0"}.get(str(device), str(device)))
    return _devices.get(key) or _devices.setdefault(key, _DeviceExecution(key[1]))


def in_basic_window() -> bool:
    """持有并发窗口名额期间，模型内部也须推迟清理共享的设备缓存。"""
    return _basic_slot.get() is not None


@contextmanager
def cuda_graph_capture_slot() -> Iterator[bool]:
    """只有独占窗口才允许录图，录制期间阻止另一窗口进入，回放不占用准入锁。"""
    state = _basic_slot.get()
    if state is None:
        yield True
        return
    with state.lock:
        yield len(state.active) == 1


def _auto_basic_windows(decision: RuntimeDevice) -> bool:
    """只看推理实际选中的卡，避免双显卡机器因另一张空闲显卡而放开并发。"""
    if sys.platform == "darwin":
        return decision.backend == "torch" and decision.model_device.partition(":")[0] == "mps"
    if sys.platform not in {"win32", "linux"}:
        return False
    selection = decision.selection
    if isinstance(selection, OnnxSelection):
        return selection.adapter is not None and selection.adapter.vendor_id in {0x10DE, 0x1002}
    if selection.device.partition(":")[0] != "cuda":
        return False
    # CUDA 与 ROCm 都使用 torch.cuda，按逻辑卡号读取名称，无法识别时保留原调度。
    try:
        import torch

        name = torch.cuda.get_device_name(selection.device)
    except (ImportError, AttributeError, OSError, RuntimeError, AssertionError, ValueError) as error:
        logger.debug("Basic OCR GPU identification failed: {}", error)
        return False
    return name.strip().lower().partition(" ")[0] in {"nvidia", "amd", "tesla", "geforce", "quadro"}


def basic_window_device() -> RuntimeDevice | None:
    """默认按平台与已选设备开启双窗口，显式设置只覆盖自动策略，不跳过内存检查。"""
    from .device_state import cached_runtime_device

    value = os.getenv("MINERU_MAX_CONCURRENT_WINDOWS", "auto").strip().lower()
    if value == "1":
        return None
    if value not in {"auto", "2"}:
        logger.warning("Invalid MINERU_MAX_CONCURRENT_WINDOWS={!r}, using auto", value)
        value = "auto"
    decision = cached_runtime_device()
    if decision is None or decision.is_cpu:
        return None
    if isinstance(decision.selection, OnnxSelection):
        if decision.selection.backend not in {"webgpu", "dml"} or decision.selection.adapter is None:
            return None
    elif decision.model_device.partition(":")[0] not in {"mps", "cuda"}:
        return None
    return decision if value == "2" or _auto_basic_windows(decision) else None


@contextmanager
def basic_window_slot(decision: RuntimeDevice, stop: threading.Event, image_bytes: int) -> Iterator[bool]:
    """在分配页图前排队。失败先停止同文档派发，窗口清理完成后才归还名额。"""
    from .cpu_threads import prepare_torch_thread
    from .window_memory import has_window_headroom

    state = _device_execution(decision.model_device)
    request = _Request(stop, image_bytes)
    blocked_by = None
    with stage_timer("pdf.window_wait"), state.lock:
        state.waiting.append(request)
        try:
            while not stop.is_set():
                if state.next_request() is request:
                    if not state.active:
                        state.active.append(request)
                        break
                    current = state.active[0]
                    if current is not blocked_by and has_window_headroom(decision, current.image_bytes + image_bytes):
                        if not stop.is_set():
                            state.active.append(request)
                        break
                    # 不反复探测同一窗口的预算，等待它退出后再调度。
                    if current is not blocked_by:
                        blocked_by = current
                        logger.debug("Basic OCR waiting for window memory on {}", decision.model_device)
                state.lock.wait(timeout=0.1)
        finally:
            state.waiting.remove(request)
            state.lock.notify_all()
        admitted = request in state.active
        active = len(state.active)
    token = _basic_slot.set(state if admitted else None)
    try:
        if admitted:
            prepare_torch_thread()
            logger.debug(
                "Basic OCR window admitted: backend={}, active={}, image_bytes={}", decision.backend, active, image_bytes
            )
        yield admitted
    except BaseException:
        stop.set()
        raise
    finally:
        _basic_slot.reset(token)
        if admitted:
            with state.lock:
                state.active.remove(request)
                state.lock.notify_all()


@contextmanager
def basic_model_lock(group: Literal["layout", "ane_layout", "formula", "table", "det", "rec", "seal"]) -> Iterator[None]:
    """只在已获准的 Basic 窗口中保护实际共享的模型，原调度仍由外层阶段锁保护。"""
    state = _basic_slot.get()
    if state is None:
        yield
        return
    # Core ML ANE 与 Metal GPU 物理隔离，保留独立锁键以实现 ANE/GPU 并发；
    # PyTorch MPS 的不同模型共用同一 Metal 命令缓冲区，仍串行编码。
    key = group if group == "ane_layout" else ("mps" if state.device == "mps" else group)
    with state.models.setdefault(key, threading.RLock()):
        yield


@contextmanager
def local_model_stage(device: str) -> Iterator[None]:
    """原有阶段独占设备执行，不长期占用状态锁以免阻塞文档登记与清理。"""
    from .cpu_threads import prepare_torch_thread

    state = _device_execution(device)
    if _basic_slot.get() is state:
        # 只有持有名额的 Basic 工作线程已在进入窗口时完成线程初始化。
        yield
        return
    prepare_torch_thread()
    tid = threading.get_ident()
    with state.lock:
        if state.exclusive_owner == tid:
            state.exclusive_depth += 1
        else:
            state.exclusive_waiters += 1
            try:
                state.lock.wait_for(lambda: not state.active and state.exclusive_owner is None and not state.cleaning)
            finally:
                state.exclusive_waiters -= 1
                state.lock.notify_all()
            state.exclusive_owner = tid
            state.exclusive_depth = 1
    try:
        yield
    finally:
        with state.lock:
            state.exclusive_depth -= 1
            if state.exclusive_depth == 0:
                state.exclusive_owner = None
                state.lock.notify_all()


def acquire_document(device: str) -> None:
    """在模型初始化后、执行文档前取得设备缓存使用租约，仅等待活跃回收完成。"""
    state = _device_execution(device)
    with state.lock:
        state.lock.wait_for(lambda: not state.cleaning)
        state.documents += 1


def complete_intermediate_window(device: str) -> None:
    """双窗口占用期间推迟到最后一份文档退出时清理，原调度保持逐窗回收。"""
    if str(device).partition(":")[0] == "cpu":
        return
    from .memory import clean_memory

    state = _device_execution(device)
    with state.lock:
        if not state.active:
            clean_memory(device)


def release_document(device: str, cleanup: Callable[[str], None]) -> None:
    """仅最后一份文档退出时回收共享缓存，不持状态锁执行清理，同时阻止新文档与回收交错。"""
    state = _device_execution(device)
    run_cleanup = False
    with state.lock:
        state.documents -= 1
        if state.documents == 0:
            state.cleaning = True
            run_cleanup = True
    if run_cleanup:
        try:
            cleanup(device)
        finally:
            with state.lock:
                state.cleaning = False
                state.lock.notify_all()


__all__ = [
    "acquire_document",
    "basic_model_lock",
    "basic_window_device",
    "basic_window_slot",
    "complete_intermediate_window",
    "cuda_graph_capture_slot",
    "in_basic_window",
    "local_model_stage",
    "release_document",
]
