# Copyright (c) Opendatalab. All rights reserved.
"""异步编排中的取消与同步资源生命周期边界。"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from contextvars import ContextVar
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
T = TypeVar("T")
_stop: ContextVar[threading.Event | None] = ContextVar("mineru_sync_stop", default=None)


def sync_stop_event() -> threading.Event:
    """同步工作可在派发下一批前检查取消信号，直接同步调用时独立持有信号。"""
    return _stop.get() or threading.Event()


async def drain_future(future: asyncio.Future[T]) -> T:
    """即使重复取消也等待已有任务结束；仅用于必须完成的资源清理。"""
    while not future.done():
        try:
            # wait 不向工作任务传播取消，也不会在取消后附加 shield 的异常日志回调。
            await asyncio.wait((future,))
        except asyncio.CancelledError:
            continue
        except BaseException:
            break
    return future.result()


async def run_sync(function: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """在线程中执行同步阶段，取消后等待线程完成再允许调用方释放资源。"""
    stop = threading.Event()
    token = _stop.set(stop)
    try:
        work = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    finally:
        _stop.reset(token)
    try:
        # 工作线程必须自行结束；异常只由当前等待者收集，避免 Python 3.14 重复报告。
        await asyncio.wait((work,))
        return work.result()
    except asyncio.CancelledError:
        stop.set()
        try:
            await drain_future(work)
        except BaseException:
            pass
        raise


__all__ = ["drain_future", "run_sync", "sync_stop_event"]
