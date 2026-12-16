# Copyright (c) Opendatalab. All rights reserved.
"""Windows Intel DirectML 首次自动校准。两个工作进程共用一个截止时间。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
import queue
import subprocess
import sys
import threading
import time
from typing import Any

from loguru import logger
import psutil

from .windows_dml_cache import ShaderCache, backup_cache, loaded_cache

_INIT_SECONDS = 1.0
_EXIT_RESERVE = 0.5
_START = "MINERU_DML_START "
_END = "MINERU_DML_END"


@contextmanager
def signal_init() -> Iterator[None]:
    """只在私有子进程内报告建会话边界。读取量不可用时禁用缓存处理，保留原校准。"""
    try:
        count = psutil.Process().io_counters().read_bytes
    except (OSError, psutil.Error):
        yield
        return
    print(f"{_START}{os.getpid()} {count}", file=sys.stderr, flush=True)
    try:
        yield
    finally:
        print(_END, file=sys.stderr, flush=True)


def _stop(launcher: psutil.Popen, deadline: float) -> None:
    """只终止本次私有校准进程及其虚拟环境启动器，确保工作进程退出后才允许改名。"""
    try:
        workers = launcher.children(recursive=True)
    except psutil.NoSuchProcess:
        workers = []
    for proc in [*reversed(workers), launcher]:
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs([*workers, launcher], timeout=max(0, deadline - time.monotonic()))
    if alive:
        raise TimeoutError("Calibration worker did not exit")


def _attempt(
    command: list[str], request: dict[str, Any], env: dict[str, str], deadline: float, monitor: bool
) -> tuple[subprocess.CompletedProcess[str], ShaderCache | None]:
    """持续排空两个输出管道。只有初始化超过一秒且确认大缓存时才中断首轮。"""
    cutoff = deadline - _EXIT_RESERVE
    if time.monotonic() >= cutoff:
        raise TimeoutError("No time left for calibration")
    events: queue.Queue[ShaderCache | None] = queue.Queue()
    finished_init = threading.Event()
    stdout: list[str] = []
    stderr: list[str] = []
    launcher = psutil.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )

    def inspect(marker: str) -> None:
        """在独立线程观察慢会话，文件查询慢或失败都不能拖住正常校准。"""
        if finished_init.wait(_INIT_SECONDS):
            return
        try:
            _, pid, initial_read = marker.split()
            worker = psutil.Process(int(pid))
            if worker != launcher and worker.parent() != launcher:
                return
            cache = loaded_cache(worker, int(initial_read))
            if cache is not None and worker.is_running() and not finished_init.is_set():
                events.put(cache)
        except (OSError, psutil.Error, ValueError, RuntimeError) as error:
            logger.debug("Cannot confirm Intel shader cache: {}", error)

    def read_stderr() -> None:
        """单独处理阶段通知，保留其余诊断，结束或失败后撤销检查。"""
        try:
            with launcher.stderr:
                for line in launcher.stderr:
                    if monitor and line.startswith(_START):
                        threading.Thread(target=inspect, args=(line,), daemon=True).start()
                    elif line.strip() == _END:
                        finished_init.set()
                    else:
                        stderr.append(line)
        finally:
            finished_init.set()

    def read_stdout() -> None:
        """读取结果至 EOF，主线程等待此事件或异常缓存证据。"""
        try:
            with launcher.stdout:
                stdout.append(launcher.stdout.read())
        finally:
            events.put(None)

    readers = [threading.Thread(target=fn, daemon=True) for fn in (read_stderr, read_stdout)]
    cache = None
    try:
        for reader in readers:
            reader.start()
        with launcher.stdin:
            launcher.stdin.write(json.dumps(request))
        while True:
            candidate = events.get(timeout=max(0, cutoff - time.monotonic()))
            if candidate is None:
                break
            if not finished_init.is_set() and launcher.poll() is None:
                cache = candidate
                break
        if cache is None:
            launcher.wait(timeout=max(0, cutoff - time.monotonic()))
    finally:
        finished_init.set()
        if launcher.poll() is None:
            _stop(launcher, deadline)
        for reader in readers:
            if reader.ident is not None:
                reader.join(timeout=max(0, deadline - time.monotonic()))
    if any(t.is_alive() for t in readers):
        raise TimeoutError("Calibration pipes did not close")
    return subprocess.CompletedProcess(command, launcher.returncode, "".join(stdout), "".join(stderr)), cache


def run_intel_calibration(
    command: list[str], request: dict[str, Any], env: dict[str, str], timeout: float
) -> subprocess.CompletedProcess[str]:
    """首轮 GPU 优先，确认异常并退出后排他备份；仅用剩余时间按原顺序重测一次。"""
    deadline = time.monotonic() + timeout
    try:
        first = dict(request, gpu_first=True, monitor_dml=True)
        result, cache = _attempt(command, first, env, deadline, True)
        if cache is None or result.returncode == 0:
            return result
        if time.monotonic() >= deadline - _EXIT_RESERVE:
            raise TimeoutError("No time left for recovery")
        try:
            backup_cache(cache)
        except OSError as error:
            logger.warning("Intel shader cache unchanged ({}), retrying calibration once", error)
        else:
            logger.warning("Slow Intel DML initialization, shader cache backed up to {}. Retrying once.", cache.backup)
        result, _ = _attempt(command, request, env, deadline, False)
    except (TimeoutError, queue.Empty, subprocess.TimeoutExpired) as error:
        raise subprocess.TimeoutExpired(command, timeout) from error
    return result
