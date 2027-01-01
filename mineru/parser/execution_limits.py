"""解析执行与客户端等待使用的显式时间预算。"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Protocol

DEFAULT_TASK_TIMEOUT_SECONDS = 3600
DEFAULT_MODEL_IDLE_TIMEOUT_SECONDS = 0
MODEL_IDLE_TIMEOUT_ENV = "MINERU_MODEL_IDLE_TIMEOUT_SECONDS"


def validate_timeout(value: float, name: str) -> float:
    """拒绝布尔值、非有限值和非正数，Python 调用允许精确到小数秒。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def resolve_model_idle_timeout_seconds(value: float | None = None) -> float:
    """显式参数优先于环境变量；零禁用空闲自动卸载，负数和非有限值立即报错。"""
    if value is None:
        raw = os.environ.get(MODEL_IDLE_TIMEOUT_ENV)
        if raw is None:
            return float(DEFAULT_MODEL_IDLE_TIMEOUT_SECONDS)
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"{MODEL_IDLE_TIMEOUT_ENV} must be a finite non-negative number") from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("model_idle_timeout_seconds must be a finite non-negative number")
    return float(value)


@dataclass(frozen=True)
class ExecutionLease:
    """同机父子进程共享单调时钟，文件身份用于关联 Router 的执行记录。"""

    execution_id: str
    file_id: str
    deadline: float


class ExecutionReporter(Protocol):
    """仅报告生命周期，不传递文档内容或模型对象。"""

    def execution_started(self, lease: ExecutionLease) -> None:
        """报告取得解析名额后的实际执行期限。"""
        ...

    def execution_finished(self, execution_id: str) -> None:
        """仅在实际执行及清理结束后撤销期限。"""
        ...

    def execution_timed_out(self, lease: ExecutionLease) -> None:
        """保留超时身份，即使取消马上完成也不能丢失父进程恢复原因。"""
        ...


__all__ = [
    "DEFAULT_MODEL_IDLE_TIMEOUT_SECONDS",
    "DEFAULT_TASK_TIMEOUT_SECONDS",
    "ExecutionLease",
    "ExecutionReporter",
    "MODEL_IDLE_TIMEOUT_ENV",
    "resolve_model_idle_timeout_seconds",
    "validate_timeout",
]
