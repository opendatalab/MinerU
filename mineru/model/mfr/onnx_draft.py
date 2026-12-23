# Copyright (c) Opendatalab. All rights reserved.
"""Plus-M Lite 的草稿验证。CPU 只绑定当前批的缓存，GPU 共用逐行提交规则。"""

from __future__ import annotations

import math
import mmap
import sys
from typing import TYPE_CHECKING

import numpy as np

from .utils import REPEAT_HISTORY, has_repeating_tail

if TYPE_CHECKING:
    import onnxruntime as ort

__all__ = ["CPUBlockDecoder", "LIMIT", "commit_block"]

LIMIT = 2560
_CHUNK = 128
_KEYS = tuple(f"{i}_{j}" for i in range(6) for j in range(2))


def _empty_cache(count: int, capacity: int) -> np.ndarray:
    """未使用的位置仍参与矩阵乘，始终返回全零缓存，避免 NaN 穿过因果掩码。"""
    shape = (12, count, 16, capacity, 32)
    if sys.platform == "darwin":
        # macOS 会留存旧的大块分配。匿名映射由 ndarray 持有，最后的绑定和视图释放后即可回收。
        storage = mmap.mmap(-1, math.prod(shape) * np.dtype(np.float32).itemsize)
        return np.ndarray(shape, dtype=np.float32, buffer=storage)
    return np.zeros(shape, dtype=np.float32)


def commit_block(
    ids: np.ndarray,
    rows: np.ndarray,
    cursor: np.ndarray,
    active: np.ndarray,
    current: np.ndarray,
    draft: np.ndarray,
    main: np.ndarray,
    proposals: np.ndarray,
    spacing: np.ndarray | None,
    *,
    synchronized: bool = False,
) -> None:
    """只接受连续匹配前缀和主模型给出的首个纠正词，逐词处理块内的终止条件。"""
    live = np.flatnonzero(active)
    width = main.shape[1]
    if synchronized:
        # 同步对照图要求每行共享同一位置，只有所有活跃行都接受才能再前进一位。
        valid = (main[live, :-1] == draft[live]) & (main[live, :-1] != 2)
        rejected = np.flatnonzero(~np.all(valid, axis=0))
        if rejected.size:
            width = int(rejected[0]) + 1
    for row in live:
        pos = int(cursor[row])
        output = ids[rows[row]]
        take = 1
        if pos:
            for i in range(width - 1):
                if main[row, i] == 2 or main[row, i] != draft[row, i]:
                    break
                take += 1
        for word in main[row, :take]:
            pos += 1
            output[pos] = word if pos < LIMIT else 2
            if output[pos] != 2 and pos >= 512 and pos % 256 == 0:
                recent = output[pos - 255 : pos + 1]
                if pos % 512 == 0:
                    if any(np.array_equal(recent[p:], recent[:-p]) for p in range(1, 33)):
                        output[pos] = 2
                elif spacing is not None and np.all(recent == spacing, axis=1).any():
                    output[pos] = 2
                if output[pos] != 2 and pos >= 768:
                    history = output[max(1, pos + 1 - REPEAT_HISTORY) : pos + 1]
                    if has_repeating_tail(history.tolist()):
                        output[pos] = 2
            if output[pos] == 2:
                active[row] = False
                break
        if active[row]:
            current[row, 0] = output[pos]
            # CPU 由图内 Gather 选择最后接受位置，GPU 图一次返回所有位置的候选。
            draft[row] = proposals[row] if proposals.ndim == 2 else proposals[row, take - 1]
        cursor[row] = pos


class CPUBlockDecoder:
    """单次调用持有自己的绑定、交叉注意力输入和自注意力缓存，允许多个批次独立解码。"""

    def __init__(self, session: ort.InferenceSession, cross_names: list[str], spacing: np.ndarray) -> None:
        """校验固定缓存的图接口，不能把旧版整段解码图当成一步验证图。"""
        inputs = session.get_inputs()
        outputs = session.get_outputs()
        expected = [*cross_names, *(f"past_{key}" for key in _KEYS), "cursor", "current_token", "proposals"]
        present = [*(f"decoder/present_{key}" for key in _KEYS), "lite_argmax", "next_proposals"]
        if [x.name for x in inputs] != expected or [x.name for x in outputs] != present:
            raise ValueError("Unexpected Plus-M CPU draft graph interface")
        self.k = inputs[-1].shape[1]
        if self.k not in (2, 4) or outputs[-2].shape[1] != self.k + 1 or outputs[-1].shape[1] != self.k:
            raise ValueError("Inconsistent Plus-M CPU draft width")
        self.session = session
        self.spacing = spacing

    def _bind(
        self,
        feeds: dict[str, np.ndarray],
        cache: np.ndarray,
        cursor: np.ndarray,
        current: np.ndarray,
        draft: np.ndarray,
        main: np.ndarray,
        proposals: np.ndarray,
    ) -> ort.IOBinding:
        """同一层的过去和现在绑定同一块内存，ScatterND 只更新本轮验证的列。"""
        binding = self.session.io_binding()
        for name, data in feeds.items():
            binding.bind_cpu_input(name, data)
        for key, data in zip(_KEYS, cache, strict=True):
            binding.bind_cpu_input(f"past_{key}", data)
            binding.bind_output(f"decoder/present_{key}", "cpu", 0, np.float32, data.shape, data.ctypes.data)
        binding.bind_cpu_input("cursor", cursor[:, None])
        binding.bind_cpu_input("current_token", current)
        binding.bind_cpu_input("proposals", draft)
        for name, data in (("lite_argmax", main), ("next_proposals", proposals)):
            binding.bind_output(name, "cpu", 0, np.int64, data.shape, data.ctypes.data)
        return binding

    def decode(self, feeds: dict[str, np.ndarray]) -> np.ndarray:
        """共享历史只在扩容时复制，结束行立即退出，后续结果按原批内行号回填。"""
        count = len(next(iter(feeds.values())))
        if not 1 <= count <= 8:
            raise ValueError("Expected one to eight formulas")
        rows = np.arange(count)
        active = np.ones(count, dtype=bool)
        ids = np.ones((count, LIMIT + 1), dtype=np.int64)
        ids[:, 0] = 0
        cursor = np.zeros(count, dtype=np.int64)
        current = np.zeros((count, 1), dtype=np.int64)
        draft = np.ones((count, self.k), dtype=np.int64)
        main = np.empty((count, self.k + 1), dtype=np.int64)
        proposals = np.empty_like(draft)
        cache = np.empty((12, count, 16, 0, 32), dtype=np.float32)
        binding = None
        for _ in range(LIMIT):
            needed = int(cursor.max()) + self.k + 1
            if needed > cache.shape[3]:
                capacity = ((needed + _CHUNK - 1) // _CHUNK) * _CHUNK
                bigger = _empty_cache(len(rows), capacity)
                bigger[:, :, :, : cache.shape[3]] = cache
                cache = bigger
                binding = None
            if binding is None:
                binding = self._bind(feeds, cache, cursor, current, draft, main, proposals)
            self.session.run_with_iobinding(binding)
            commit_block(ids, rows, cursor, active, current, draft, main, proposals, self.spacing)
            if not active.any():
                return ids
            if not active.all():
                # 只向前搬移，未移动的行不复制。不把非连续切片交给 OrtValue。
                keep = np.flatnonzero(active)
                for dest, src in enumerate(keep):
                    if src != dest:
                        cache[:, dest] = cache[:, src]
                cache = cache[:, : len(keep)]
                feeds = {key: data[keep] for key, data in feeds.items()}
                rows, cursor, current, draft = rows[keep], cursor[keep], current[keep], draft[keep]
                main, proposals = main[: len(keep)], proposals[: len(keep)]
                active = np.ones(len(keep), dtype=bool)
                binding = None
        raise RuntimeError("Plus-M CPU draft decoder failed to stop")
