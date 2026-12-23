# Copyright (c) Opendatalab. All rights reserved.
"""OCR 批次规划与有界 CPU 预处理。"""

from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

import numpy as np

_T = TypeVar("_T")
_U = TypeVar("_U")


def detection_batches(
    images: list[np.ndarray],
    limit: int,
    output_size: Callable[[int, int], tuple[int, int]],
    *,
    flush_full: bool = False,
) -> list[list[int]]:
    """只按尺寸分桶，保留同尺寸原图顺序，不提前物化整窗的浮点图像。"""
    groups: dict[tuple[int, int], list[int]] = {}
    batches: list[list[int]] = []
    for index, image in enumerate(images):
        h, w = image.shape[:2]
        size = output_size(h, w) if h and w else (h, w)
        indices = groups.setdefault(size, [])
        indices.append(index)
        # ONNX 原来满桶即发，Torch 按尺寸首次出现的顺序逐桶执行。
        if flush_full and len(indices) == limit:
            batches.append(groups.pop(size))
    for indices in groups.values():
        batches.extend(indices[i : i + limit] for i in range(0, len(indices), limit))
    return batches


def prepare_batches(
    batches: Sequence[_T], prepare: Callable[[_T], _U], *, prefetch: bool
) -> Generator[_U, None, None]:
    """仅让下一批 CPU 预处理与本批推理重叠，调用方在提前退出时关闭生成器并收回线程。"""
    if not prefetch or len(batches) < 2:
        yield from map(prepare, batches)
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ocr-prep") as worker:
        it = iter(batches)
        ready = prepare(next(it))
        for batch in it:
            future = worker.submit(prepare, batch)
            yield ready
            ready = future.result()
        yield ready


__all__ = ["detection_batches", "prepare_batches"]
