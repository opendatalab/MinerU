# Copyright (c) Opendatalab. All rights reserved.
"""在已确定的物理格内恢复短横和勾叉，不改变表格结构。"""

from collections import Counter
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from docvortex.image import gray_image


class SymbolCell(NamedTuple):
    """只接收未合并的单元格，行列编号来自结构模型。"""

    row: int
    col: int
    text: str
    bounds: Sequence[float]


def _has_dash(image: np.ndarray, bounds: Sequence[float], height: float) -> bool:
    """检查格内是否只有一段连续短横，排除边框、刻度点和省略号。"""
    x, y, r, b = map(round, bounds)
    crop = image[max(0, y + 2) : max(0, b - 2), max(0, x + 2) : max(0, r - 2)]
    if min(crop.shape[:2]) < 6:
        return False
    if crop.ndim == 3:
        crop = gray_image(crop, color_order="bgr")
    if int(crop.max()) - int(crop.min()) < 60:
        return False
    ink = crop < float(np.median(crop)) - 60
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    if not len(rows) or rows[0] == 0 or rows[-1] == crop.shape[0] - 1 or cols[0] == 0 or cols[-1] == crop.shape[1] - 1:
        return False
    w, h = cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1
    if len(cols) != w or len(rows) != h:
        return False
    if not (0.15 * height <= w <= 1.1 * height and 2 * h <= w and h <= 0.25 * height):
        return False
    return bool(ink.sum() >= max(5, 0.55 * w * h))


def recover_cell_symbols(image: np.ndarray, cells: dict[int, SymbolCell], text_height: float | None) -> dict[int, str]:
    """在转正后的灰度图或 BGR 图上复核普通单元格，仅返回需要更新的文字。"""
    counts = Counter(cell.text for cell in cells.values())
    visible = len(cells) - counts[""]
    if counts["√"] >= 2 and counts["×"] >= 2 and 3 * (counts["√"] + counts["×"]) >= visible:
        marks = [cell for cell in cells.values() if cell.text in ("√", "×")]
        rows = {cell.row for cell in marks}
        cols = {cell.col for cell in marks}
        replacements = {"V": "√", "レ": "√", "X": "×"}
        return {
            i: replacements[cell.text]
            for i, cell in cells.items()
            if cell.text in replacements and cell.row in rows and cell.col in cols
        }

    # 已识别的 "-" 也须通过图像复核，才能为其他格的占位横线提供证据。
    dash_candidates = ("", "一", "-", "–", "—")
    candidate_count = sum(counts[text] for text in dash_candidates)
    if not text_height or candidate_count < 2 or candidate_count == counts["-"]:
        return {}
    # 允许带单位的数值和括号负数，排除“项目1”这类仅在文字中夹有数字的标题。
    numbers = [cell for cell in cells.values() if cell.text.lstrip(" +-−(（")[:1].isdecimal()]
    if len(numbers) < 5 or 3 * len(numbers) < visible:
        return {}
    rows = {cell.row for cell in numbers}
    cols = {cell.col for cell in numbers}
    dashes = [
        i
        for i, cell in cells.items()
        if cell.text in dash_candidates and cell.row in rows and cell.col in cols and _has_dash(image, cell.bounds, text_height)
    ]
    if len(dashes) < 2:
        return {}
    return {i: "-" for i in dashes if cells[i].text != "-"}
