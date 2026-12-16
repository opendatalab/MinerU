# Adapted from LynxTSR and RapidDoc (Apache-2.0), modified for MinerU. See NOTICE.
"""LynxTSR cell geometry and text ordering, adapted from upstream table.py."""

from collections.abc import Iterable
from typing import Any

import numpy as np

from .....integrations.table_text import join_cell_lines
from ..cell_ocr import side_image
from . import decode


def build_cells(
    grid: np.ndarray, row_edges: list[float], column_edges: list[float], tokens: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """按网格合并关系构造物理格，再将 OCR 框按中心点归入对应单元格。"""
    nr, nc = grid.shape
    owner = np.full((nr, nc), -1, dtype=np.int32)
    cells = []

    def add(r: int, c: int, r1: int, c1: int) -> None:
        """写入不重叠的单元格并更新行列归属。"""
        owner[r:r1, c:c1] = len(cells)
        cells.append(
            {
                "row_nums": range(r, r1),
                "column_nums": range(c, c1),
                "bbox": [column_edges[c], row_edges[r], column_edges[c1], row_edges[r1]],
                "spans": [],
            }
        )

    for r, c in np.argwhere(grid == decode.START):
        if owner[r, c] >= 0:
            continue
        c1, r1 = c + 1, r + 1
        while c1 < nc and grid[r, c1] == decode.LEFT and owner[r, c1] < 0:
            c1 += 1
        while (
            r1 < nr
            and grid[r1, c] == decode.UP
            and not (owner[r1, c:c1] >= 0).any()
            and not (grid[r1, c:c1] == decode.START).any()
        ):
            r1 += 1
        add(r, c, r1, c1)

    for r, c in np.argwhere(owner < 0):
        add(r, c, r + 1, c + 1)

    inner_rows = np.asarray(row_edges[1:-1])
    inner_columns = np.asarray(column_edges[1:-1])
    for token in tokens:
        x0, y0, x1, y1 = token["bbox"]
        r = np.searchsorted(inner_rows, (y0 + y1) / 2, side="right")
        c = np.searchsorted(inner_columns, (x0 + x1) / 2, side="right")
        cells[owner[r, c]]["spans"].append(token)

    return cells


def _cjk(c: str) -> bool:
    """判断字符是否适合与相邻中日韩字符紧接。"""
    return (
        "\u3040" <= c <= "\u30ff" or "\u3400" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7a3" or "\U00020000" <= c <= "\U000323af"
    )


def _join_parts(parts: Iterable[str]) -> str:
    """同一行保持中文紧接，分开的数字和英文单词用空格分隔。"""
    result = []
    for part in parts:
        if not part:
            continue
        if result:
            previous = result[-1]
            left, right = previous[-1], part[0]
            compact = (
                left.isspace()
                or right.isspace()
                or (_cjk(left) and _cjk(right))
                or (
                    len(previous) >= 2
                    and previous[-2].isascii()
                    and right.isascii()
                    and right.isdigit()
                    and ((left == "." and previous[-2].isdigit()) or (left == "-" and previous[-2].isalnum()))
                )
            )
            if not compact:
                result.append(" ")
        result.append(part)
    return "".join(result)


def order_text(spans: list[dict[str, Any]]) -> str:
    """左右并排的图文按块排序，其余内容按纵向中心划行。"""
    if len(spans) >= 3:
        objects = {i: span.get("image_bbox") for i, span in enumerate(spans) if span.get("atomic")}
        if objects:
            side = side_image([span["bbox"] for span in spans], objects)
            if side:
                index, position = side
                image = spans[index]["text"]
                text = _order_lines(spans[:index] + spans[index + 1 :])
                return image + text if position == "left" else text + image
    return _order_lines(spans)


def _order_lines(spans: list[dict[str, Any]]) -> str:
    """按纵向中心划行，同一行从左到右排序。"""
    words = []
    for span in spans:
        x0, y0, _, y1 = span["bbox"]
        words.append(((y0 + y1) / 2, x0, abs(y1 - y0), span["text"]))
    lines = []
    current = []
    top, height = 0.0, 0.0
    for cy, x0, h, text in sorted(words):
        if current and cy - top > 0.5 * max(height, h, 1e-6):
            lines.append(current)
            current = []
        if not current:
            top, height = cy, h
        current.append((x0, text))
    if current:
        lines.append(current)
    ordered = (_join_parts(text for _, text in sorted(line)) for line in lines)
    return join_cell_lines(ordered)
