# Copyright (c) Opendatalab. All rights reserved.
"""用 PDF 原生文字行复核 Advanced 表格中多行型号缺失的分隔。"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from itertools import pairwise

from docvortex.analyzers.pdf import PDFTextEvidence, PDFTextLine

from .....integrations.table_text import join_cell_lines
from .....types import BBox

# VLM 归一化坐标量化后，预测框可能略小于 PDF 的实际表框。
_EDGE_TOLERANCE_PT = 2.0


def _table_rules(bbox: BBox, evidence: PDFTextEvidence) -> tuple[list[float], list[float]]:
    """只取穿过表框大半宽度或高度的分隔线，排除表内插图的短线。"""
    if evidence.vector_geometry is None:
        return [], []
    left, top, right, bottom = bbox
    xs, ys = set(), set()
    for rule in evidence.vector_geometry.drawing_lines:
        x0, y0, x1, y1 = rule.bbox
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        if rule.orientation == "horizontal" and top - _EDGE_TOLERANCE_PT <= y <= bottom + _EDGE_TOLERANCE_PT:
            if min(x1, right) - max(x0, left) > (right - left) / 2:
                ys.add(y)
        elif rule.orientation == "vertical" and left - _EDGE_TOLERANCE_PT <= x <= right + _EDGE_TOLERANCE_PT:
            if min(y1, bottom) - max(y0, top) > (bottom - top) / 2:
                xs.add(x)
    return sorted(xs), sorted(ys)


def _looks_like_identifiers(parts: list[str]) -> bool:
    """要求各行都含数字，且每行都是混合编号，或有数字编号及其字母变体相互印证。"""
    if not all(any(c.isdecimal() for c in part) for part in parts):
        return False
    codes = [p for p in parts if p.isalnum() and any(c.isalpha() for c in p)]
    numbers = {p for p in parts if p.isdecimal()}
    return len(codes) == len(parts) or any(digits in numbers for code in codes for digits in re.findall(r"\d+", code))


def _spaced_text(text: str, lines: list[PDFTextLine]) -> str:
    """只接受上下分离、横向重叠且逐字匹配的完整行，禁止替换型号字符。"""
    lines.sort(key=lambda line: line.bbox[1])
    for upper, lower in pairwise(lines):
        a, b = upper.bbox, lower.bbox
        if a[3] > b[1] or min(a[2], b[2]) <= max(a[0], b[0]):
            return text
    parts = [line.text.strip() for line in lines]
    # PDF 行是明文，不能把字面量实体交给按 HTML 解释输入的 OCR 拼行逻辑。
    if "".join(parts) != text or any(c in text for c in "&<>\u00ad"):
        return text
    if re.fullmatch(r"\d+[eE]\d+", text) or not _looks_like_identifiers(parts):
        return text
    return join_cell_lines(parts)


def restore_table_cell_spaces(html: str, bbox: BBox, evidence: PDFTextEvidence) -> str:
    """仅在原生网格和 VLM 行列数一致时按格核验，保留模型的结构和所有富内容。"""
    if not html or not evidence.lines:
        return html
    xs, ys = _table_rules(bbox, evidence)
    if len(xs) < 2 or len(ys) < 2:
        return html

    cells: dict[tuple[int, int], list[PDFTextLine]] = defaultdict(list)
    for line in evidence.lines:
        x0, y0, x1, y1 = line.bbox
        col, row = bisect_right(xs, x0) - 1, bisect_right(ys, y0) - 1
        if not (0 <= col < len(xs) - 1 and 0 <= row < len(ys) - 1):
            continue
        if not line.angle and x1 <= xs[col + 1] and y1 <= ys[row + 1]:
            cells[row, col].append(line)

    if not any(len(lines) > 1 for lines in cells.values()):
        return html
    from docvortex.content.table import build_table_state_from_html

    state = build_table_state_from_html(html)
    if state is None or len(state.rows) != len(ys) - 1 or state.total_cols != len(xs) - 1:
        return html
    if state.soup.find(attrs={"rowspan": True}) or len(state.soup.find_all("table")) != 1:
        return html

    # 只替换已逐字核对的单元格，邻格的实体、公式和图片保留原始拼写。
    starts = [0, *(m.end() for m in re.finditer("\n", html))]
    output: list[str] = []
    cursor = 0
    for row, tr in enumerate(state.rows):
        if state.row_effective_cols[row] != state.total_cols:
            continue
        for col, cell in enumerate(tr.find_all(["td", "th"], recursive=False)):
            # 跨列格之后的 DOM 下标与物理列号不再一一对应。
            if cell.has_attr("colspan"):
                break
            lines = cells.get((row, col))
            if not lines or len(lines) < 2 or cell.find() or not cell.string:
                continue
            spaced = _spaced_text(str(cell.string), lines)
            if spaced == cell.string or not cell.sourceline or cell.sourcepos is None:
                continue
            if cell.sourceline > len(starts):
                continue
            start = starts[cell.sourceline - 1] + cell.sourcepos
            original = str(cell)
            if start < cursor or not html.startswith(original, start):
                continue
            cell.string = spaced
            output.extend((html[cursor:start], str(cell)))
            cursor = start + len(original)
    if not output:
        return html
    output.append(html[cursor:])
    return "".join(output)
