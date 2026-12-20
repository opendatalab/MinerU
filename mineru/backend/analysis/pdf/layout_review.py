# Copyright (c) Opendatalab. All rights reserved.
"""仅在 Advanced 使用 VLM 版面的页面上，用已有的 V4 框复核分类冲突。"""

from __future__ import annotations

from typing import Any

from docvortex.geometry import calculate_overlap_area_2_minbox_area_ratio as overlap
from docvortex.geometry import calculate_overlap_area_in_bbox1_area_ratio as coverage
from docvortex.geometry import normalize_bbox

from ....types import BlockType

_Block = dict[str, Any]


def _recover_header_titles(blocks: list[_Block], local: list[_Block]) -> None:
    """正文缺失时，要求连续的非空页眉片段与一个本地标题双向吻合。"""
    if any(b["type"] in {BlockType.TEXT, BlockType.REF_TEXT, BlockType.LIST, BlockType.CODE} for b in blocks):
        return
    for title in local:
        if title["type"] not in {BlockType.DOC_TITLE, BlockType.PARAGRAPH_TITLE} or title.get("angle"):
            continue
        box = title["bbox"]
        if any(b["type"] == BlockType.HEADER and overlap(box, b["bbox"]) >= 0.5 for b in local):
            continue
        indices = [
            i
            for i, b in enumerate(blocks)
            if b["type"] == BlockType.HEADER
            and not b.get("angle")
            and isinstance(b.get("content"), str)
            and b["content"].strip()
            and (bbox := normalize_bbox(b.get("bbox"))) is not None
            and coverage(bbox, box) >= 0.5
        ]
        if not indices or indices[-1] - indices[0] + 1 != len(indices):
            continue
        parts = [blocks[i] for i in indices]
        boxes = [b["bbox"] for b in parts]
        if any(left[2] > right[0] for left, right in zip(boxes, boxes[1:])):
            continue
        union = [boxes[0][0], min(b[1] for b in boxes), boxes[-1][2], max(b[3] for b in boxes)]
        if coverage(box, union) < 0.8 or coverage(union, box) < 0.6:
            continue
        blocks[indices[0] : indices[-1] + 1] = [
            {
                "type": title["type"],
                "level": 1 if title["type"] == BlockType.DOC_TITLE else 2,
                "bbox": union,
                "content": " ".join(b["content"].strip() for b in parts),
            }
        ]


def _plain_rows(content: str, *, dense: bool) -> list[list[str]] | None:
    """复用表格结构读取纯文本行，带表头、跨行、富内容或不明确的结构保持原样。"""
    from docvortex.content.table import build_table_state_from_html

    if not content.startswith("<table>") or not content.endswith("</table>"):
        return None
    state = build_table_state_from_html(content)
    if state is None or (not dense and len(state.rows) < 6) or (dense and state.total_cols > 2):
        return None
    if len(state.soup.find_all("table")) != 1 or state.soup.find(["th", "caption", "thead"]):
        return None
    rows = []
    for row in state.rows:
        cells = row.find_all("td", recursive=False)
        if not cells:
            return None
        for cell in cells:
            # 密集名单常用整行跨列表示分组名，保留该行原文。
            if cell.find() or cell.has_attr("rowspan"):
                return None
            if cell.has_attr("colspan") and not (dense and len(cells) == 1 and cell["colspan"] == str(state.total_cols)):
                return None
        values = [cell.get_text(strip=True) for cell in cells]
        # 每个非空字段都应含文字，保留带独立数值列的表格。
        if not any(values) or any(value and not any(c.isalpha() for c in value) for value in values):
            return None
        rows.append(values)
    # 结构读取可能容忍游离在单元格外的文字，无法无损提取时保留原表。
    if "".join(cell for row in rows for cell in row) != state.soup.get_text(strip=True):
        return None
    return rows


def _list_entries(rows: list[list[str]], boxes: list[list[float]]) -> list[_Block]:
    """仅在 V4 独立词条框与识别行逐行对齐时，按 V4 阅读顺序保留每条的几何。"""
    n = len(rows)
    if len(boxes) == 2 * n:
        # 两栏必须左右分离、逐行相交。每栏一对字段，末尾允许有零星补充项。
        if any(a[2] > b[0] or min(a[3], b[3]) <= max(a[1], b[1]) for a, b in zip(boxes[:n], boxes[n:])):
            return []
        if any(len(row) not in (4, 5) or not all(row[:4]) for row in rows) or all(any(row[4:]) for row in rows):
            return []
        rows = [row[:2] for row in rows] + [row[2:] for row in rows]
    elif len(boxes) != n or any(len(row) > 2 for row in rows):
        return []
    if any(i % n and box[1] <= boxes[i - 1][1] for i, box in enumerate(boxes)):
        return []
    return [
        {"type": BlockType.TEXT, "bbox": list(box), "content": " ".join(filter(None, row))}
        for box, row in zip(boxes, rows, strict=True)
    ]


def review_advanced_layout(blocks: list[_Block], local: list[_Block]) -> None:
    """保留 VLM 的阅读顺序和识别文字，只改判有明确局部证据的页眉和表格。"""
    _recover_header_titles(blocks, local)
    tables = [(i, b) for i, b in enumerate(blocks) if b["type"] == BlockType.TABLE]
    if not tables:
        return
    # 名单页会把标题下的每段都识别为独立小表，单个小表可能只对应一个正文框。
    dense = (
        len(tables) >= 8
        and sum(b["type"] == BlockType.PARAGRAPH_TITLE for b in local) >= len(tables)
        and not any(b["type"] == BlockType.TABLE for b in local)
    )
    # 倒序替换，避免展开前一个候选后改变后续块的下标。
    for index, table in reversed(tables):
        box = normalize_bbox(table.get("bbox"))
        if box is None or table.get("angle") or table.get("cell_merge") or not isinstance(table.get("content"), str):
            continue
        if any(
            b["type"] in {BlockType.TABLE, BlockType.IMAGE, BlockType.CHART, BlockType.EQUATION}
            and overlap(box, b["bbox"]) >= 0.3
            for b in local
        ):
            continue
        words = [b["bbox"] for b in local if b["type"] == BlockType.TEXT and overlap(box, b["bbox"]) >= 0.75]
        if (not dense and len(words) < 8) or sum(coverage(box, word) for word in words) < 0.6:
            continue
        rows = _plain_rows(table["content"].strip(), dense=dense)
        if not rows:
            continue
        if dense:
            # 密集名单的段落与表格行不一一对应，保留原段落和原框。
            text = "\n".join(" ".join(filter(None, row)) for row in rows).strip()
            if text:
                blocks[index] = {"type": BlockType.TEXT, "bbox": table["bbox"], "content": text}
        elif entries := _list_entries(rows, words):
            blocks[index : index + 1] = entries
