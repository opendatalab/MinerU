# Copyright (c) Opendatalab. All rights reserved.
"""仅在 Advanced 使用 VLM 版面的页面上，用已有的 V4 框复核分类冲突。"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from docvortex.geometry import calculate_overlap_area_2_minbox_area_ratio as overlap
from docvortex.geometry import calculate_overlap_area_in_bbox1_area_ratio as coverage
from docvortex.geometry import normalize_bbox

from ....types import BBox, BlockType

_Block = dict[str, Any]


def _recover_header_titles(
    blocks: list[_Block], local: list[_Block], native_title_check: Callable[[list[BBox]], bool] | None
) -> None:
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
            and (native_title_check is not None or (isinstance(b.get("content"), str) and b["content"].strip()))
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
        # TXT 的页眉尚未回填，只有每个片段都有可见文字时才合框，交给正常标题流程组行。
        if native_title_check is not None and not native_title_check(boxes):
            continue
        blocks[indices[0] : indices[-1] + 1] = [
            {
                "type": title["type"],
                "level": 1 if title["type"] == BlockType.DOC_TITLE else 2,
                "bbox": union,
                "content": None if native_title_check is not None else " ".join(b["content"].strip() for b in parts),
            }
        ]


def _recover_page_footnotes(blocks: list[_Block], local: list[_Block]) -> None:
    """只在下半页确认脚注，按同栏几何向下补判，保持 VLM 原有分块和阅读顺序。"""
    notes = [b["bbox"] for b in local if b["type"] == BlockType.PAGE_FOOTNOTE and not b.get("angle")]
    if not notes and not any(b["type"] == BlockType.PAGE_FOOTNOTE for b in blocks):
        return

    barriers = [b["bbox"] for b in local if b["type"] not in {BlockType.TEXT, BlockType.PAGE_FOOTNOTE} or b.get("angle")]
    lower = [(box, b) for b in blocks if (box := normalize_bbox(b.get("bbox"))) is not None and box[1] >= 0.5]
    lower.sort(key=lambda item: item[0][1])
    starts: set[int] = set()
    eligible: set[int] = set()
    for i, (box, block) in enumerate(lower):
        if block.get("angle") or block["type"] not in {BlockType.TEXT, BlockType.PAGE_FOOTNOTE}:
            continue
        if block["type"] == BlockType.TEXT:
            # V4 已明确覆盖的页脚、题注等不能当作脚注漏框。
            if any(coverage(box, barrier) >= 0.9 for barrier in barriers):
                continue
            # V4 可能把相邻的小图标也框进脚注，允许反向覆盖略低，但不吸收大框内的零散文字。
            matches = [note for note in notes if coverage(box, note) >= 0.9 and coverage(note, box) >= 0.75]
            if len(matches) > 1:
                continue
            if matches:
                block["type"] = BlockType.PAGE_FOOTNOTE
        eligible.add(i)
        if block["type"] == BlockType.PAGE_FOOTNOTE:
            starts.add(i)

    for i, ((left, _, right, bottom), _) in enumerate(lower):
        if i not in starts:
            continue
        # 始终按首个脚注的横向范围判断同栏。短行只能推进纵向位置，不能把范围扩展到邻栏。
        for j in range(i + 1, len(lower)):
            box, block = lower[j]
            x0, top, x1, end = box
            # 按页高容许相邻框最多间隔 1.5% 或轻微重叠 0.5%。
            if top - bottom > 0.015:
                break
            shared = min(x1, right) - max(x0, left)
            if shared <= 0:
                continue
            if shared < 0.8 * (x1 - x0) or top < bottom - 0.005:
                break
            if j not in eligible:
                break
            starts.discard(j)
            block["type"] = BlockType.PAGE_FOOTNOTE
            bottom = end


def review_advanced_layout(
    blocks: list[_Block],
    local: list[_Block],
    *,
    native_title_check: Callable[[list[BBox]], bool] | None = None,
) -> None:
    """依据原始正文判断页眉，再恢复脚注。图、表及其注释沿用 VLM 的判定。"""
    _recover_header_titles(blocks, local, native_title_check)
    _recover_page_footnotes(blocks, local)
