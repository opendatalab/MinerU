# Adapted from LynxTSR and RapidDoc (Apache-2.0), modified for MinerU. See NOTICE.
"""Grid-guided OCR adapted from LynxTSR's ocr/grid.py. See LICENSE and NOTICE."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from docvortex.image import gray_image

from ..cell_ocr import Box, ink_mask, recognize_lines, text_lines
from .grid import order_text


def _pieces(grey: np.ndarray, box: Box, edges: np.ndarray) -> list[Box]:
    """从跨列 OCR 框内寻找与列界相邻的空隙并生成分割片段。"""
    x0, y0, x1, y1 = box
    height = y1 - y0
    inset = round(0.12 * height)
    line = grey[y0 + inset : y1 - inset, x0:x1]
    free = np.flatnonzero(~ink_mask(line).any(axis=0)) + x0
    gaps = []
    for edge in edges:
        near = free[(free >= np.floor(edge - 0.35 * height)) & (free <= np.ceil(edge + 0.35 * height))]
        if not len(near):
            continue
        left, right = near[near <= edge], near[near >= edge]
        gaps.append((int(left[-1] if len(left) else right[0]), int(right[0] if len(right) else left[-1])))
    if not gaps:
        return []

    pieces = []
    start = x0
    for end, next_start in [*gaps, (x1, x1)]:
        if end - start > 0.15 * height and ink_mask(line[:, start - x0 : end - x0]).any():
            pieces.append((start, y0, end, y1))
        start = max(start, next_start)
    return pieces


def _overlaps_protected_region(box: Box, regions: list[Sequence[float]]) -> bool:
    """防止空格补读覆盖图片、公式或已保留的跨格文字。"""
    x0, y0, x1, y1 = box
    return any(min(x1, r) > max(x0, left) and min(y1, b) > max(y0, t) for left, t, r, b in regions)


def refine_cell_text(
    image: np.ndarray, cells: list[dict[str, Any]], rows: list[float], columns: list[float], ocr_engine: Any
) -> None:
    """先拆分有留白的跨列文字，再对有墨迹的空格补读，保留图片和公式。"""
    if not cells:
        return
    grey = gray_image(image, color_order="bgr")
    height, width = grey.shape
    owners = np.full((len(rows) - 1, len(columns) - 1), -1, dtype=np.int32)
    for i, cell in enumerate(cells):
        r, c = cell["row_nums"], cell["column_nums"]
        owners[r.start : r.stop, c.start : c.stop] = i

    row_edges, col_edges = np.asarray(rows[1:-1]), np.asarray(columns[1:-1])
    spans = [list(cell["spans"]) for cell in cells]
    split_boxes, plans, heights = [], [], []
    placeholders = []
    for i, group in enumerate(spans):
        for token in group:
            x0, y0, x1, y1 = token["bbox"]
            if token["atomic"]:
                # 图片按中心小框归格，补读时须保护整张图片。公式沿用原框。
                placeholders.append(token.get("image_bbox", token["bbox"]))
                continue
            h = y1 - y0
            if x1 - x0 >= 0.6 * h:
                heights.append(h)
            if x1 - x0 < 1.2 * h or "$" in token["text"]:
                continue
            box = np.asarray(token["quad"]).reshape(-1, 2)
            if len(box) == 4 and max(
                abs(box[0, 1] - box[1, 1]), abs(box[3, 1] - box[2, 1]), abs(box[0, 0] - box[3, 0]), abs(box[1, 0] - box[2, 0])
            ) > max(1, 0.15 * h):
                continue
            r = np.searchsorted(row_edges, (y0 + y1) / 2, side="right")
            edges = col_edges[(col_edges > x0 + 0.3 * h) & (col_edges < x1 - 0.3 * h) & (owners[r, :-1] != owners[r, 1:])]
            if not len(edges):
                continue
            clipped = (max(0, int(x0)), max(0, int(y0)), min(width, int(np.ceil(x1))), min(height, int(np.ceil(y1))))
            if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
                continue
            pieces = _pieces(grey, clipped, edges)
            destinations = [owners[r, np.searchsorted(col_edges, (p[0] + p[2]) / 2, side="right")] for p in pieces]
            if len(set(destinations)) < 2:
                continue
            start = len(split_boxes)
            split_boxes.extend(pieces)
            plans.append((i, token, destinations, start, len(split_boxes)))

    protected = placeholders.copy()
    split_results = recognize_lines(image, split_boxes, ocr_engine) or []
    for i, token, destinations, start, stop in plans:
        group = split_results[start:stop]
        if not group or not all(text and score >= 0.5 for text, score in group):
            # 原串已完整保留，不能在相邻空格中再次补读它的片段。
            protected.extend(split_boxes[start:stop])
            continue
        spans[i] = [old for old in spans[i] if old is not token]
        for cell, box, (text, score) in zip(destinations, split_boxes[start:stop], group):
            spans[cell].append(dict(token, bbox=box, text=text, confidence=score))

    text_height = float(np.median(heights)) if len(heights) >= 3 else None
    empty_boxes, destinations = [], []
    for i, cell in enumerate(cells):
        if any(token["text"].strip() for token in spans[i]):
            continue
        for box in text_lines(grey, cell["bbox"], text_height):
            if protected and _overlaps_protected_region(box, protected):
                continue
            empty_boxes.append(box)
            destinations.append(i)
    extra = [[] for _ in cells]
    recognized = recognize_lines(image, empty_boxes, ocr_engine)
    if recognized is not None:
        for i, box, (text, score) in zip(destinations, empty_boxes, recognized):
            if text and score >= 0.5:
                extra[i].append({"bbox": box, "text": text})

    for cell, original, recovered in zip(cells, spans, extra):
        cell["spans"] = original
        cell["cell text"] = order_text(original + recovered)
