# Copyright (c) Opendatalab. All rights reserved.
"""表格方向检测、Medium 表格识别与 Flash OCR 文本投影。"""

from __future__ import annotations

import html
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from docvortex.analyzers.pdf import PDFTablePage, PDFTableRecoveryError, prepare_table_page, recover_table_region
from docvortex.analyzers.pdf import project_table_text as project_ocr_table_text
from docvortex.assets import encode_crop_as_webp_data_uri
from docvortex.assets import image_size as _normalize_page_size
from docvortex.assets import rotate_image_to_upright as _rotate_visual_block_image_to_upright
from docvortex.document.pdf import PDFPage, PDFPageTextGeometry, PDFPageVectorGeometry, get_lines_from_chars
from docvortex.geometry import bbox_center as _table_bbox_center
from docvortex.geometry import bbox_to_quad as _medium_bbox_to_quad
from docvortex.geometry import calculate_overlap_area_2_minbox_area_ratio, calculate_overlap_area_in_bbox1_area_ratio
from docvortex.geometry import normalize_quarter_turn_angle as _normalize_visual_block_angle
from docvortex.geometry import rotate_bbox as _rotate_medium_table_bbox
from loguru import logger

from ....model.ocr.image import mask_formula_regions_for_ocr_det, rgb_to_bgr
from ....model.runtime.execution import basic_model_lock
from ....types import RAW_ALGORITHM, RAW_CAPTION, RAW_FORMULA_NUMBER, RAW_PHONETIC, BBox, BlockType
from .constants import (
    BATCH_RATIO,
    OCR_DET_BASE_BATCH_SIZE,
    TABLE_TEXT_LINE_OVERLAP_THRESHOLD,
    TABLE_TEXT_ORIENTATION_ANGLES,
    TABLE_TEXT_ORIENTATION_MIN_DOMINANCE_RATIO,
    TABLE_TEXT_ORIENTATION_MIN_VALID_LINES,
)
from .model_inputs import (
    _basic_inline_math_parts,
    _bbox_to_pixel_bbox,
    _get_medium_table_virtual_image_bbox,
    _normalize_layout_bbox_to_unit,
    _normalize_medium_content,
    _sidecar_bbox_to_page_bbox,
    _table_crop_bbox,
)
from .native_table import NativeTableOcrEngine
from .seals import table_seal_masks
from .snapshots import (
    PageSnapshotCache,
    get_page_snapshot_entry,
    get_page_unicode_map_errors,
    get_visible_chars,
    get_visible_chars_with_geometry,
)

if TYPE_CHECKING:
    from ....model.runtime.hybrid import HybridLocalModelContext
    from ....model.table.selection import PreparedTable


# 只在同一渲染窗口内按页、原图像素裁框和最终角度复用，不持有页图或写入输出块。
TableDetections = dict[tuple[int, tuple[int, int, int, int], int], np.ndarray]

_TABLE_SMALL_FORMULA_MAX_SIDE_RATIO = 0.035
_TABLE_SMALL_FORMULA_KEEP_SCORE = 0.90


_NATIVE_TABLE_ALWAYS_COMPLEX_BLOCK_TYPES = {
    BlockType.IMAGE,
    BlockType.CHART,
    BlockType.CODE,
    RAW_ALGORITHM,
}
_NATIVE_TABLE_FORMULA_BLOCK_TYPES = {
    BlockType.EQUATION,
    RAW_FORMULA_NUMBER,
}
_NATIVE_TABLE_INTERNAL_TEXT_BLOCK_TYPES = {
    BlockType.TEXT,
    BlockType.DOC_TITLE,
    BlockType.PARAGRAPH_TITLE,
    BlockType.ASIDE_TEXT,
    BlockType.REF_TEXT,
    BlockType.LIST,
    BlockType.INDEX,
    RAW_PHONETIC,
}
_NATIVE_TABLE_FORMULA_LAYOUT_LABELS = {"inline_formula", "display_formula", "formula_number"}
_NATIVE_TABLE_INTERNAL_BLOCK_COVERAGE = 0.9
_NATIVE_TABLE_OVERLAP_FALLBACK_COVERAGE = 0.8
_VLM_SOURCE_ORDER_KEY = "_vlm_source_order"


@dataclass(frozen=True)
class _NativeTablePrioritySummary:
    """记录单个窗口内原生表格优先解析的稳定统计。"""

    total: int = 0
    accepted: int = 0
    complex_fallbacks: int = 0
    rejected: int = 0
    errors: int = 0
    removed_internal_text: int = 0
    removed_formula_blocks: int = 0
    removed_formula_layout_items: int = 0


def _has_non_empty_table_content(block: dict[str, Any]) -> bool:
    """判断表格块是否已经持有可直接输出的非空内容。"""

    content = block.get("content")
    return isinstance(content, str) and bool(content.strip())


def _mark_native_table_complex_entries(
    table_entries: list[dict[str, Any]],
    page_blocks: list[dict[str, Any]],
    page_size: tuple[int, int],
) -> None:
    """按现有归属几何标记含模型语义对象或重叠表格的候选。"""

    for block in page_blocks:
        block_type = block.get("type")
        if block_type not in _NATIVE_TABLE_ALWAYS_COMPLEX_BLOCK_TYPES:
            continue
        block_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
        if block_bbox is None:
            continue
        owner = _select_table_owner(block_bbox, table_entries)
        if owner is not None:
            owner["complex_reasons"].add(str(block.get("type")))

    for entry_index, table_entry in enumerate(table_entries):
        table_bbox = table_entry["table_bbox"]
        for peer_entry in table_entries[entry_index + 1 :]:
            peer_bbox = peer_entry["table_bbox"]
            overlap_bbox = _table_bbox_intersection(table_bbox, peer_bbox)
            if overlap_bbox is None:
                continue
            overlap_area = float(overlap_bbox[2] - overlap_bbox[0]) * float(overlap_bbox[3] - overlap_bbox[1])
            table_area = float(table_bbox[2] - table_bbox[0]) * float(table_bbox[3] - table_bbox[1])
            peer_area = float(peer_bbox[2] - peer_bbox[0]) * float(peer_bbox[3] - peer_bbox[1])
            smaller_area = min(table_area, peer_area)
            if smaller_area <= 0 or overlap_area / smaller_area < _NATIVE_TABLE_OVERLAP_FALLBACK_COVERAGE:
                continue
            table_entry["complex_reasons"].add("overlapping_table")
            peer_entry["complex_reasons"].add("overlapping_table")


def _remove_native_table_internal_text_blocks(
    page_blocks: list[dict[str, Any]],
    accepted_entries: list[dict[str, Any]],
    page_size: tuple[int, int],
) -> int:
    """删除已被原生 HTML 完整吸收的重复正文块，并保留视觉注释。"""

    if not accepted_entries:
        return 0

    removed_count = 0
    retained_blocks: list[dict[str, Any]] = []
    for block in page_blocks:
        if block.get("type") not in _NATIVE_TABLE_INTERNAL_TEXT_BLOCK_TYPES:
            retained_blocks.append(block)
            continue
        block_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
        if block_bbox is None:
            retained_blocks.append(block)
            continue
        owner = _select_table_owner(block_bbox, accepted_entries)
        if owner is None or calculate_overlap_area_in_bbox1_area_ratio(block_bbox, owner["table_bbox"]) < (
            _NATIVE_TABLE_INTERNAL_BLOCK_COVERAGE
        ):
            retained_blocks.append(block)
            continue
        removed_count += 1

    page_blocks[:] = retained_blocks
    return removed_count


def _remove_native_table_formula_items(
    page_blocks: list[dict[str, Any]],
    layout_res: list[dict[str, Any]],
    accepted_entries: list[dict[str, Any]],
    page_size: tuple[int, int],
) -> tuple[int, int]:
    """原子删除 Medium/High 原生命中表内的公式 block 与原始 layout 项。"""

    if not accepted_entries:
        return 0, 0

    removed_block_count = 0
    retained_blocks: list[dict[str, Any]] = []
    for block in page_blocks:
        if block.get("type") not in _NATIVE_TABLE_FORMULA_BLOCK_TYPES:
            retained_blocks.append(block)
            continue
        block_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
        if block_bbox is None or _select_table_owner(block_bbox, accepted_entries) is None:
            retained_blocks.append(block)
            continue
        removed_block_count += 1
    page_blocks[:] = retained_blocks

    removed_layout_count = 0
    retained_layout_items: list[dict[str, Any]] = []
    for layout_item in layout_res:
        label = str(layout_item.get("label") or layout_item.get("type") or "")
        if label not in _NATIVE_TABLE_FORMULA_LAYOUT_LABELS:
            retained_layout_items.append(layout_item)
            continue
        formula_bbox = _bbox_to_pixel_bbox(layout_item.get("bbox"), page_size)
        if formula_bbox is None or _select_table_owner(formula_bbox, accepted_entries) is None:
            retained_layout_items.append(layout_item)
            continue
        removed_layout_count += 1
    layout_res[:] = retained_layout_items
    return removed_block_count, removed_layout_count


_NativeLayout = list[tuple[str, BBox]]
_HEADER_LABELS = {"header", "header_image"}
_FOOTER_LABELS = {"footer", "footer_image", "number"}
_TABLE_PROBE_BARRIERS = {
    "table",
    "image",
    "chart",
    "equation",
    "code",
    "algorithm",
    "abstract",
    "doc_title",
    "figure_title",
    "vision_footnote",
    "header",
    "footer",
    "footnote",
}
_TABLE_PROBE_PROTECTED = (
    _TABLE_PROBE_BARRIERS | _NATIVE_TABLE_FORMULA_LAYOUT_LABELS | _HEADER_LABELS | _FOOTER_LABELS | {"seal"}
)


def _horizontal_table_rules(table_page: PDFTablePage, layout: _NativeLayout) -> list[BBox]:
    """以 PDF 点合并同一横线的重复描边，并排除页眉页脚分隔线。"""
    width, height = table_page.page_size
    lines = sorted(
        (
            line.bbox
            for line in table_page.drawing_lines
            if line.orientation == "horizontal" and line.bbox[2] - line.bbox[0] >= 0.30 * width
        ),
        key=lambda box: (box[1] + box[3], box[0]),
    )
    if len(lines) < 2:
        return []

    header = max((box[3] + 4 for label, box in layout if label in _HEADER_LABELS), default=0.0)
    footer = min((box[1] - 4 for label, box in layout if label in _FOOTER_LABELS), default=height)
    first_content = min((box[3] for label, box in layout if label not in _HEADER_LABELS), default=height)
    last_content = max((box[1] for label, box in layout if label not in _FOOTER_LABELS), default=0.0)
    rules: list[BBox] = []
    for x, y, r, b in lines:
        center = (y + b) / 2
        merged = False
        for i in range(len(rules) - 1, -1, -1):
            left, top, right, bottom = rules[i]
            if center - (top + bottom) / 2 > 2:
                break
            if x < right and r > left:
                rules[i] = (min(x, left), min(y, top), max(r, right), max(b, bottom))
                merged = True
                break
        if not merged:
            rules.append((x, y, r, b))
    return [
        box
        for box in rules
        if header < (cy := (box[1] + box[3]) / 2) < footer
        and (cy > 0.08 * height or first_content <= cy)
        and (cy < 0.92 * height or last_content >= cy)
    ]


def _has_unassigned_table_text(table_page: PDFTablePage, bounds: BBox, layout: _NativeLayout) -> bool:
    """只统计表带内尚未被版面覆盖的可见非空白字符。"""
    count = 0
    for char in table_page.geometry.chars:
        if not char["char"].strip() or char.get("text_render_mode") in {3, 7}:
            continue
        x, y = _table_bbox_center(char["bbox"])
        if not (bounds[0] <= x <= bounds[2] and bounds[1] <= y <= bounds[3]):
            continue
        if any(box[0] <= x <= box[2] and box[1] <= y <= box[3] for _, box in layout):
            continue
        count += 1
        if count >= 10:
            return True
    return False


def _vector_table_bands(table_page: PDFTablePage, layout: _NativeLayout) -> list[BBox]:
    """按左右端点分组，跨越视觉或语义边界时断开，只保留有表格证据的横线带。"""
    barriers = [box for label, box in layout if label in _TABLE_PROBE_BARRIERS]
    groups: list[list[BBox]] = []
    for rule in _horizontal_table_rules(table_page, layout):
        group = next(
            (g for g in reversed(groups) if abs(g[0][0] - rule[0]) <= 15 and abs(g[0][2] - rule[2]) <= 15),
            None,
        )
        if group:
            prev = group[-1]
            gap = (min(prev[0], rule[0]), prev[3], max(prev[2], rule[2]), rule[1])
            if not any(_table_bbox_intersection(box, gap) for box in barriers):
                group.append(rule)
                continue
        groups.append([rule])

    bands = []
    for group in groups:
        if len(group) < 2 or group[-1][3] - group[0][1] <= 20:
            continue
        x = min(rule[0] for rule in group)
        r = max(rule[2] for rule in group)
        y, b = group[0][1], group[-1][3]
        bounds = (x, y, r, b)
        anchored = any(
            box[0] < r
            and box[2] > x
            and (
                (label == "figure_title" and -4 <= y - box[3] <= 45) or (label == "vision_footnote" and -4 <= box[1] - b <= 45)
            )
            for label, box in layout
        )
        if len(group) >= 3 or anchored or _has_unassigned_table_text(table_page, bounds, layout):
            bands.append(bounds)
    return bands


def _bracket_table_bounds(layout: _NativeLayout) -> list[BBox]:
    """图题与图注之间至少有两个连续正文或段标题，且区间外没有其他内容侵入。"""
    candidates = []
    for start, (label, caption) in enumerate(layout):
        if label != "figure_title":
            continue
        end = start + 1
        while end < len(layout) and layout[end][0] in {"text", "paragraph_title"}:
            end += 1
        if end < start + 3 or end == len(layout) or layout[end][0] != "vision_footnote":
            continue
        boxes = [box for _, box in layout[start + 1 : end]]
        bounds = (min(b[0] for b in boxes), caption[3], max(b[2] for b in boxes), layout[end][1][1])
        if any(calculate_overlap_area_in_bbox1_area_ratio(box, bounds) <= 0.95 for box in boxes):
            continue
        if any(_table_bbox_intersection(box, bounds) for i, (_, box) in enumerate(layout) if i < start or i > end):
            continue
        candidates.append(bounds)
    return candidates


def _native_table_region(
    bounds: BBox, page_size: tuple[int, int], native_size: tuple[float, float]
) -> tuple[list[float], BBox, BBox] | None:
    """让原生恢复范围覆盖原始点坐标和归一化后的表框，避免边缘字符被取整截掉。"""
    x, y, r, b = bounds
    width, height = native_size
    sx, sy = page_size[0] / width, page_size[1] / height
    unit_bbox = _normalize_layout_bbox_to_unit((x * sx, y * sy, r * sx, b * sy), page_size)
    if unit_bbox is None:
        return None
    table_bbox = _bbox_to_pixel_bbox(unit_bbox, page_size)
    rounded = _sidecar_bbox_to_page_bbox(unit_bbox, (width, height), 1.0)
    if table_bbox is None or rounded is None:
        return None
    crop = (
        max(0.0, min(x, rounded[0])),
        max(0.0, min(y, rounded[1])),
        min(width, max(r, rounded[2])),
        min(height, max(b, rounded[3])),
    )
    return unit_bbox, table_bbox, crop


def _native_table_probes(
    page_blocks: list[dict[str, Any]], layout_res: list[dict[str, Any]], page_size: tuple[int, int], table_page: PDFTablePage
) -> list[dict[str, Any]]:
    """范围相近时优先探测横线带，恢复范围须覆盖归一化后的表框和待替换的正文。"""
    width, height = table_page.page_size
    sx, sy = page_size[0] / width, page_size[1] / height

    def to_points(box: BBox) -> BBox:
        """按实际渲染宽高还原坐标，兼容页图尺寸取整。"""
        return (box[0] / sx, box[1] / sy, box[2] / sx, box[3] / sy)

    layout = [(item.get("label") or item.get("type", ""), to_points(item["bbox"])) for item in layout_res]
    blocks = [
        (i, block["type"], to_points(box))
        for i, block in enumerate(page_blocks)
        if (box := _bbox_to_pixel_bbox(block.get("bbox"), page_size)) is not None
    ]
    protected = [box for label, box in layout if label in _TABLE_PROBE_PROTECTED]
    protected.extend(box for _, kind, box in blocks if kind not in _NATIVE_TABLE_INTERNAL_TEXT_BLOCK_TYPES)
    replaceable = [(i, box) for i, kind, box in blocks if kind in _NATIVE_TABLE_INTERNAL_TEXT_BLOCK_TYPES]

    def make_probe(bounds: BBox) -> dict[str, Any] | None:
        """拒绝切穿正文或覆盖外部对象的候选，仅为完整包住表内文字略扩裁图。"""
        x, y, r, b = bounds
        interior = (x + 1, y + 1, r - 1, b - 1)
        if any(_table_bbox_intersection(box, interior) for box in protected):
            return None
        inner = [(i, box) for i, box in replaceable if _table_bbox_intersection(box, bounds)]
        for _, box in inner:
            if calculate_overlap_area_in_bbox1_area_ratio(box, bounds) < 0.85:
                return None
            x, y, r, b = min(x, box[0]), min(y, box[1]), max(r, box[2]), max(b, box[3])
        region = _native_table_region((x, y, r, b), page_size, table_page.page_size)
        if region is None:
            return None
        unit_bbox, table_bbox, crop = region
        if any(_table_bbox_intersection(box, crop) != box for _, box in inner):
            return None
        if crop != bounds:
            if max((bounds[0] - x) * sx, (bounds[1] - y) * sy, (r - bounds[2]) * sx, (b - bounds[3]) * sy) > 12:
                return None
            if any(_table_bbox_intersection(box, crop) != _table_bbox_intersection(box, bounds) for box in protected):
                return None
            if any(_table_bbox_intersection(box, crop) and not _table_bbox_intersection(box, bounds) for _, box in replaceable):
                return None

        if inner:
            insert_at = inner[0][0]
        else:
            captions = [
                (box[3], i)
                for i, kind, box in blocks
                if kind == RAW_CAPTION and -4 <= y - box[3] <= 45 and box[0] < r and box[2] > x
            ]
            insert_at = max(captions)[1] + 1 if captions else next((i for i, _, box in blocks if box[1] >= y), len(page_blocks))
        table = {"type": BlockType.TABLE, "bbox": unit_bbox, "angle": 0}
        return {
            "table_block": table,
            "table_bbox": table_bbox,
            "point_bbox": crop,
            "insert_at": insert_at,
        }

    def area(box: BBox) -> float:
        """按实际恢复框的页面坐标比较候选面积。"""
        return (box[2] - box[0]) * (box[3] - box[1])

    vectors = {p["point_bbox"]: p for box in _vector_table_bands(table_page, layout) if (p := make_probe(box))}
    probes = list(vectors.values())
    for bounds in _bracket_table_bounds(layout):
        probe = make_probe(bounds)
        if probe is None or any(probe["point_bbox"] == other["point_bbox"] for other in probes):
            continue
        # 横线可能仅包住表头；先试完整范围，失败后仍可回退到横线带。
        bracket = probe["point_bbox"]
        for i, other in enumerate(probes):
            box = other["point_bbox"]
            if (
                box in vectors
                and area(box) < 0.85 * area(bracket)
                and calculate_overlap_area_2_minbox_area_ratio(box, bracket) > 0.5
            ):
                probes.insert(i, probe)
                break
        else:
            probes.append(probe)
    return probes


def _has_split_row_evidence(
    table_page: PDFTablePage, a: BBox, b: BBox, *, vector_geometry: PDFPageVectorGeometry | None = None
) -> bool:
    """只认从上表延伸至下表的可见填色行或落在两表空隙内的可见字符。"""
    left, right = min(a[0], b[0]), max(a[2], b[2])
    # 原生表格矩形可能丢失填充色，优先从同页矢量路径排除白底和透明填充。
    paths = getattr(vector_geometry, "path_infos", None)
    for path in paths if paths is not None else table_page.rectangles:
        if not getattr(path, "fill_visible", False):
            continue
        rgba = getattr(path, "fill_rgba", None)
        if rgba is None:
            if paths is not None:
                continue
        elif rgba[3] <= 0 or min(rgba[:3]) >= 248:
            continue
        for x, y, r, d in getattr(path, "rectangle_bboxes", None) or (path.bbox,):
            if (
                0 < d - y <= 60
                and x >= left - 5
                and r <= right + 5
                and y < a[3] - 1
                and a[3] + 1 < d <= b[3] + 2
                and d >= b[1] - 2
            ):
                return True
    if b[1] > a[3]:
        for char in table_page.geometry.chars:
            if not char["char"].strip() or char.get("text_render_mode") in {3, 7}:
                continue
            x, y = _table_bbox_center(char["bbox"])
            if left < x < right and a[3] < y < b[1]:
                return True
    return False


def _merge_split_native_tables(
    page_blocks: list[dict[str, Any]],
    layout_res: list[dict[str, Any]],
    accepted_entries: list[dict[str, Any]],
    page_size: tuple[int, int],
    table_page: PDFTablePage,
    *,
    vector_geometry: PDFPageVectorGeometry | None = None,
) -> None:
    """在清理表内对象前按阅读顺序合表，只有结构守恒时才替换已接受的结果。"""
    from docvortex.content.table import build_table_state_from_html

    entries = {}
    for entry in accepted_entries:
        block = entry["table_block"]
        if block["type"] == BlockType.TABLE and _normalize_visual_block_angle(block.get("angle", 0)) == 0:
            entries[id(block)] = entry
    width, height = table_page.page_size
    sx, sy = page_size[0] / width, page_size[1] / height

    barriers = [
        item["bbox"]
        for item in layout_res
        if (item.get("label") or item.get("type")) not in _NATIVE_TABLE_FORMULA_LAYOUT_LABELS | {"table"}
    ]

    def try_merge(first: dict[str, Any], second: dict[str, Any]) -> bool:
        """用同一份页面几何复核接缝及合并后的行列数，失败时保持两表原样。"""
        a, b = first["point_bbox"], second["point_bbox"]
        tol = max(8.0, 0.05 * max(a[2] - a[0], b[2] - b[0]))
        if not (a[1] < b[1] and abs(a[0] - b[0]) <= tol and abs(a[2] - b[2]) <= tol and -6 <= b[1] - a[3] <= 20):
            return False
        left, right = min(a[0], b[0]), max(a[2], b[2])
        seam = (left * sx, min(a[3], b[1]) * sy, right * sx, max(a[3], b[1]) * sy)
        upper, lower = first["table_block"], second["table_block"]
        if any(_table_bbox_intersection(box, seam) for box in barriers):
            return False
        for block in page_blocks:
            if block is upper or block is lower:
                continue
            box = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
            if box is not None and _table_bbox_intersection(box, seam):
                return False
        if not _has_split_row_evidence(table_page, a, b, vector_geometry=vector_geometry):
            return False
        region = _native_table_region((left, a[1], right, max(a[3], b[3])), page_size, table_page.page_size)
        if region is None:
            return False
        unit_bbox, table_bbox, crop = region
        try:
            result = recover_table_region(table_page, crop, angle=0)
        except PDFTableRecoveryError:
            return False
        if result is None or result.confidence != 1.0 or not result.html.strip():
            return False
        s1 = build_table_state_from_html(upper["content"])
        s2 = build_table_state_from_html(lower["content"])
        merged = build_table_state_from_html(result.html)
        if not (
            s1 is not None
            and s2 is not None
            and merged is not None
            and merged.total_cols == s1.total_cols == s2.total_cols >= 2
            and len(merged.rows) == len(s1.rows) + len(s2.rows)
        ):
            return False
        upper.update(bbox=unit_bbox, content=result.html)
        first.update(table_bbox=table_bbox, point_bbox=crop)
        return True

    i = 0
    while i + 1 < len(page_blocks):
        first, second = entries.get(id(page_blocks[i])), entries.get(id(page_blocks[i + 1]))
        if first is not None and second is not None and try_merge(first, second):
            del page_blocks[i + 1]
            accepted_entries.remove(second)
        else:
            i += 1


def _apply_native_txt_table_priority(
    model_list: list[list[dict[str, Any]]],
    images_layout_res: list[list[dict[str, Any]]],
    pdf_pages: list[PDFPage],
    images_list: list[dict[str, Any]],
    *,
    effort: Literal["medium", "high"],
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None,
    page_vector_geometries: list[PDFPageVectorGeometry | None] | None = None,
    page_snapshots: PageSnapshotCache | None = None,
) -> _NativeTablePrioritySummary:
    """在 Medium/High TXT 模型表格识别前回填高置信原生 HTML。"""

    total = 0
    accepted = 0
    complex_fallbacks = 0
    rejected = 0
    errors = 0
    removed_internal_text = 0
    removed_formula_blocks = 0
    removed_formula_layout_items = 0

    for page_idx, (page_blocks, layout_res, pdf_page, image_dict) in enumerate(
        zip(model_list, images_layout_res, pdf_pages, images_list, strict=True)
    ):
        page_size = _normalize_page_size(image_dict["img_pil"])
        table_entries: list[dict[str, Any]] = []
        for block in page_blocks:
            if block.get("type") != BlockType.TABLE:
                continue
            total += 1
            table_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
            if table_bbox is None:
                rejected += 1
                continue
            table_entries.append(
                {
                    "table_block": block,
                    "table_bbox": table_bbox,
                    "complex_reasons": set(),
                }
            )

        if table_entries:
            _mark_native_table_complex_entries(table_entries, page_blocks, page_size)
        for table_entry in table_entries:
            if table_entry["complex_reasons"]:
                logger.debug(
                    "Hybrid native table kept model fallback for complex content: "
                    f"page_idx={page_idx}, bbox={table_entry['table_block'].get('bbox')}, "
                    f"reasons={sorted(table_entry['complex_reasons'])}"
                )
        eligible_entries = [entry for entry in table_entries if not entry["complex_reasons"]]
        complex_fallbacks += len(table_entries) - len(eligible_entries)
        # 普通正文页不提前物化字符和矢量；已有可恢复表格时复用同一份页面原语。
        if not eligible_entries and not (
            any(item.get("label") in {"figure_title", "vision_footnote"} for item in layout_res)
            and any(block.get("type") in _NATIVE_TABLE_INTERNAL_TEXT_BLOCK_TYPES for block in page_blocks)
        ):
            continue

        try:
            page_text_geometry = page_text_geometries[page_idx] if page_text_geometries is not None else None
            vector_geometry = page_vector_geometries[page_idx] if page_vector_geometries is not None else None
            snapshot_entry = get_page_snapshot_entry(
                page_snapshots,
                page_idx,
                pdf_page,
                geometry=page_text_geometry,
                vector_geometry=vector_geometry,
            )
            if snapshot_entry is not None:
                # 表格恢复仍消费其真实可变 geometry，但不提前把该兼容副本放进窗口正文缓存。
                full_snapshot = snapshot_entry.get_full_snapshot(pdf_page)
                table_page = prepare_table_page(pdf_page, snapshot=full_snapshot)
                vector_geometry = full_snapshot.vector_geometry
            else:
                if vector_geometry is None:
                    vector_geometry = pdf_page.get_vector_geometry()
                if page_text_geometry is None:
                    page_text_geometry = get_visible_chars_with_geometry(pdf_page)
                table_page = prepare_table_page(pdf_page, geometry=page_text_geometry, vector_geometry=vector_geometry)
                page_text_geometry = table_page.geometry
                if page_text_geometries is not None:
                    page_text_geometries[page_idx] = page_text_geometry
                if page_vector_geometries is not None:
                    page_vector_geometries[page_idx] = vector_geometry
            native_page_size = table_page.page_size
            render_scale = float(image_dict.get("scale", 1.0) or 1.0)
        except Exception as exc:
            # 仅由孤立标注触发时，页面准备失败也要记录一次失败的探测。
            if not eligible_entries:
                total += 1
            errors += len(eligible_entries) or 1
            logger.warning(
                "Hybrid native table page primitives failed and kept model fallback: "
                f"page_idx={page_idx}, tables={len(eligible_entries)}, error={exc}"
            )
            continue

        eligible_entries.extend(_native_table_probes(page_blocks, layout_res, page_size, table_page))
        accepted_entries: list[dict[str, Any]] = []
        for table_entry in eligible_entries:
            table_block = table_entry["table_block"]
            if "insert_at" in table_entry:
                table_bbox = table_entry["point_bbox"]
                # 表头横线带可能只覆盖一行，只有恢复成功的表格才能排除后续候选。
                if any(
                    calculate_overlap_area_2_minbox_area_ratio(table_bbox, entry["point_bbox"]) > 0.5
                    for entry in accepted_entries
                ):
                    continue
                total += 1
            else:
                table_bbox = _sidecar_bbox_to_page_bbox(table_block.get("bbox"), native_page_size, render_scale)
            if table_bbox is None:
                rejected += 1
                continue
            try:
                result = recover_table_region(
                    table_page, table_bbox, angle=_normalize_visual_block_angle(table_block.get("angle", 0))
                )
            except PDFTableRecoveryError as exc:
                errors += 1
                logger.warning(
                    "Hybrid native table recovery failed and kept model fallback: "
                    f"page_idx={page_idx}, bbox={table_block.get('bbox')}, error={exc}"
                )
                continue
            if result is None or not result.html.strip():
                rejected += 1
                logger.debug(
                    f"Hybrid native table rejected and kept model fallback: page_idx={page_idx}, bbox={table_block.get('bbox')}"
                )
                continue
            if "insert_at" in table_entry:
                # 推断框没有模型表格兜底，只接受文字覆盖与结构评分均满分的多行多列表格。
                from docvortex.content.table import build_table_state_from_html

                state = build_table_state_from_html(result.html) if result.confidence == 1.0 else None
                if state is None or len(state.rows) < 2 or state.total_cols < 2:
                    rejected += 1
                    continue
            table_block["content"] = result.html
            table_entry["point_bbox"] = table_bbox
            accepted_entries.append(table_entry)
            accepted += 1
            logger.debug(
                "Hybrid native table accepted: "
                f"page_idx={page_idx}, bbox={table_block.get('bbox')}, "
                f"source={result.source}, confidence={result.confidence:.3f}"
            )

        # 倒序插入已确认的表格，失败的试探框始终不会进入模型识别。
        insertions = [entry for entry in accepted_entries if "insert_at" in entry]
        for entry in sorted(insertions, key=lambda e: (e["insert_at"], e["table_bbox"][1]), reverse=True):
            page_blocks.insert(entry["insert_at"], entry["table_block"])

        # 公式只按原显式表格清理，避免合并顺序改变探测框的权限。统计仍按原始恢复尝试计数。
        explicit_entries = [entry.copy() for entry in accepted_entries if "insert_at" not in entry]
        if len(accepted_entries) >= 2:
            _merge_split_native_tables(
                page_blocks, layout_res, accepted_entries, page_size, table_page, vector_geometry=vector_geometry
            )

        page_removed_formula_blocks, page_removed_formula_layout_items = _remove_native_table_formula_items(
            page_blocks,
            layout_res,
            explicit_entries,
            page_size,
        )
        removed_formula_blocks += page_removed_formula_blocks
        removed_formula_layout_items += page_removed_formula_layout_items

        removed_internal_text += _remove_native_table_internal_text_blocks(
            page_blocks,
            accepted_entries,
            page_size,
        )

    return _NativeTablePrioritySummary(
        total=total,
        accepted=accepted,
        complex_fallbacks=complex_fallbacks,
        rejected=rejected,
        errors=errors,
        removed_internal_text=removed_internal_text,
        removed_formula_blocks=removed_formula_blocks,
        removed_formula_layout_items=removed_formula_layout_items,
    )


def _split_vlm_input_blocks(
    model_list: list[list[dict[str, Any]]],
    *,
    local_pages: frozenset[int] | None = None,
) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]:
    """仅在使用本地版面的页面暂存原生表格和印章，共用原始阅读顺序。"""

    vlm_blocks_list: list[list[dict[str, Any]]] = []
    retained_list: list[list[dict[str, Any]]] = []
    for page_idx, page_blocks in enumerate(model_list):
        if local_pages is not None and page_idx not in local_pages:
            # 整页 VLM 自行决定版面，不能把本地检测结果回插到这类页。
            vlm_blocks_list.append([])
            retained_list.append([])
            continue
        retained = [
            block
            for block in page_blocks
            if (block.get("type") == BlockType.TABLE and _has_non_empty_table_content(block))
            or (block.get("type") == BlockType.IMAGE and block.get("sub_type") == "seal")
        ]
        retained_list.append(retained)
        if not retained:
            vlm_blocks_list.append(page_blocks)
            continue

        retained_ids = {id(block) for block in retained}
        vlm_blocks: list[dict[str, Any]] = []
        for source_order, block in enumerate(page_blocks):
            block[_VLM_SOURCE_ORDER_KEY] = source_order
            if id(block) not in retained_ids:
                vlm_blocks.append(block)
        vlm_blocks_list.append(vlm_blocks)
    return vlm_blocks_list, retained_list


def _restore_local_blocks(
    vlm_results: list[Any],
    retained_list: list[list[dict[str, Any]]],
) -> list[list[Any]]:
    """VLM 可能已吸收表内插图，按幸存块的源顺序回插，不能直接用旧下标。"""

    if len(vlm_results) != len(retained_list):
        raise ValueError("VLM result count does not match local layout page count")

    restored_pages: list[list[Any]] = []
    for page_results, retained in zip(vlm_results, retained_list, strict=True):
        restored_blocks = list(page_results)
        for local_block in retained:
            source_order = local_block[_VLM_SOURCE_ORDER_KEY]
            insert_at = len(restored_blocks)
            for block_idx, block in enumerate(restored_blocks):
                block_order = block.get(_VLM_SOURCE_ORDER_KEY) if isinstance(block, dict) else None
                if isinstance(block_order, int) and block_order > source_order:
                    insert_at = block_idx
                    break
            restored_blocks.insert(insert_at, local_block)
        restored_pages.append(restored_blocks)
    return restored_pages


def _apply_table_rotate_labels(
    table_items: list[dict[str, Any]],
    rotate_labels: list[str],
) -> None:
    """按分类输入顺序将表格旋转角写回原始 layout 检测项。"""
    if len(rotate_labels) != len(table_items):
        raise ValueError("Hybrid table orientation result count mismatch")
    for table_item, rotate_label in zip(table_items, rotate_labels):
        table_item["layout_item"]["angle"] = int(rotate_label or "0")


def _detect_table_angle_from_pdf_lines(
    pdf_lines: list[dict[str, Any]],
    table_bbox: BBox,
    *,
    page_rotation: int,
) -> int | None:
    """将原生文本角度转换到页面视觉坐标系，满足强众数门槛时返回表格角度。"""
    angle_counts: Counter[int] = Counter()
    for pdf_line in pdf_lines:
        try:
            raw_bbox = pdf_line.get("bbox")
            line_bbox = getattr(raw_bbox, "bbox", raw_bbox)
            if line_bbox is None or len(line_bbox) != 4:
                continue
            x0, y0, x1, y1 = [float(value) for value in line_bbox]
            if x1 <= x0 or y1 <= y0:
                continue

            line_text = "".join(str(pdf_span.get("text", "") or "") for pdf_span in pdf_line.get("spans", [])).strip()
            if not line_text:
                continue

            rotation = float(pdf_line.get("rotation", 0.0) or 0.0)
        except (AttributeError, TypeError, ValueError):
            continue

        if (
            calculate_overlap_area_in_bbox1_area_ratio(
                (x0, y0, x1, y1),
                table_bbox,
            )
            <= TABLE_TEXT_LINE_OVERLAP_THRESHOLD
        ):
            continue
        # 行框已应用页面 /Rotate，但 rotation 仍是原始文本角度；两者相加才是视觉方向。
        visual_angle = (math.degrees(rotation) + page_rotation) % 360
        if not math.isfinite(visual_angle):
            continue

        angle = int(round(visual_angle)) % 360
        if angle in TABLE_TEXT_ORIENTATION_ANGLES and abs((visual_angle - angle + 180) % 360 - 180) < 0.1:
            angle_counts[angle] += 1

    valid_line_count = sum(angle_counts.values())
    if valid_line_count < TABLE_TEXT_ORIENTATION_MIN_VALID_LINES:
        return None

    max_count = max(angle_counts.values())
    dominant_angles = [angle for angle, count in angle_counts.items() if count == max_count]
    if len(dominant_angles) != 1:
        return None
    if max_count / valid_line_count < TABLE_TEXT_ORIENTATION_MIN_DOMINANCE_RATIO:
        return None
    return dominant_angles[0]


def _resolve_txt_table_orientations(
    table_items: list[dict[str, Any]],
    pdf_pages: list[PDFPage],
    images_list: list[dict[str, Any]],
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None,
    *,
    page_snapshots: PageSnapshotCache | None = None,
) -> list[dict[str, Any]]:
    """优先用原生 PDF 文本行写回表格角度，并返回需要视觉兜底的表格。"""
    fallback_table_items: list[dict[str, Any]] = []
    page_lines_cache: dict[int, list[dict[str, Any]] | None] = {}

    for table_item in table_items:
        page_idx = table_item.get("page_idx")
        if not isinstance(page_idx, int) or page_idx < 0 or page_idx >= len(pdf_pages) or page_idx >= len(images_list):
            fallback_table_items.append(table_item)
            continue

        try:
            pdf_page = pdf_pages[page_idx]
            page_rotation = pdf_page.rotation
            render_scale = float(images_list[page_idx].get("scale", 0) or 0)
            table_bbox = _sidecar_bbox_to_page_bbox(
                table_item["layout_item"].get("bbox"),
                tuple(float(value) for value in pdf_page.size),
                render_scale,
            )
        except Exception as exc:
            logger.warning(f"Hybrid txt table orientation falls back to visual model: page_idx={page_idx}, error={exc}")
            fallback_table_items.append(table_item)
            continue

        if table_bbox is None:
            fallback_table_items.append(table_item)
            continue

        if page_idx not in page_lines_cache:
            try:
                geometry = page_text_geometries[page_idx] if page_text_geometries is not None else None
                snapshot_entry = None
                geometry_failed = False
                try:
                    snapshot_entry = get_page_snapshot_entry(page_snapshots, page_idx, pdf_page, geometry=geometry)
                except Exception as exc:
                    geometry_failed = True
                    logger.debug(f"Hybrid table orientation uses plain chars after owned geometry failure: {exc}")
                if snapshot_entry is not None:
                    if snapshot_entry.text_owner is not None:
                        page_lines_cache[page_idx] = snapshot_entry.text_owner.get_line_summaries(0.7, 0.1)
                    else:
                        page_lines_cache[page_idx] = snapshot_entry.get_full_snapshot(pdf_page).get_lines(0.7, 0.1)
                else:
                    if geometry is None and page_text_geometries is not None and not geometry_failed:
                        try:
                            geometry = get_visible_chars_with_geometry(pdf_page)
                        except Exception as exc:
                            # 扩展几何失败不应让本来可成功的普通字符投票改走视觉模型。
                            logger.debug(f"Hybrid table orientation uses plain chars after geometry failure: {exc}")
                        else:
                            page_text_geometries[page_idx] = geometry
                    chars = geometry.chars if geometry is not None else get_visible_chars(pdf_page)
                    page_lines_cache[page_idx] = get_lines_from_chars(chars)
            except Exception as exc:
                logger.warning(f"Hybrid txt table orientation falls back to visual model: page_idx={page_idx}, error={exc}")
                page_lines_cache[page_idx] = None

        pdf_lines = page_lines_cache[page_idx]
        if pdf_lines is None:
            fallback_table_items.append(table_item)
            continue

        table_angle = _detect_table_angle_from_pdf_lines(pdf_lines, table_bbox, page_rotation=page_rotation)
        if table_angle is None:
            fallback_table_items.append(table_item)
            continue
        table_item["layout_item"]["angle"] = table_angle

    return fallback_table_items


def _apply_table_orientations(
    table_items: list[dict[str, Any]],
    parse_mode: Literal["txt", "ocr"],
    pdf_pages: list[PDFPage],
    images_list: list[dict[str, Any]],
    hybrid_model: HybridLocalModelContext,
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None,
    *,
    page_snapshots: PageSnapshotCache | None = None,
) -> TableDetections:
    """写回表格角度，保留视觉方向判断得到的转正后检测框。"""
    if parse_mode == "txt":
        fallback_table_items = _resolve_txt_table_orientations(
            table_items,
            pdf_pages,
            images_list,
            page_text_geometries,
            **({"page_snapshots": page_snapshots} if page_snapshots is not None else {}),
        )
    elif parse_mode == "ocr":
        fallback_table_items = table_items
    else:
        raise ValueError(f"Unsupported parse mode: {parse_mode}")

    if not fallback_table_items:
        return {}

    detected_boxes: dict[int, np.ndarray] = {}
    with basic_model_lock("table"):
        rotate_labels = hybrid_model.table_orientation_cls_model.batch_predict(
            fallback_table_items,
            det_batch_size=BATCH_RATIO * OCR_DET_BASE_BATCH_SIZE,
            tqdm_enable=True,
            detected_boxes=detected_boxes,
        )
    _apply_table_rotate_labels(fallback_table_items, rotate_labels)
    detections: TableDetections = {}
    for index, boxes in detected_boxes.items():
        item = fallback_table_items[index]
        detections[item["page_idx"], item["table_bbox"], item["layout_item"]["angle"]] = boxes
    return detections


def _table_bbox_intersection(bbox1: BBox, bbox2: BBox) -> BBox | None:
    """计算两个 bbox 的有效交集，无重叠时返回 None。"""
    x0 = max(float(bbox1[0]), float(bbox2[0]))
    y0 = max(float(bbox1[1]), float(bbox2[1]))
    x1 = min(float(bbox1[2]), float(bbox2[2]))
    y1 = min(float(bbox1[3]), float(bbox2[3]))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _select_table_owner(
    item_bbox: BBox,
    table_entries: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """为本地 layout 对象匹配所属表格，多表命中时选择交叠面积最大的表格。"""
    center_x, center_y = _table_bbox_center(item_bbox)
    candidates: list[tuple[float, dict[str, Any]]] = []
    for table_entry in table_entries:
        table_bbox = table_entry["table_bbox"]
        if not (
            float(table_bbox[0]) <= center_x <= float(table_bbox[2])
            and float(table_bbox[1]) <= center_y <= float(table_bbox[3])
        ):
            continue
        overlap_bbox = _table_bbox_intersection(item_bbox, table_bbox)
        if overlap_bbox is None:
            continue
        overlap_area = float(overlap_bbox[2] - overlap_bbox[0]) * float(overlap_bbox[3] - overlap_bbox[1])
        candidates.append((overlap_area, table_entry))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _build_table_external_mfr_inputs(
    images_formula_list: list[list[dict[str, Any]]],
    model_list: list[list[dict[str, Any]]],
    page_sizes: list[tuple[int, int]],
) -> list[list[dict[str, Any]]]:
    """按最终版面筛选 High/Xhigh 表外行内公式，保留原始公式供 OCR 遮罩使用。"""
    mfr_inputs: list[list[dict[str, Any]]] = []
    for formulas, blocks, page_size in zip(images_formula_list, model_list, page_sizes, strict=True):
        table_entries = []
        for block in blocks:
            if block.get("type") != BlockType.TABLE:
                continue
            bbox = block.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            try:
                coordinates = tuple(float(value) for value in bbox)
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(value) for value in coordinates):
                continue
            if coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]:
                continue
            table_bbox = _bbox_to_pixel_bbox(coordinates, page_size)
            if table_bbox is not None:
                table_entries.append({"table_bbox": table_bbox})

        page_inputs = []
        for formula in formulas:
            if formula.get("label") != "inline_formula":
                continue
            # MFD 框已经处于页面像素空间；表格 angle 不改变其页面上的归属范围。
            formula_bbox = formula.get("bbox")
            if formula_bbox is not None and _select_table_owner(formula_bbox, table_entries) is not None:
                continue
            page_inputs.append({**formula, "bbox": list(formula_bbox) if formula_bbox is not None else None})
        mfr_inputs.append(page_inputs)
    return mfr_inputs


def _pending_medium_table_bbox(block: dict[str, Any], page_size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """公式筛选和表格 OCR 共用同一组待识别表格及其实际裁图范围。"""
    if block.get("type") != BlockType.TABLE or _has_non_empty_table_content(block):
        return None
    return _table_crop_bbox(block.get("bbox"), page_size)


def _filter_small_table_formulas(
    formulas: list[dict[str, Any]], blocks: list[dict[str, Any]], page_size: tuple[int, int]
) -> list[dict[str, Any]]:
    """仅将 Basic 待识别表内的低分小行内框交回 OCR，保留高分小符号和表外公式。"""
    tables = [{"table_bbox": box} for block in blocks if (box := _pending_medium_table_bbox(block, page_size)) is not None]
    if not tables:
        return formulas

    max_side = min(page_size) * _TABLE_SMALL_FORMULA_MAX_SIDE_RATIO
    retained = []
    for formula in formulas:
        if formula["label"] == "inline_formula" and formula["score"] < _TABLE_SMALL_FORMULA_KEEP_SCORE:
            # MFD 坐标已是页图像素，旋转表格仍按页面上的长边和归属判断。
            x0, y0, x1, y1 = formula["bbox"]
            if max(x1 - x0, y1 - y0) <= max_side and _select_table_owner(formula["bbox"], tables) is not None:
                continue
        retained.append(formula)
    return retained


def _collect_medium_table_tasks(
    model_list: list[list[dict[str, Any]]],
    inline_formula_list: list[list[dict[str, Any]]],
    np_images: list[np.ndarray],
    table_detections: TableDetections | None = None,
) -> list[dict[str, Any]]:
    """从当前窗口 model_list 收集表格任务，并提前消费表内图片和行内公式。"""
    table_tasks: list[dict[str, Any]] = []
    for page_idx, (page_model_list, page_inline_formulas, np_image) in enumerate(
        zip(model_list, inline_formula_list, np_images)
    ):
        image_h, image_w = np_image.shape[:2]
        page_size = (image_w, image_h)
        seal_masks = table_seal_masks(page_model_list, np_image)
        table_entries: list[dict[str, Any]] = []
        for block in page_model_list:
            table_bbox = _pending_medium_table_bbox(block, page_size)
            if table_bbox is None:
                continue
            x0, y0, x1, y1 = table_bbox
            table_crop = np_image[y0:y1, x0:x1].copy()
            if table_crop.size == 0:
                continue
            if table_bbox in seal_masks:
                table_crop[seal_masks[table_bbox]] = 255
            table_entries.append(
                {
                    "table_block": block,
                    "table_bbox": table_bbox,
                    "table_crop": table_crop,
                    "angle": _normalize_visual_block_angle(block.get("angle", 0)),
                    "inline_objects": [],
                }
            )

        if not table_entries:
            continue

        consumed_image_ids: set[int] = set()
        consumed_formula_ids: set[int] = set()
        for block in page_model_list:
            # 印章覆盖的文字和格线仍需参与表格识别，整章留给专用 OCR。
            if block.get("type") != BlockType.IMAGE or block.get("sub_type") == "seal":
                continue
            image_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
            if image_bbox is None:
                continue
            owner = _select_table_owner(image_bbox, table_entries)
            if owner is None:
                continue
            owner["inline_objects"].append(
                {
                    "kind": "image",
                    "page_bbox": image_bbox,
                    "score": float(block.get("score", 1.0) or 0.0),
                }
            )
            consumed_image_ids.add(id(block))

        for formula in page_inline_formulas:
            latex = _normalize_medium_content(formula.get("latex", ""))
            formula_bbox = _bbox_to_pixel_bbox(formula.get("bbox"), page_size)
            if formula_bbox is None:
                continue
            owner = _select_table_owner(formula_bbox, table_entries)
            if owner is None:
                continue
            owner["inline_objects"].append(
                {
                    "kind": "formula",
                    "page_bbox": formula_bbox,
                    "latex": latex,
                    "score": float(formula.get("score", 1.0) or 0.0),
                }
            )
            consumed_formula_ids.add(id(formula))

        # 匹配完成后立即删除原始对象；后续 OCR 或结构识别失败均不回滚。
        page_model_list[:] = [block for block in page_model_list if id(block) not in consumed_image_ids]
        page_inline_formulas[:] = [formula for formula in page_inline_formulas if id(formula) not in consumed_formula_ids]

        for table_entry in table_entries:
            table_bbox = table_entry["table_bbox"]
            table_crop = table_entry["table_crop"]
            angle = table_entry["angle"]
            crop_h, crop_w = table_crop.shape[:2]
            rotated_crop = _rotate_visual_block_image_to_upright(table_crop, angle)
            rotated_h, rotated_w = rotated_crop.shape[:2]
            prepared_objects: list[dict[str, Any]] = []
            for inline_object in table_entry["inline_objects"]:
                overlap_bbox = _table_bbox_intersection(inline_object["page_bbox"], table_bbox)
                if overlap_bbox is None:
                    continue
                relative_bbox = (
                    float(overlap_bbox[0]) - float(table_bbox[0]),
                    float(overlap_bbox[1]) - float(table_bbox[1]),
                    float(overlap_bbox[2]) - float(table_bbox[0]),
                    float(overlap_bbox[3]) - float(table_bbox[1]),
                )
                rotated_bbox = _rotate_medium_table_bbox(relative_bbox, crop_w, crop_h, angle)
                if inline_object["kind"] == "formula":
                    latex = inline_object["latex"]
                    # 表格的 eq 标签只容纳单个公式，混排或有歧义的内容保留原样。
                    parts = _basic_inline_math_parts(latex)
                    if parts is not None and len(parts) == 3 and not parts[0] and not parts[2]:
                        latex = parts[1]
                    content = f"<eq>{html.escape(latex)}</eq>" if latex else ""
                    token_bbox = rotated_bbox
                else:
                    image_src = encode_crop_as_webp_data_uri(np_image, inline_object["page_bbox"], angle)
                    content = f'<img src="{image_src}"/>' if image_src else ""
                    token_bbox = _get_medium_table_virtual_image_bbox(
                        rotated_bbox,
                        (rotated_w, rotated_h),
                    )
                prepared_objects.append(
                    {
                        **inline_object,
                        "mask_bbox": rotated_bbox,
                        "token_bbox": token_bbox,
                        "content": content,
                    }
                )

            table_tasks.append(
                {
                    "page_idx": page_idx,
                    "table_block": table_entry["table_block"],
                    "table_bbox": table_bbox,
                    "angle": angle,
                    "table_img": rotated_crop,
                    # 方向检测使用原图，处理过印色、插图或公式的表格须用实际输入重新检测。
                    "det_boxes": table_detections.get((page_idx, table_bbox, angle))
                    if table_detections and not prepared_objects and table_bbox not in seal_masks
                    else None,
                    "ocr_result": [],
                    "atomic_token_indices": frozenset(),
                    "inline_objects": prepared_objects,
                }
            )
    return table_tasks


def _sort_medium_table_ocr_result(
    ocr_result: list[list[Any]], objects: dict[int, dict[str, Any]]
) -> tuple[frozenset[int], dict[int, BBox]]:
    """按排序后的索引关联原子对象和图片真实框，归格继续使用三元组中的中心小框。"""

    def sort_key(index: int) -> tuple[float, float]:
        """提取四点框的最小 y/x，兼容普通列表和 numpy 数组。"""
        box = np.asarray(ocr_result[index][0], dtype=np.float32).reshape(-1, 2)
        return float(np.min(box[:, 1])), float(np.min(box[:, 0]))

    order = sorted(range(len(ocr_result)), key=sort_key)
    ocr_result[:] = [ocr_result[i] for i in order]
    ordered = {index: objects[i] for index, i in enumerate(order) if i in objects}
    return frozenset(ordered), {i: obj["mask_bbox"] for i, obj in ordered.items() if obj["kind"] == "image"}


def _run_table_ocr(model: Any, image: np.ndarray, det_boxes: np.ndarray | None) -> list[Any] | None:
    """Basic 与 Flash 共用表内识别入口，未命中方向框时执行完整 OCR。"""
    from ....model.runtime.hybrid import run_ocr_inference

    if det_boxes is None:
        return run_ocr_inference(model.ocr, image)
    return run_ocr_inference(model.ocr, image, det_boxes=det_boxes)


def _prepare_medium_table_ocr_results(
    table_ocr_model: Any,
    table_tasks: list[dict[str, Any]],
) -> None:
    """遮盖表内图片和公式后逐表执行 OCR，并合并内联对象 token。"""
    for table_task in table_tasks:
        ocr_result: list[list[Any]] = []
        objects: dict[int, dict[str, Any]] = {}
        bgr_image = rgb_to_bgr(table_task["table_img"])
        mask_boxes = [{"bbox": item["mask_bbox"]} for item in table_task["inline_objects"]]
        masked_image = mask_formula_regions_for_ocr_det(bgr_image, mask_boxes)

        try:
            if (engine := table_task.get("ocr_engine")) is not None:
                ocr_result = engine.tokens(masked_image, table_task["det_boxes"])
            else:
                page_ocr_results = _run_table_ocr(table_ocr_model, masked_image, table_task["det_boxes"])
                raw_ocr_result = page_ocr_results[0] if page_ocr_results else None
                for raw_item in raw_ocr_result or []:
                    if not raw_item or len(raw_item) < 2:
                        continue
                    box, rec_result = raw_item[0], raw_item[1]
                    if not rec_result or len(rec_result) < 2:
                        continue
                    text, score = rec_result[0], rec_result[1]
                    normalized_text = _normalize_medium_content(text)
                    if not normalized_text:
                        continue
                    ocr_result.append(
                        [
                            np.asarray(box, dtype=np.float32),
                            html.escape(normalized_text),
                            float(score or 0.0),
                        ]
                    )
        except Exception as exc:
            logger.warning(f"Hybrid medium table OCR failed: page_idx={table_task['page_idx']}, error={exc}")

        for inline_object in table_task["inline_objects"]:
            if not inline_object["content"]:
                continue
            objects[len(ocr_result)] = inline_object
            ocr_result.append(
                [
                    _medium_bbox_to_quad(inline_object["token_bbox"]),
                    inline_object["content"],
                    inline_object["score"],
                ]
            )
        table_task["atomic_token_indices"], table_task["image_boxes"] = _sort_medium_table_ocr_result(ocr_result, objects)
        table_task["ocr_result"] = ocr_result


def _trim_medium_table_html(html_code: Any) -> str:
    """从模型输出中截取核心 table HTML；未带外围标签时保留原字符串。"""
    if not isinstance(html_code, str):
        return ""
    stripped_html = html_code.strip()
    lower_html = stripped_html.lower()
    start_index = lower_html.find("<table")
    end_index = lower_html.rfind("</table>")
    if start_index >= 0 and end_index >= start_index:
        return stripped_html[start_index : end_index + len("</table>")]
    return stripped_html


def _apply_medium_table_recognition(
    local_model_context: HybridLocalModelContext,
    model_list: list[list[dict[str, Any]]],
    inline_formula_list: list[list[dict[str, Any]]],
    np_images: list[np.ndarray],
    table_detections: TableDetections | None = None,
    *,
    joint_pages: frozenset[int] = frozenset(),
    parse_mode: Literal["txt", "ocr"] = "ocr",
    pdf_pages: list[PDFPage] | None = None,
    images_list: list[dict[str, Any]] | None = None,
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None,
    page_snapshots: PageSnapshotCache | None = None,
) -> None:
    """基于共享 OCR 和物理格证据选择 UNet 或 LynxTSR，只有不确定的表格才双跑。"""
    table_tasks = _collect_medium_table_tasks(model_list, inline_formula_list, np_images, table_detections)
    if not table_tasks:
        return
    native_pages = {}
    if parse_mode == "txt" and pdf_pages is not None and images_list is not None:
        # 仅在调度线程读取 PDF，跨表复用同一页的可见几何和映射错误索引。
        for index in dict.fromkeys(task["page_idx"] for task in table_tasks):
            page = pdf_pages[index]
            scale = float(images_list[index].get("scale") or 0)
            if index in joint_pages or page is None or not math.isfinite(scale) or scale <= 0:
                continue
            try:
                geometry = page_text_geometries[index] if page_text_geometries is not None else None
                entry = get_page_snapshot_entry(page_snapshots, index, page, geometry=geometry)
                if geometry is None:
                    geometry = entry.get_full_snapshot(page).text_geometry if entry else get_visible_chars_with_geometry(page)
                if not len(geometry.chars):
                    # 整页无可见原文时，保留模型原有的一体化检测和识别。
                    continue
                errors = get_page_unicode_map_errors(page, geometry, entry)
            except Exception as exc:
                logger.warning("Native table text unavailable, using OCR: page_idx={}, error={}", index, exc)
                continue
            native_pages[index] = (geometry, errors, scale)
    with basic_model_lock("table"):
        _recognize_medium_tables(local_model_context, table_tasks, joint_pages, native_pages=native_pages)


def _recognize_medium_tables(
    local_model_context: HybridLocalModelContext,
    table_tasks: list[dict[str, Any]],
    joint_pages: frozenset[int],
    *,
    native_pages: dict[int, tuple[PDFPageTextGeometry, frozenset[int], float]] | None = None,
) -> None:
    """窗口内相邻表格交叠主 OCR 和结构识别，按原顺序完成回填。"""
    from ....model.table.selection import prepare_table_structure, recognize_table

    # 两个结构模型也依赖同一个 TableOCR，初始化失败时直接传播原始异常。
    table_ocr_model = local_model_context.table_ocr_model
    for task in table_tasks:
        if native_pages and (native := native_pages.get(task["page_idx"])) is not None:
            geometry, errors, scale = native
            height, width = task["table_img"].shape[:2]
            task["ocr_engine"] = NativeTableOcrEngine(
                geometry, errors, task["table_bbox"], task["angle"], scale, (width, height), table_ocr_model
            )

    def render(task: dict[str, Any], prepared: PreparedTable | None = None) -> None:
        """每次只写入当前表格，补读仍由结构模型按原有顺序触发。"""
        html_code = recognize_table(
            local_model_context,
            task["table_img"],
            task["ocr_result"],
            task["atomic_token_indices"],
            image_boxes=task["image_boxes"],
            prepared=prepared,
            joint=task["page_idx"] in joint_pages,
            **({"ocr_engine": task["ocr_engine"]} if "ocr_engine" in task else {}),
        )
        if html_code:
            task["table_block"]["content"] = _trim_medium_table_html(html_code)

    if not getattr(local_model_context, "enable_table_overlap", False):
        _prepare_medium_table_ocr_results(table_ocr_model, table_tasks)
        for task in table_tasks:
            render(task)
        return

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="table-structure") as worker:
        current = table_tasks[0]
        if len(table_tasks) == 1:
            # 单表没有相邻任务，只把不依赖 OCR 的图像计算交给工作线程。
            geometry = worker.submit(
                copy_context().run,
                prepare_table_structure,
                local_model_context,
                current["table_img"],
                joint=current["page_idx"] in joint_pages,
            )
            _prepare_medium_table_ocr_results(table_ocr_model, table_tasks)
            render(current, geometry.result())
            return

        _prepare_medium_table_ocr_results(table_ocr_model, [current])
        for following in table_tasks[1:]:
            # 传递模型租约和计时上下文。只提前处理下一张，不在持有 OCR 锁时等待结构任务。
            # render 仅调用 det=False 识别路径，避免工作线程在主线程持有 MPS 执行锁时触发检测锁竞争。
            pending = worker.submit(copy_context().run, render, current)
            # 主线程失败时由线程池退出逻辑等待收尾，避免后台异常覆盖主异常。
            _prepare_medium_table_ocr_results(table_ocr_model, [following])
            pending.result()
            current = following
        render(current)


def _remove_flash_ocr_table_inner_blocks(
    images_list: list[dict[str, Any]],
    model_list: list[list[dict[str, Any]]],
) -> None:
    """按表格中心点归属规则移除 Flash OCR 表内图片、公式和公式编号块。"""
    inner_block_types = {
        BlockType.IMAGE,
        BlockType.EQUATION,
        RAW_FORMULA_NUMBER,
    }
    for image_dict, page_model_list in zip(images_list, model_list):
        page_size = _normalize_page_size(image_dict["img_pil"])
        table_entries = []
        for block in page_model_list:
            if block.get("type") != BlockType.TABLE:
                continue
            table_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
            if table_bbox is not None:
                table_entries.append({"table_bbox": table_bbox})

        if not table_entries:
            continue

        retained_blocks = []
        for block in page_model_list:
            if block.get("type") not in inner_block_types:
                retained_blocks.append(block)
                continue
            block_bbox = _bbox_to_pixel_bbox(block.get("bbox"), page_size)
            if block_bbox is None or _select_table_owner(block_bbox, table_entries) is None:
                retained_blocks.append(block)
        page_model_list[:] = retained_blocks


def _fill_flash_ocr_table_contents(
    images_list: list[dict[str, Any]],
    model_list: list[list[dict[str, Any]]],
    local_model_context: HybridLocalModelContext,
    table_detections: TableDetections | None = None,
) -> None:
    """为 Flash OCR 表格回填 OCR 空间投影文本。"""
    table_entries: list[dict[str, Any]] = []
    for page_idx, page_model_list in enumerate(model_list):
        table_idx = 0
        for block in page_model_list:
            if block.get("type") != BlockType.TABLE:
                continue
            block["content"] = ""
            table_entries.append(
                {
                    "page_idx": page_idx,
                    "table_idx": table_idx,
                    "block": block,
                }
            )
            table_idx += 1

    if not table_entries:
        return

    # 表格一旦认领内部对象便立即从 model_list 删除，后续文本回填失败也不恢复。
    _remove_flash_ocr_table_inner_blocks(images_list, model_list)

    try:
        table_ocr_model = local_model_context.table_ocr_model
    except Exception as exc:
        for table_entry in table_entries:
            logger.warning(
                "Flash OCR table text failed: "
                f"page_idx={table_entry['page_idx']}, "
                f"table_idx={table_entry['table_idx']}, "
                f"bbox={table_entry['block'].get('bbox')}, "
                f"error=OCR model initialization failed: {exc}"
            )
        return

    page_image_cache: dict[int, np.ndarray] = {}
    for table_entry in table_entries:
        page_idx = table_entry["page_idx"]
        table_idx = table_entry["table_idx"]
        table_block = table_entry["block"]
        try:
            if page_idx not in page_image_cache:
                page_image_cache[page_idx] = np.asarray(images_list[page_idx]["img_pil"]).copy()
            np_image = page_image_cache[page_idx]
            image_height, image_width = np_image.shape[:2]
            table_bbox = _table_crop_bbox(table_block.get("bbox"), (image_width, image_height))
            if table_bbox is None:
                raise ValueError("invalid table bbox")
            x0, y0, x1, y1 = table_bbox
            table_crop = np_image[y0:y1, x0:x1].copy()
            if table_crop.size == 0:
                raise ValueError("empty table crop")

            angle = _normalize_visual_block_angle(table_block.get("angle", 0))
            rotated_crop = _rotate_visual_block_image_to_upright(table_crop, angle)
            bgr_crop = rgb_to_bgr(rotated_crop)
            boxes = table_detections.get((page_idx, table_bbox, angle)) if table_detections else None
            page_ocr_results = _run_table_ocr(table_ocr_model, bgr_crop, boxes)
            raw_ocr_result = page_ocr_results[0] if page_ocr_results else None
            rotated_height, rotated_width = rotated_crop.shape[:2]
            table_block["content"] = project_ocr_table_text(
                raw_ocr_result,
                (rotated_width, rotated_height),
            )
            if not table_block["content"]:
                logger.warning(
                    f"Flash OCR table text is empty: page_idx={page_idx}, table_idx={table_idx}, bbox={table_block.get('bbox')}"
                )
        except Exception as exc:
            logger.warning(
                "Flash OCR table text failed: "
                f"page_idx={page_idx}, "
                f"table_idx={table_idx}, bbox={table_block.get('bbox')}, error={exc}"
            )
