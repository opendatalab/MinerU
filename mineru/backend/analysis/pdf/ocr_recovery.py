# Copyright (c) Opendatalab. All rights reserved.
"""仅在 OCR 模式下，用首次 V4 推理的候选复核漏检表格和正文。"""

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from docvortex.geometry import calculate_overlap_area_in_bbox1_area_ratio as _coverage
from docvortex.geometry import normalize_to_int_bbox

from ....model.layout.pp_doclayout_v4_base import (
    DEFAULT_CLASS_THRESHOLDS,
    PP_DOCLAYOUT_V4_LABEL_TO_ID as _IDS,
    PP_DOCLAYOUT_V4_LABELS,
    PPDocLayoutV4PostProcessor as _Layout,
)
from ....model.layout.reading_order import _RECOVERY_SCORE, _ranks
from ....model.ocr.image import get_rotate_crop_image_for_text_rec, rgb_to_bgr
from ....model.runtime.execution import basic_model_lock
from .constants import BATCH_RATIO, OCR_DET_BASE_BATCH_SIZE
from .ocr import _normalize_batch_ocr_det_boxes
from .tables import _bracket_table_bounds

if TYPE_CHECKING:
    from ....model.runtime.hybrid import HybridLocalModelContext

__all__ = ["promote_weak_ocr_table_brackets", "recover_weak_ocr_text_blocks"]

_Raw = dict[str, np.ndarray]
_Block = dict[str, Any]
_Box = tuple[int, int, int, int]
_TEXT_IDS = (_IDS["text"], _IDS["paragraph_title"])
_MARGINAL_COMPETITOR_IDS = tuple(
    _IDS[name] for name in ("header", "footer", "header_image", "footer_image", "number", "aside_text")
)
_VISUAL_IDS = (_IDS["table"], _IDS["image"], _IDS["chart"])
_PROTECTED = {
    "image",
    "chart",
    "table",
    "seal",
    "header_image",
    "footer_image",
    "header",
    "footer",
    "number",
    "display_formula",
    "inline_formula",
    "formula_number",
}
_PAD = 20
_MAX_CANDIDATES_PER_PAGE = 12


class _Candidate(NamedTuple):
    """保留候选行号，便于复用压缩后的查询编号和顺序头。"""

    row: int
    label: str
    score: float
    bbox: _Box


def _block(label: str, score: float, bbox: _Box) -> _Block:
    """构造与 V4 后处理一致的像素框，合入整页后再统一编号。"""
    return {"cls_id": _IDS[label], "label": label, "score": round(float(score), 4), "bbox": list(bbox), "index": 0}


def _candidates(raw: _Raw, rows: np.ndarray, size: tuple[int, int]) -> list[_Candidate]:
    """仅对参与本轮判断的四角点取外接框并裁到当前页。"""
    result = []
    for row in rows:
        bbox = normalize_to_int_bbox(raw["candidate_quads"][row], image_size=size)
        if bbox is not None:
            label = PP_DOCLAYOUT_V4_LABELS[raw["candidate_labels"][row]]
            result.append(_Candidate(int(row), label, float(raw["candidate_scores"][row]), tuple(bbox)))
    return result


def promote_weak_ocr_table_brackets(
    images_layout_res: list[list[_Block]], raw_predictions: list[_Raw | None], np_images: list[np.ndarray]
) -> dict[int, list[_Block]]:
    """复用原生表格的孤立图题区间，仅在表格证据胜出时替换内部块，返回失效裁片的原块。"""
    removed: dict[int, list[_Block]] = defaultdict(list)
    for offset, (page, raw, image) in enumerate(zip(images_layout_res, raw_predictions, np_images, strict=True)):
        if not raw or "candidate_labels" not in raw:
            continue
        labels, scores = raw["candidate_labels"], raw["candidate_scores"]
        if not np.any((labels == _IDS["table"]) & (scores >= _RECOVERY_SCORE)):
            continue
        layout = [(item["label"], item["bbox"]) for item in page]
        brackets = _bracket_table_bounds(layout)
        if not brackets:
            continue
        rows = np.flatnonzero(np.isin(labels, _VISUAL_IDS) & (scores >= _RECOVERY_SCORE))
        visuals = _candidates(raw, rows, image.shape[:2])
        for bounds in reversed(brackets):
            table_score = competitor = 0.0
            for candidate in visuals:
                overlap = _Layout._calculate_overlap_ratio(candidate.bbox, bounds)
                covered = _coverage(bounds, candidate.bbox)
                if candidate.label == "table":
                    if overlap >= 0.70 and covered >= 0.50:
                        table_score = max(table_score, candidate.score)
                elif overlap >= 0.70 or covered >= 0.50:
                    competitor = max(competitor, candidate.score)
            if table_score < _RECOVERY_SCORE or competitor >= table_score:
                continue
            # 区间检查已保证只有连续内部块与范围相交。倒序替换，保持原始下标有效。
            inner = [i for i, (_, box) in enumerate(layout) if _Layout._calculate_intersection_area(box, bounds)]
            span = slice(inner[0], inner[-1] + 1)
            removed[offset].extend(page[span])
            page[span] = [_block("table", table_score, tuple(map(int, bounds)))]
        if offset in removed:
            _Layout._renumber_indices(page)
    return removed


def _conflicts(box: _Box, item: _Block) -> bool:
    """普通块按较小框去重，视觉、页边和公式块还要排除局部侵入及中心落入。"""
    other = item["bbox"]
    if _Layout._calculate_overlap_ratio(box, other) > 0.15:
        return True
    if item["label"] not in _PROTECTED:
        return False
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return _coverage(box, other) > 0.05 or (other[0] <= x <= other[2] and other[1] <= y <= other[3])


def _weak_text(page: list[_Block], raw: _Raw, size: tuple[int, int]) -> list[_Candidate]:
    """先筛低分正文和段标题，再按分数、面积择优，每页只复核有限个不重叠的框。"""
    labels, scores = raw["candidate_labels"], raw["candidate_scores"]
    thresholds = np.asarray(DEFAULT_CLASS_THRESHOLDS, dtype=scores.dtype)
    rows = np.flatnonzero(np.isin(labels, _TEXT_IDS) & (scores >= _RECOVERY_SCORE) & (scores < thresholds[labels]))
    if not len(rows):
        return []
    marginal_rows = np.flatnonzero(np.isin(labels, _MARGINAL_COMPETITOR_IDS) & (scores > _RECOVERY_SCORE))
    marginals = _candidates(raw, marginal_rows, size)
    candidates = _candidates(raw, rows, size)
    candidates.sort(key=lambda c: (-c.score, -_Layout._calculate_bbox_area(c.bbox)))
    selected = []
    for candidate in candidates:
        x, y, r, b = candidate.bbox
        if r - x < 12 or b - y < 8 or any(_conflicts(candidate.bbox, item) for item in page):
            continue
        if any(m.score > candidate.score and _coverage(candidate.bbox, m.bbox) >= 0.50 for m in marginals):
            continue
        if any(_Layout._calculate_overlap_ratio(candidate.bbox, other.bbox) > 0.15 for other in selected):
            continue
        selected.append(candidate)
        if len(selected) == _MAX_CANDIDATES_PER_PAGE:
            break
    return selected


def _verify_text(crops: list[np.ndarray], context: HybridLocalModelContext) -> list[_Box | None]:
    """整窗各调用一次检测与识别，返回通过复核的行在去白边裁片内的外接框。"""
    model = context.ocr_model
    batch_size = min(len(crops), BATCH_RATIO * OCR_DET_BASE_BATCH_SIZE)
    detector = model.text_detector
    det_lock = (
        nullcontext()
        if getattr(type(detector), "_manages_basic_lock", False) is True
        else basic_model_lock("det")
    )
    with det_lock:
        detections = detector.batch_predict(crops, batch_size, tqdm_enable=False)

    lines, owners = [], []
    for i, (crop, (boxes, _)) in enumerate(zip(crops, detections, strict=True)):
        if boxes is None or not len(boxes):
            continue
        height, width = crop.shape[:2]
        # 排除完全落在白边的检测框，避免与真实行合并。
        points = np.asarray(boxes)
        valid = (points.max(axis=1) > _PAD).all(axis=1) & (points.min(axis=1) < (width - _PAD, height - _PAD)).all(axis=1)
        for box in _normalize_batch_ocr_det_boxes(points[valid], []):
            line = get_rotate_crop_image_for_text_rec(crop, box)
            if line is not None:
                lines.append(line)
                owners.append((i, box))

    confident = [False] * len(crops)
    counts = [0] * len(crops)
    verified = [[] for _ in crops]
    if lines:
        with basic_model_lock("rec"):
            results = model.ocr(lines, det=False, tqdm_enable=False, split_wide_batches=True)[0]
        for (i, box), (text, score) in zip(owners, results, strict=True):
            if score >= 0.85:
                confident[i] = True
            if score >= 0.80:
                counts[i] += sum(ch.isalnum() for ch in text)
                verified[i].extend(box)
    envelopes = []
    for i, crop in enumerate(crops):
        box = None
        if confident[i] and counts[i] >= 2:
            h, w = crop.shape[:2]
            box = normalize_to_int_bbox(np.asarray(verified[i]) - _PAD, image_size=(h - 2 * _PAD, w - 2 * _PAD))
        envelopes.append(box)
    return envelopes


def _trim_overlaps(rect: _Box, overlaps: list[_Box]) -> _Box | None:
    """逐个扣除贴边重叠条带，仅保留可由单个矩形表示的未覆盖区域。"""
    left, top, right, bottom = rect
    for x0, y0, x1, y1 in overlaps:
        if x1 <= left or right <= x0 or y1 <= top or bottom <= y0:
            continue
        if x0 <= left and right <= x1 and y0 <= top:
            top = y1
        elif x0 <= left and right <= x1 and bottom <= y1:
            bottom = y0
        elif y0 <= top and bottom <= y1 and x0 <= left:
            left = x1
        elif y0 <= top and bottom <= y1 and right <= x1:
            right = x0
        else:
            # 无法用一个矩形完整保留未覆盖部分时，不冒险重复插入。
            return None
    return (left, top, right, bottom) if left < right and top < bottom else None


def _uncovered_bbox(bbox: _Box, lines: _Box, overlaps: list[_Box]) -> _Box | None:
    """重叠候选先尝试外扩两像素，补白导致无法裁切时再用复核行原框。"""
    if not overlaps:
        return bbox
    x, y, r, b = bbox
    left, top, right, bottom = x + lines[0], y + lines[1], x + lines[2], y + lines[3]
    padded = (max(x, left - 2), max(y, top - 2), min(r, right + 2), min(b, bottom + 2))
    return _trim_overlaps(padded, overlaps) or _trim_overlaps((left, top, right, bottom), overlaps)


def _insert_text(page: list[_Block], raw: _Raw, size: tuple[int, int], accepted: list[_Candidate]) -> None:
    """仅用匹配的原块和通过复核的查询重算顺序，保持已有后处理块的相对次序。"""
    anchors = [[] for _ in page]
    if page and "candidate_queries" in raw:
        queries = raw["candidate_queries"]
        by_label = defaultdict(list)
        for candidate in _candidates(raw, np.arange(len(queries)), size):
            by_label[candidate.label].append(candidate)
        for matches, item in zip(anchors, page, strict=True):
            threshold = DEFAULT_CLASS_THRESHOLDS[_IDS[item["label"]]]
            item_score = float(item.get("score", threshold))
            # 提升的弱框按自身分数定位，容许四位小数舍入误差。
            min_score = threshold if item_score >= threshold else item_score - 1e-4
            candidates = [c for c in by_label[item["label"]] if c.score >= min_score]
            for candidate in candidates:
                if _Layout._calculate_iou(item["bbox"], candidate.bbox) >= 0.90:
                    matches.append(queries[candidate.row])
            if not matches:
                # 合并后的表格或正文可由其包含的同类原框定位。
                matches.extend(queries[c.row] for c in candidates if _coverage(c.bbox, item["bbox"]) >= 0.90)

    if any(anchors):
        new_ids = [queries[c.row] for c in accepted]
        ids = np.unique([q for group in anchors for q in group] + new_ids)
        index = np.ix_(ids, ids)
        ranks = dict(zip(ids, _ranks(raw["candidate_relative"][index], raw["candidate_successor"][index]), strict=True))
        old_keys = [min((ranks[q] for q in group), default=None) for group in anchors]
        new_keys = [ranks[q] for q in new_ids]
    else:
        old_keys = [(block["bbox"][1], block["bbox"][0]) for block in page]
        new_keys = [(c.bbox[1], c.bbox[0]) for c in accepted]

    # 从后往前插入，同一锚点前的多个新块也遵循模型顺序。
    for key, candidate in sorted(zip(new_keys, accepted, strict=True), reverse=True):
        pos = len(page)
        for i, old in enumerate(old_keys):
            if old is None:
                x, y, r, _ = page[i]["bbox"]
                before = candidate.bbox[3] <= y and min(candidate.bbox[2], r) > max(candidate.bbox[0], x)
            else:
                before = old > key
            if before:
                pos = i
                break
        page.insert(pos, _block(candidate.label, candidate.score, candidate.bbox))
        old_keys.insert(pos, key)
    _Layout._renumber_indices(page)


def recover_weak_ocr_text_blocks(
    images_layout_res: list[list[_Block]],
    raw_predictions: list[_Raw | None],
    np_images: list[np.ndarray],
    local_model_context: HybridLocalModelContext,
) -> None:
    """只给未覆盖的弱文本框做批量 OCR 复核，实际内容仍由各档位的正常识别链路生成。"""
    pending = []
    for offset, (page, raw, image) in enumerate(zip(images_layout_res, raw_predictions, np_images, strict=True)):
        if raw and "candidate_labels" in raw:
            pending.extend((offset, c) for c in _weak_text(page, raw, image.shape[:2]))
    if not pending or getattr(local_model_context, "ocr_model", None) is None:
        return

    crops, overlaps = [], []
    for offset, candidate in pending:
        x, y, r, b = candidate.bbox
        crop = np_images[offset][y:b, x:r].copy()
        covered = []
        for item in images_layout_res[offset]:
            left, top, right, bottom = item["bbox"]
            x0, y0, x1, y1 = max(x, left), max(y, top), min(r, right), min(b, bottom)
            if x0 < x1 and y0 < y1:
                crop[y0 - y : y1 - y, x0 - x : x1 - x] = 255
                covered.append((x0, y0, x1, y1))
        overlaps.append(covered)
        crops.append(rgb_to_bgr(np.pad(crop, ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), constant_values=255)))
    accepted = defaultdict(list)
    for (offset, candidate), covered, lines in zip(pending, overlaps, _verify_text(crops, local_model_context), strict=True):
        if lines is not None:
            bbox = _uncovered_bbox(candidate.bbox, lines, covered)
            if bbox is not None:
                accepted[offset].append(candidate._replace(bbox=bbox))
    for offset, candidates in accepted.items():
        raw = raw_predictions[offset]
        assert raw is not None
        _insert_text(images_layout_res[offset], raw, np_images[offset].shape[:2], candidates)
