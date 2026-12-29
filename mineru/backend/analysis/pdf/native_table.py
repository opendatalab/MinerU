# Copyright (c) Opendatalab. All rights reserved.
"""Basic 模型表格的原生文字回填，主检测框与结构模型补读共用坐标和回退逻辑。"""

from __future__ import annotations

import html
from dataclasses import dataclass
from functools import cached_property
from statistics import median
from typing import Any

import numpy as np
from docvortex.document.pdf import Char, PDFPageTextGeometry
from docvortex.geometry import rotate_bbox
from loguru import logger

from ....model.ocr.geometry import bbox_to_points, merge_det_boxes, sorted_boxes
from ....model.ocr.image import get_rotate_crop_image_for_text_rec
from ....model.ocr.results import OcrConfidence
from ....types import BBox, ContentType
from .model_inputs import _normalize_medium_content
from .text.diagnostics import mark_unsupported_ocr, unsupported_scripts
from .text.models import _AnalyzeSpan
from .text.native import _get_chars_for_span_fill, _replace_private_use_chars, fill_char_in_spans


@dataclass(frozen=True)
class NativeTableOcrEngine:
    """仅持有已物化的页面几何和共享 OCR 引擎，结构线程不访问 PDF 页面。"""

    geometry: PDFPageTextGeometry
    unicode_map_errors: frozenset[int]
    table_bbox: BBox
    angle: int
    render_scale: float
    rotated_size: tuple[int, int]
    model: Any

    @cached_property
    def _chars(self) -> list[Char]:
        """主识别与补读复用过滤斜向水印后的字符，坏字替换不修改共享页面几何。"""
        chars = _get_chars_for_span_fill(self.geometry.chars, origins=self.geometry.origins)
        if not self.unicode_map_errors:
            return chars
        return [{**c, "char": "\ufffd"} if c["char_idx"] in self.unicode_map_errors and c["char"].strip() else c for c in chars]

    def _page_span(self, box: BBox, *, whole_cell: bool) -> _AnalyzeSpan:
        """先逆转表格方向，再将页图像素平移、缩放回 PDF 点坐标。"""
        x, y, r, b = rotate_bbox(box, *self.rotated_size, (-self.angle) % 360)
        tx, ty = self.table_bbox[:2]
        scale = self.render_scale
        bbox = ((x + tx) / scale, (y + ty) / scale, (r + tx) / scale, (b + ty) / scale)
        width, height = (r - x) / scale, (b - y) / scale
        full_height = whole_cell or self.angle in {90, 270} or height > width * 1.5
        return _AnalyzeSpan(
            ContentType.TEXT, bbox, metadata={"chars": [], "width": width, "height": height, "_full_height": full_height}
        )

    def recognize_boxes(
        self, image: np.ndarray, boxes: list[BBox], *, quads: list[np.ndarray] | None = None
    ) -> list[tuple[str, float]]:
        """按框一次分配原文，仅批量识别空框或坏字框，返回对齐且已转义的结果。"""
        from ....model.runtime.hybrid import run_ocr_inference

        if not boxes:
            return []
        spans = [self._page_span(box, whole_cell=quads is None) for box in boxes]
        fill_char_in_spans(
            spans,
            self._chars,
            median(span.metadata["height"] for span in spans),
            tight_bboxes=self.geometry.tight_bboxes,
            origins=self.geometry.origins,
            detect_scripts=False,
            unicode_map_errors=self.unicode_map_errors,
        )
        results = []
        crops, fallbacks = [], []
        for i, span in enumerate(spans):
            raw_normalized = _normalize_medium_content(span.content)
            text = _normalize_medium_content(_replace_private_use_chars(span.content).replace("\ufffd", " "))
            results.append((html.escape(text), 1.0) if text else ("", 0.0))
            if text and text == raw_normalized:
                continue
            quad = quads[i].copy() if quads is not None else bbox_to_points(boxes[i])
            crop = get_rotate_crop_image_for_text_rec(image, quad)
            if crop is not None and crop.size:
                scripts = unsupported_scripts(text)
                if scripts:
                    mark_unsupported_ocr()
                crops.append(crop)
                fallbacks.append((i, scripts))
        if crops:
            try:
                recognized = run_ocr_inference(self.model.ocr, crops, det=False, rec=True)[0]
                if recognized is None or len(recognized) != len(fallbacks):
                    raise ValueError("Table recognition result count mismatch")
                threshold = getattr(self.model, "drop_score", OcrConfidence.min_confidence)
                for (index, scripts), (raw, score) in zip(fallbacks, recognized, strict=True):
                    if score >= threshold and (text := _normalize_medium_content(raw)):
                        if scripts and not scripts.issubset(unsupported_scripts(text)):
                            continue
                        # 1.0 专用于原生文字，供结构模型区分可纠正的 OCR 结果。
                        results[index] = (html.escape(text), min(float(score), 0.999))
            except Exception as exc:
                logger.warning("Table OCR fallback failed, keeping native text: {}", exc)
        return results

    def tokens(self, image: np.ndarray, det_boxes: np.ndarray | None) -> list[list[Any]]:
        """复用方向检测框时补齐排序与合并，新检测沿用模型自身的后处理。"""
        from ....model.runtime.hybrid import run_ocr_inference

        if det_boxes is None:
            detected = run_ocr_inference(self.model.ocr, image, det=True, rec=False)[0]
            if detected is None:
                return []
        else:
            detected = sorted_boxes(det_boxes)
            if getattr(self.model, "enable_merge_det_boxes", False):
                detected = merge_det_boxes(detected)
        quads = [np.asarray(q, dtype=np.float32) for q in detected]
        boxes = [(*q.min(0), *q.max(0)) for q in quads]
        results = self.recognize_boxes(image, boxes, quads=quads)
        return [[q, text, score] for q, (text, score) in zip(quads, results, strict=True) if text]
