# Copyright (c) Opendatalab. All rights reserved.
"""在文字片段仍有坐标时定位段内小图。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unicodedata import normalize

import numpy as np
from docvortex.geometry import calculate_overlap_area_in_bbox1_area_ratio

from .....types import BBox, BlockType, ContentType
from ...contracts import InlineImageGroup
from ..model_inputs import _bbox_to_pixel_bbox
from .lines import group_spans_to_lines
from .models import _AnalyzeLine, _AnalyzeSpan

if TYPE_CHECKING:
    from PIL.Image import Image

    from .....model.runtime.hybrid import HybridLocalModelContext

INLINE_IMAGE_GROUP = "_mineru_inline_image_group"


def _image_boxes(blocks: list[dict[str, Any]], index: int) -> tuple[BBox, ...]:
    """仅收集题干后连续、主体在题干内且面积较小的普通图片。"""
    body = blocks[index]["bbox"]
    area = (body[2] - body[0]) * (body[3] - body[1])
    images = []
    for i in range(index + 1, len(blocks)):
        item = blocks[i]
        box = item.get("bbox")
        if item.get("type") != BlockType.IMAGE or item.get("sub_type") or not box:
            break
        if (box[2] - box[0]) * (box[3] - box[1]) > area / 4 or calculate_overlap_area_in_bbox1_area_ratio(box, body) < 0.7:
            break
        images.append(tuple(box))
    return tuple(images)


def _locate_images(
    lines: list[_AnalyzeLine], boxes: tuple[BBox, ...], page_size: tuple[float, float]
) -> InlineImageGroup | None:
    """按横排片段的相对位置确定插入点，跨过图片的整行文字不能按字数比例切分。"""
    spans = [span for line in lines for span in line.spans if span.content.strip()]
    if not spans or any(line.is_vertical for line in lines) or any(span.type != ContentType.TEXT for span in spans):
        return None
    parts = ["".join(span.content.split()) for span in spans]
    text = "".join(parts)
    offsets = []
    for box in boxes:
        x0, y0, x1, y1 = (value * size for value, size in zip(box, page_size * 2, strict=True))
        cx = (x0 + x1) / 2
        offset = 0
        seen_right = False
        for span, part in zip(spans, parts, strict=True):
            left, top, right, bottom = span.bbox
            cy = (top + bottom) / 2
            if y0 <= cy <= y1 and left < cx < right:
                return None
            if cy < y0 or (cy <= y1 and right <= cx):
                if seen_right:
                    return None
                offset += len(part)
            else:
                seen_right = True
        if offsets and offset <= offsets[-1]:
            return None
        offsets.append(offset)
    # 单张图只处理有前后文的位置，避免把行首徽标、行末配图当作占位符。
    if not offsets[0] or (len(boxes) == 1 and offsets[0] == len(text)):
        return None
    return InlineImageGroup(text, tuple(offsets), boxes)


def _locate_masked_images(
    block: dict[str, Any], boxes: tuple[BBox, ...], image: Image, context: HybridLocalModelContext, original: _AnalyzeSpan
) -> InlineImageGroup | None:
    """复用行内公式的遮罩和分框能力，避免把邮票等小图识别为题干文字。"""
    from ..ocr import _apply_ocr_rec_results, _ocr_det

    pixels = np.asarray(image)

    def recognize(regions: list[dict[str, Any]]) -> list[_AnalyzeLine]:
        """只复核当前正文框，单独组行，避免挤掉页面中其他块的文字。"""
        results = _ocr_det(context, [pixels], [[block.copy()]], [regions], True, {BlockType.TEXT})
        _apply_ocr_rec_results(context, results)
        return group_spans_to_lines(
            [_AnalyzeSpan(type=ContentType.TEXT, bbox=item["bbox"], content=item["text"]) for item in results[0]]
        )

    masked = recognize([{"bbox": _bbox_to_pixel_bbox(box, image.size)} for box in boxes])
    if len(masked) != 1 or len(masked[0].spans) != len(boxes) + 1:
        return None
    group = _locate_images(masked, boxes, image.size)
    if group is None or group.offsets[-1] == len(group.text):
        return None
    # 批量 OCR 有时把小图识别成字。文字不一致时，必须由无遮罩的单独识别再次确认。
    expected = normalize("NFKC", group.text)
    if normalize("NFKC", "".join(original.content.split())) != expected:
        plain = recognize([])
        if len(plain) != 1:
            return None
        text = " ".join(span.content.strip() for span in plain[0].spans)
        if normalize("NFKC", "".join(text.split())) != expected:
            return None
        original.content = text
    return group


def record_inline_images(
    blocks: list[dict[str, Any]],
    block_lines: dict[int, list[_AnalyzeLine]],
    page_size: tuple[float, float],
    *,
    image: Image,
    ocr_context: HybridLocalModelContext | None,
) -> None:
    """记录候选关系，图注归组和页面映射完成后再成对生成引用。"""
    for index, lines in block_lines.items():
        block = blocks[index]
        if block.get("type") != BlockType.TEXT or not block.get("bbox") or block.get("angle"):
            continue
        boxes = _image_boxes(blocks, index)
        if not boxes:
            continue
        group = _locate_images(lines, boxes, page_size)
        # 只有整行被识别为一个文本框时才复核。已有的分段、公式和模型正文不改写。
        if (
            group is None
            and ocr_context is not None
            and len(boxes) > 1
            and not block.get("content")
            and len(lines) == 1
            and not lines[0].is_vertical
            and len(lines[0].spans) == 1
            and lines[0].spans[0].type == ContentType.TEXT
        ):
            group = _locate_masked_images(block, boxes, image, ocr_context, lines[0].spans[0])
        if group is not None:
            block[INLINE_IMAGE_GROUP] = group
