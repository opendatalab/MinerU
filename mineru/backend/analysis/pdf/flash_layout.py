# Copyright (c) Opendatalab. All rights reserved.
"""为 Flash/TXT 的告警页批量运行布局模型，按请求内物理页号提交完整结果。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import ExitStack
from functools import partial
import html
import re
from typing import TYPE_CHECKING, Any

from docvortex.document.pdf.visuals import attach_visual_block_images
from docvortex.geometry import normalize_bbox
from loguru import logger

from ....model.runtime.execution import acquire_document, local_model_stage, release_document
from ....model.runtime.memory import clean_memory
from ....types import BBox
from .constants import MODEL_JSON_VISUAL_BLOCK_TYPES
from .images import load_images_from_pdf_bytes_range

if TYPE_CHECKING:
    from docvortex.document.pdf import PDFDocument
    from PIL import Image
    from ....model.layout.pp_doclayout_v4_onnx import PPDocLayoutV4LayoutModelONNX
    from ....model.layout.pp_doclayout_v4 import PPDocLayoutV4LayoutModel

    from .flash_unicode_repair import FlashUnicodeLineRepairer

    LayoutModel = PPDocLayoutV4LayoutModel | PPDocLayoutV4LayoutModelONNX


def _load_layout_model() -> tuple[str, LayoutModel]:
    """首次命中时复用当前设备的布局原子模型，避免初始化整个 Hybrid 识别栈。"""
    from ....model.runtime.contracts import AtomicModelName
    from ....model.runtime.device_state import resolve_model_device
    from ....model.runtime.hybrid import AtomModelSingleton

    device = resolve_model_device().model_device
    return device, AtomModelSingleton().get_atom_model(AtomicModelName.Layout)


def _predict_batch(layout_model: LayoutModel, device: str, images: list[Image.Image]) -> list[list[dict]]:
    """在共享设备锁内推理，并检查预测与输入物理页一一对应。"""
    with local_model_stage(device):
        predictions = layout_model.batch_predict(images, batch_size=len(images))
    if len(predictions) != len(images):
        raise ValueError("Flash layout prediction page count mismatch")
    return predictions


def _predict_pages(
    layout_model: LayoutModel, device: str, rendered: list[tuple[int, dict[str, Any]]]
) -> Iterator[tuple[tuple[int, dict[str, Any]], list[dict]]]:
    """批任务异常时单独重试各页，保住同批其他页的可用结果。"""
    images = [image["img_pil"] for _, image in rendered]
    try:
        predictions = _predict_batch(layout_model, device, images)
    except Exception as exc:
        if len(rendered) == 1:
            logger.warning("Flash TXT kept native layout for page {}: {}", rendered[0][0] + 1, exc)
            return
        logger.warning("Flash layout batch failed; retrying {} pages separately: {}", len(rendered), exc)
    else:
        yield from zip(rendered, predictions, strict=True)
        return

    # 先离开异常处理，让失败前向的栈帧释放张量，再为单页推理分配显存。
    for entry in rendered:
        yield from _predict_pages(layout_model, device, [entry])


_CONTENT_BLOCK_TYPES = frozenset({"text", "paragraph_title", "doc_title", "code", "list", "table"})
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_EMPTY_PP_MIN_NATIVE_CHARS = 50
_UNCOVERED_MIN_CHARS = 150
_UNCOVERED_MIN_RATIO = 0.30
_REVERSAL_MIN_NATIVE_CONF = 0.60
_REVERSAL_MAX_PP_CONF = 0.40
_REVERSAL_MIN_DROP = 0.25


def _visible_nonws_chars(block: dict[str, Any]) -> int:
    """统计块内可见非空白字符数；表格去除 HTML 标签，递归展开嵌套列表与行内 span。"""
    content = block.get("content")
    if isinstance(content, list):
        return sum(_visible_nonws_chars(item) for item in content if isinstance(item, dict))
    if not isinstance(content, str):
        return 0
    text = html.unescape(_HTML_TAG_RE.sub(" ", content)) if block.get("type") == "table" and "<" in content else content
    return sum(not ch.isspace() for ch in text)


def _union_coverage_unit(target: BBox, covers: list[BBox]) -> float:
    """按 x 切片计算多个 PP 区域并集对目标块面积的精确覆盖，不重复计重叠部分。"""
    intersections = [
        (max(target[0], box[0]), max(target[1], box[1]), min(target[2], box[2]), min(target[3], box[3]))
        for box in covers
        if min(target[2], box[2]) > max(target[0], box[0]) and min(target[3], box[3]) > max(target[1], box[1])
    ]
    if not intersections:
        return 0.0
    x_values = sorted({value for box in intersections for value in (box[0], box[2])})
    area = 0.0
    for left, right in zip(x_values, x_values[1:]):
        spans = sorted((box[1], box[3]) for box in intersections if box[0] <= left < box[2])
        end = target[1]
        for start, stop in spans:
            area += (right - left) * max(0.0, stop - max(end, start))
            end = max(end, stop)
    return area


def _count_uncovered_native_chars(
    native_content: list[tuple[dict[str, Any], int]],
    pp_boxes: list[BBox],
    unassigned_char_centers: list[tuple[float, float]] | None,
) -> int:
    """统计完全遗漏块的原文及部分覆盖块内落空的字形，重叠区域只认领一次落空字形。"""
    uncovered_chars = 0
    missing_boxes = []
    partial_boxes = []
    partial_chars = 0
    for block, chars in native_content:
        box = normalize_bbox(block.get("bbox"))
        if box is None or not chars:
            continue
        area = (box[2] - box[0]) * (box[3] - box[1])
        covered = _union_coverage_unit(box, pp_boxes)
        if covered == 0:
            uncovered_chars += chars
            missing_boxes.append(box)
        elif covered < area:
            if unassigned_char_centers is None:
                # 只有块几何时以未覆盖面积估算；实际回填使用逐字归属。
                uncovered_chars += round(chars * (1 - covered / area))
            else:
                lines = [
                    bbox
                    for line in block.get("lines") or ()
                    if isinstance(line, dict) and (bbox := normalize_bbox(line.get("bbox"))) is not None
                ]
                partial_boxes.extend(lines or [box])
                partial_chars += chars
    if partial_boxes and unassigned_char_centers:
        lost_in_partial = sum(
            any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in partial_boxes)
            and not any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in missing_boxes)
            for x, y in unassigned_char_centers
        )
        uncovered_chars += min(partial_chars, lost_in_partial)
    return uncovered_chars


def _check_pp_replacement_safety(
    native_blocks: list[dict[str, Any]],
    pp_blocks: list[dict[str, Any]],
    *,
    native_confidence: float | None = None,
    unassigned_char_centers: list[tuple[float, float]] | None = None,
) -> str | None:
    """拦截 PP 严重漏检正文或对边界页造成反向重度碎裂的替换，返回拒绝原因或 None。"""
    native_content = [
        (block, _visible_nonws_chars(block)) for block in native_blocks if block.get("type") in _CONTENT_BLOCK_TYPES
    ]
    total_native_chars = sum(chars for _, chars in native_content)

    if not pp_blocks:
        has_visual = any(
            block.get("type") in MODEL_JSON_VISUAL_BLOCK_TYPES or block.get("type") == "image_block" for block in native_blocks
        )
        if has_visual or total_native_chars >= _EMPTY_PP_MIN_NATIVE_CHARS:
            return f"empty_pp_output(native_chars={total_native_chars}, native_visual={has_visual})"
        return None

    if total_native_chars >= _UNCOVERED_MIN_CHARS:
        pp_boxes = [box for block in pp_blocks if (box := normalize_bbox(block.get("bbox"))) is not None]
        uncovered_chars = _count_uncovered_native_chars(native_content, pp_boxes, unassigned_char_centers)
        uncovered_ratio = uncovered_chars / total_native_chars
        if uncovered_chars >= _UNCOVERED_MIN_CHARS and uncovered_ratio >= _UNCOVERED_MIN_RATIO:
            return f"uncovered_text_loss({uncovered_chars}/{total_native_chars}={uncovered_ratio:.0%})"

    if native_confidence is not None and native_confidence > _REVERSAL_MIN_NATIVE_CONF:
        from docvortex.analyzers.pdf import assess_layout_page

        pp_assessment = assess_layout_page(pp_blocks)
        if (
            pp_assessment.confidence <= _REVERSAL_MAX_PP_CONF
            and pp_assessment.confidence <= native_confidence - _REVERSAL_MIN_DROP
            and pp_assessment.domain_points.get("fragmentation", 0) >= 60
        ):
            return f"severe_fragmentation_reversal(native={native_confidence:.2f}->pp={pp_assessment.confidence:.2f})"
    return None


def replace_flash_layout_pages(
    document: PDFDocument,
    native_pages: list[list[dict]],
    page_indices: list[int],
    batch_size: int,
    *,
    native_confidences: dict[int, float] | None = None,
    unicode_error_line_repairer: FlashUnicodeLineRepairer | None = None,
) -> set[int]:
    """只渲染命中的物理页；回填、防退化校验及素材裁切全部通过后才替换该页的原生块。"""
    from .flash_layout_fill import fill_flash_layout_page_with_coverage

    try:
        device, layout_model = _load_layout_model()
    except Exception as exc:
        logger.warning("Flash TXT kept native layout for {} pages; layout model unavailable: {}", len(page_indices), exc)
        return set()
    completed = set()
    acquire_document(device)
    try:
        for start in range(0, len(page_indices), batch_size):
            with ExitStack() as resources:
                rendered = []
                for index in page_indices[start : start + batch_size]:
                    try:
                        (image,) = load_images_from_pdf_bytes_range(
                            document.bytes, document=document, start_page_id=index, end_page_id=index
                        )
                        resources.callback(image["img_pil"].close)
                        rendered.append((index, image))
                    except Exception as exc:
                        logger.warning("Flash TXT kept native layout for page {} after render failure: {}", index + 1, exc)
                if not rendered:
                    continue
                for (index, image), items in _predict_pages(layout_model, device, rendered):
                    try:
                        native_blocks = native_pages[index]
                        native_chars = sum(
                            _visible_nonws_chars(block) for block in native_blocks if block.get("type") in _CONTENT_BLOCK_TYPES
                        )
                        page = document[index]
                        blocks, unassigned_char_centers = fill_flash_layout_page_with_coverage(
                            page,
                            items,
                            image["img_pil"].size,
                            repair_page=(
                                partial(
                                    unicode_error_line_repairer.repair_page_candidates,
                                    page_image=image["img_pil"],
                                    scale=float(image["scale"]),
                                    page_size=page.size,
                                )
                                if unicode_error_line_repairer is not None and "scale" in image
                                else None
                            ),
                            measure_text_loss=native_chars >= _UNCOVERED_MIN_CHARS,
                        )
                    except Exception as exc:
                        logger.warning("Flash TXT kept native layout for page {} after refill failure: {}", index + 1, exc)
                        continue
                    native_conf = native_confidences.get(index) if native_confidences else None
                    if reject_reason := _check_pp_replacement_safety(
                        native_blocks, blocks, native_confidence=native_conf, unassigned_char_centers=unassigned_char_centers
                    ):
                        logger.info(
                            "Flash TXT kept native layout for page {} after PP quality guard: {}",
                            index + 1,
                            reject_reason,
                        )
                        continue
                    try:
                        attach_visual_block_images([blocks], [image], page_start_index=index)
                    except Exception as exc:
                        logger.warning("Flash TXT kept native layout for page {} after crop failure: {}", index + 1, exc)
                        continue
                    native_pages[index] = blocks
                    completed.add(index)
    finally:
        release_document(device, clean_memory)
    return completed
