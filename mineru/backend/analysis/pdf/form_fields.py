# Copyright (c) Opendatalab. All rights reserved.
"""把已填写的 AcroForm 字段值补回 PDF model-list。

表单值存放在 widget 注释的字段字典中，不在页面内容流里；原生文本提取和
页面渲染都看不到它们，填写内容会整段丢失。这里按 widget 的可见矩形把
文本/选择字段的值、以及复选框/单选按钮的选中状态作为普通文本块插入
对应页面，位置与阅读顺序按几何关系确定。已扁平化到页面内容、并已被
正常提取的字段值不重复插入；密码字段和不可见 widget 一律跳过。
"""

from __future__ import annotations

import html
import re
from io import BytesIO
from typing import Any

from loguru import logger

from ....types import BlockType

# 注释标志位（PDF 32000-1 表 165）：不可见、隐藏、不显示。
_ANNOT_HIDDEN_FLAGS = 0b1 | 0b10 | 0b100000
# 字段标志位（表 220/226/228）：密码、单选按钮、按钮（pushbutton）。
_FIELD_PASSWORD_FLAG = 1 << 13
_FIELD_RADIO_FLAG = 1 << 15
_FIELD_PUSHBUTTON_FLAG = 1 << 16

_CHECKED_SYMBOLS = ("☑", "✓", "✔", "◉", "●")
_UNCHECKED_SYMBOLS = ("☐", "○")


def _inherited(widget: Any, key: str) -> Any:
    """沿字段父链查找可继承属性（/FT、/V、/Ff 等）。"""
    node = widget
    seen = set()
    while node is not None and id(node) not in seen:
        seen.add(id(node))
        if key in node:
            return node[key]
        parent = node.get("/Parent")
        node = parent.get_object() if parent is not None else None
    return None


def _field_text(widget: Any) -> str | None:
    """把一个可见 widget 的填写内容转换为文本；无内容或不应输出时返回 None。"""
    field_type = _inherited(widget, "/FT")
    flags = int(_inherited(widget, "/Ff") or 0)
    if flags & _FIELD_PASSWORD_FLAG:
        return None
    value = _inherited(widget, "/V")
    if field_type == "/Tx":
        text = str(value or "").strip()
        return text or None
    if field_type == "/Ch":
        # /Opt 可为 [导出值, 显示文本] 对，输出用户在表单上看到的显示文本。
        display = {}
        for option in _inherited(widget, "/Opt") or []:
            if isinstance(option, (list, tuple)) and len(option) == 2:
                display[str(option[0])] = str(option[1])
        values = value if isinstance(value, (list, tuple)) else [value]
        text = ", ".join(display.get(str(item), str(item)).strip() for item in values if str(item or "").strip())
        return text or None
    if field_type == "/Btn":
        if flags & _FIELD_PUSHBUTTON_FLAG:
            return None
        # 只输出选中状态：大表单的未选框逐个输出会淹没正文，且未选本身不携带填写内容。
        state = widget.get("/AS")
        if state is None:
            appearance = widget.get("/AP")
            normal = appearance.get_object().get("/N") if appearance is not None else None
            on_states = [key for key in (normal or {}) if str(key) != "/Off"]
            selected = value is not None and str(value) in on_states
        else:
            selected = str(state) != "/Off"
        if not selected:
            return None
        return "◉" if flags & _FIELD_RADIO_FLAG else "☑"
    return None


def _visual_bbox(rect: Any, cropbox: Any, rotation: int) -> list[float] | None:
    """把 widget 矩形（PDF 坐标）转换为视觉页的归一化 bbox。"""
    try:
        x0, y0, x1, y1 = (float(value) for value in rect)
        cx0, cy0, cx1, cy1 = (float(value) for value in cropbox)
    except (TypeError, ValueError):
        return None
    width, height = cx1 - cx0, cy1 - cy0
    x0, x1 = min(x0, x1), max(x0, x1)
    y0, y1 = min(y0, y1), max(y0, y1)
    if width <= 0 or height <= 0 or x1 <= x0 or y1 <= y0:
        return None
    points = []
    for x in (x0, x1):
        for y in (y0, y1):
            u, v = (x - cx0) / width, (y - cy0) / height
            if rotation == 90:
                points.append((v, u))
            elif rotation == 180:
                points.append((1 - u, v))
            elif rotation == 270:
                points.append((1 - v, 1 - u))
            else:
                points.append((u, 1 - v))
    left = max(0.0, min(point[0] for point in points))
    top = max(0.0, min(point[1] for point in points))
    right = min(1.0, max(point[0] for point in points))
    bottom = min(1.0, max(point[1] for point in points))
    if right <= left or bottom <= top:
        return None
    return [left, top, right, bottom]


def _block_text(block: dict[str, Any]) -> str:
    """提取已有块的可见文本，用于判断字段值是否已被正常提取。"""
    content = block.get("content")
    if isinstance(content, str):
        return html.unescape(re.sub(r"<[^>]+>", " ", content))
    if isinstance(content, list):
        return " ".join(str(span.get("content") or "") for span in content if isinstance(span, dict))
    return ""


def _already_extracted(blocks: list[dict[str, Any]], bbox: list[float], text: str) -> bool:
    """字段值已出现在与 widget 重叠的已有块中时视为已提取，避免扁平化表单重复。"""
    symbols = _CHECKED_SYMBOLS if text in _CHECKED_SYMBOLS else _UNCHECKED_SYMBOLS if text in _UNCHECKED_SYMBOLS else (text,)
    center_x, center_y = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
    for block in blocks:
        other = block.get("bbox")
        if not isinstance(other, (list, tuple)) or len(other) != 4:
            continue
        try:
            ox0, oy0, ox1, oy1 = (float(value) for value in other)
        except (TypeError, ValueError):
            continue
        overlap = max(0.0, min(bbox[2], ox1) - max(bbox[0], ox0)) * max(0.0, min(bbox[3], oy1) - max(bbox[1], oy0))
        if overlap < 0.25 * area and not (ox0 <= center_x <= ox1 and oy0 <= center_y <= oy1):
            continue
        block_text = _block_text(block)
        if any(symbol in block_text for symbol in symbols):
            return True
    return False


def _insertion_index(blocks: list[dict[str, Any]], bbox: list[float]) -> int:
    """插入到第一个完全位于字段下方的块之前，使值紧跟同行标签。"""
    for index, block in enumerate(blocks):
        other = block.get("bbox")
        if not isinstance(other, (list, tuple)) or len(other) != 4:
            continue
        try:
            top = float(other[1])
        except (TypeError, ValueError):
            continue
        if top >= bbox[3] - 0.005:
            return index
    return len(blocks)


def append_pdf_form_field_blocks(
    file_bytes: bytes,
    model_list: list[list[dict[str, Any]]],
    *,
    skip_pages: set[int] | None = None,
) -> int:
    """将可见 AcroForm 字段值插入对应页的 model-list，返回插入的块数。

    解析失败时只记录警告并保持原结果，表单补全不能让整份文档解析失败。
    矫正过的页面坐标系与原始页不一致，由调用方通过 skip_pages 跳过。
    """
    if b"/AcroForm" not in file_bytes and b"/Widget" not in file_bytes:
        return 0
    try:
        from pypdf import PdfReader

        reader = PdfReader(BytesIO(file_bytes), strict=False)
        if reader.is_encrypted:
            reader.decrypt("")
        pages = reader.pages
    except Exception as exc:
        logger.warning("PDF form field extraction unavailable: {}", exc)
        return 0

    inserted = 0
    skip_pages = skip_pages or set()
    for page_index, page in enumerate(pages):
        if page_index >= len(model_list) or page_index in skip_pages:
            continue
        try:
            annots = page.get("/Annots")
            if not annots:
                continue
            rotation = int(page.rotation or 0) % 360
            cropbox = page.cropbox
            blocks = model_list[page_index]
            seen: set[tuple[Any, ...]] = set()
            pending: list[tuple[list[float], str]] = []
            for annot_ref in annots:
                widget = annot_ref.get_object()
                if widget.get("/Subtype") != "/Widget":
                    continue
                if int(widget.get("/F") or 0) & _ANNOT_HIDDEN_FLAGS:
                    continue
                text = _field_text(widget)
                if text is None:
                    continue
                bbox = _visual_bbox(widget.get("/Rect"), cropbox, rotation)
                if bbox is None:
                    continue
                key = (tuple(round(value, 4) for value in bbox), text)
                if key in seen:
                    continue
                seen.add(key)
                if _already_extracted(blocks, bbox, text):
                    continue
                pending.append((bbox, text))
            # 同一行 widget 的顶边常有数磅偏差，先按行分组再按横坐标排序。
            pending.sort(key=lambda item: (item[0][1], item[0][0]))
            rows: list[list[tuple[list[float], str]]] = []
            for item in pending:
                if rows and item[0][1] - rows[-1][0][0][1] <= 0.01:
                    rows[-1].append(item)
                else:
                    rows.append([item])
            ordered = [item for row in rows for item in sorted(row, key=lambda item: item[0][0])]
            for bbox, text in ordered:
                block = {"type": BlockType.TEXT, "bbox": bbox, "content": text}
                blocks.insert(_insertion_index(blocks, bbox), block)
                inserted += 1
        except Exception as exc:
            logger.warning("PDF form field extraction failed on page {}: {}", page_index + 1, exc)
    if inserted:
        logger.info("PDF form fields: inserted {} filled value block(s)", inserted)
    return inserted


__all__ = ["append_pdf_form_field_blocks"]
