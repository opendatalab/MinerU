# Copyright (c) Opendatalab. All rights reserved.
"""按文档汇总原生文字覆盖率和本地 OCR 语言限制，不持有页面或图像。"""

from __future__ import annotations

import html
import re
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from docvortex.assets import calculate_contrast
from docvortex.content.spans import inline_span_plain_text
from docvortex.document.pdf import PDFDocument, PDFPageTextGeometry
from loguru import logger

from .....types import BlockType
from ..constants import CODE_CONTENT_BLOCK_TYPES, NATURAL_LANGUAGE_CONTENT_BLOCK_TYPES
from .native import MAX_NATIVE_TEXT_CHARS_PER_PAGE


@dataclass
class _TextDiagnostics:
    """窗口与表格线程只记录计数和单向标记，由文档收尾统一告警。"""

    visible: dict[int, int] = field(default_factory=dict)
    unsupported: bool = False


_current: ContextVar[_TextDiagnostics | None] = ContextVar("pdf_text_diagnostics", default=None)


@contextmanager
def document_text_diagnostics() -> Iterator[None]:
    """隔离并发文档，复制上下文的工作线程共享同一份诊断。"""
    token = _current.set(_TextDiagnostics())
    try:
        yield
    finally:
        _current.reset(token)


def unsupported_scripts(text: str) -> set[str]:
    """按 Unicode 字母名称识别拉丁及中日韩文字以外的文字系统。"""
    return {
        script
        for char in unicodedata.normalize("NFKC", text)
        if not char.isascii()
        and char.isalpha()
        and (script := unicodedata.name(char, "").partition(" ")[0])
        and script not in {"LATIN", "CJK", "HIRAGANA", "KATAKANA", "HANGUL", "BOPOMOFO"}
    }


def mark_unsupported_ocr() -> None:
    """仅标记实际交给本地 ch OCR 的疑似不支持文字。"""
    if (state := _current.get()) is not None:
        state.unsupported = True


def _output_chars(blocks: list[dict[str, Any]]) -> int:
    """只计输出文字，不计表格标签、图片数据或行坐标。"""
    count = 0
    for block in blocks:
        kind, content = block.get("type"), block.get("content")
        if kind == BlockType.TABLE and isinstance(content, str):
            text = html.unescape(re.sub(r"<[^>]*>", "", content))
        elif kind in {BlockType.LIST, BlockType.INDEX} and isinstance(content, list):
            text = inline_span_plain_text(
                span
                for item in content
                if isinstance(item, dict)
                for span in (item["content"] if isinstance(item.get("content"), list) else [item])
                if isinstance(span, dict)
            )
        elif kind in NATURAL_LANGUAGE_CONTENT_BLOCK_TYPES or kind in CODE_CONTENT_BLOCK_TYPES or kind == BlockType.EQUATION:
            text = inline_span_plain_text(s for s in content if isinstance(s, dict)) if isinstance(content, list) else content
        else:
            continue
        if isinstance(text, str):
            count += len("".join(text.split()))
    return count


def record_window_text(
    start: int,
    pages: list[list[dict[str, Any]]],
    geometries: list[PDFPageTextGeometry | None] | None,
    ocr_images: list[np.ndarray] | None,
) -> None:
    """释放窗口前复用可见字符，近空 OCR 页只采样已有页图检查对比度。"""
    state = _current.get()
    if state is None:
        return
    if geometries is not None:
        for index, geometry in enumerate(geometries, start):
            if geometry is not None:
                state.visible[index] = sum(bool(c["char"].strip()) for c in geometry.chars)
    if ocr_images is not None and not state.unsupported:
        for blocks, image in zip(pages, ocr_images):
            if _output_chars(blocks) < 10 and calculate_contrast(image[::4, ::4], "rgb") >= 0.17:
                state.unsupported = True
                break


def warn_text_loss(document: PDFDocument, pages: list[list[dict[str, Any]]], parse_mode: str) -> None:
    """对规范化后的低覆盖页逐页告警，已知语言限制每份文档只提示一次。"""
    state = _current.get()
    if state is not None and state.unsupported:
        reason = "Unsupported native script sent to OCR" if parse_mode == "txt" else "Near-empty OCR on a high-contrast page"
        logger.warning(
            "{}. Local Basic PP-OCRv6 (ch) "
            "supports Chinese, English and digits only. For scanned PDFs in other languages use a VLM tier (high/xhigh).",
            reason,
        )
    if parse_mode != "txt":
        return
    for index, blocks in enumerate(pages):
        output = _output_chars(blocks)
        visible = state.visible.get(index) if state is not None else None
        if visible is None:
            # Flash 已缓存原始字形数；即便全部可见也不会告警时，避免再次物化页面。
            try:
                if type(document) is PDFDocument:
                    raw_count = document.page_char_count(index)
                    if raw_count < max(100, 4 * output + 1) or raw_count > MAX_NATIVE_TEXT_CHARS_PER_PAGE:
                        continue
                visible = sum(bool(c["char"].strip()) for c in document.get_page_chars(index, visible_only=True))
            except Exception as exc:
                logger.debug("Cannot check native text coverage on page {}: {}", index + 1, exc)
                continue
        if visible < 100 or output * 4 >= visible:
            continue
        visual_area = sum(
            (x1 - x0) * (y1 - y0)
            for block in blocks
            if block.get("type") in {BlockType.IMAGE, BlockType.CHART, BlockType.EQUATION}
            for x0, y0, x1, y1 in [block.get("bbox") or (0, 0, 0, 0)]
        )
        if not output or visual_area < 0.5:
            logger.warning(
                "Low native text coverage on page {}: {} visible native characters, {} output characters ({:.1%} retained).",
                index + 1,
                visible,
                output,
                output / visible,
            )
