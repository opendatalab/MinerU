# Copyright (c) Opendatalab. All rights reserved.
"""PDF 分析的文档级生命周期与领域阶段编排。"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from docvortex.document.pdf import PDFDocument
from loguru import logger

from ....utils.timing import stage_timer

from ....config import VlmConfig
from ....model.runtime.execution import acquire_document, release_document
from ....model.runtime.ownership import runtime_document_scope
from ....utils.async_utils import run_sync
from ....model.vlm.contracts import VlmPredictor
from ....model.runtime.memory import clean_memory, trim_process_heap
from ....model.vlm.client import get_vlm_predictor
from ..contracts import AnalysisResult, AnalyzeEffort, ParseMode, ResolvedParseMode
from .normalization import _normalize_pdf_model_list
from .text.diagnostics import document_text_diagnostics, warn_text_loss
from .window import aio_process_pdf_windows, process_pdf_windows

if TYPE_CHECKING:
    from ....model.runtime.hybrid import HybridLocalModelContext
    from .rectify import RectifiedGeometry


_SUPPORTED_PDF_EFFORTS = {"flash", "medium", "high", "xhigh"}


@dataclass
class _PDFAnalysis:
    """显式持有准备阶段部分完成时的资源，保证取消和初始化错误也能清理。"""

    document: PDFDocument | None = None
    hybrid_model: HybridLocalModelContext | None = None
    predictor: VlmPredictor | None = None
    parse_mode: ResolvedParseMode = "txt"
    flash_txt_mode: bool = False


def _prepare_analysis(
    state: _PDFAnalysis,
    file_bytes: bytes,
    effort: AnalyzeEffort,
    parse_mode: ParseMode,
    vlm_config: VlmConfig | None,
) -> None:
    """创建 PDF、解析模式和模型，所有阶段共享同一文档级资源状态。"""
    import os

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if effort not in _SUPPORTED_PDF_EFFORTS:
        raise ValueError(f"Unsupported analyze effort: {effort}")
    state.document = PDFDocument(file_bytes)
    if parse_mode == "auto":
        parse_mode = state.document.classify()
    if parse_mode not in ["txt", "ocr"]:
        raise ValueError(f"parse_mode {parse_mode} is not supported")
    state.parse_mode = cast(ResolvedParseMode, parse_mode)
    state.flash_txt_mode = effort == "flash" and state.parse_mode == "txt"
    if not state.flash_txt_mode:
        from ....model.runtime.hybrid import HybridLocalModelContextSingleton

        state.hybrid_model = HybridLocalModelContextSingleton().get_model()
        acquire_document(state.hybrid_model.device)
        if effort in {"high", "xhigh"}:
            state.predictor, _backend = get_vlm_predictor(vlm_config)


def _close_analysis(state: _PDFAnalysis) -> None:
    """先释放文档，最后一份相关文档退出后再回收共享设备缓存。"""
    try:
        if state.document is not None:
            state.document.close()
    finally:
        try:
            if state.hybrid_model is not None:
                release_document(state.hybrid_model.device, clean_memory)
        finally:
            trim_process_heap()


def analyze_pdf(
    file_bytes: bytes,
    effort: AnalyzeEffort = "high",
    parse_mode: ParseMode = "auto",
    image_analysis: bool = True,
    vlm_config: VlmConfig | None = None,
) -> AnalysisResult:
    """使用共享资源生命周期与同步窗口编排生产 PDF 模型结果。"""
    with runtime_document_scope(), document_text_diagnostics():
        state = _PDFAnalysis()
        try:
            with stage_timer("pdf.prepare"):
                _prepare_analysis(state, file_bytes, effort, parse_mode, vlm_config)
            rectified_pages: dict[int, RectifiedGeometry] = {}
            infer_started_at = time.perf_counter()
            model_list = process_pdf_windows(
                file_bytes,
                state.document,
                effort=effort,
                parse_mode=state.parse_mode,
                image_analysis=image_analysis,
                flash_txt_mode=state.flash_txt_mode,
                hybrid_model=state.hybrid_model,
                vlm_predictor=state.predictor,
                rectified_pages=rectified_pages,
            )
            result = _build_pdf_analysis_result(state, model_list, effort, infer_started_at, rectified_pages)
        finally:
            with stage_timer("pdf.cleanup"):
                _close_analysis(state)
        return result


async def aio_analyze_pdf(
    file_bytes: bytes,
    effort: AnalyzeEffort = "high",
    parse_mode: ParseMode = "auto",
    image_analysis: bool = True,
    vlm_config: VlmConfig | None = None,
) -> AnalysisResult:
    """原生异步调度 VLM；同步准备、回填与清理使用取消安全的线程边界。"""
    with runtime_document_scope(), document_text_diagnostics():
        state = _PDFAnalysis()
        try:
            await run_sync(_prepare_analysis, state, file_bytes, effort, parse_mode, vlm_config)
            if state.document is None or state.hybrid_model is None or state.predictor is None:
                raise ValueError("Native async PDF analysis requires a high/xhigh VLM pipeline")
            rectified_pages: dict[int, RectifiedGeometry] = {}
            infer_started_at = time.perf_counter()
            model_list = await aio_process_pdf_windows(
                file_bytes,
                state.document,
                effort=effort,
                parse_mode=state.parse_mode,
                image_analysis=image_analysis,
                hybrid_model=state.hybrid_model,
                vlm_predictor=state.predictor,
                rectified_pages=rectified_pages,
            )
            result = await run_sync(_build_pdf_analysis_result, state, model_list, effort, infer_started_at, rectified_pages)
        finally:
            await run_sync(_close_analysis, state)
        return result


def _build_pdf_analysis_result(
    state: _PDFAnalysis,
    model_list: list,
    effort: AnalyzeEffort,
    started_at: float,
    rectified_pages: dict[int, RectifiedGeometry] | None = None,
) -> AnalysisResult:
    """规范化模型结果，并在关闭现有 PDF 之前汇集各档位页面几何与裁图方向。"""
    from docvortex.document.pdf.layout import attach_layout_image_rotations, extract_layout_geometry, remap_layout_geometry

    from .text.inline_images import INLINE_IMAGE_GROUP

    assert state.document is not None
    # 表单值不在页面内容流中，各档位都看不到；规范化前按 widget 位置补回。
    # 矫正页的坐标系已改变，跳过以免把值插到错误位置。
    from .form_fields import append_pdf_form_field_blocks

    append_pdf_form_field_blocks(
        state.document.bytes,
        model_list,
        skip_pages=set(rectified_pages or {}),
    )
    # 规范化会删除 angle 并过滤无效块，先按对象保存裁图方向，再按最终索引登记。
    angles = {id(block): block.get("angle", 0) for page in model_list for block in page}
    _normalize_pdf_model_list(model_list)
    warn_text_loss(state.document, model_list, state.parse_mode)
    # 过滤空块后才有稳定的页内索引。定位依据不进入公开的 ModelJson。
    inline_images = {
        (page_pos, index): block.pop(INLINE_IMAGE_GROUP)
        for page_pos, page in enumerate(model_list)
        for index, block in enumerate(page)
        if INLINE_IMAGE_GROUP in block
    }
    elapsed = time.perf_counter() - started_at
    with stage_timer("pdf.geometry"):
        geometry, diagnostics = extract_layout_geometry(state.document, None)
        if rectified_pages:
            for page in geometry["pages"]:
                rectified = rectified_pages.get(page["page_idx"])
                size = rectified.logical_page_size if rectified is not None else None
                if size is not None and all(math.isfinite(value) and value > 0 for value in size):
                    page["width_pt"] = float(size[0])
                    page["height_pt"] = float(size[1])
            geometry = remap_layout_geometry(geometry, None)
    rotation_pages = [[{**block, "angle": angles.get(id(block), 0)} for block in page] for page in model_list]
    attach_layout_image_rotations(geometry, rotation_pages, None)
    for diagnostic in diagnostics:
        logger.warning("{}: {}", diagnostic.code, diagnostic.message)
    transforms = {str(idx): page.to_source for idx, page in (rectified_pages or {}).items()}
    return AnalysisResult(model_list, effort, state.parse_mode, elapsed, geometry, inline_images, transforms)


__all__ = ["analyze_pdf", "aio_analyze_pdf"]
