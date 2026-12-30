# Copyright (c) Opendatalab. All rights reserved.
"""PDF 处理窗口、资源生命周期和窗口内阶段编排。"""

from __future__ import annotations

import asyncio
import inspect
import os
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, wait as cf_wait
from contextlib import ExitStack, nullcontext
from contextvars import copy_context
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from docvortex.document.pdf import PDFRenderSession
    from PIL.Image import Image
    from ....model.vlm.contracts import VlmPredictor
    from ....model.vlm.text_recognition import TextRecognitionResult
    from .inline_recognition import InlineRecognitionBatch
    from .tables import TableDetections
    from .wide_text import WideTextBatch

import numpy as np
from docvortex.assets import image_size as _normalize_page_size
from docvortex.document.pdf import PDFDocument, PDFPage, PDFPageTextGeometry, PDFPageVectorGeometry
from docvortex.document.pdf.visuals import attach_visual_block_images as _attach_visual_block_images
from docvortex.document.pdf.visuals import attach_visual_block_images_from_pdf
from docvortex.geometry import convert_bbox
from loguru import logger
from PIL import Image as PILImage

from ....config import get_config
from ....types import BBox
from ....utils.timing import stage_timer

from ....model.runtime.execution import (
    basic_model_lock,
    basic_window_device,
    basic_window_slot,
    complete_intermediate_window,
    local_model_stage,
)
from ....utils.async_utils import drain_future, run_sync, sync_stop_event
from ....model.runtime.memory import trim_process_heap
from ....model.vlm.errors import is_fatal_engine_error
from ..contracts import AnalyzeEffort
from .constants import (
    BATCH_RATIO,
    LAYOUT_BASE_BATCH_SIZE,
    MFR_BASE_BATCH_SIZE,
    NOT_EXTRACT_TYPES,
    PIPELINE_DET_TYPE,
)
from .images import (
    get_document_render_session,
    get_load_images_auto_upscale,
    get_load_images_dpi,
    get_load_images_threads,
    get_load_images_timeout,
    load_images_from_pdf_bytes_range,
)
from .layout import (
    _build_vl_style_layout_blocks,
    _collect_table_items,
    _convert_vlm_results_to_model_list,
    _normalize_xhigh_vlm_blocks,
)
from .layout_review import review_advanced_layout
from .normalization import _apply_layout_title_split
from .seals import table_seal_masks
from .snapshots import (
    PageSnapshotCache,
    clear_page_snapshot_cache,
    create_page_snapshot_cache,
    get_page_snapshot_entry,
    get_visible_chars_with_geometry,
)
from .text.diagnostics import record_window_text
from .visual_containers import supplement_missing_image_block_containers as _supplement_missing_image_block_containers

if TYPE_CHECKING:
    from ....model.layout.pp_doclayout_v4 import PPDocLayoutV4LayoutModel
    from ....model.layout.pp_doclayout_v4_onnx import PPDocLayoutV4LayoutModelONNX
    from ....model.runtime.device_types import RuntimeDevice
    from ....model.runtime.hybrid import HybridLocalModelContext
    from .block_crops import MixedOrientationCandidate
    from .rectify import RectifiedGeometry


def _configured_window_size(default: int = 64) -> int:
    """读取 PDF 分析窗口大小，非法配置回退到正整数默认值。"""
    raw_value = os.getenv("MINERU_PROCESSING_WINDOW_SIZE")
    if raw_value is None:
        return default
    try:
        return max(1, int(raw_value))
    except ValueError:
        logger.warning(f"Invalid MINERU_PROCESSING_WINDOW_SIZE value: {raw_value}, use default {default}")
        return default


@dataclass(frozen=True)
class _ProcessingWindow:
    """记录单个 Hybrid 处理窗口的页码范围。"""

    index: int
    total: int
    start: int
    end: int


def _build_processing_windows(page_count: int, configured_window_size: int) -> list[_ProcessingWindow]:
    """根据页数和配置窗口大小生成稳定的 Hybrid 分段处理计划。"""
    effective_window_size = min(page_count, configured_window_size) if page_count else 0
    if effective_window_size <= 0:
        return []

    total_windows = (page_count + effective_window_size - 1) // effective_window_size
    return [
        _ProcessingWindow(
            index=window_index,
            total=total_windows,
            start=window_start,
            end=min(page_count - 1, window_start + effective_window_size - 1),
        )
        for window_index, window_start in enumerate(range(0, page_count, effective_window_size))
    ]


def _get_window_pdf_pages(pdf_doc: PDFDocument, window: _ProcessingWindow) -> list[PDFPage]:
    """按窗口闭区间获取对应的 PDFPage 对象，供窗口内后续处理复用。"""
    return [pdf_doc[page_idx] for page_idx in range(window.start, window.end + 1)]


def _log_processing_window_plan(page_count: int, configured_window_size: int, total_windows: int) -> None:
    """输出 Hybrid 分段处理计划日志，避免同步和异步入口文案漂移。"""
    logger.info(
        f"Hybrid processing-window run. page_count={page_count}, "
        f"window_size={configured_window_size}, total_windows={total_windows}"
    )


def _log_processing_window(window: _ProcessingWindow, page_count: int, image_count: int) -> None:
    """输出单个 Hybrid 处理窗口的页码范围日志。"""
    logger.info(
        f"Hybrid processing window {window.index + 1}/{window.total}: "
        f"pages {window.start + 1}-{window.end + 1}/{page_count} "
        f"({image_count} pages)"
    )


def _close_images(images_list: list[dict[str, Any]]) -> None:
    """尽力关闭窗口内全部 PIL 图片，确保异常路径也能释放图像资源。"""
    for image_dict in images_list or []:
        image_dict.pop("block_crops", None)
        pil_img = image_dict.get("img_pil")
        if pil_img is not None:
            try:
                pil_img.close()
            except Exception:
                pass


def _process_flash_ocr(
    images_list: list[dict[str, Any]],
    pdf_pages: list[PDFPage],
    model_list: list[list[dict[str, Any]]],
    local_model_context: HybridLocalModelContext,
    images_layout_res: list[list[dict[str, Any]]],
    *,
    np_images: list[np.ndarray] | None = None,
    table_detections: TableDetections | None = None,
) -> list[list[dict[str, Any]]]:
    """使用本地 OCR 为 Flash layout block 填充正文和表格内容。"""
    from .ocr import _apply_ocr_rec_results, _ocr_det
    from .tables import _fill_flash_ocr_table_contents
    from .text.content import _fill_window_block_content_and_lines, _validate_text_formula_window_inputs

    _validate_text_formula_window_inputs(
        images_list,
        pdf_pages,
        model_list,
        images_layout_res,
    )

    if np_images is None:
        np_images = [np.asarray(image_dict["img_pil"]).copy() for image_dict in images_list]
    empty_formula_list: list[list[dict[str, Any]]] = [[] for _ in model_list]
    with stage_timer("pdf.ocr_detection"):
        ocr_res_list = _ocr_det(
            local_model_context,
            np_images,
            model_list,
            empty_formula_list,
            True,
            PIPELINE_DET_TYPE,
            **_ocr_crop_options(images_list),
        )
    with stage_timer("pdf.ocr_recognition"):
        _apply_ocr_rec_results(local_model_context, ocr_res_list)
    with stage_timer("pdf.text_fill"):
        model_list = _fill_window_block_content_and_lines(
            images_list,
            pdf_pages,
            model_list,
            empty_formula_list,
            ocr_res_list,
            "ocr",
            "flash",
            PIPELINE_DET_TYPE,
            local_model_context,
        )
    _fill_flash_ocr_table_contents(
        images_list,
        model_list,
        local_model_context,
        **({"table_detections": table_detections} if table_detections else {}),
    )
    return model_list


def _resolve_basic_model(
    local_model_context: HybridLocalModelContext,
    attr: str,
    group: Literal["layout", "formula", "table", "det", "rec", "seal"],
) -> Any:
    """读取可能惰性加载的本地模型；冷启动首次初始化时持有对应设备执行锁。"""
    context_dict = getattr(local_model_context, "__dict__", None)
    cached = context_dict.get(attr) if context_dict is not None else None
    if cached is not None:
        return cached
    with basic_model_lock(group):
        return getattr(local_model_context, attr)


def _ocr_crop_options(images_list: list[dict[str, Any]]) -> dict[str, Any]:
    """没有局部裁片时保留普通 OCR 路径，窗口内按相对页号对齐。"""
    if any(item.get("block_crops") for item in images_list):
        return {"block_crops": [item.get("block_crops", {}) for item in images_list]}
    return {}


def _process_text_and_formulas(
    images_list: list[dict[str, Any]],
    pdf_pages: list[PDFPage],
    model_list: list[list[dict[str, Any]]],
    parse_mode: Literal["txt", "ocr"],
    effort: Literal["medium", "high", "xhigh"],
    local_model_context: HybridLocalModelContext,
    images_layout_res: list[list[dict[str, Any]]],
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None,
    *,
    page_vector_geometries: list[PDFPageVectorGeometry | None] | None = None,
    page_snapshots: PageSnapshotCache | None = None,
    np_images: list[np.ndarray] | None = None,
    table_detections: TableDetections | None = None,
    joint_pages: frozenset[int] = frozenset(),
    recognized_inline_formulas: list[list[dict[str, Any]]] | None = None,
) -> list[list[dict[str, Any]]]:
    """在当前窗口内完成 OCR、公式、原生文本及 block 行信息回填。"""
    from .formulas import (
        _apply_medium_display_formula_results,
        _apply_medium_formula_number_ocr,
        _build_formula_inputs,
        _split_formula_results,
        optimize_hybrid_formula_number_blocks,
    )
    from .ocr import _apply_ocr_rec_results, _build_ocr_det_type_and_mfr_enable, _ocr_det
    from .tables import _apply_medium_table_recognition, _filter_small_table_formulas
    from .text.content import _fill_window_block_content_and_lines, _validate_text_formula_window_inputs

    _validate_text_formula_window_inputs(
        images_list,
        pdf_pages,
        model_list,
        images_layout_res,
    )
    images_pil_list = [image_dict["img_pil"] for image_dict in images_list]

    # 遍历model_list,对文本块截图交由OCR识别
    # 根据 parse_mode 和 effort 决定需要ocr的文本块的类型以及只开det还是det+rec
    ocr_det_type, mfr_enable = _build_ocr_det_type_and_mfr_enable(
        parse_mode=parse_mode,
        effort=effort,
    )

    # 窗口持有独立页图数组；只有直接调用本阶段且未提供数组时才构建。
    if np_images is None:
        np_images = [np.asarray(pil_image).copy() for pil_image in images_pil_list]

    mfd_res = _build_formula_inputs(images_layout_res)
    # Basic 的 MFR 和 OCR 遮罩共用筛选结果，交给表格 OCR 的小框必须保留原图像素。
    if mfr_enable:
        mfd_res = [
            _filter_small_table_formulas(formulas, blocks, image.size)
            for formulas, blocks, image in zip(mfd_res, model_list, images_pil_list, strict=True)
        ]
    images_formula_list = mfd_res

    # high/xhigh TXT 的 VLM 与局部 MFR 回退已在窗口阶段完成，不能重新识别成功切片。
    if effort in {"high", "xhigh"} and parse_mode == "txt":
        if recognized_inline_formulas is None:
            raise ValueError("High/Xhigh TXT requires window inline recognition results")
        images_formula_list = recognized_inline_formulas
    elif mfr_enable and any(mfd_res):
        # 只传入独立公式的识别图，原检测框仍供表格及正文遮罩使用。
        formula_inputs = mfd_res.copy()
        for i, (items, image, pixels) in enumerate(zip(mfd_res, images_list, np_images, strict=True)):
            if crops := image.get("block_crops"):
                from .block_crops import prepare_formula_crops

                formula_inputs[i] = prepare_formula_crops(items, pixels, crops)
        with stage_timer("pdf.formulas"):
            mfr_model = _resolve_basic_model(local_model_context, "mfr_model", "formula")
            formula_lock = (
                nullcontext()
                if getattr(type(mfr_model), "_manages_basic_lock", False) is True
                else basic_model_lock("formula")
            )
            with formula_lock:
                images_formula_list = mfr_model.batch_predict(
                    formula_inputs,
                    np_images,
                    batch_size=BATCH_RATIO * MFR_BASE_BATCH_SIZE,
                    interline_enable=True,
                )
        del formula_inputs

    inline_formula_list, display_formula_list = _split_formula_results(images_formula_list)
    if effort == "medium":
        # 表格解析必须早于正文行填充，确保表内图片和行内公式只由表格模型消费一次。
        with stage_timer("pdf.table_recognition"):
            _apply_medium_table_recognition(
                local_model_context,
                model_list,
                inline_formula_list,
                np_images,
                table_detections,
                joint_pages=joint_pages,
                parse_mode=parse_mode,
                pdf_pages=pdf_pages,
                images_list=images_list,
                page_text_geometries=page_text_geometries,
                page_snapshots=page_snapshots,
            )
        # 将行间公式span回填入block
        _apply_medium_display_formula_results(
            model_list,
            display_formula_list,
            images_pil_list,
        )
        # 使用ocr识别行间公式标号
        with stage_timer("pdf.formula_numbers"):
            _apply_medium_formula_number_ocr(
                local_model_context,
                model_list,
                np_images,
            )

    # 行间公式标号回填到block
    for page_model_list in model_list:
        page_model_list[:] = optimize_hybrid_formula_number_blocks(page_model_list)

    need_rec_img = parse_mode == "ocr" and effort == "medium"
    # vlm没有执行ocr，需要ocr_det
    with stage_timer("pdf.ocr_detection"):
        ocr_res_list = _ocr_det(
            local_model_context,
            np_images,
            model_list,
            mfd_res,
            need_rec_img,
            ocr_det_type,
            rescore_empty=parse_mode == "ocr",
            **(_ocr_crop_options(images_list) if need_rec_img else {}),
        )

    # 如果有rec_img则做ocr_rec
    if need_rec_img:
        with stage_timer("pdf.ocr_recognition"):
            _apply_ocr_rec_results(local_model_context, ocr_res_list)

    with stage_timer("pdf.text_fill"):
        return _fill_window_block_content_and_lines(
            images_list,
            pdf_pages,
            model_list,
            inline_formula_list,
            ocr_res_list,
            parse_mode,
            effort,
            ocr_det_type,
            local_model_context,
            page_text_geometries,
            page_vector_geometries=page_vector_geometries,
            **({"page_snapshots": page_snapshots} if page_snapshots is not None else {}),
        )


@dataclass
class _WindowInputs:
    """在准备、推理与回填阶段之间显式传递当前窗口资源。"""

    window: _ProcessingWindow
    images_list: list[dict[str, Any]]
    window_pages: list[PDFPage]
    images_pil_list: list[Image]
    np_images: list[np.ndarray]
    images_layout_res: list[list[dict[str, Any]]]
    vl_style_layout_blocks: list[list[dict[str, Any]]]
    high_vlm_blocks: list[list[dict[str, Any]]]
    retained_local_blocks: list[list[dict[str, Any]]]
    page_text_geometries: list[PDFPageTextGeometry | None] | None
    page_vector_geometries: list[PDFPageVectorGeometry | None] | None = None
    page_snapshots: PageSnapshotCache | None = None
    inline_recognition: InlineRecognitionBatch | None = None
    inline_outputs: list[TextRecognitionResult] | None = None
    table_detections: TableDetections | None = None
    joint_pages: frozenset[int] = frozenset()
    wide_text: WideTextBatch | None = None

    def vlm_layout_pages(self) -> list[int]:
        """返回 Advanced 中仍需整页 VLM 版面的窗口内页号。"""
        return [i for i in range(len(self.images_pil_list)) if i not in self.joint_pages]

    def close(self) -> None:
        """推理及回填真正退出后关闭图片，仅清除本层拥有的容器。"""
        try:
            try:
                if self.wide_text is not None:
                    self.wide_text.close()
                if self.inline_recognition is not None:
                    self.inline_recognition.close()
            finally:
                _close_images(self.images_list)
        finally:
            self.inline_outputs = None
            self.inline_recognition = None
            self.table_detections = None
            self.images_list.clear()
            self.images_pil_list.clear()
            self.np_images.clear()
            self.window_pages.clear()
            if self.page_text_geometries is not None:
                self.page_text_geometries.clear()
            if self.page_vector_geometries is not None:
                self.page_vector_geometries.clear()
            clear_page_snapshot_cache(self.page_snapshots)


def _predict_window_layout_and_rectify(
    layout_model: PPDocLayoutV4LayoutModel | PPDocLayoutV4LayoutModelONNX,
    images_list: list[dict[str, Any]],
    images_pil_list: list[Image],
    np_images: list[np.ndarray],
    *,
    window: _ProcessingWindow,
    parse_mode: Literal["txt", "ocr"],
    rectified_pages: dict[int, RectifiedGeometry] | None = None,
    effort: AnalyzeEffort = "medium",
    mixed_candidates: list[MixedOrientationCandidate] | None = None,
    raw_predictions: list[dict[str, np.ndarray] | None] | None = None,
) -> list[list[dict[str, Any]]]:
    """在裁图前同步矫正 OCR 页图和版面，复用一次推理的四角点。"""
    batch_size = min(8, BATCH_RATIO * LAYOUT_BASE_BATCH_SIZE)
    supports_geometry = callable(getattr(type(layout_model), "batch_predict_with_geometry", None))
    if parse_mode != "ocr" or not supports_geometry or not get_config().model.page_rectification:
        return layout_model.batch_predict(images_pil_list, batch_size=batch_size)

    from .block_crops import build_block_crops, collect_mixed_orientation_candidates
    from .rectify import keystone_deg, project_raw_layout_prediction, rectify_layout_page

    predictions = layout_model.batch_predict_with_geometry(images_pil_list, batch_size=batch_size)
    results = [page.boxes for page in predictions]
    for offset, (page, image_dict) in enumerate(zip(predictions, images_list, strict=True)):
        raw = page.raw_prediction
        if raw_predictions is not None:
            raw_predictions.append(raw)
        if page.warp_params is None:
            continue
        pixels = np_images[offset]
        original = images_pil_list[offset]
        rectified, local = rectify_layout_page(
            original, pixels, float(image_dict["scale"]), page.warp_params, raw["quads"], raw["labels"]
        )
        if rectified is not None:
            page_idx = window.start + offset
            old_size = original.size
            _close_images([image_dict])
            image_dict.update(img_pil=rectified.image_pil, scale=rectified.scale, logical_page_size=rectified.logical_page_size)
            images_pil_list[offset] = rectified.image_pil
            np_images[offset] = rectified.np_image
            if rectified_pages is not None:
                rectified_pages[page_idx] = rectified.geometry(old_size)
            raw = project_raw_layout_prediction(raw, rectified.matrix)
            if raw_predictions is not None:
                raw_predictions[-1] = raw
            results[offset] = layout_model.postprocess_prediction(raw, rectified.np_image.shape[:2])

        # Advanced 未做整页联合矫正的页仍由 VLM 自行定位，不能套用本地框。
        joint = rectified is not None and rectified.correction.homography is not None
        if local and (effort != "xhigh" or joint):
            crops = build_block_crops(results[offset], raw, pixels, rectified, vlm=effort in {"high", "xhigh"})
            if crops:
                image_dict["block_crops"] = crops
        if rectified is None:
            continue

        # 联合变换被否决时仍可能保留直角旋转，页码回取不依赖局部拉平许可。
        if mixed_candidates is not None and rectified.correction.rot90_k in {1, 3} and (effort != "xhigh" or joint):
            mixed_candidates.extend(
                collect_mixed_orientation_candidates(
                    results[offset],
                    raw,
                    pixels,
                    rectified,
                    vlm=effort in {"high", "xhigh"},
                    existing=image_dict.get("block_crops"),
                    page_offset=offset,
                )
            )

        roll, conf, shear, kx, ky = page.warp_params
        logger.debug(
            "Rectified page {}: {} roll={:.2f} shear={:.2f} keystone={:.2f} conf={:.3f} {} -> {}",
            page_idx + 1,
            "rot90" if rectified.correction.homography is None else "homography",
            roll,
            shear,
            keystone_deg(pixels.shape, kx, ky),
            conf,
            old_size,
            rectified.image_pil.size,
        )

    return results


def _apply_mixed_orientation_block_crops(
    candidates: list[MixedOrientationCandidate],
    images_list: list[dict[str, Any]],
    local_model_context: HybridLocalModelContext,
) -> None:
    """整窗一次识别成对裁片，按窗口内页号合并胜出的原图方案。"""
    from ....model.ocr.image import rgb_to_bgr
    from .block_crops import select_mixed_orientation_crops

    try:
        batch = []
        for candidate in candidates:
            assert candidate.plan.source is not None
            batch.extend((rgb_to_bgr(candidate.current), rgb_to_bgr(candidate.plan.source)))
        with basic_model_lock("rec"), stage_timer("pdf.block_orientation"):
            ocr_out = local_model_context.ocr_model.ocr(batch, det=False, rec=True, tqdm_enable=False)
        selected = select_mixed_orientation_crops(candidates, ocr_out[0] if ocr_out else [])
        for offset, plans in selected.items():
            images_list[offset].setdefault("block_crops", {}).update(plans)
    finally:
        candidates.clear()


def _prepare_pdf_window(
    file_bytes: bytes,
    document: PDFDocument,
    window: _ProcessingWindow,
    *,
    page_count: int,
    effort: AnalyzeEffort,
    parse_mode: Literal["txt", "ocr"],
    hybrid_model: HybridLocalModelContext,
    rectified_pages: dict[int, RectifiedGeometry] | None = None,
) -> _WindowInputs:
    """渲染并准备布局、原生表格和 VLM 输入；失败时由本阶段关闭图片。"""
    from .tables import _apply_native_txt_table_priority, _apply_table_orientations, _split_vlm_input_blocks

    images_list: list[dict[str, Any]] = []
    images_pil_list = []
    np_images = []
    table_items = []
    mixed_candidates: list[MixedOrientationCandidate] = []
    table_detections = None
    page_text_geometries: list[PDFPageTextGeometry | None] | None = None
    page_vector_geometries: list[PDFPageVectorGeometry | None] | None = None
    page_snapshots: PageSnapshotCache | None = None
    try:
        window_pages = _get_window_pdf_pages(document, window)
        with stage_timer("pdf.render"):
            images_list = load_images_from_pdf_bytes_range(
                pdf_bytes=file_bytes,
                document=document,
                start_page_id=window.start,
                end_page_id=window.end,
                image_type="pil_img",
            )
        if len(window_pages) != len(images_list):
            raise ValueError("Hybrid processing window PDF page count does not match image count")
        images_pil_list = [image_dict["img_pil"] for image_dict in images_list]
        _log_processing_window(window, page_count, len(images_pil_list))
        page_text_geometries = (
            [None] * len(window_pages) if parse_mode == "txt" and effort in {"medium", "high", "xhigh"} else None
        )
        page_vector_geometries = [None] * len(window_pages) if page_text_geometries is not None else None
        page_snapshots = create_page_snapshot_cache(window_pages, enabled=page_text_geometries is not None)

        local_model_context = hybrid_model
        if local_model_context is None:
            raise ValueError("Hybrid local model context is required outside Flash TXT mode")
        np_images = [np.asarray(pil_image).copy() for pil_image in images_pil_list]
        if rectified_pages is None:
            rectified_pages = {}
        raw_predictions: list[dict[str, np.ndarray] | None] = []
        with stage_timer("pdf.layout"):
            layout_model = _resolve_basic_model(local_model_context, "layout_model", "layout")
            layout_lock = (
                nullcontext()
                if getattr(type(layout_model), "_manages_basic_lock", False) is True
                else basic_model_lock("layout")
            )
            with layout_lock:
                images_layout_res = _predict_window_layout_and_rectify(
                    layout_model,
                    images_list,
                    images_pil_list,
                    np_images,
                    window=window,
                    parse_mode=parse_mode,
                    rectified_pages=rectified_pages,
                    effort=effort,
                    mixed_candidates=mixed_candidates,
                    raw_predictions=raw_predictions if effort in {"medium", "high"} else None,
                )
        if mixed_candidates:
            _apply_mixed_orientation_block_crops(mixed_candidates, images_list, local_model_context)

        if parse_mode == "ocr" and effort in {"medium", "high"} and any(raw_predictions):
            from .ocr_recovery import promote_weak_ocr_table_brackets, recover_weak_ocr_text_blocks

            if effort == "high":
                from .block_crops import _crop_box

                removed = promote_weak_ocr_table_brackets(images_layout_res, raw_predictions, np_images)
                for offset, blocks in removed.items():
                    if crops := images_list[offset].get("block_crops"):
                        for block in blocks:
                            crops.pop(_crop_box(block, images_pil_list[offset].size, vlm=True), None)
            recover_weak_ocr_text_blocks(images_layout_res, raw_predictions, np_images, local_model_context)
            raw_predictions.clear()

        # 只按实际成功的联合矫正分流，纯直角旋转和原图继续使用 Advanced 版面。
        joint_pages = frozenset(
            i
            for i in range(len(images_list))
            if (geometry := rectified_pages.get(window.start + i)) is not None and geometry.joint
        )
        if parse_mode == "ocr" and (effort in {"medium", "high"} or (effort == "xhigh" and joint_pages)):
            from .block_crops import build_overlap_mask_crops

            for offset, image_dict in enumerate(images_list):
                if effort == "xhigh" and offset not in joint_pages:
                    continue
                mask_crops = build_overlap_mask_crops(
                    images_layout_res[offset],
                    np_images[offset],
                    vlm=effort in {"high", "xhigh"},
                    existing=image_dict.get("block_crops"),
                )
                if mask_crops:
                    image_dict.setdefault("block_crops", {}).update(mask_crops)

        if effort != "xhigh" or joint_pages:
            # 保留窗口下标，避免表格方向写回其他页。
            table_layout = images_layout_res
            if effort == "xhigh":
                table_layout = [page if i in joint_pages else [] for i, page in enumerate(images_layout_res)]
            table_items = _collect_table_items(table_layout, np_images, use_ocr_crop=effort in {"flash", "medium"})
            if table_items:
                with stage_timer("pdf.table_orientation"):
                    table_detections = _apply_table_orientations(
                        table_items,
                        parse_mode,
                        window_pages,
                        images_list,
                        local_model_context,
                        page_text_geometries,
                        **({"page_snapshots": page_snapshots} if page_snapshots is not None else {}),
                    )

        vl_style_layout_blocks = _build_vl_style_layout_blocks(
            images_layout_res, images_pil_list, preserve_vertical=effort == "medium" and parse_mode == "ocr"
        )

        if parse_mode == "txt" and effort in {"medium", "high"}:
            with stage_timer("pdf.native_tables"):
                native_table_summary = _apply_native_txt_table_priority(
                    vl_style_layout_blocks,
                    images_layout_res,
                    window_pages,
                    images_list,
                    effort=effort,
                    page_text_geometries=page_text_geometries,
                    page_vector_geometries=page_vector_geometries,
                    **({"page_snapshots": page_snapshots} if page_snapshots is not None else {}),
                )
            if native_table_summary.total:
                native_table_stats = {
                    "effort": effort,
                    "total": native_table_summary.total,
                    "accepted": native_table_summary.accepted,
                    "complex_fallbacks": native_table_summary.complex_fallbacks,
                    "rejected": native_table_summary.rejected,
                    "errors": native_table_summary.errors,
                    "removed_internal_text": native_table_summary.removed_internal_text,
                    "removed_formula_blocks": native_table_summary.removed_formula_blocks,
                    "removed_formula_layout_items": native_table_summary.removed_formula_layout_items,
                }
                logger.bind(native_table_priority=native_table_stats).debug(
                    "Hybrid native table priority. "
                    f"effort={native_table_stats['effort']}, total={native_table_stats['total']}, "
                    f"accepted={native_table_stats['accepted']}, "
                    f"complex_fallbacks={native_table_stats['complex_fallbacks']}, "
                    f"rejected={native_table_stats['rejected']}, "
                    f"errors={native_table_stats['errors']}, "
                    f"removed_internal_text={native_table_stats['removed_internal_text']}, "
                    f"removed_formula_blocks={native_table_stats['removed_formula_blocks']}, "
                    f"removed_formula_layout_items={native_table_stats['removed_formula_layout_items']}"
                )

        # 两个几何列表由本窗口新建；紧凑快照不可用时，记录表格阶段亲自读取的文字几何。
        if page_snapshots is not None and page_text_geometries is not None:
            for entry, geometry in zip(page_snapshots, page_text_geometries, strict=True):
                if entry is not None:
                    entry.table_geometry = geometry

        high_vlm_blocks = vl_style_layout_blocks
        retained_local_blocks = []
        if effort == "high" or (effort == "xhigh" and joint_pages):
            high_vlm_blocks, retained_local_blocks = _split_vlm_input_blocks(
                vl_style_layout_blocks, local_pages=joint_pages if effort == "xhigh" else None
            )
        wide_text = None
        if effort == "high" and parse_mode == "ocr" and page_count == 1 and window.start not in rectified_pages:
            from .wide_text import prepare_wide_text

            wide_text = prepare_wide_text(
                file_bytes, images_pil_list[0], high_vlm_blocks[0], crops=images_list[0].get("block_crops")
            )
        return _WindowInputs(
            window,
            images_list,
            window_pages,
            images_pil_list,
            np_images,
            images_layout_res,
            vl_style_layout_blocks,
            high_vlm_blocks,
            retained_local_blocks,
            page_text_geometries,
            page_vector_geometries,
            page_snapshots=page_snapshots,
            table_detections=table_detections if effort in {"flash", "medium"} else None,
            joint_pages=joint_pages,
            wide_text=wide_text,
        )
    except BaseException:
        try:
            _close_images(images_list)
        finally:
            images_list.clear()
            images_pil_list.clear()
            np_images.clear()
            if page_text_geometries is not None:
                page_text_geometries.clear()
            if page_vector_geometries is not None:
                page_vector_geometries.clear()
            clear_page_snapshot_cache(page_snapshots)
        raise
    finally:
        table_items.clear()
        mixed_candidates.clear()


def _has_native_title_text(state: _WindowInputs, index: int, boxes: list[BBox]) -> bool:
    """只对通过标题几何检查的 TXT 候选读取可见字符，避免把图形页眉并入标题。"""
    from .text.native import MAX_NATIVE_TEXT_CHARS_PER_PAGE, _bbox_center_inside_span

    page = state.window_pages[index]
    try:
        char_count = page.get_char_count()
    except Exception as exc:
        logger.debug("Failed to count page characters for title recovery: {}", exc)
        return False
    if not 0 < char_count <= MAX_NATIVE_TEXT_CHARS_PER_PAGE:
        return False
    geometry = state.page_text_geometries[index] if state.page_text_geometries is not None else None
    if geometry is None:
        entry = get_page_snapshot_entry(state.page_snapshots, index, page)
        geometry = entry.get_full_snapshot(page).text_geometry if entry is not None else get_visible_chars_with_geometry(page)
    size = page.size
    for box in boxes:
        region = convert_bbox(box, source_space="unit", target_space="point", page_size=size)
        if region is None or not any(
            char["char"].strip() and _bbox_center_inside_span(char.get("tight_bbox") or char["bbox"], region)
            for char in geometry.chars
        ):
            return False
    return True


_TABLES_FIRST_HEADSTART_SECONDS = 0.12


def _page_table_area(blocks: Sequence[dict[str, Any]]) -> float:
    """计算页面内待 VLM 识别表格的总归一化面积，用于优先排入大表避免尾部拖长。"""
    area = 0.0
    for block in blocks:
        if block.get("type") != "table":
            continue
        bbox = block.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            area += max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))
    return area


def _order_tables_first(indices: list[int], blocks_list: Sequence[Sequence[dict[str, Any]]]) -> tuple[list[int], bool]:
    """将含表格页按表格面积降序排前，其余页保持原序，并返回是否存在待识别表格。"""
    table_pages: list[tuple[float, int]] = []
    other_pages: list[int] = []
    for page_index in indices:
        blocks = blocks_list[page_index] if page_index < len(blocks_list) else ()
        area = _page_table_area(blocks)
        if area > 0.0:
            table_pages.append((area, page_index))
        else:
            other_pages.append(page_index)
    if not table_pages:
        return indices, False
    table_pages.sort(key=lambda item: (-item[0], item[1]))
    return [page_index for _, page_index in table_pages] + other_pages, True


def _page_table_bboxes(blocks: Sequence[dict[str, Any]]) -> list[tuple[float, ...]] | None:
    """提取排序后的页面表格归一化框签名；遇到异常非数值框返回 None 以触发安全重算。"""
    boxes: list[tuple[float, ...]] = []
    for block in blocks:
        if block.get("type") != "table":
            continue
        bbox = block.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return None
        try:
            boxes.append(tuple(float(v) for v in bbox))
        except (TypeError, ValueError):
            return None
    boxes.sort()
    return boxes


def _table_bboxes_match(
    predicted_blocks: Sequence[Sequence[dict[str, Any]]],
    final_blocks: Sequence[Sequence[dict[str, Any]]],
) -> bool:
    """比较窗口逐页表格框集合是否与预估完全一致。"""
    if len(predicted_blocks) != len(final_blocks):
        return False
    for predicted, final in zip(predicted_blocks, final_blocks, strict=True):
        predicted_boxes = _page_table_bboxes(predicted)
        final_boxes = _page_table_bboxes(final)
        if predicted_boxes is None or final_boxes is None or predicted_boxes != final_boxes:
            return False
    return True


def _vlm_supports_concurrent_requests(vlm_predictor: VlmPredictor | None) -> bool:
    """仅当预测器显式声明 supports_concurrent_requests=True 时启用并发调度。"""
    return vlm_predictor is not None and getattr(vlm_predictor, "supports_concurrent_requests", False) is True


def _can_overlap_high_inline_vlm(
    state: _WindowInputs,
    *,
    effort: AnalyzeEffort,
    parse_mode: Literal["txt", "ocr"],
    vlm_predictor: VlmPredictor | None,
) -> bool:
    """仅 Standard TXT、无超宽文本分支且后端支持多槽位并发时重叠主推理与行内识别。"""
    return (
        effort == "high"
        and parse_mode == "txt"
        and state.wide_text is None
        and _vlm_supports_concurrent_requests(vlm_predictor)
    )


def _prepare_window_result(
    state: _WindowInputs,
    window_model_list: list[Any],
    *,
    effort: AnalyzeEffort,
    parse_mode: Literal["txt", "ocr"],
) -> list[list[dict[str, Any]]]:
    """先确定最终版面与原生表格归属，再准备表外行内切片。"""
    from .inline_recognition import prepare_inline_recognition
    from .tables import _restore_local_blocks

    if any(state.retained_local_blocks):
        window_model_list = _restore_local_blocks(window_model_list, state.retained_local_blocks)
    if effort in {"high", "xhigh"}:
        window_model_list = _convert_vlm_results_to_model_list(window_model_list)
    if effort == "xhigh" and (indices := state.vlm_layout_pages()):
        pages = [window_model_list[i] for i in indices]
        for i in indices:
            review_advanced_layout(
                window_model_list[i],
                state.vl_style_layout_blocks[i],
                native_title_check=partial(_has_native_title_text, state, i) if parse_mode == "txt" else None,
            )
        _normalize_xhigh_vlm_blocks(pages)
        _apply_layout_title_split(
            pages,
            [state.images_layout_res[i] for i in indices],
            [_normalize_page_size(state.images_pil_list[i]) for i in indices],
        )
    if parse_mode == "txt" and effort in {"high", "xhigh"}:
        if state.inline_recognition is not None and state.inline_outputs is not None:
            if _table_bboxes_match(state.vl_style_layout_blocks, window_model_list):
                return window_model_list
            # 若最终表格归属与预估不一致，则关闭预识别切片并按最终版面重新准备。
            state.inline_recognition.close()
            state.inline_recognition = None
            state.inline_outputs = None
        state.inline_recognition = prepare_inline_recognition(state.images_layout_res, window_model_list, state.images_pil_list)
        state.inline_outputs = []
    return window_model_list


def _finish_pdf_window(
    state: _WindowInputs,
    window_model_list: list[list[dict[str, Any]]],
    *,
    effort: AnalyzeEffort,
    parse_mode: Literal["txt", "ocr"],
    hybrid_model: HybridLocalModelContext,
) -> list[list[dict[str, Any]]]:
    """在本地模型锁内完成失败片段回退、正文回填与视觉素材。"""
    from .formulas import optimize_hybrid_formula_number_blocks
    from .inline_recognition import finish_inline_recognition
    from .ocr import _apply_seal_ocr

    images_list = state.images_list
    window_pages = state.window_pages
    np_images = state.np_images
    images_layout_res = state.images_layout_res
    vl_style_layout_blocks = state.vl_style_layout_blocks
    page_text_geometries = state.page_text_geometries
    window = state.window
    local_model_context = hybrid_model
    inline_options: dict[str, list[list[dict[str, Any]]]] = {}
    if state.inline_recognition is not None:
        if state.inline_outputs is None:
            raise ValueError("Missing window inline recognition outputs")
        inline_options["recognized_inline_formulas"] = finish_inline_recognition(
            state.inline_recognition, state.inline_outputs, hybrid_model, np_images, page_offset=window.start
        )

    if effort == "flash":
        window_model_list = _process_flash_ocr(
            images_list,
            window_pages,
            window_model_list,
            local_model_context,
            images_layout_res,
            np_images=np_images,
            **({"table_detections": state.table_detections} if state.table_detections else {}),
        )
        # Flash OCR 在表内对象清理后复用统一公式编号合并，确保视觉裁图包含编号区域。
        for page_model_list in window_model_list:
            page_model_list[:] = optimize_hybrid_formula_number_blocks(page_model_list)
    else:
        window_model_list = _process_text_and_formulas(
            images_list,
            window_pages,
            window_model_list,
            parse_mode,
            effort,
            local_model_context,
            images_layout_res,
            page_text_geometries,
            page_vector_geometries=state.page_vector_geometries,
            **({"page_snapshots": state.page_snapshots} if state.page_snapshots is not None else {}),
            np_images=np_images,
            **({"table_detections": state.table_detections} if state.table_detections else {}),
            **({"joint_pages": state.joint_pages} if effort == "medium" and state.joint_pages else {}),
            **inline_options,
        )

    if effort in {"medium", "high", "xhigh"}:
        local_pages = sorted(state.joint_pages) if effort == "xhigh" else range(len(window_model_list))
        if local_pages:
            with stage_timer("pdf.seals"):
                _apply_seal_ocr(
                    local_model_context, [window_model_list[i] for i in local_pages], [np_images[i] for i in local_pages]
                )
    if effort == "xhigh" and (indices := state.vlm_layout_pages()):
        _supplement_missing_image_block_containers(
            [window_model_list[i] for i in indices],
            [vl_style_layout_blocks[i] for i in indices],
        )

    record_window_text(
        window.start,
        window_model_list,
        page_text_geometries,
        np_images if parse_mode == "ocr" and effort in {"flash", "medium"} else None,
    )
    with stage_timer("pdf.image_assets"):
        _attach_visual_block_images(
            window_model_list,
            images_list,
            page_start_index=window.start,
        )
    if window.index + 1 < window.total:
        complete_intermediate_window(hybrid_model.device)
    return window_model_list


def _inference_batches(
    state: _WindowInputs,
    effort: AnalyzeEffort,
    parse_mode: Literal["txt", "ocr"],
    image_analysis: bool,
    *,
    tables_first: bool = False,
) -> Iterator[tuple[list[int], bool, dict[str, Any]]]:
    """按版面来源分批；多槽位并发时 Standard 将含表格页排前减少尾部拖长，页号用于按原序回填。"""
    if effort == "high":
        local_pages = list(range(len(state.images_pil_list)))
        if tables_first:
            local_pages, _ = _order_tables_first(local_pages, state.high_vlm_blocks)
        vlm_pages: list[int] = []
    else:
        local_pages, vlm_pages = sorted(state.joint_pages), state.vlm_layout_pages()
    for indices, use_local in ((local_pages, True), (vlm_pages, False)):
        if not indices:
            continue
        options: dict[str, Any] = {
            "images": [state.images_pil_list[i] for i in indices],
            "image_analysis": effort == "xhigh" and image_analysis,
        }
        if use_local:
            options["blocks_list"] = [state.high_vlm_blocks[i] for i in indices]
        if parse_mode == "txt":
            options["not_extract_list"] = NOT_EXTRACT_TYPES
        with ExitStack() as copies:
            # Standard 整窗走本地版面，只替换送去识别的副本，行内识别、印章和素材仍用原页。
            if effort == "high":
                for offset, i in enumerate(indices):
                    if i >= len(state.retained_local_blocks) or not state.retained_local_blocks[i]:
                        continue
                    masks = table_seal_masks(state.vl_style_layout_blocks[i], state.np_images[i])
                    if not masks:
                        continue
                    image = state.images_pil_list[i].copy()
                    copies.callback(image.close)
                    for box, mask in masks.items():
                        with PILImage.fromarray(mask) as region:
                            image.paste((255, 255, 255), box, region)
                    options["images"][offset] = image
            if use_local:
                for offset, i in enumerate(indices):
                    if crops := state.images_list[i].get("block_crops"):
                        from .block_crops import RecognitionPage

                        options["images"][offset] = RecognitionPage(options["images"][offset], crops)
            yield indices, use_local, options


def _run_overlapped_high_vlm_sync(
    state: _WindowInputs,
    vlm_predictor: VlmPredictor,
    options: dict[str, Any],
    *,
    has_tables: bool,
) -> list[Any]:
    """在多槽位同步后端上重叠主 VLM 抽取与表外行内识别，退出前完整排空工作线程。"""
    from .inline_recognition import prepare_inline_recognition

    candidate_inline = prepare_inline_recognition(
        state.images_layout_res, state.vl_style_layout_blocks, state.images_pil_list
    )
    if not candidate_inline.crops:
        candidate_inline.close()
        return vlm_predictor.batch_extract_with_layout(**options)

    state.inline_recognition = candidate_inline
    inline_images = candidate_inline.images
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="mineru-vlm-main") as pool:
        main_future = pool.submit(copy_context().run, partial(vlm_predictor.batch_extract_with_layout, **options))
        try:
            if has_tables:
                # 优先让表格页完成裁图、编码并占槽，防止短行内切片先填满队列拖慢大表。
                done, _ = cf_wait((main_future,), timeout=_TABLES_FIRST_HEADSTART_SECONDS)
                if done and main_future.exception() is not None:
                    main_future.result()
            with stage_timer("pdf.inline_vlm"):
                inline_outputs = vlm_predictor.batch_recognize_text(inline_images)
        except BaseException as primary:
            main_future.cancel()
            cf_wait((main_future,))
            if not main_future.cancelled():
                main_error = main_future.exception()
                if (
                    isinstance(primary, Exception)
                    and not is_fatal_engine_error(primary)
                    and isinstance(main_error, Exception)
                    and is_fatal_engine_error(main_error)
                ):
                    raise main_error from primary
            raise
        pages = main_future.result()
    state.inline_outputs = inline_outputs
    return pages


async def _run_overlapped_high_vlm_async(
    state: _WindowInputs,
    vlm_predictor: VlmPredictor,
    options: dict[str, Any],
    *,
    has_tables: bool,
) -> list[Any]:
    """在原生异步后端上重叠主 VLM 抽取与表外行内识别，取消或异常时排空全部任务。"""
    from .inline_recognition import prepare_inline_recognition

    holder: list[InlineRecognitionBatch] = []

    def prepare_inline() -> None:
        """显式交接预裁切片所有权，避免准备阶段取消后丢失切片关闭。"""
        holder.append(prepare_inline_recognition(state.images_layout_res, state.vl_style_layout_blocks, state.images_pil_list))

    try:
        await run_sync(prepare_inline)
    finally:
        if holder:
            state.inline_recognition = holder[0]
    candidate_inline = state.inline_recognition
    assert candidate_inline is not None
    if not candidate_inline.crops:
        state.inline_recognition = None
        await run_sync(candidate_inline.close)
        return await vlm_predictor.aio_batch_extract_with_layout(**options)

    inline_images = candidate_inline.images

    async def recognize_inline() -> list[TextRecognitionResult]:
        """独立计时行内识别任务，不混入主任务等待时间。"""
        with stage_timer("pdf.inline_vlm"):
            return await vlm_predictor.aio_batch_recognize_text(inline_images)

    main_task = asyncio.create_task(vlm_predictor.aio_batch_extract_with_layout(**options))
    inline_task: asyncio.Task[list[TextRecognitionResult]] | None = None
    try:
        if has_tables:
            done, _ = await asyncio.wait((main_task,), timeout=_TABLES_FIRST_HEADSTART_SECONDS)
            if done and not main_task.cancelled() and main_task.exception() is not None:
                main_task.result()
        inline_task = asyncio.create_task(recognize_inline())
        pending: set[asyncio.Task[Any]] = {main_task, inline_task}
        while pending:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        state.inline_outputs = inline_task.result()
        return main_task.result()
    except BaseException as primary:
        tasks = [task for task in (main_task, inline_task) if task is not None]
        for task in tasks:
            if not task.done():
                task.cancel()
        results = await drain_future(asyncio.gather(*tasks, return_exceptions=True))
        if isinstance(primary, Exception) and not is_fatal_engine_error(primary):
            for item in results:
                if isinstance(item, Exception) and is_fatal_engine_error(item):
                    raise item from primary
        raise


def _process_pdf_window(
    file_bytes: bytes,
    document: PDFDocument,
    window: _ProcessingWindow,
    *,
    page_count: int,
    effort: AnalyzeEffort,
    parse_mode: Literal["txt", "ocr"],
    image_analysis: bool,
    hybrid_model: HybridLocalModelContext | None,
    vlm_predictor: VlmPredictor | None,
    rectified_pages: dict[int, RectifiedGeometry] | None = None,
) -> list[list[dict[str, Any]]]:
    """同步编排共享窗口阶段，在 VLM 等待期间释放本地模型执行锁。"""
    if hybrid_model is None:
        raise ValueError("Hybrid local model context is required outside Flash TXT mode")
    with local_model_stage(hybrid_model.device):
        state = _prepare_pdf_window(
            file_bytes,
            document,
            window,
            page_count=page_count,
            effort=effort,
            parse_mode=parse_mode,
            rectified_pages=rectified_pages,
            hybrid_model=hybrid_model,
        )
    try:
        result = state.vl_style_layout_blocks
        if effort in {"high", "xhigh"}:
            if vlm_predictor is None:
                raise ValueError("VLM predictor is required for high/xhigh")
            concurrent_vlm = _vlm_supports_concurrent_requests(vlm_predictor)
            overlap_inline = _can_overlap_high_inline_vlm(
                state, effort=effort, parse_mode=parse_mode, vlm_predictor=vlm_predictor
            )
            result = [[] for _ in state.images_pil_list]
            for indices, use_local, options in _inference_batches(
                state, effort, parse_mode, image_analysis, tables_first=concurrent_vlm
            ):
                if state.wide_text is not None:
                    if state.wide_text.fill(vlm_predictor.batch_recognize_text(state.wide_text.images)):
                        options["not_extract_list"] = ["text"]
                    state.wide_text.close()
                if use_local:
                    if overlap_inline:
                        has_tables = any(_page_table_area(blocks) > 0.0 for blocks in options["blocks_list"])
                        pages = _run_overlapped_high_vlm_sync(state, vlm_predictor, options, has_tables=has_tables)
                    else:
                        pages = vlm_predictor.batch_extract_with_layout(**options)
                else:
                    pages = vlm_predictor.batch_two_step_extract(**options)
                for index, page in zip(indices, pages, strict=True):
                    result[index] = page
        result = _prepare_window_result(state, result, effort=effort, parse_mode=parse_mode)
        if state.inline_recognition is not None and state.inline_recognition.crops and not state.inline_outputs:
            with stage_timer("pdf.inline_vlm"):
                state.inline_outputs = vlm_predictor.batch_recognize_text(state.inline_recognition.images)
        with local_model_stage(hybrid_model.device):
            return _finish_pdf_window(state, result, effort=effort, parse_mode=parse_mode, hybrid_model=hybrid_model)
    finally:
        state.close()


def _prepare_locked_window(
    file_bytes: bytes,
    document: PDFDocument,
    window: _ProcessingWindow,
    *,
    page_count: int,
    effort: AnalyzeEffort,
    parse_mode: Literal["txt", "ocr"],
    hybrid_model: HybridLocalModelContext,
    rectified_pages: dict[int, RectifiedGeometry] | None = None,
) -> _WindowInputs:
    """在线程内取得和释放本地模型锁，避免事件循环线程等待同步锁。"""
    with local_model_stage(hybrid_model.device):
        return _prepare_pdf_window(
            file_bytes,
            document,
            window,
            page_count=page_count,
            effort=effort,
            parse_mode=parse_mode,
            rectified_pages=rectified_pages,
            hybrid_model=hybrid_model,
        )


def _finish_locked_window(
    state: _WindowInputs,
    result: list[Any],
    *,
    effort: AnalyzeEffort,
    parse_mode: Literal["txt", "ocr"],
    hybrid_model: HybridLocalModelContext,
) -> list[list[dict[str, Any]]]:
    """回填阶段与同步入口共用本地模型执行锁。"""
    with local_model_stage(hybrid_model.device):
        return _finish_pdf_window(state, result, effort=effort, parse_mode=parse_mode, hybrid_model=hybrid_model)


async def _run_window_prepare(prepare: Callable[[], None], render_session: PDFRenderSession | None) -> None:
    """取消时先中止会话渲染，再等待准备线程退出，避免文档提前关闭。"""
    if render_session is None:
        return await run_sync(prepare)
    work = asyncio.create_task(asyncio.to_thread(prepare))
    try:
        return await asyncio.shield(work)
    except asyncio.CancelledError:
        cleanup = asyncio.create_task(asyncio.to_thread(render_session.cancel))
        try:
            await drain_future(cleanup)
        finally:
            try:
                await drain_future(work)
            except BaseException:
                pass
        raise


async def aio_process_pdf_windows(
    file_bytes: bytes,
    document: PDFDocument,
    *,
    effort: AnalyzeEffort,
    parse_mode: Literal["txt", "ocr"],
    image_analysis: bool,
    hybrid_model: HybridLocalModelContext,
    vlm_predictor: VlmPredictor,
    rectified_pages: dict[int, RectifiedGeometry] | None = None,
) -> list[list[dict[str, Any]]]:
    """逐窗口原生异步推理；仅不同文档可交错推进，保留单文档内存上界。"""
    page_count = document.page_count
    window_size = _configured_window_size(default=64)
    windows = _build_processing_windows(page_count, window_size)
    _log_processing_window_plan(page_count, window_size, len(windows))
    model_list = []
    render_session = get_document_render_session(document) if windows else None
    for window in windows:
        state = None
        try:
            # 让资源在外层拥有：准备线程取消后仍需要关闭其成功返回的图片。
            holder: list[_WindowInputs] = []

            def prepare() -> None:
                """显式交接窗口所有权，使取消不会丢失线程返回的资源。"""
                holder.append(
                    _prepare_locked_window(
                        file_bytes,
                        document,
                        window,
                        page_count=page_count,
                        effort=effort,
                        parse_mode=parse_mode,
                        rectified_pages=rectified_pages,
                        hybrid_model=hybrid_model,
                    )
                )

            try:
                await _run_window_prepare(prepare, render_session)
            finally:
                state = holder[0] if holder else None
            concurrent_vlm = _vlm_supports_concurrent_requests(vlm_predictor)
            overlap_inline = _can_overlap_high_inline_vlm(
                state, effort=effort, parse_mode=parse_mode, vlm_predictor=vlm_predictor
            )
            result = [[] for _ in state.images_pil_list]
            for indices, use_local, options in _inference_batches(
                state, effort, parse_mode, image_analysis, tables_first=concurrent_vlm
            ):
                if state.wide_text is not None:
                    if state.wide_text.fill(await vlm_predictor.aio_batch_recognize_text(state.wide_text.images)):
                        options["not_extract_list"] = ["text"]
                    state.wide_text.close()
                if use_local:
                    if overlap_inline:
                        has_tables = any(_page_table_area(blocks) > 0.0 for blocks in options["blocks_list"])
                        pages = await _run_overlapped_high_vlm_async(state, vlm_predictor, options, has_tables=has_tables)
                    else:
                        pages = await vlm_predictor.aio_batch_extract_with_layout(**options)
                else:
                    pages = await vlm_predictor.aio_batch_two_step_extract(**options)
                for index, page in zip(indices, pages, strict=True):
                    result[index] = page
            result = await run_sync(_prepare_window_result, state, result, effort=effort, parse_mode=parse_mode)
            if state.inline_recognition is not None and state.inline_recognition.crops and not state.inline_outputs:
                with stage_timer("pdf.inline_vlm"):
                    state.inline_outputs = await vlm_predictor.aio_batch_recognize_text(state.inline_recognition.images)
            model_list.extend(
                await run_sync(
                    _finish_locked_window,
                    state,
                    result,
                    effort=effort,
                    parse_mode=parse_mode,
                    hybrid_model=hybrid_model,
                )
            )
        except asyncio.CancelledError:
            if render_session is not None:
                cleanup = asyncio.create_task(asyncio.to_thread(render_session.cancel))
                await drain_future(cleanup)
            raise
        finally:
            if state is not None:
                await run_sync(state.close)
            await run_sync(trim_process_heap)
    return model_list


def _supports_unicode_error_line_repairer(predict: Callable[..., Any]) -> bool:
    """兼容旧预测入口，只向明确接受此关键字的模型传入局部修复器。"""
    try:
        parameters = inspect.signature(predict).parameters
    except (TypeError, ValueError):
        return False
    named = parameters.get("unicode_error_line_repairer")
    return named is not None and named.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)


def _process_flash_txt(document: PDFDocument) -> list[list[dict[str, Any]]]:
    """在同一 OCR 租约内完成原生预测及告警页回填，之后再补齐视觉素材。"""
    from docvortex.analyzers.native import PdfModel
    from docvortex.document.pdf.constants import MODEL_JSON_VISUAL_BLOCK_TYPES

    from .flash_unicode_repair import FlashUnicodeLineRepairer

    with FlashUnicodeLineRepairer(document) as unicode_repairer:
        window_size = _configured_window_size(default=64)
        model = PdfModel()
        options = (
            {"unicode_error_line_repairer": unicode_repairer} if _supports_unicode_error_line_repairer(model.predict) else {}
        )
        indices = []
        flagged_domains: dict[str, int] = {}
        if hasattr(model, "layout_page_confidences"):
            model_list = model.predict(document, collect_layout_diagnostics=True, **options)
            threshold = get_config().flash.layout_confidence_threshold
            assessments = getattr(model, "layout_page_assessments", ())
            has_assessments = len(assessments) == len(model.layout_page_confidences)
            for index, confidence in enumerate(model.layout_page_confidences):
                if confidence < 1.0 and confidence < threshold:
                    indices.append(index)
                    if has_assessments:
                        assessment = assessments[index]
                        domain = getattr(assessment, "primary_domain", None) or "unknown"
                        flagged_domains[domain] = flagged_domains.get(domain, 0) + 1
                        reasons = "; ".join(getattr(assessment, "reasons", ()))
                        logger.debug(
                            "Flash layout page {}: confidence {} < {} (domain={}, reasons={})",
                            index + 1,
                            confidence,
                            threshold,
                            domain,
                            reasons,
                        )
                    else:
                        logger.debug("Flash layout page {}: confidence {} < {}", index + 1, confidence, threshold)
        else:
            # 已发布的 DocVortex 0.6.26 仅提供原生版面。
            model_list = model.predict(document, **options)
        extensions = getattr(model, "extensions", None)
        structure_ext = extensions.get("docvortex_pdf_structure") if isinstance(extensions, dict) else None
        order_repairs = structure_ext.get("order_repairs") if isinstance(structure_ext, dict) else None
        if order_repairs:
            repair_counts: dict[str, int] = {}
            repaired_pages: set[int] = set()
            for entry in order_repairs:
                if not isinstance(entry, dict):
                    continue
                action = str(entry.get("action") or "unknown")
                repair_counts[action] = repair_counts.get(action, 0) + 1
                page_idx = entry.get("page_idx")
                if isinstance(page_idx, int) and not isinstance(page_idx, bool):
                    repaired_pages.add(page_idx)
            if repair_counts:
                summary = ", ".join(f"{name}={count}" for name, count in sorted(repair_counts.items()))
                logger.info(
                    "Flash TXT applied tagged reading-order repairs on {} pages ({})",
                    len(repaired_pages) or len(order_repairs),
                    summary,
                )
        crop_pages = model_list
        if indices:
            from .flash_layout import replace_flash_layout_pages

            completed = replace_flash_layout_pages(
                document,
                model_list,
                indices,
                min(window_size, 8, BATCH_RATIO * LAYOUT_BASE_BATCH_SIZE),
                unicode_error_line_repairer=unicode_repairer,
                native_confidences={index: model.layout_page_confidences[index] for index in indices},
            )
            if flagged_domains:
                domain_summary = ", ".join(f"{name}={count}" for name, count in sorted(flagged_domains.items()))
                logger.info(
                    "Flash TXT used PP layout on {}/{} flagged pages ({})",
                    len(completed),
                    len(indices),
                    domain_summary,
                )
            else:
                logger.info("Flash TXT used PP layout on {}/{} flagged pages", len(completed), len(indices))
            # 已成功回填的页直接利用推理页图完成了裁图，保留稀疏物理页的位置。
            crop_pages = [([] if i in completed else page) for i, page in enumerate(model_list)]
    # 纯文本不创建会话输入文件；视觉容器会在引擎补图前折叠为 image。
    needs_images = any(
        block.get("type") in MODEL_JSON_VISUAL_BLOCK_TYPES or block.get("type") == "image_block"
        for page in crop_pages
        for block in page
    )
    render_session = get_document_render_session(document) if needs_images else None
    attach_visual_block_images_from_pdf(
        document,
        crop_pages,
        window_size=window_size,
        timeout=get_load_images_timeout(),
        threads=get_load_images_threads(),
        **({"session": render_session} if render_session is not None else {}),
    )
    return model_list


def _process_basic_windows(
    file_bytes: bytes,
    document: PDFDocument,
    windows: list[_ProcessingWindow],
    decision: RuntimeDevice,
    hybrid_model: HybridLocalModelContext,
    parse_mode: Literal["txt", "ocr"],
    image_analysis: bool,
    rectified_pages: dict[int, RectifiedGeometry] | None,
) -> list[list[dict[str, Any]]]:
    """在已有分窗内滚动执行，最早一窗归并前不提交第三窗。"""
    from docvortex.document.pdf.raster import estimate_page_image_bytes

    stop = sync_stop_event()
    page_count = document.page_count
    dpi, upscale = get_load_images_dpi(), get_load_images_auto_upscale()
    pages: list[list[dict[str, Any]]] = []

    def estimate(window: _ProcessingWindow) -> int:
        """仅调度线程读取原文档的尺寸缓存，采用与实际渲染相同的放大策略。"""
        return sum(
            estimate_page_image_bytes(document.page_size(i), dpi, auto_upscale=upscale)
            for i in range(window.start, window.end + 1)
        )

    def run(window: _ProcessingWindow, image_bytes: int) -> tuple[list[list[dict[str, Any]]], dict[int, RectifiedGeometry]]:
        """独立持有窗口 PDF、渲染会话与矫正结果，归还名额前关闭全部临时资源。"""
        geometry: dict[int, RectifiedGeometry] = {}
        with basic_window_slot(decision, stop, image_bytes) as admitted:
            if not admitted or stop.is_set():
                return [], {}
            try:
                with PDFDocument(file_bytes) as handle:
                    result = _process_pdf_window(
                        file_bytes,
                        handle,
                        window,
                        page_count=page_count,
                        effort="medium",
                        parse_mode=parse_mode,
                        image_analysis=image_analysis,
                        hybrid_model=hybrid_model,
                        vlm_predictor=None,
                        rectified_pages=geometry,
                    )
                return result, geometry
            finally:
                trim_process_heap()

    def merge(result: tuple[list[list[dict[str, Any]]], dict[int, RectifiedGeometry]]) -> None:
        """只在调度线程按页序写入文档级容器。"""
        blocks, geometry = result
        pages.extend(blocks)
        if rectified_pages is not None:
            rectified_pages.update(geometry)

    if len(windows) == 1:
        merge(run(windows[0], estimate(windows[0])))
    else:
        initializer = None
        if decision.model_device == "cuda":
            # 未编号的 cuda 依赖线程当前卡，复制 ContextVar 不能传播这个索引。
            import torch

            initializer = partial(torch.cuda.set_device, torch.cuda.current_device())
        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="mineru-basic", initializer=initializer) as pool:
            pending = deque()
            try:
                for window in windows:
                    if len(pending) == 2:
                        merge(pending.popleft().result())
                    if stop.is_set():
                        break
                    pending.append(pool.submit(copy_context().run, run, window, estimate(window)))
                for future in pending:
                    merge(future.result())
            except BaseException:
                # 先通知等待名额的同文档窗口，再由线程池等待在途工作退出。
                stop.set()
                raise
    if stop.is_set():
        raise asyncio.CancelledError
    return pages


def process_pdf_windows(
    file_bytes: bytes,
    document: PDFDocument,
    *,
    effort: AnalyzeEffort,
    parse_mode: Literal["txt", "ocr"],
    image_analysis: bool,
    flash_txt_mode: bool,
    hybrid_model: HybridLocalModelContext | None,
    vlm_predictor: VlmPredictor | None,
    rectified_pages: dict[int, RectifiedGeometry] | None = None,
) -> list[list[dict[str, Any]]]:
    """按固定阶段处理全部 PDF 窗口并返回完整 model-list。"""
    page_count = document.page_count
    model_list: list[list[dict[str, Any]]] = []
    if flash_txt_mode:
        return _process_flash_txt(document)

    configured_window_size = _configured_window_size(default=64)
    windows = _build_processing_windows(page_count, configured_window_size)
    _log_processing_window_plan(page_count, configured_window_size, len(windows))

    if windows and effort == "medium" and parse_mode in {"ocr", "txt"} and hybrid_model is not None:
        decision = basic_window_device()
        if decision is not None and decision.model_device == hybrid_model.device:
            return _process_basic_windows(
                file_bytes, document, windows, decision, hybrid_model, parse_mode, image_analysis, rectified_pages
            )

    for window in windows:
        try:
            model_list.extend(
                _process_pdf_window(
                    file_bytes,
                    document,
                    window,
                    page_count=page_count,
                    effort=effort,
                    parse_mode=parse_mode,
                    image_analysis=image_analysis,
                    rectified_pages=rectified_pages,
                    hybrid_model=hybrid_model,
                    vlm_predictor=vlm_predictor,
                )
            )
        finally:
            # 单窗口作用域退出后再回收，避免上一窗口临时数组与下一窗口渲染重叠。
            trim_process_heap()

    return model_list


__all__ = ["process_pdf_windows", "aio_process_pdf_windows"]
