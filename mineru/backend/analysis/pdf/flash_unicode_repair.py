# Copyright (c) Opendatalab. All rights reserved.
"""为 Flash TXT 按需识别有 PDFium 映射错误的原生行。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from types import TracebackType
from typing import TYPE_CHECKING, Protocol

import numpy as np
from docvortex.assets import calculate_contrast, rotate_image_to_upright
from loguru import logger

from ....model.ocr.image import rgb_to_bgr
from ....model.ocr.results import OcrConfidence
from ....model.runtime.execution import acquire_document, local_model_stage, release_document
from ....model.runtime.memory import clean_memory
from ....types import BBox
from .images import get_crop_img, load_images_from_pdf_bytes_range
from .text.diagnostics import mark_unsupported_ocr, unsupported_scripts

if TYPE_CHECKING:
    from docvortex.document.pdf import PDFDocument
    from PIL import Image

    from ....model.ocr.pp_ocr_v6_onnx import PPOCRv6ONNX
    from ....model.ocr.pytorch_paddle import PytorchPaddleOCR


class _UnicodeErrorLineCandidate(Protocol):
    """声明行识别器从原生解析和 PP 回填候选读取的字段。"""

    @property
    def candidate_id(self) -> int:
        """本次修复使用的候选标识。"""

    @property
    def page_index(self) -> int:
        """从零开始的物理页号。"""

    @property
    def bbox(self) -> BBox:
        """视觉页面上以 PDF 点计量的行框。"""

    @property
    def angle(self) -> int:
        """将行裁图转为正向所需的角度。"""

    @property
    def text(self) -> str:
        """修复前的原生行文本。"""


@dataclass(frozen=True, slots=True)
class FlashUnicodeLineCandidate:
    """传递由 PP 区域独占且需要修复的行片段。"""

    candidate_id: int
    page_index: int
    bbox: BBox
    angle: int
    text: str
    preserved_text: str | None = None


def _load_ocr_model() -> tuple[str, PPOCRv6ONNX | PytorchPaddleOCR]:
    """只有出现待修复行时才导入识别后端并取得当前设备的原子模型。"""
    from ....model.runtime.contracts import AtomicModelName
    from ....model.runtime.device_state import resolve_model_device
    from ....model.runtime.hybrid import AtomModelSingleton

    return resolve_model_device().model_device, AtomModelSingleton().get_atom_model(AtomicModelName.OCR)


def _crop_candidates(
    candidates: Sequence[_UnicodeErrorLineCandidate], page_image: Image.Image, scale: float, page_size: tuple[float, float]
) -> list[tuple[int, np.ndarray, frozenset[str]]]:
    """在视觉页内给字形留出笔画边距，按 DocVortex 回正角度裁出可辨识行。"""
    crops = []
    for candidate in candidates:
        x0, y0, x1, y1 = candidate.bbox
        angle = candidate.angle % 360
        if angle % 180 == 0:
            height = max(1.0, y1 - y0)
            pad_x, pad_y = max(1.0, 0.15 * height), max(1.0, 0.12 * height)
        else:
            width = max(1.0, x1 - x0)
            pad_x, pad_y = max(1.0, 0.12 * width), max(1.0, 0.15 * width)
        bbox = max(0.0, x0 - pad_x), max(0.0, y0 - pad_y), min(page_size[0], x1 + pad_x), min(page_size[1], y1 + pad_y)
        with get_crop_img(bbox, page_image, scale) as crop:
            if min(crop.size) == 0:
                continue
            bgr = rgb_to_bgr(np.array(crop))
        if calculate_contrast(bgr, img_mode="bgr") < 0.17:
            continue
        upright = rotate_image_to_upright(bgr, angle) if angle else bgr
        preserved = getattr(candidate, "preserved_text", None)
        scripts = frozenset(unsupported_scripts(candidate.text if preserved is None else preserved))
        if scripts:
            mark_unsupported_ocr()
        crops.append((candidate.candidate_id, np.ascontiguousarray(upright), scripts))
    return crops


class FlashUnicodeLineRepairer:
    """在一次文档解析中共享惰性 OCR 租约，按页释放渲染图与行裁图。"""

    def __init__(self, document: PDFDocument) -> None:
        """只保存文档引用，纯净页面无需创建模型和渲染会话。"""
        self._document = document
        self._device: str | None = None
        self._ocr_model: PPOCRv6ONNX | PytorchPaddleOCR | None = None
        self._unavailable = False

    def __enter__(self) -> FlashUnicodeLineRepairer:
        """进入文档作用域，保持资源未初始化。"""
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        """即使解析或清理失败也重置本次租约。"""
        try:
            if self._device is not None:
                release_document(self._device, clean_memory)
        finally:
            self._device = self._ocr_model = None
            self._unavailable = False

    def _ensure_model(self) -> bool:
        """首次命中时取得租约，缺少权重等错误在本次解析内只报告一次。"""
        if self._device is not None:
            return True
        if self._unavailable:
            return False
        try:
            device, model = _load_ocr_model()
            acquire_document(device)
        except Exception as exc:
            self._unavailable = True
            logger.warning("Flash TXT Unicode repair unavailable: {}", exc)
            return False
        self._device, self._ocr_model = device, model
        return True

    def _recognize(self, crops: list[tuple[int, np.ndarray, frozenset[str]]]) -> dict[int, str]:
        """批量识别单页裁图，仅接受高分、非空且保留原有文字系统的结果。"""
        if not crops:
            return {}
        from ....model.runtime.hybrid import run_ocr_inference

        assert self._device is not None and self._ocr_model is not None
        with local_model_stage(self._device):
            results = run_ocr_inference(self._ocr_model.ocr, [img for _, img, _ in crops], det=False, tqdm_enable=False)[0]
        return {
            index: cleaned
            for (index, _, scripts), (text, score) in zip(crops, results, strict=True)
            if score > OcrConfidence.min_confidence
            and (cleaned := " ".join(str(text or "").splitlines()).strip())
            and (not scripts or scripts.issubset(unsupported_scripts(cleaned)))
        }

    def __call__(self, candidates: Sequence[_UnicodeErrorLineCandidate]) -> dict[int, str]:
        """只渲染含错误行的物理页，裁图完毕立即关闭页图再执行识别。"""
        if not candidates or not self._ensure_model():
            return {}
        by_page: dict[int, list[_UnicodeErrorLineCandidate]] = defaultdict(list)
        for candidate in candidates:
            by_page[candidate.page_index].append(candidate)
        repaired = {}
        for index, group in by_page.items():
            try:
                with ExitStack() as resources:
                    (image,) = load_images_from_pdf_bytes_range(
                        self._document.bytes, document=self._document, start_page_id=index, end_page_id=index
                    )
                    resources.callback(image["img_pil"].close)
                    crops = _crop_candidates(group, image["img_pil"], float(image["scale"]), self._document[index].size)
                repaired.update(self._recognize(crops))
            except Exception as exc:
                logger.warning("Flash TXT kept native Unicode text on page {}: {}", index + 1, exc)
        return repaired

    def repair_page_candidates(
        self,
        candidates: Sequence[_UnicodeErrorLineCandidate],
        page_image: Image.Image,
        scale: float,
        page_size: tuple[float, float],
    ) -> dict[int, str]:
        """借用 PP 已渲染的页图，页图的生命周期仍由调用方管理。"""
        if not candidates or not self._ensure_model():
            return {}
        try:
            return self._recognize(_crop_candidates(candidates, page_image, scale, page_size))
        except Exception as exc:
            logger.warning("Flash TXT kept native Unicode text on page {}: {}", candidates[0].page_index + 1, exc)
            return {}


__all__ = ["FlashUnicodeLineCandidate", "FlashUnicodeLineRepairer"]
