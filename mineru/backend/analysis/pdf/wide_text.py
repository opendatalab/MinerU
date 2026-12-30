# Copyright (c) Opendatalab. All rights reserved.
"""宽幅单图保留整页版面，只为缩小后的小正文框重取源像素。"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from PIL.Image import Image

    from ....model.vlm.text_recognition import TextRecognitionResult
    from .block_crops import BlockCrops


_MAX_SOURCE_PIXELS = 32_000_000
_MAX_BATCH_PIXELS = 16_000_000
_MAX_CROP_PIXELS = 512_000


@dataclass
class WideTextBatch:
    """保存同一页的正文框与切片，按原版面顺序整体回填。"""

    blocks: list[dict[str, Any]]
    images: list[Image]

    def close(self) -> None:
        """窗口正常结束、异常或取消时均释放切片。"""
        for image in self.images:
            image.close()
        self.images.clear()

    def fill(self, outputs: list[TextRecognitionResult]) -> bool:
        """客户端按类型跳过整页正文，因此必须全部成功才可跳过原有识别。"""
        if len(outputs) != len(self.blocks):
            raise ValueError("Wide image text recognition count mismatch")
        for block, text in zip(self.blocks, outputs, strict=True):
            if isinstance(text, Exception) or not text:
                logger.warning("Wide image text crop {} failed, using page extraction: {}", block["bbox"], text)
                return False
        for block, text in zip(self.blocks, outputs, strict=True):
            block["content"] = text
        return True


def prepare_wide_text(
    pdf_bytes: bytes, page: Image, blocks: list[dict[str, Any]], *, crops: BlockCrops | None = None
) -> WideTextBatch | None:
    """只处理显著降采样的宽幅图，源图验证或资源预算不满足时保留原识别流程。"""
    if page.width < 1.8 * page.height:
        return None
    text = [block for block in blocks if block["type"] == "text"]
    if not text or len(text) > 512 or any(block.get("angle") for block in text):
        return None
    from docvortex.document.image_pagination import read_single_image_rgb

    from .block_crops import RecognitionPage

    try:
        source = read_single_image_rgb(pdf_bytes, min_width=round(page.width * 1.3), max_pixels=_MAX_SOURCE_PIXELS)
    except (ValueError, OSError) as error:
        logger.debug("Skipping original image crops for unsupported PDF: {}", error)
        return None
    if source is None:
        return None
    with closing(source):
        # 分配前检查整批预算。客户接口按块类型跳过识别，大框须沿用页面像素并保持相对顺序。
        view = RecognitionPage(page, crops) if crops else None
        jobs = []
        remaining = _MAX_BATCH_PIXELS
        for block in text:
            x0, y0, x1, y1 = block["bbox"]
            area = (x1 - x0) * source.width * (y1 - y0) * source.height
            # 已有遮罩或矫正的正文须沿用识别裁片，其余小框仍可独立重取源图。
            box = (round(x0 * page.width), round(y0 * page.height), round(x1 * page.width), round(y1 * page.height))
            if view is not None and (plan := view.crops.get(box)) is not None:
                image = view
                w, h = plan.size
            else:
                image = page
                if area <= _MAX_CROP_PIXELS:
                    image = source
                    width, height = source.size
                    box = (round(x0 * width), round(y0 * height), round(x1 * width), round(y1 * height))
                w, h = box[2] - box[0], box[3] - box[1]
            remaining -= w * h
            if min(w, h) < 1 or remaining < 0:
                return None
            jobs.append((image, box))
        upgraded = sum(image is source for image, _ in jobs)
        if not upgraded:
            return None
        logger.debug("Wide image text crops: {}/{} from {} instead of {}", upgraded, len(text), source.size, page.size)
        batch = WideTextBatch(text, [])
        try:
            for image, box in jobs:
                batch.images.append(image.crop(box))
        except BaseException:
            batch.close()
            raise
    return batch
