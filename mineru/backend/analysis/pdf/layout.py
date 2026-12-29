# Copyright (c) Opendatalab. All rights reserved.
"""Layout、VLM 块转换和页面坐标归一化。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any

import numpy as np
from docvortex.assets import image_size as _normalize_page_size
from docvortex.geometry import normalize_to_int_bbox
from PIL import Image

from ....model.vlm.formula import move_text_scripts_to_math, recover_repeated_array
from ....types import BlockType
from .constants import (
    VLM_LAYOUT_LABEL_MAP,
    VLM_MODEL_LIST_FIELDS,
    VLM_VISUAL_ANNOTATION_TYPE_MAP,
)
from .model_inputs import _normalize_layout_bbox_to_unit, _table_crop_bbox


def _layout_item_to_content_block(layout_item: dict[str, Any], page_size: tuple[int, int]) -> dict | None:
    """将本地 layout 小模型检测项转换为 mineru-vl-utils 的 ContentBlock。"""
    label = layout_item.get("label") or layout_item.get("type")

    block_type = VLM_LAYOUT_LABEL_MAP.get(str(label))
    if block_type is None:
        return None

    bbox = _normalize_layout_bbox_to_unit(layout_item.get("bbox"), page_size)
    if bbox is None:
        return None

    content_block = {
        "type": block_type,
        "bbox": bbox,
        "angle": layout_item.get("angle", 0),
    }

    if block_type == BlockType.IMAGE and label == "seal":
        content_block["sub_type"] = "seal"

    return content_block


def _collect_table_items(
    images_layout_res: list[list[dict[str, Any]]],
    np_images: list[np.ndarray],
    *,
    use_ocr_crop: bool = False,
) -> list[dict[str, Any]]:
    """收集各页有效表格检测项及其裁图，供方向分类阶段批量处理。"""
    table_items = []
    for page_idx, (layout_res, np_img) in enumerate(zip(images_layout_res, np_images)):
        height, width = np_img.shape[:2]
        for table_res in layout_res:
            if table_res.get("label") != "table":
                continue
            # Basic 和 Flash 的表格块经过三位小数归一化，原始框可能相差数个像素。
            if use_ocr_crop:
                unit = _normalize_layout_bbox_to_unit(table_res["bbox"], (width, height))
                bbox = _table_crop_bbox(unit, (width, height))
            else:
                bbox = normalize_to_int_bbox(table_res["bbox"], image_size=(height, width))
            if bbox is None:
                continue
            x0, y0, x1, y1 = bbox
            table_items.append(
                {
                    "table_img": np_img[y0:y1, x0:x1],
                    "table_bbox": bbox,
                    "layout_item": table_res,
                    "page_idx": page_idx,
                }
            )
    return table_items


def _build_vl_style_layout_blocks(
    images_layout_res: list[list[dict[str, Any]]],
    images_pil_list: list[Image.Image],
    *,
    preserve_vertical: bool = False,
) -> list[list[Any]]:
    """按页转换本地版面，仅在 Basic OCR 组行前保留竖排提示。"""
    blocks_list: list[list[Any]] = []
    for layout_res, image in zip(images_layout_res, images_pil_list):
        page_size = _normalize_page_size(image)
        page_blocks = []
        for layout_item in layout_res:
            content_block = _layout_item_to_content_block(layout_item, page_size)
            if content_block is not None:
                if preserve_vertical and layout_item.get("label") == "vertical_text":
                    content_block["_vertical_text"] = True
                page_blocks.append(content_block)
        blocks_list.append(page_blocks)
    return blocks_list


def _convert_vlm_results_to_model_list(
    vlm_results: Iterable[Iterable[Mapping[str, Any]]],
) -> list[list[dict[str, Any]]]:
    """将 VLM 结果投影为允许进入 Analyze 的字段，丢弃未采用的外部属性。"""
    pages = [
        [
            {field_name: deepcopy(value) for field_name, value in dict(block).items() if field_name in VLM_MODEL_LIST_FIELDS}
            for block in page_blocks
        ]
        for page_blocks in vlm_results
    ]
    for page in pages:
        for block in page:
            content = block.get("content")
            if block.get("type") == BlockType.EQUATION and isinstance(content, str):
                block["content"] = move_text_scripts_to_math(recover_repeated_array(content) or content)
    return pages


def _normalize_xhigh_vlm_blocks(model_list: list[list[dict[str, Any]]]) -> None:
    """归一化 xhigh VLM 的视觉注释类型。"""
    for page_model_list in model_list:
        for block in page_model_list:
            normalized_type = VLM_VISUAL_ANNOTATION_TYPE_MAP.get(block.get("type"))
            if normalized_type is not None:
                block["type"] = normalized_type
