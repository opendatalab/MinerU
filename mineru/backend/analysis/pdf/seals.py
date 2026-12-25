# Copyright (c) Opendatalab. All rights reserved.
"""印章与表格重叠时，两种识别输入共用的颜色和区域判断。"""

from __future__ import annotations

from typing import Any

import numpy as np
from docvortex.geometry import calculate_overlap_area_2_minbox_area_ratio, normalize_to_int_bbox

from ....types import BlockType
from .model_inputs import _bbox_to_pixel_bbox


def _red_excess(rgb: np.ndarray) -> np.ndarray:
    """有符号计算红色相对另外两个通道的优势，避免浅灰扫描底色触发。"""
    return rgb[..., 0].astype(np.int16) - np.maximum(rgb[..., 1], rgb[..., 2])


def is_red_seal(rgb: np.ndarray) -> bool:
    """整章至少有 3% 的像素明显偏红才尝试分离印色。"""
    return bool(np.mean(_red_excess(rgb) >= 48) >= 0.03)


def table_seal_masks(blocks: list[dict[str, Any]], rgb: np.ndarray) -> dict[tuple[int, int, int, int], np.ndarray]:
    """为尚待识别的表格生成局部去红掩码，原页、印章和插图始终从原图取像。"""
    if not any(b.get("sub_type") == "seal" for b in blocks) or rgb.ndim != 3 or rgb.shape[2] != 3:
        return {}

    size = (rgb.shape[1], rgb.shape[0])
    boxes = [
        (b, _bbox_to_pixel_bbox(b.get("bbox"), size)) for b in blocks if b.get("type") in (BlockType.TABLE, BlockType.IMAGE)
    ]
    pictures = [box for b, box in boxes if box and b.get("type") == BlockType.IMAGE and b.get("sub_type") != "seal"]
    stamps = []
    for seal, stamp in boxes:
        if not stamp or seal.get("type") != BlockType.IMAGE or seal.get("sub_type") != "seal":
            continue
        bounds = normalize_to_int_bbox(stamp, image_size=rgb.shape[:2])
        if not bounds or any(calculate_overlap_area_2_minbox_area_ratio(stamp, pic) > 0 for pic in pictures):
            continue
        left, top, right, bottom = bounds
        if is_red_seal(rgb[top:bottom, left:right]):
            stamps.append((stamp, bounds))
    if not stamps:
        return {}
    masks = {}
    for table, box in boxes:
        if not box or table.get("type") != BlockType.TABLE or table.get("content"):
            continue
        crop = normalize_to_int_bbox(box, image_size=rgb.shape[:2])
        if crop is None:
            continue
        x0, y0, x1, y1 = crop
        regions = [bounds for stamp, bounds in stamps if calculate_overlap_area_2_minbox_area_ratio(stamp, box) > 0]
        if not regions:
            continue

        table_rgb = rgb[y0:y1, x0:x1]
        excess = _red_excess(table_rgb)
        other_red = excess >= 48
        inside = np.zeros_like(other_red)
        for sx, sy, ex, ey in regions:
            left, top = max(0, sx - x0), max(0, sy - y0)
            right, bottom = min(x1, ex) - x0, min(y1, ey) - y0
            inside[top:bottom, left:right] = True
            # 仅在判断是否还有红字时容忍章框定位偏差，去红区域本身不外扩。
            pad = round(max(right - left, bottom - top) * 0.05)
            other_red[max(0, top - pad) : bottom + pad, max(0, left - pad) : right + pad] = False
        if other_red.any():
            continue
        # 只淡去白纸上的浅红印色，保留压在深色字和格线上的笔画及饱和红色。
        red, green, blue = np.moveaxis(table_rgb, 2, 0)
        mask = inside & (excess > 0) & (red >= 224) & (np.minimum(green, blue) >= 96)
        if mask.any():
            masks[crop] = mask
    return masks
