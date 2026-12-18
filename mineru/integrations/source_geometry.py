"""将矫正空间中的归一化版面映射回原始页图，仅供原文截图和预览使用。"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ..types import BBox, BlockBase, PageInfo

__all__ = ["SOURCE_TRANSFORMS", "remap_source_transforms", "source_page"]

# 页号为原文零基页码，矩阵作用于显示方向的归一化坐标，不重复应用 PDF 的 /Rotate。
SOURCE_TRANSFORMS = "mineru_source_transforms"


def remap_source_transforms(transforms: Mapping[str, Any], page_index_map: list[int] | None) -> dict[str, Any]:
    """与文档的选页映射同步迁移稀疏的逆变换，拒绝越界或负页码。"""
    if not isinstance(transforms, dict):
        raise ValueError("Invalid source transforms")
    if not page_index_map:
        return dict(transforms)
    result = {}
    for key, matrix in transforms.items():
        index = int(key)
        if not 0 <= index < len(page_index_map):
            raise ValueError(f"Invalid source transform page {key}")
        result[str(page_index_map[index])] = matrix
    return result


def _source_bbox(bbox: BBox, matrix: list[list[float]]) -> BBox | None:
    """投影四个角点后取裁到原页的外接框，白边或无效投影不提供定位。"""
    (a, b, c), (d, e, f), (g, h, i) = matrix
    left, top, right, bottom = 1.0, 1.0, 0.0, 0.0
    for x in (bbox[0], bbox[2]):
        for y in (bbox[1], bbox[3]):
            z = g * x + h * y + i
            if z <= 1e-6:
                return None
            u, v = (a * x + b * y + c) / z, (d * x + e * y + f) / z
            if not math.isfinite(u) or not math.isfinite(v):
                return None
            left, top = min(left, u), min(top, v)
            right, bottom = max(right, u), max(bottom, v)
    left, top = max(0.0, left), max(0.0, top)
    right, bottom = min(1.0, right), min(1.0, bottom)
    return (left, top, right, bottom) if left < right and top < bottom else None


def source_page(page: PageInfo, extensions: Mapping[str, Any]) -> PageInfo:
    """只为有变换的页构造原文视图，正文父块、子块和 HTML 来源使用同一坐标。"""
    transforms = extensions.get(SOURCE_TRANSFORMS, {})
    if not isinstance(transforms, dict):
        raise ValueError("Invalid source transforms")
    matrix = transforms.get(str(page.page_idx))
    if matrix is None:
        return page

    def project(block: BlockBase) -> None:
        """先转换子块，保证写入父框时视觉主体的坐标已经同步。"""
        content = getattr(block, "content", None)
        if isinstance(content, list):
            for child in content:
                if isinstance(child, BlockBase):
                    project(child)
        if block.bbox is not None:
            block.bbox = _source_bbox(block.bbox, matrix)

    view = page.model_copy(deep=True)
    for block in view.blocks:
        project(block)
    return view
