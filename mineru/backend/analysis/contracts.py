# Copyright (c) Opendatalab. All rights reserved.
"""文档分析分支汇合前使用的内部结果契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

from ...types import BBox

AnalyzeEffort: TypeAlias = Literal["flash", "medium", "high", "xhigh"]
# 请求阶段允许自动分类，分析结果中的模式必须已经收敛为 txt 或 ocr。
ParseMode: TypeAlias = Literal["auto", "txt", "ocr"]
ResolvedParseMode: TypeAlias = Literal["txt", "ocr"]
OfficeSuffix: TypeAlias = Literal["doc", "docx", "ppt", "pptx", "xls", "xlsx", "rtf", "odt", "ods", "odp"]


@dataclass(frozen=True, slots=True)
class InlineImageGroup:
    """从组行到图注归组之间保留的定位依据，偏移量按非空白字符计。"""

    text: str
    offsets: tuple[int, ...]
    image_boxes: tuple[BBox, ...]


@dataclass(slots=True)
class AnalysisResult:
    """封装 model-list 及分析分支最终采用的元数据和计时结果。"""

    model_list: list[list[dict[str, Any]]]
    effort: AnalyzeEffort
    parse_mode: ResolvedParseMode
    elapsed: float
    layout_geometry: dict[str, Any] | None = None
    inline_images: dict[tuple[int, int], InlineImageGroup] = field(default_factory=dict)
    source_transforms: dict[str, list[list[float]]] = field(default_factory=dict)
