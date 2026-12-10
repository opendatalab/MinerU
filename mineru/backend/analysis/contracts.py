# Copyright (c) Opendatalab. All rights reserved.
"""文档分析分支汇合前使用的内部结果契约。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

AnalyzeEffort: TypeAlias = Literal["flash", "medium", "high", "xhigh"]
# 请求阶段允许自动分类或逐页自动路由，分析结果中的模式收敛为 txt、ocr 或 mixed。
ParseMode: TypeAlias = Literal["auto", "txt", "ocr", "page_auto"]
ResolvedParseMode: TypeAlias = Literal["txt", "ocr", "mixed"]
OfficeSuffix: TypeAlias = Literal["doc", "docx", "ppt", "pptx", "xls", "xlsx", "rtf", "odt", "ods", "odp"]


@dataclass(slots=True)
class AnalysisResult:
    """封装 model-list 及分析分支最终采用的元数据和计时结果。"""

    model_list: list[list[dict[str, Any]]]
    effort: AnalyzeEffort
    parse_mode: ResolvedParseMode
    elapsed: float
    layout_geometry: dict[str, Any] | None = None
    routing_rule_version: str | None = None
    page_parse_modes: list[dict[str, Any]] | None = None
