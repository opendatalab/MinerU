# Copyright (c) Opendatalab. All rights reserved.
"""Torch 与 ONNX 共用的 OCR 资源，导入不加载推理框架。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..download import ModelPath, ModelRepo

PPOCRV6_DICT_PATH = Path(__file__).with_name("data") / "ppocrv6_dict.txt"


def ocr_detector(repo: ModelRepo, lang: str, *, table: bool = False) -> ModelPath:
    """表格方向与表内检测统一使用 Small，印章使用专用权重，正文使用 Tiny。"""
    if lang == "seal":
        return repo.seal_det
    return repo.table_det if table else repo.ocr_det


__all__ = ["PPOCRV6_DICT_PATH", "ocr_detector"]
