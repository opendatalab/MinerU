# Copyright (c) Opendatalab. All rights reserved.
"""Torch 与 ONNX 共用的 OCR 资源，导入不加载推理框架。"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..download import ModelPath, ModelRepo

PPOCRV6_DICT_PATH = Path(__file__).with_name("data") / "ppocrv6_dict.txt"


def ocr_detector(repo: ModelRepo, lang: str, *, table: bool = False, accelerated: bool = False) -> ModelPath:
    """CPU 正文使用 Tiny，GPU 正文与所有表格共用 Small 权重，印章始终使用专用权重。"""
    if lang == "seal":
        return repo.seal_det
    return repo.table_det if table or accelerated else repo.ocr_det


__all__ = ["PPOCRV6_DICT_PATH", "ocr_detector"]
