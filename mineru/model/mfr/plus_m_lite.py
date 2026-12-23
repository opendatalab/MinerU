# Copyright (c) Opendatalab. All rights reserved.
"""加载本地 Plus-M 轻量包，统一校验两种后端的词表和模型文件。"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import ZipFile

import numpy as np

from .._release import digest
from ..runtime.onnx_mfr import GRAPH_ARCHIVE

if TYPE_CHECKING:
    from .pp_formulanet.predict_formula import FormulaRecognizer
    from .pp_formulanet_plus_m_onnx import PPFormulaNetPlusMONNX

__all__ = [
    "DRAFT_FILE",
    "DRAFT_ONNX",
    "LiteVocabulary",
    "GRAPH_MEMBERS",
    "load_plus_m_lite",
    "validate_original_ids",
]

_CONFIG = "PP-FormulaNet_plus-M_inference.json"
_MAPPING = "original_ids.npy"
DRAFT_FILE = "plus_m_draft.safetensors"
DRAFT_ONNX = "decoder.draft.onnx"
# 校验与当前模型配对的四步草稿头。
_DRAFT_SHA = "10999d4642e9fd36bbfd0e285b82f52c54085a94533fa8f6f5164cc1c7f1be4c"
# 对原 ID 的小端 int32 序列做校验，避免同样行数但选词不同的映射混用。
_IDS_SHA = "21593334f8a399471bbf2b7c07b8d90e41746d7be5e67bca911a8b1b44ad1bf3"
GRAPH_MEMBERS = {
    _CONFIG,
    _MAPPING,
    "encoder.onnx",
    "encoder.fp16.onnx",
    DRAFT_ONNX,
    "decoder.draft.k4.onnx",
    "decoder.draft.fp16.onnx",
    "decoder.dml.draft.onnx",
}


@dataclass(frozen=True)
class LiteVocabulary:
    """将轻量模型的输出编号还原到分词器词表。"""

    original_ids: np.ndarray

    def spacing_patterns(self) -> np.ndarray:
        """额外检查只匹配连续 128 次的 quad 间距命令，允许窗口从任一 token 开始。"""
        # 4.5 原分词器的反斜杠与 quad，紧凑图使用对应的局部编号。
        pair = np.searchsorted(self.original_ids, [82, 2189]).astype(np.int64)
        return np.tile([pair, pair[::-1]], (1, 128))


def validate_original_ids(ids: np.ndarray) -> None:
    """加载时校验固定的 25,600 行映射，特殊 ID 0 到 22 保持原位。"""
    if ids.shape != (25600,) or ids.dtype != np.dtype("<i4") or hashlib.sha256(ids).hexdigest() != _IDS_SHA:
        raise ValueError("Unexpected Plus-M Lite vocabulary mapping")


def load_plus_m_lite(folder: Path, backend: str, device: str | None = None) -> FormulaRecognizer | PPFormulaNetPlusMONNX:
    """从发布目录加载 Plus-M Lite 及配套的草稿解码器。"""
    if backend == "onnx":
        archive = folder / GRAPH_ARCHIVE
        with ZipFile(archive) as graphs:
            names = graphs.namelist()
            if len(names) != len(GRAPH_MEMBERS) or set(names) != GRAPH_MEMBERS:
                raise ValueError(f"Invalid Plus-M R4 graph archive: {archive}")
            ids = np.load(BytesIO(graphs.read(_MAPPING)), allow_pickle=False)
            config = graphs.read(_CONFIG)
    elif backend == "torch":
        ids = np.load(folder / _MAPPING, allow_pickle=False)
    else:
        raise ValueError(f"Unknown Plus-M backend: {backend}")
    validate_original_ids(ids)
    ids.flags.writeable = False
    if backend == "torch":
        if digest(folder / DRAFT_FILE) != _DRAFT_SHA:
            raise ValueError("Unexpected Plus-M R4 draft head")
        from .pp_formulanet.predict_formula import FormulaRecognizer

        return FormulaRecognizer(str(folder), device or "cpu", lite=LiteVocabulary(ids))
    from .pp_formulanet_plus_m_onnx import PPFormulaNetPlusMONNX

    return PPFormulaNetPlusMONNX(
        str(archive / "encoder.onnx"),
        config,
        decoder_path=str(archive / DRAFT_ONNX),
        lite=LiteVocabulary(ids),
    )
