# Copyright (c) Opendatalab. All rights reserved.
"""加载本地 Plus-M 轻量包，统一校验两种后端的词表和模型文件。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .._mfr_templates import digest

if TYPE_CHECKING:
    from .pp_formulanet.predict_formula import FormulaRecognizer
    from .pp_formulanet_plus_m_onnx import PPFormulaNetPlusMONNX

__all__ = ["DRAFT_FILE", "DRAFT_ONNX", "LiteVocabulary", "load_plus_m_lite", "validate_draft", "validate_original_ids"]

_CONFIG = "PP-FormulaNet_plus-M_inference.json"
_MAPPING = "original_ids.npy"
DRAFT_FILE = "plus_m_draft.safetensors"
DRAFT_ONNX = "decoder.draft.onnx"
# 第四轮四步头和训练时的主模型清单，避免把其他词表或训练轮次的权重装进同一个包。
_DRAFT_SHA = "10999d4642e9fd36bbfd0e285b82f52c54085a94533fa8f6f5164cc1c7f1be4c"
_TEACHER_SHA = "0e6e4d9211889887ddc024b04a2bd2e194b9edb49c0681cde7307ba9d26671a4"
# 对原 ID 的小端 int32 序列做校验，避免同样行数但选词不同的映射混用。
_IDS_SHA = "21593334f8a399471bbf2b7c07b8d90e41746d7be5e67bca911a8b1b44ad1bf3"
# 两张解码图共用该数据文件。清单误删映射时也不能把紧凑 ID 当成原 ID。
_DECODER_SHA = "fbc52fde10d96cb3382d8a9e57f876d6e053a9c2422e5049ffd8d5822280aee8"
_FILES = {
    "torch": {_CONFIG, "PP-FormulaNet_plus-M.safetensors"},
    "onnx": {_CONFIG, "encoder.onnx", "encoder.fp16.onnx", "encoder.data", "decoder.onnx", "decoder.fp16.onnx", "decoder.data"},
}
_DRAFT_FILES = (_FILES["onnx"] - {"decoder.onnx", "decoder.fp16.onnx"}) | {
    _MAPPING,
    DRAFT_ONNX,
    "decoder.draft.k4.onnx",
    "decoder.draft.fp16.onnx",
    "decoder.dml.draft.onnx",
    "draft.data",
}


@dataclass(frozen=True)
class LiteVocabulary:
    """轻量包的反查表，完整词表对照包无需转换。"""

    original_ids: np.ndarray | None

    def spacing_patterns(self) -> np.ndarray | None:
        """额外检查只匹配连续 128 次的 quad 间距命令，允许窗口从任一 token 开始。"""
        if self.original_ids is None:
            return None
        # 4.5 原分词器的反斜杠与 quad，紧凑图使用对应的局部编号。
        pair = np.searchsorted(self.original_ids, [82, 2189]).astype(np.int64)
        return np.tile([pair, pair[::-1]], (1, 128))


def validate_original_ids(ids: np.ndarray) -> None:
    """导出、加载都使用同一份已验证的 25,600 行映射，特殊 ID 0 到 22 保持原位。"""
    if ids.shape != (25600,) or ids.dtype != np.dtype("<i4") or hashlib.sha256(ids).hexdigest() != _IDS_SHA:
        raise ValueError("Unexpected Plus-M Lite vocabulary mapping")


def validate_draft(checks: dict[str, str]) -> None:
    """按教师模型导出时的顺序重建摘要，校验草稿头、主模型、分词器和反查表的配对。"""
    teacher = {name: sha for name, sha in checks.items() if name != DRAFT_FILE}
    signature = hashlib.sha256(json.dumps(teacher, indent=2, sort_keys=True).encode()).hexdigest()
    if checks.get(DRAFT_FILE) != _DRAFT_SHA or signature != _TEACHER_SHA:
        raise ValueError("Unexpected Plus-M Lite draft head or teacher")


def load_plus_m_lite(root: str, backend: str, device: str | None = None) -> FormulaRecognizer | PPFormulaNetPlusMONNX:
    """逐一核对同一导出包的图、共享权重和词表，缺失时不混用原版文件。"""
    if backend not in _FILES:
        raise ValueError(f"Unknown Plus-M backend: {backend}")
    folder = Path(root).expanduser() / backend
    checks = json.loads((folder / "sha256.json").read_bytes())
    optional = {_MAPPING, DRAFT_FILE} if backend == "torch" else {_MAPPING}
    draft = backend == "onnx" and isinstance(checks, dict) and checks.keys() == _DRAFT_FILES
    if not isinstance(checks, dict) or (not draft and checks.keys() - optional != _FILES[backend]):
        raise ValueError(f"Invalid Plus-M Lite manifest: {folder}")
    if DRAFT_FILE in checks:
        validate_draft(checks)
    for name, checksum in checks.items():
        if digest(folder / name) != checksum:
            raise ValueError(f"Unexpected Plus-M Lite checksum: {folder / name}")
    ids = None
    if _MAPPING in checks:
        ids = np.load(folder / _MAPPING, allow_pickle=False)
        validate_original_ids(ids)
        ids.flags.writeable = False
    if backend == "onnx" and (checks["decoder.data"] == _DECODER_SHA) != (ids is not None):
        raise ValueError("Plus-M Lite decoder and vocabulary mapping do not match")
    lite = LiteVocabulary(ids)
    if backend == "torch":
        from .pp_formulanet.predict_formula import FormulaRecognizer

        return FormulaRecognizer(str(folder), device or "cpu", lite=lite, use_draft=DRAFT_FILE in checks)

    from .pp_formulanet_plus_m_onnx import PPFormulaNetPlusMONNX

    return PPFormulaNetPlusMONNX(
        str(folder / "encoder.onnx"),
        str(folder / _CONFIG),
        device=device,
        decoder_path=str(folder / (DRAFT_ONNX if draft else "decoder.onnx")),
        lite=lite,
        draft=draft,
    )
