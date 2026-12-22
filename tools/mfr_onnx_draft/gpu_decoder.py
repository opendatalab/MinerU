"""在现有 FP16Decoder 上执行 ONNX 草稿图，一次同步只回读主模型 ID 与短候选。"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np


from mineru.model.mfr.onnx_gpu_decoder import FP16BlockDecoder
from mineru.model.mfr.onnx_draft import commit_block

if TYPE_CHECKING:
    from mineru.model.mfr.pp_formulanet_plus_m_onnx import PPFormulaNetPlusMONNX
    from mineru.model.runtime.device_types import OnnxSelection


def load_gpu_draft(model_dir: Path, graph: Path, selection: OnnxSelection) -> PPFormulaNetPlusMONNX:
    """为显式选中的 NVIDIA 设备创建独立实例，不更改模型注册表或运行中的共享模型。"""
    from mineru.model.mfr.plus_m_lite import load_plus_m_lite
    from mineru.model.runtime.device_state import model_device_scope
    from mineru.model.runtime.device_types import RuntimeDevice

    if selection.device != "gpu" or selection.adapter is None or selection.adapter.vendor_id != 0x10DE:
        raise ValueError("NVIDIA DML/WebGPU required")
    with model_device_scope(RuntimeDevice(selection)):
        net = load_plus_m_lite(str(model_dir), "onnx")
    if net._gpu_decoder is None or net._gpu_decoder._spacing is None:
        raise RuntimeError("NVIDIA Plus-M Lite decoder unavailable")
    if hashlib.sha256((graph.parent / "decoder.data").read_bytes()).hexdigest() != (
        "fbc52fde10d96cb3382d8a9e57f876d6e053a9c2422e5049ffd8d5822280aee8"
    ):
        raise ValueError("Wrong external decoder weights")
    net._gpu_decoder = FP16BlockDecoder(graph, selection.adapter, spacing=net._gpu_decoder._spacing)
    return net


def commit(
    ids: np.ndarray,
    cursor: np.ndarray,
    active: np.ndarray,
    inputs: np.ndarray,
    main: np.ndarray,
    proposals: np.ndarray,
    spacing: np.ndarray | None,
    *,
    synchronized: bool = False,
) -> None:
    """对照实验沿用正式图的按行提交逻辑。"""
    commit_block(
        ids,
        np.arange(len(active)),
        cursor,
        active,
        inputs[:, :1],
        inputs[:, 1:],
        main,
        proposals,
        spacing,
        synchronized=synchronized,
    )
