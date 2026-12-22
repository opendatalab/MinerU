# Copyright (c) Opendatalab. All rights reserved.
"""用指定设备识别行间公式裁图，标准输出为按输入顺序排列的 JSON。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from mineru.model.mfr.plus_m_lite import load_plus_m_lite

if TYPE_CHECKING:
    from mineru.model.mfr.pp_formulanet_plus_m_onnx import PPFormulaNetPlusMONNX


def _onnx_model(folder: Path, backend: str) -> PPFormulaNetPlusMONNX:
    """显式选择 CPU、DirectML 或 WebGPU，不修改进程的自动选卡偏好。"""
    from mineru.model.runtime.device_state import model_device_scope
    from mineru.model.runtime.device_types import OnnxSelection, RuntimeDevice

    selection = OnnxSelection()
    if backend == "webgpu" and sys.platform == "linux":
        from mineru.model.runtime.webgpu import discover_webgpu_devices, select_webgpu_device

        adapter = select_webgpu_device(discover_webgpu_devices())
        if adapter is None:
            raise RuntimeError("No eligible Linux WebGPU device")
        selection = OnnxSelection("gpu", adapter, "explicit_backend", "webgpu")
        print(f"Adapter: {adapter}", file=sys.stderr)
    elif backend != "cpu":
        from mineru.model.runtime.webgpu import windows_webgpu_device
        from mineru.model.runtime.windows_gpu import discover_gpus, preferred_gpu

        gpu = preferred_gpu(discover_gpus())
        if gpu is None:
            raise RuntimeError("No Windows GPU available")
        adapter = windows_webgpu_device(gpu) if backend == "webgpu" else gpu
        selection = OnnxSelection("gpu", adapter, "explicit_backend", backend)
        print(f"Adapter: {gpu.name} ({gpu.luid})", file=sys.stderr)
    with model_device_scope(RuntimeDevice(selection)):
        return load_plus_m_lite(str(folder), "onnx")


def _check_onnx(model: PPFormulaNetPlusMONNX, backend: str) -> None:
    """区分预期的 CPU 分段解码和运行中意外发生的 GPU 回退。"""
    expected = {"cpu": "CPUExecutionProvider", "dml": "DmlExecutionProvider", "webgpu": "WebGpuExecutionProvider"}[backend]
    encoder = model.session.get_providers()[0]
    decoder = model._gpu_decoder.session if model._gpu_decoder is not None else model._decoder_session
    actual = decoder.get_providers()[0]
    adapter = model._selection.adapter
    selected = expected if adapter and adapter.vendor_id == 0x10DE else "CPUExecutionProvider"
    if encoder != expected or (backend != "cpu" and model._kv_cast is None) or actual != selected:
        raise RuntimeError(f"Unexpected {backend} execution providers: {encoder} / {actual}")
    print(f"Encoder: {encoder}, decoder: {actual}", file=sys.stderr)


def main() -> None:
    """走实际批量裁图入口，使用产品的批宽和原始 RGB 输入。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="含 onnx 或 torch 子目录的导出根目录")
    parser.add_argument(
        "--device",
        required=True,
        choices=("mps", "cuda", "torch-cpu", "dml", "webgpu", "cpu"),
        help="cpu 使用 ONNX，torch-cpu 使用 Torch FP32",
    )
    parser.add_argument("images", nargs="+", type=Path)
    args = parser.parse_args()
    use_onnx = args.device in {"dml", "webgpu", "cpu"}
    if use_onnx:
        model = _onnx_model(args.model_dir, args.device)
        _check_onnx(model, args.device)
    else:
        device = "cpu" if args.device == "torch-cpu" else args.device
        model = load_plus_m_lite(str(args.model_dir), "torch", device)
        param = next(model.net.parameters())
        if param.device.type != device:
            raise RuntimeError(f"Expected {device}, got {param.device}")
        print(f"Torch: {param.device}, {param.dtype}", file=sys.stderr)
    images, targets = [], []
    for path in args.images:
        with Image.open(path) as image:
            images.append(np.array(image.convert("RGB")))
            targets.append([{"label": "display_formula", "bbox": [0, 0, image.width, image.height]}])
    results = model.batch_predict(targets, images, batch_size=8 if use_onnx else 32)
    if use_onnx:
        _check_onnx(model, args.device)
    rows = [{"path": str(path), "latex": row[0]["latex"]} for path, row in zip(args.images, results, strict=True)]
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
