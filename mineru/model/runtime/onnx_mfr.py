# Copyright (c) Opendatalab. All rights reserved.
"""仅为选定的 GPU 按需派生 Plus-M 半精度图。"""

from __future__ import annotations

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from filelock import FileLock
from loguru import logger

from ...config import get_config
from .._mfr_templates import GraphTemplate, digest
from .._release import installed_onnx_sha

if TYPE_CHECKING:
    import onnxruntime as ort

    from ..mfr.onnx_gpu_decoder import FP16Decoder
    from ..mfr.plus_m_lite import LiteVocabulary
    from .device_types import OnnxSelection
    from .onnx import DirectMLSession, WebGPUSession

__all__ = ["try_create_fp16_encoder", "try_create_gpu_decoder"]


def _prepare_fp16_graph(source: Path) -> Path | None:
    """仅从已知 FP32 权重派生，校验通过后再原子发布到独立的版本缓存。"""
    name = source.with_suffix(".fp16.onnx").name
    template = GraphTemplate.load(name)
    # 未登记的输入按实际内容识别，未知图不能创建或命中官方模型缓存。
    installed_sha = installed_onnx_sha(source)
    if (installed_sha or digest(source)) != template.source_sha:
        return None
    key = f"plus-m-v2-{template.source_sha[:16]}-{template.target_sha[:16]}"
    folder = Path(get_config().model.base_dir).expanduser() / ".derived" / "mfr" / key
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / name
    with FileLock(str(folder / "build.lock"), timeout=180):
        # 版本目录已绑定源和目标摘要，命中发布模型时无需再通读两份权重。
        if target.is_file() and target.stat().st_size == template.target_size:
            return target
        if installed_sha is not None and digest(source) != template.source_sha:
            return None
        with TemporaryDirectory(dir=folder) as temp:
            candidate = Path(temp) / name
            template.write(source, candidate)
            candidate.replace(target)
    return target


def _prepare_fp16_encoder(encoder: Path) -> Path | None:
    """派生已验证的半精度编码器。"""
    return _prepare_fp16_graph(encoder)


def try_create_gpu_decoder(
    decoder_path: str, selection: OnnxSelection, *, lite: LiteVocabulary | None = None
) -> FP16Decoder | None:
    """只在选中的 NVIDIA 适配器上派生定长图，其他设备及初始化失败时使用 CPU 分段解码。"""
    from .webgpu import WebGPUDevice
    from .windows_gpu import GpuAdapter

    adapter = selection.adapter
    if selection.device != "gpu" or adapter is None or adapter.vendor_id != 0x10DE:
        return None
    if isinstance(adapter, WebGPUDevice):
        # Linux 上仅凭 EP 注册信息无法确认 Dawn 实际选卡。
        if selection.backend != "webgpu" or (sys.platform == "linux" and adapter.vulkan_device is None):
            return None
    elif selection.backend != "dml" or not isinstance(adapter, GpuAdapter):
        return None

    try:
        from ..mfr.onnx_gpu_decoder import FP16Decoder

        if lite:
            return FP16Decoder(Path(decoder_path).with_suffix(".fp16.onnx"), adapter, spacing=lite.spacing_patterns())
        path = _prepare_fp16_graph(Path(decoder_path))
        return FP16Decoder(path, adapter) if path is not None else None
    except Exception as error:
        logger.warning("Formula GPU decoder unavailable, using CPU FP32 decoder: {}", error)
        return None


def try_create_fp16_encoder(
    encoder_path: str, selection: OnnxSelection, intra_op_num_threads: int, *, lite: bool = False
) -> tuple[DirectMLSession | WebGPUSession, ort.InferenceSession] | None:
    """只在已选 GPU 上尝试半精度编码，避免通用会话自动把半精度图交给 CPU。"""
    from .webgpu import WebGPUDevice
    from .windows_gpu import GpuAdapter

    if selection.device != "gpu" or not (
        (selection.backend == "dml" and isinstance(selection.adapter, GpuAdapter))
        or (selection.backend == "webgpu" and isinstance(selection.adapter, WebGPUDevice))
    ):
        return None

    from .onnx import create_ort_session
    from .onnx_device import confirm_gpu_session

    try:
        path = Path(encoder_path).with_suffix(".fp16.onnx") if lite else _prepare_fp16_encoder(Path(encoder_path))
        if path is None:
            return None
        from ..mfr.onnx_graph import build_cross_kv_cast

        promote = create_ort_session(build_cross_kv_cast(), intra_op_num_threads=1, inter_op_num_threads=1)
        encoder = create_ort_session(
            str(path), adapter=selection.adapter, model_kind="mfr", intra_op_num_threads=intra_op_num_threads
        )
    except Exception as error:
        logger.warning("Formula FP16 encoder preparation failed, retrying FP32: {}", error)
        return None
    confirm_gpu_session(selection)
    return encoder, promote
