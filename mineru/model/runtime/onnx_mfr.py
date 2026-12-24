# Copyright (c) Opendatalab. All rights reserved.
"""按所选适配器加载发布包中的 Plus-M 编码图和验证图。"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import ZipFile

from loguru import logger

if TYPE_CHECKING:
    import onnxruntime as ort

    from ..mfr.onnx_gpu_decoder import FP16BlockDecoder
    from ..mfr.plus_m_lite import LiteVocabulary
    from .device_types import OnnxSelection
    from .onnx import DirectMLSession, WebGPUSession

__all__ = [
    "GRAPH_ARCHIVE",
    "draft_cpu_path",
    "draft_cpu_options",
    "draft_cpu_threads",
    "preferred_draft_device",
    "read_draft_graph",
    "try_create_fp16_encoder",
    "try_create_gpu_decoder",
]

GRAPH_ARCHIVE = "graphs.zip"


def read_draft_graph(source: str | bytes, options: ort.SessionOptions) -> bytes:
    """从 graphs.zip/图名 读取选中的图，ORT 直接打开同级权重。内存上传图原样传递。"""
    if isinstance(source, bytes):
        return source
    path = Path(source)
    archive = path.parent
    if archive.name != GRAPH_ARCHIVE:
        raise ValueError(f"Expected a graph in {GRAPH_ARCHIVE}: {source}")
    options.add_session_config_entry("session.model_external_initializers_file_folder_path", str(archive.parent.absolute()))
    with ZipFile(archive) as graphs:
        return graphs.read(path.name)


def preferred_draft_device(selection: OnnxSelection) -> OnnxSelection:
    """仅对 Windows NVIDIA 的公式草稿包优先同一张卡的 WebGPU，不改全局选型。"""
    from .device_types import OnnxSelection
    from .webgpu import windows_webgpu_device
    from .windows_gpu import GpuAdapter

    adapter = selection.adapter
    if (
        sys.platform == "win32"
        and selection.device == "gpu"
        and selection.backend == "dml"
        and selection.reason != "explicit_backend"
        and isinstance(adapter, GpuAdapter)
        and adapter.vendor_id == 0x10DE
    ):
        try:
            return OnnxSelection("gpu", windows_webgpu_device(adapter), selection.reason, "webgpu")
        except Exception as error:
            logger.warning("Formula WebGPU adapter unavailable, keeping DirectML: {}", error)
    return selection


def draft_cpu_path(path: str, selection: OnnxSelection) -> str:
    """AMD 的两种编码后端共用四步验证图，其他设备默认用两步图。"""
    if selection.device == "gpu" and selection.adapter is not None and selection.adapter.vendor_id == 0x1002:
        return str(Path(path).with_name("decoder.draft.k4.onnx"))
    return path


def draft_cpu_threads(configured: int) -> int:
    """草稿的 CPU 推理会话最多用四线程，用户的更小限制和进程配额仍然有效。"""
    from .cpu_threads import effective_cpu_count
    from .onnx import get_op_num_threads

    requested = configured if configured > 0 else get_op_num_threads("MINERU_INTRA_OP_NUM_THREADS")
    return min(4, effective_cpu_count(), requested if requested > 0 else 4)


def draft_cpu_options() -> ort.SessionOptions:
    """会话在最后一次 Run 返回时停止自旋，避免空闲线程占用 CPU。"""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.force_spinning_stop", "1")
    return options


def try_create_gpu_decoder(decoder_path: str, selection: OnnxSelection, *, lite: LiteVocabulary) -> FP16BlockDecoder | None:
    """仅为绑定到具体 NVIDIA 适配器的会话加载定长解码图，失败由调用方决定是否重试。"""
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
        from ..mfr.onnx_gpu_decoder import FP16BlockDecoder

        name = "decoder.dml.draft.onnx" if selection.backend == "dml" else "decoder.draft.fp16.onnx"
        decoder = FP16BlockDecoder(Path(decoder_path).with_name(name), adapter, spacing=lite.spacing_patterns())
        logger.info("Formula R4 GPU decoder: graph={}, gpu={}", name, adapter)
        return decoder
    except Exception as error:
        logger.warning("Formula {} decoder initialization failed on {}: {}", selection.backend, adapter, error)
        return None


def try_create_fp16_encoder(
    encoder_path: str, selection: OnnxSelection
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
        path = Path(encoder_path).with_suffix(".fp16.onnx")
        from ..mfr.onnx_graph import build_cross_kv_cast

        promote = create_ort_session(build_cross_kv_cast(), intra_op_num_threads=1, inter_op_num_threads=1)
        import onnxruntime as ort

        options = ort.SessionOptions()
        encoder = create_ort_session(
            read_draft_graph(str(path), options),
            adapter=selection.adapter,
            model_kind="mfr",
            intra_op_num_threads=1,
            inter_op_num_threads=1,
            sess_options=options,
        )
    except Exception as error:
        logger.warning("Formula {} FP16 encoder initialization failed on {}: {}", selection.backend, selection.adapter, error)
        return None
    confirm_gpu_session(selection)
    return encoder, promote
