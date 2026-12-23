# Copyright (c) Opendatalab. All rights reserved.
"""ONNX Runtime CPU 会话与自动选择设备的表格会话。"""

import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Any

import onnxruntime as ort
from loguru import logger

from ...config import get_config
from .cpu_threads import effective_cpu_count
from .device_state import current_model_device, resolve_model_backend, resolve_model_device
from .device_types import OnnxSelection
from .onnx_device import OCR_DET_KINDS, confirm_gpu_session, metacommands_enabled
from .platform import is_apple_silicon_cpu, is_mac_environment
from .webgpu import (
    WEBGPU_PROVIDER,
    WebGPUDevice,
    attach_webgpu_provider,
    discover_webgpu_devices,
    execution_lock,
    select_webgpu_device,
    webgpu_session_scope,
    windows_webgpu_device,
)
from .windows_gpu import GpuAdapter


# 识别在不同设备上收益相反，仅对实测型号沿用检测的同卡 WebGPU 优先策略。
_WEBGPU_REC_DEVICES = {
    (0x1002, 0x1586),  # Radeon 8060S
    (0x10DE, 0x2489),  # RTX 3060 Ti
}


class _SerializedSession:
    """Serialize native calls independently of host inference-lock settings."""

    def __init__(self, session: ort.InferenceSession, lock: Any) -> None:
        self._session = session
        self._lock = lock

    def run(self, output_names: list[str] | None, input_feed: dict[str, Any], run_options: Any = None) -> list[Any]:
        with self._lock:
            return self._session.run(output_names, input_feed, run_options)

    @contextmanager
    def locked_session(self) -> Iterator[ort.InferenceSession]:
        """原生 I/O 绑定的多步调用必须与普通推理共用同一把执行锁。"""
        with self._lock:
            yield self._session

    def get_inputs(self) -> list[Any]:
        return self._session.get_inputs()

    def get_outputs(self) -> list[Any]:
        return self._session.get_outputs()

    def get_providers(self) -> list[str]:
        return self._session.get_providers()

    def get_provider_options(self) -> dict[str, dict[str, str]]:
        return self._session.get_provider_options()

    def end_profiling(self) -> str:
        with self._lock:
            return self._session.end_profiling()


class DirectMLSession(_SerializedSession):
    """混用 DML 和 WebGPU 时共享原生执行锁，允许公式解码嵌套进入上传会话。"""

    def __init__(self, session: ort.InferenceSession) -> None:
        super().__init__(session, execution_lock())


class WebGPUSession(_SerializedSession):
    """WebGPU sessions share one process-wide Dawn runtime and execution lock."""

    def __init__(self, session: ort.InferenceSession) -> None:
        super().__init__(session, execution_lock())


def _copy_session_options(source: ort.SessionOptions | None) -> ort.SessionOptions:
    """复制通用会话设置，隔离不同 EP 的插件绑定和固定维度约束。"""
    target = ort.SessionOptions()
    if source is not None:
        for name in (
            "intra_op_num_threads",
            "inter_op_num_threads",
            "enable_cpu_mem_arena",
            "enable_mem_pattern",
            "enable_mem_reuse",
            "enable_profiling",
            "profile_file_prefix",
            "execution_mode",
            "execution_order",
            "graph_optimization_level",
            "log_severity_level",
            "log_verbosity_level",
            "logid",
            "optimized_model_filepath",
            "use_deterministic_compute",
        ):
            setattr(target, name, getattr(source, name))
        # MPS 表格会话回退到 CPU 时也要保留算子线程的等待策略。
        key = "session.intra_op.allow_spinning"
        try:
            spinning = source.get_session_config_entry(key)
        except RuntimeError:
            pass
        else:
            target.add_session_config_entry(key, spinning)
    return target


def get_op_num_threads(env_name: str) -> int:
    """读取 ONNX 算子线程数，缺失或非法时返回负一。"""
    raw_value = os.getenv(env_name)
    if raw_value is None:
        return -1
    try:
        value = int(raw_value)
    except ValueError:
        return -1
    return value if value > 0 else -1


def configure_ort_threads(
    opts: ort.SessionOptions,
    *,
    intra_op_num_threads: int = 0,
    inter_op_num_threads: int = 0,
) -> None:
    """统一设置线程数：显式正数及已有会话配置优先，其次环境变量，最后回退为 4/1。"""
    for attr, configured, env_name, default in (
        ("intra_op_num_threads", intra_op_num_threads, "MINERU_INTRA_OP_NUM_THREADS", 4),
        ("inter_op_num_threads", inter_op_num_threads, "MINERU_INTER_OP_NUM_THREADS", 1),
    ):
        threads = configured if configured > 0 else getattr(opts, attr)
        if threads <= 0:
            threads = get_op_num_threads(env_name)
        setattr(opts, attr, threads if threads > 0 else default)


def ort_providers(device: str | None = None) -> list[tuple[str, dict[str, object]]]:
    """通用 ONNX 模型固定使用 CPU；表格工厂独立选择 CUDA provider。"""
    return [("CPUExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"})]


def create_ort_session(
    model_path: str | bytes,
    *,
    adapter: GpuAdapter | WebGPUDevice | None = None,
    model_kind: str = "",
    intra_op_num_threads: int = 0,
    inter_op_num_threads: int = 0,
    profile_prefix: str | None = None,
    sess_options: ort.SessionOptions | None = None,
) -> ort.InferenceSession | DirectMLSession | WebGPUSession:
    """Create an explicit CPU/DML/WebGPU session without selection or config writes."""
    opts = sess_options if sess_options is not None else ort.SessionOptions()
    opts.log_severity_level = 3
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    configure_ort_threads(opts, intra_op_num_threads=intra_op_num_threads, inter_op_num_threads=inter_op_num_threads)
    providers = ort_providers()
    if isinstance(adapter, GpuAdapter):
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DmlExecutionProvider is unavailable")
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if model_kind == "lynxtsr_splitter":
            # LynxTSR 每次只传一张画布。固定原图 canvas 的批量维度，便于 DirectML 融合切分网络。
            opts.add_free_dimension_override_by_name("DynamicDimension.0", 1)
        options: dict[str, object] = {"device_id": adapter.index}
        enabled = metacommands_enabled(adapter.vendor, model_kind)
        if enabled is not None:
            options["disable_metacommands"] = "false" if enabled else "true"
        providers = [("DmlExecutionProvider", options), *providers]
    if profile_prefix is not None:
        opts.enable_profiling = True
        opts.profile_file_prefix = profile_prefix
    if isinstance(adapter, WebGPUDevice):
        with webgpu_session_scope(adapter):
            attach_webgpu_provider(opts, adapter)
            # Passing providers= here overrides (and removes) the plugin attached to opts.
            session = ort.InferenceSession(model_path, sess_options=opts)
            if not session.get_providers() or session.get_providers()[0] != WEBGPU_PROVIDER:
                raise RuntimeError("Requested WebGPU session fell back to CPU during initialization")
            session.disable_fallback()
            return WebGPUSession(session)
    if adapter is not None:
        with execution_lock():
            if sys.platform == "win32":
                # Windows ML 通过 ORT 默认日志报告 DML 设备号重复设置，单个会话的日志等级对此无效。
                ort.set_default_logger_severity(3)
            session = ort.InferenceSession(model_path, sess_options=opts, providers=providers)
            if session.get_providers()[0] != "DmlExecutionProvider":
                raise RuntimeError("Requested DML session fell back to CPU during initialization")
            session.disable_fallback()
            return DirectMLSession(session)
    return ort.InferenceSession(model_path, sess_options=opts, providers=providers)


def ort_session(
    model_path: str | bytes,
    device: str | None = None,
    intra_op_num_threads: int = 0,
    *,
    model_kind: str = "",
    selection: OnnxSelection | None = None,
    sess_options: ort.SessionOptions | None = None,
) -> ort.InferenceSession | DirectMLSession | WebGPUSession:
    """按模型和平台复用 ONNX 设备选型，未启用加速的模型直接使用 CPU。"""
    is_detector = model_kind in OCR_DET_KINDS
    eligible = is_detector or model_kind in {"layout", "ocr_rec", "mfr", "unet", "lynxtsr_splitter"}
    selection_threads = intra_op_num_threads
    if selection_threads <= 0 and sess_options is not None:
        selection_threads = sess_options.intra_op_num_threads
    route = OnnxSelection()
    if eligible:
        route = (
            selection
            or resolve_model_device(
                "onnx",
                intra_op_num_threads=selection_threads,
                inter_op_num_threads=sess_options.inter_op_num_threads if sess_options is not None else 0,
            ).selection
        )
        assert isinstance(route, OnnxSelection)
    adapter = route.adapter if route.device == "gpu" else None
    started = time.perf_counter()
    session = None
    if sys.platform == "win32" and isinstance(adapter, GpuAdapter) and (
        is_detector or (model_kind == "ocr_rec" and (adapter.vendor_id, adapter.device_id) in _WEBGPU_REC_DEVICES)
    ):
        try:
            webgpu = windows_webgpu_device(adapter)
            session = create_ort_session(
                model_path,
                adapter=webgpu,
                model_kind=model_kind,
                intra_op_num_threads=intra_op_num_threads,
                sess_options=_copy_session_options(sess_options),
            )
            adapter = webgpu
        except Exception as error:
            logger.warning("ONNX {} WebGPU initialization failed; retrying DirectML: {}", model_kind, error)
    if session is None:
        isolate_options = isinstance(adapter, WebGPUDevice) or (
            isinstance(adapter, GpuAdapter) and model_kind == "lynxtsr_splitter"
        )
        fallback_opts = _copy_session_options(sess_options) if isolate_options else sess_options
        try:
            session = create_ort_session(
                model_path,
                adapter=adapter,
                model_kind=model_kind,
                intra_op_num_threads=intra_op_num_threads,
                sess_options=sess_options,
            )
        except Exception as error:
            if adapter is None:
                raise
            logger.warning("ONNX {} {} initialization failed; using CPU: {}", model_kind, route.backend, error)
            session = create_ort_session(model_path, intra_op_num_threads=intra_op_num_threads, sess_options=fallback_opts)
            adapter = None
    if adapter is not None:
        confirm_gpu_session(route)
    logger.info(
        "ONNX session ready: kind={}, providers={}, gpu={}, metacommands={}, init_s={:.3f}",
        model_kind,
        session.get_providers(),
        adapter,
        metacommands_enabled(adapter.vendor, model_kind) if isinstance(adapter, GpuAdapter) else None,
        time.perf_counter() - started,
    )
    return session


@cache
def _preload_table_cuda() -> None:
    """由 ORT 查找 CUDA 和 cuDNN 动态库，纯 ONNX 进程无需预先导入 Torch。"""
    ort.preload_dlls()


def _cuda_table_session(model_path: str, opts: ort.SessionOptions) -> ort.InferenceSession:
    """三个表格结构模型共用 CUDA 配置，关闭 TF32 以减少单元格边界变化。"""
    _preload_table_cuda()
    current = current_model_device()
    # 使用当前模型的逻辑卡号，进程仅暴露单卡或未指定编号时沿用 0。
    device = current.model_device if current is not None else ""
    options = {
        "device_id": int(device.removeprefix("cuda:")) if device.startswith("cuda:") else 0,
        "use_tf32": 0,
        "cudnn_conv_algo_search": "HEURISTIC",
        "do_copy_in_default_stream": True,
        "arena_extend_strategy": "kSameAsRequested",
    }
    return ort.InferenceSession(model_path, sess_options=opts, providers=[("CUDAExecutionProvider", options), *ort_providers()])


def _uses_apple_mps() -> bool:
    """仅在当前模型实际使用 Apple Silicon 的 MPS 时启用表格优化。"""
    current = current_model_device()
    return (
        current is not None
        and current.model_device.partition(":")[0] == "mps"
        and is_mac_environment()
        and is_apple_silicon_cpu()
    )


def _apply_mps_table_defaults(opts: ort.SessionOptions) -> None:
    """MPS 负责 OCR 时增加两个结构模型的 CPU 线程，等待任务时让出 CPU。"""
    if opts.intra_op_num_threads > 0 or get_op_num_threads("MINERU_INTRA_OP_NUM_THREADS") > 0:
        return
    if effective_cpu_count() < 12:
        return
    opts.intra_op_num_threads = 8
    # ORT 读取未设置的键时抛出 RuntimeError，保留调用方显式指定的等待方式。
    key = "session.intra_op.allow_spinning"
    try:
        opts.get_session_config_entry(key)
    except RuntimeError:
        opts.add_session_config_entry(key, "0")


def table_ort_session(
    model_path: str,
    *,
    sess_options: ort.SessionOptions | None = None,
    small_backend: str | None = None,
    model_kind: str = "",
) -> ort.InferenceSession | DirectMLSession | WebGPUSession:
    """表格结构优先使用 CUDA，MPS 下的 UNet 和切分模型可独立使用 WebGPU。"""
    device = os.getenv("MINERU_TABLE_DEVICE", "auto").strip().lower()
    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError("MINERU_TABLE_DEVICE must be 'auto', 'cpu' or 'cuda'")
    opts = sess_options if sess_options is not None else ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    onnx_backend = resolve_model_backend(small_backend) == "onnx"
    eligible = model_kind in {"unet", "lynxtsr_splitter"}
    mps_table = eligible and not onnx_backend and _uses_apple_mps()
    if mps_table:
        _apply_mps_table_defaults(opts)
    configure_ort_threads(opts)
    profile_dir = os.getenv("MINERU_ONNX_PROFILE_DIR")
    if profile_dir:
        Path(profile_dir).mkdir(parents=True, exist_ok=True)
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(profile_dir) / f"{Path(model_path).stem}-{os.getpid()}")
    allow_adapter = onnx_backend and eligible
    if onnx_backend and get_config().model.onnx_device == "cpu":
        device = "cpu"
    started = time.perf_counter()
    session = None
    if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
        try:
            session = _cuda_table_session(model_path, opts)
        except Exception as error:
            logger.warning("Table CUDA initialization failed; using default fallback: {}: {}", model_path, error)
        else:
            # 驱动或动态库不可用时 ORT 可能静默回退，只有切分和 UNet 还可尝试 DML/WebGPU。
            actual = session.get_providers()
            if not actual or actual[0] != "CUDAExecutionProvider":
                logger.warning("Table requested CUDA but actual providers are {}: {}", actual, model_path)
                if allow_adapter:
                    session = None
    elif device == "cuda":
        logger.warning("Table CUDA unavailable; using default fallback: {}", model_path)
    if session is None:
        if allow_adapter:
            return ort_session(model_path, model_kind=model_kind, sess_options=opts)
        if mps_table and device == "auto":
            try:
                adapter = select_webgpu_device(discover_webgpu_devices())
                if adapter is None:
                    raise RuntimeError("No WebGPU device available")
            except Exception as error:
                logger.warning("Table {} WebGPU discovery failed; using CPU: {}", model_kind, error)
            else:
                # 只为当前表格模型指定 EP，不触发全局 ONNX 选型或写入设备偏好。
                route = OnnxSelection("gpu", adapter, "mps_table", "webgpu")
                return ort_session(model_path, model_kind=model_kind, selection=route, sess_options=opts)
        session = create_ort_session(model_path, adapter=None, model_kind=model_kind, sess_options=opts)
    logger.info(
        "Table ONNX ready: model={}, requested={}, providers={}, init_s={:.3f}, pid={}",
        Path(model_path).name,
        device,
        session.get_providers(),
        time.perf_counter() - started,
        os.getpid(),
    )
    return session


__all__ = [
    "DirectMLSession",
    "WebGPUSession",
    "configure_ort_threads",
    "create_ort_session",
    "get_op_num_threads",
    "ort_providers",
    "ort_session",
    "table_ort_session",
]
