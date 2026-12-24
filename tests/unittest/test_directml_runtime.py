"""Production DML presets, explicit calibration sessions, and serialization."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

from mineru.model.runtime import onnx_device
from mineru.config import get_config

import pytest

from mineru.model.runtime.gpu import classify_d3d12_gpu, with_gpu_classification
from mineru.model.runtime import onnx
from mineru.model.runtime.onnx_device import OnnxSelection
from mineru.model.runtime.windows_gpu import GpuAdapter


@pytest.mark.parametrize(
    ("kind", "use_dml"),
    [("lynxtsr_splitter", True), ("lynxtsr_splitter", False), ("unet", True), ("lynxtsr_head", False)],
)
def test_only_directml_lynxtsr_splitter_fixes_canvas_batch(monkeypatch: pytest.MonkeyPatch, kind: str, use_dml: bool) -> None:
    """只对 DirectML 切分网络的画布批量施加约束，其他模型及 CPU 保持动态。"""
    adapter = GpuAdapter(1, "luid", "gpu", 0x10DE, 1, 0) if use_dml else None
    opts = Mock(intra_op_num_threads=0, inter_op_num_threads=0)
    providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if use_dml else ["CPUExecutionProvider"]
    native = Mock(get_providers=lambda: providers)
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: providers)
    monkeypatch.setattr(onnx.ort, "InferenceSession", Mock(return_value=native))
    onnx.create_ort_session("model.onnx", adapter=adapter, model_kind=kind, sess_options=opts)
    if use_dml and kind == "lynxtsr_splitter":
        opts.add_free_dimension_override_by_name.assert_called_once_with("DynamicDimension.0", 1)
    else:
        opts.add_free_dimension_override_by_name.assert_not_called()


@pytest.mark.parametrize(
    ("vendor", "enabled"),
    [
        (0x8086, [False, True, False, False, False, False, False]),
        (0x1002, [True, True, True, True, False, False, False]),
        (0x10DE, [True, True, False, False, False, False, False]),
        (0xFFFF, [None, None, None, None, None, None, None]),
    ],
)
def test_vendor_presets_and_actual_index(monkeypatch: pytest.MonkeyPatch, vendor: int, enabled: list[bool | None]) -> None:
    adapter = with_gpu_classification(GpuAdapter(7, "luid", "gpu", vendor, 1, 0), classify_d3d12_gpu(True))
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    native = SimpleNamespace(get_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"], disable_fallback=Mock())
    factory = Mock(return_value=native)
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    for kind, preset in zip(("layout", "mfr", "ocr_rec", "unet", "ocr_det", "table_det", "seal_det"), enabled, strict=True):
        session = onnx.create_ort_session("test.onnx", adapter=adapter, model_kind=kind)
        assert isinstance(session, onnx.DirectMLSession)
        kwargs = factory.call_args.kwargs
        options = kwargs["providers"][0][1]
        assert options["device_id"] == 7
        assert options.get("disable_metacommands") == (None if preset is None else "false" if preset else "true")
        assert not kwargs["sess_options"].enable_mem_pattern
        assert kwargs["sess_options"].execution_mode == onnx.ort.ExecutionMode.ORT_SEQUENTIAL
    assert native.disable_fallback.call_count == len(enabled)


def test_cpu_models_do_not_select_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    select = Mock(side_effect=AssertionError("selection"))
    factory = Mock(return_value=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
    monkeypatch.setattr(get_config().model, "small_backend", "onnx")
    monkeypatch.setattr(onnx_device, "resolve_onnx_device", select)
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    for kind in ("", "lynxtsr_head", "table", "mfr_tail_cpu"):
        onnx.ort_session("test.onnx", model_kind=kind)
    select.assert_not_called()
    assert all(call.kwargs["providers"] == onnx.ort_providers() for call in factory.call_args_list)


@pytest.mark.parametrize("use_gpu", [True, False])
@pytest.mark.parametrize("kind", ["ocr_det", "table_det", "seal_det"])
def test_text_det_uses_shared_selection(monkeypatch: pytest.MonkeyPatch, use_gpu: bool, kind: str) -> None:
    """三类检测复用主选型，CPU 不探测 WebGPU，插件缺失时仍使用选中的 DML 适配器。"""
    adapter = GpuAdapter(2, "luid", "gpu", 0x8086, 1, 0)
    selection = OnnxSelection("gpu", adapter, "configured_gpu", "dml") if use_gpu else OnnxSelection()
    resolve = Mock(return_value=SimpleNamespace(selection=selection))
    monkeypatch.setattr(onnx, "resolve_model_device", resolve)
    monkeypatch.setattr(onnx, "sys", SimpleNamespace(platform="win32"))
    discover = Mock(side_effect=ImportError("missing plugin"))
    monkeypatch.setattr(onnx, "windows_webgpu_device", discover)
    session = Mock()
    monkeypatch.setattr(onnx, "create_ort_session", session)
    onnx.ort_session("det.onnx", model_kind=kind)
    assert session.call_args.kwargs["adapter"] == (adapter if use_gpu else None)
    assert session.call_args.kwargs["model_kind"] == kind
    assert discover.call_count == int(use_gpu)
    resolve.assert_called_once()


@pytest.mark.parametrize("failure", ["unavailable", "exception", "silent"])
@pytest.mark.parametrize("kind", ["layout", "unet", "ocr_det", "table_det", "seal_det"])
def test_production_fallback_does_not_save_gpu(monkeypatch: pytest.MonkeyPatch, failure: str, kind: str) -> None:
    adapter = with_gpu_classification(GpuAdapter(1, "id", "gpu", 0x8086, 1, 0), classify_d3d12_gpu(False))
    cpu = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    monkeypatch.setattr(
        onnx.ort, "get_available_providers", lambda: [] if failure == "unavailable" else ["DmlExecutionProvider"]
    )
    factory = Mock(side_effect=[RuntimeError("gpu init"), cpu] if failure == "exception" else None, return_value=cpu)
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    save = Mock()
    monkeypatch.setattr(onnx, "confirm_gpu_session", save)
    opts = onnx.ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_profiling = True
    opts.profile_file_prefix = "unet-profile"
    assert (
        onnx.ort_session(
            "test.onnx", model_kind=kind, selection=OnnxSelection("gpu", adapter, "discrete_gpu", "dml"), sess_options=opts
        )
        is cpu
    )
    save.assert_not_called()
    assert factory.call_args.kwargs["providers"] == onnx.ort_providers()
    for call in factory.call_args_list:
        assert call.kwargs["sess_options"] is opts
        assert (opts.intra_op_num_threads, opts.inter_op_num_threads) == (2, 1)
        assert not opts.enable_cpu_mem_arena
        assert opts.enable_profiling and opts.profile_file_prefix == "unet-profile"


def test_calibration_factory_fails_instead_of_falling_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: ["DmlExecutionProvider"])
    monkeypatch.setattr(
        onnx.ort, "InferenceSession", Mock(return_value=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
    )
    with pytest.raises(RuntimeError, match="fell back"):
        onnx.create_ort_session(
            "test.onnx", adapter=with_gpu_classification(GpuAdapter(0, "id", "gpu", 1, 1, 0), classify_d3d12_gpu(True))
        )


def test_run_is_serialized_per_session() -> None:
    active = 0
    maximum = 0
    lock = threading.Lock()

    def run(names: object, feed: object, options: object) -> list[int]:
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(active, maximum)
        time.sleep(0.01)
        with lock:
            active -= 1
        return [1]

    session = onnx.DirectMLSession(SimpleNamespace(run=run))
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(lambda _: session.run(None, {}), range(8))) == [[1]] * 8
    assert maximum == 1


@pytest.mark.parametrize(
    ("vendor", "device", "prefer_webgpu"),
    [(0x1002, 0x1586, True), (0x10DE, 0x2489, True), (0x8086, 0x7D51, False), (0x1002, 1, False)],
)
@pytest.mark.parametrize("unavailable", [False, True])
def test_windows_ocr_rec_session_preference(
    monkeypatch: pytest.MonkeyPatch, vendor: int, device: int, prefer_webgpu: bool, unavailable: bool
) -> None:
    """只有已验证的设备优先使用同卡 WebGPU，创建失败时重试原 DirectML 会话。"""
    adapter = GpuAdapter(1, "luid", "gpu", vendor, device, 0)
    selection = OnnxSelection("gpu", adapter, "configured_gpu", "dml")
    webgpu = onnx.WebGPUDevice(vendor, device)
    discover = Mock(return_value=webgpu)
    session = Mock()
    factory = Mock(side_effect=[RuntimeError("init"), session] if prefer_webgpu and unavailable else [session])
    monkeypatch.setattr(onnx, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(onnx, "windows_webgpu_device", discover)
    monkeypatch.setattr(onnx, "create_ort_session", factory)
    monkeypatch.setattr(onnx, "confirm_gpu_session", Mock())
    assert onnx.ort_session("rec.onnx", selection=selection, model_kind="ocr_rec") is session
    assert discover.call_count == int(prefer_webgpu)
    expected = [webgpu] if prefer_webgpu else [adapter]
    if prefer_webgpu and unavailable:
        expected.append(adapter)
    assert [call.kwargs["adapter"] for call in factory.call_args_list] == expected
