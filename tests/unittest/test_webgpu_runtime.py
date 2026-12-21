"""WebGPU 插件生命周期、Windows 和 Linux 模型路由、真实后端校验与共享锁。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

from mineru.model.runtime import onnx_device
from mineru.config import get_config

import pytest

from mineru.model.runtime.gpu import classify_vulkan_gpu, with_gpu_classification
from mineru.model.runtime import onnx, vulkan, webgpu
from mineru.model.runtime.onnx_device import OnnxSelection
from mineru.model.runtime.windows_gpu import GpuAdapter


def device() -> webgpu.WebGPUDevice:
    return webgpu.WebGPUDevice(0x1002, 1, (("pci_bus_id", "0000:00:01.0"),))


def test_registration_is_lazy_once_per_process_and_filters_virtual_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin = SimpleNamespace(get_library_path=lambda: "webgpu.so")
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", plugin)
    monkeypatch.setattr(webgpu, "_registered_pid", None)
    register = Mock()
    monkeypatch.setattr(onnx.ort, "register_execution_provider_library", register)
    gpu = SimpleNamespace(type=onnx.ort.OrtHardwareDeviceType.GPU, vendor_id=0x1002, device_id=1, metadata={})
    virtual = SimpleNamespace(type=onnx.ort.OrtHardwareDeviceType.GPU, vendor_id=0, device_id=0, metadata={})
    cpu = SimpleNamespace(type=onnx.ort.OrtHardwareDeviceType.CPU, vendor_id=1, device_id=0, metadata={})
    monkeypatch.setattr(
        onnx.ort,
        "get_ep_devices",
        lambda: [SimpleNamespace(ep_name=webgpu.WEBGPU_PROVIDER, device=item) for item in (virtual, cpu, gpu)],
    )
    # CPU creation never imports/registers the plugin or enumerates hardware.
    monkeypatch.setattr(onnx.ort, "InferenceSession", Mock(return_value=object()))
    onnx.create_ort_session("cpu.onnx")
    register.assert_not_called()
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: webgpu.discover_webgpu_devices(), range(8)))
    assert register.call_count == 1
    assert all(row == (webgpu.WebGPUDevice(0x1002, 1),) for row in results)
    assert len({OnnxSelection("gpu", row[0], backend="webgpu") for row in results}) == 1
    monkeypatch.setattr(webgpu, "_registered_pid", -1)
    webgpu.discover_webgpu_devices()
    assert register.call_count == 2


def test_production_options_resolve_native_handles_locally(monkeypatch: pytest.MonkeyPatch) -> None:
    """容量证据不影响运行时匹配原生句柄，且可随描述符序列化。"""
    ep = SimpleNamespace(device=SimpleNamespace(vendor_id=0x1002, device_id=1, metadata=dict(device().metadata)))
    monkeypatch.setattr(webgpu, "_devices", lambda: [ep])
    options = SimpleNamespace(add_provider_for_devices=Mock())
    webgpu.attach_webgpu_provider(
        options,
        with_gpu_classification(
            replace(device(), vulkan_device=(0x1002, 1), dedicated_memory_bytes=8 * 1024**3), classify_vulkan_gpu(2)
        ),
    )
    options.add_provider_for_devices.assert_called_once_with([ep], webgpu.WEBGPU_OPTIONS)
    if sys.platform == "darwin":
        assert "dawnBackendType" not in webgpu.WEBGPU_OPTIONS
    else:
        assert webgpu.WEBGPU_OPTIONS["dawnBackendType"] == "Vulkan"
    descriptor = json.loads(json.dumps(asdict(device())))
    assert descriptor == {
        "vendor_id": 0x1002,
        "device_id": 1,
        "metadata": [["pci_bus_id", "0000:00:01.0"]],
        "vulkan_device": None,
        "dedicated_memory_bytes": None,
        "kind": "unknown",
        "kind_source": "unknown",
        "unified_memory": None,
    }
    with pytest.raises(RuntimeError, match="no longer available"):
        webgpu.attach_webgpu_provider(options, webgpu.WebGPUDevice(1, 2))


def test_registration_failure_can_be_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(webgpu, "_registered_pid", None)
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", SimpleNamespace(get_library_path=lambda: "missing.so"))
    register = Mock(side_effect=OSError("libvulkan missing"))
    monkeypatch.setattr(onnx.ort, "register_execution_provider_library", register)
    for _ in range(2):
        with pytest.raises(OSError, match="libvulkan"):
            webgpu.discover_webgpu_devices()
    assert register.call_count == 2 and webgpu._registered_pid is None


@pytest.mark.parametrize(
    ("platform", "debug", "filtered"), [("darwin", False, True), ("darwin", True, False), ("linux", False, False)]
)
def test_registration_filters_only_macos_telemetry_warning(
    monkeypatch: pytest.MonkeyPatch, capfdbinary: pytest.CaptureFixture[bytes], platform: str, debug: bool, filtered: bool
) -> None:
    """仅过滤 ORT 和 WebGPU 的已知重名提示，注册失败后仍能收到其他原生诊断。"""
    warning = (
        b"objc[123]: Class MATStreamingSessionDelegate is implemented in both "
        b"/onnxruntime_pybind11_state.so (0x1) and /libonnxruntime_providers_webgpu.dylib (0x2).\n"
    )
    other = warning.replace(b"MATStreamingSessionDelegate", b"OtherClass") + warning.replace(b"webgpu", b"other")

    def register(name: str, library: str) -> None:
        """模拟插件加载时直接写入原生标准错误并抛出注册异常。"""
        os.write(2, warning + other + b"load failed\xff")
        raise RuntimeError("registration failed")

    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.delenv("OBJC_DEBUG_DUPLICATE_CLASSES", raising=False)
    if debug:
        monkeypatch.setenv("OBJC_DEBUG_DUPLICATE_CLASSES", "YES")
    monkeypatch.setattr(webgpu, "_registered_pid", None)
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", SimpleNamespace(get_library_path=lambda: "webgpu.dylib"))
    monkeypatch.setattr(onnx.ort, "register_execution_provider_library", register)
    inheritable = os.get_inheritable(2)
    with pytest.raises(RuntimeError, match="registration failed"):
        webgpu.discover_webgpu_devices()
    assert webgpu._registered_pid is None and os.get_inheritable(2) == inheritable
    os.write(2, b" restored")
    assert capfdbinary.readouterr().err == (b"" if filtered else warning) + other + b"load failed\xff restored"


@pytest.mark.skipif(sys.platform != "darwin", reason="仅 macOS 过滤原生注册提示")
def test_registration_survives_closed_stderr_pipe(monkeypatch: pytest.MonkeyPatch) -> None:
    """日志管道断开时保留注册异常，重试成功后不再重复注册原生库。"""
    monkeypatch.delenv("OBJC_DEBUG_DUPLICATE_CLASSES", raising=False)
    monkeypatch.setattr(webgpu, "_registered_pid", None)
    monkeypatch.setitem(sys.modules, "onnxruntime_ep_webgpu", SimpleNamespace(get_library_path=lambda: "webgpu.dylib"))
    monkeypatch.setattr(onnx.ort, "get_ep_devices", lambda: [])
    register = Mock(side_effect=[RuntimeError("registration failed"), None])

    def register_with_diagnostic(name: str, library: str) -> None:
        """成功和失败时均模拟原生库写入诊断。"""
        os.write(2, b"native diagnostic\n")
        register(name, library)

    monkeypatch.setattr(onnx.ort, "register_execution_provider_library", register_with_diagnostic)
    inheritable = os.get_inheritable(2)
    saved = os.dup(2)
    reader, writer = os.pipe()
    os.close(reader)
    try:
        os.dup2(writer, 2)
        with pytest.raises(RuntimeError, match="registration failed"):
            webgpu.discover_webgpu_devices()
        webgpu.discover_webgpu_devices()
        webgpu.discover_webgpu_devices()
        assert register.call_count == 2
    finally:
        os.dup2(saved, 2, inheritable=inheritable)
        os.close(saved)
        os.close(writer)


def test_factory_uses_attached_plugin_without_provider_override(monkeypatch: pytest.MonkeyPatch) -> None:
    attach = Mock()
    native = SimpleNamespace(get_providers=lambda: [webgpu.WEBGPU_PROVIDER, "CPUExecutionProvider"], disable_fallback=Mock())
    factory = Mock(return_value=native)
    monkeypatch.setattr(onnx, "attach_webgpu_provider", attach)
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    session = onnx.create_ort_session("rec.onnx", adapter=device(), model_kind="ocr_rec")
    assert isinstance(session, onnx.WebGPUSession)
    assert "providers" not in factory.call_args.kwargs
    assert attach.call_args.args[1] == device()
    native.disable_fallback.assert_called_once()


@pytest.mark.parametrize("kind", ["unet", "lynxtsr_splitter", "seal_det"])
@pytest.mark.parametrize("failure", ["plugin_missing", "vulkan_error", "exception", "silent"])
def test_gpu_failure_uses_clean_cpu_options(monkeypatch: pytest.MonkeyPatch, failure: str, kind: str) -> None:
    """WebGPU 会话初始化失败时，CPU 重建保留线程和分析选项，清除插件绑定。"""

    def attach(opts: object, descriptor: object) -> None:
        opts.add_session_config_entry("test.plugin", "attached")
        if failure == "plugin_missing":
            raise ImportError("missing plugin")
        if failure == "vulkan_error":
            raise OSError("libvulkan missing")

    cpu = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    factory = Mock(side_effect=[RuntimeError("device lost"), cpu] if failure == "exception" else None, return_value=cpu)
    monkeypatch.setattr(onnx, "attach_webgpu_provider", attach)
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    save = Mock()
    monkeypatch.setattr(onnx, "confirm_gpu_session", save)
    options = onnx.ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 3
    options.enable_cpu_mem_arena = False
    options.enable_profiling = True
    options.profile_file_prefix = f"{kind}-profile"
    assert (
        onnx.ort_session(
            "table.onnx", model_kind=kind, selection=OnnxSelection("gpu", device(), backend="webgpu"), sess_options=options
        )
        is cpu
    )
    fallback = factory.call_args.kwargs["sess_options"]
    assert fallback is not options
    assert (fallback.intra_op_num_threads, fallback.inter_op_num_threads) == (2, 3)
    assert not fallback.enable_cpu_mem_arena
    assert fallback.enable_profiling and fallback.profile_file_prefix == f"{kind}-profile"
    with pytest.raises(RuntimeError):
        fallback.get_session_config_entry("test.plugin")
    save.assert_not_called()


@pytest.mark.parametrize("vendor", [0x8086, 0x1002, 0x10DE])
def test_windows_det_uses_matching_webgpu_only(monkeypatch: pytest.MonkeyPatch, vendor: int) -> None:
    """同型号多卡按完整 LUID 匹配，三类检测均优先 WebGPU，其他会话仍复用主选型。"""
    adapter = GpuAdapter(1, "00000001:00000002", "gpu", vendor, 3, 0)
    selected = OnnxSelection("gpu", adapter, "configured_gpu", "dml")
    gpu = webgpu.WebGPUDevice(vendor, 3, (("LUID", str(2**32 + 2)),))
    discover = Mock(return_value=(replace(gpu, metadata=(("LUID", "2"),)), gpu))
    monkeypatch.setattr(onnx, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(webgpu, "discover_webgpu_devices", discover)
    factory = Mock()
    monkeypatch.setattr(onnx, "create_ort_session", factory)
    for kind in ("ocr_det", "table_det", "seal_det"):
        onnx.ort_session("det.onnx", model_kind=kind, selection=selected)
        assert factory.call_args.kwargs["adapter"] == replace(gpu, vulkan_device=(vendor, 3))
        assert factory.call_args.kwargs["model_kind"] == kind
        onnx.ort_session("det.onnx", model_kind=kind, selection=OnnxSelection())
        assert factory.call_args.kwargs["adapter"] is None
    for kind in ("ocr_rec", "layout", "unet", "lynxtsr_splitter", "mfr"):
        onnx.ort_session("test.onnx", model_kind=kind, selection=selected)
        assert factory.call_args.kwargs["adapter"] is adapter
    assert discover.call_count == 3


@pytest.mark.parametrize(
    "luids", [("00000001:00000002",), ("00000000:00000002",), (None,), ("00000001:00000002", "00000000:00000002")]
)
def test_windows_det_checks_vulkan_luid_before_webgpu(monkeypatch: pytest.MonkeyPatch, luids: tuple[str | None, ...]) -> None:
    """只有 Vulkan 过滤后唯一可见的物理卡与 DXGI 一致才使用 WebGPU，否则回到原卡 DirectML。"""
    adapter = GpuAdapter(1, "00000001:00000002", "gpu", 0x10DE, 3, 0)
    gpu = webgpu.WebGPUDevice(0x10DE, 3, (("LUID", str(2**32 + 2)),))
    visible = tuple(vulkan.VulkanDevice(0x10DE, 3, "gpu", luid=luid) for luid in luids)
    monkeypatch.setattr(onnx, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(webgpu, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(webgpu, "_runtime_pid", None)
    monkeypatch.setattr(webgpu, "_runtime_device", None)
    monkeypatch.setattr(webgpu, "discover_webgpu_devices", lambda: (gpu,))
    monkeypatch.setattr(vulkan, "enumerate_vulkan_devices", lambda: visible)
    attach = Mock()
    monkeypatch.setattr(onnx, "attach_webgpu_provider", attach)
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: ["DmlExecutionProvider"])
    set_severity = Mock()
    monkeypatch.setattr(onnx.ort, "set_default_logger_severity", set_severity)

    def create(path: str, **kwargs: object) -> SimpleNamespace:
        """按实际请求的 EP 返回会话，保留真实的路由和 Vulkan 过滤逻辑。"""
        provider = "DmlExecutionProvider" if "providers" in kwargs else webgpu.WEBGPU_PROVIDER
        if provider == "DmlExecutionProvider":
            set_severity.assert_called_once_with(3)
        else:
            set_severity.assert_not_called()
        return SimpleNamespace(get_providers=lambda: [provider], disable_fallback=Mock())

    monkeypatch.setattr(onnx.ort, "InferenceSession", create)
    selection = OnnxSelection("gpu", adapter, "configured_gpu", "dml")
    session = onnx.ort_session("det.onnx", model_kind="ocr_det", selection=selection)
    if luids == (adapter.luid,):
        assert isinstance(session, onnx.WebGPUSession)
        attach.assert_called_once()
    else:
        assert isinstance(session, onnx.DirectMLSession)
        attach.assert_not_called()
        assert webgpu._runtime_pid is None


@pytest.mark.parametrize("kind", ["ocr_det", "table_det", "seal_det"])
@pytest.mark.parametrize("failure", ["missing", "wrong_card", "duplicate", "init", "both"])
def test_windows_det_falls_back_with_clean_options(monkeypatch: pytest.MonkeyPatch, failure: str, kind: str) -> None:
    """插件不可用、设备不唯一或初始化异常时，先用原卡 DML，两者都失败才用 CPU。"""
    adapter = GpuAdapter(2, "00000000:0000000a", "gpu", 0x8086, 3, 0)
    gpu = webgpu.WebGPUDevice(0x8086, 3, (("LUID", "10"),))
    devices = {"wrong_card": (replace(gpu, device_id=4),), "duplicate": (gpu, gpu)}.get(failure, (gpu,))
    discover = Mock(side_effect=ImportError("plugin missing") if failure == "missing" else None, return_value=devices)
    monkeypatch.setattr(onnx, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(webgpu, "discover_webgpu_devices", discover)
    save = Mock()
    monkeypatch.setattr(onnx, "confirm_gpu_session", save)
    options = onnx.ort.SessionOptions()
    options.intra_op_num_threads = 3
    errors = [RuntimeError("WebGPU init")] if failure in ("init", "both") else []
    if failure == "both":
        errors.append(RuntimeError("DML init"))
    create = Mock(side_effect=[*errors, Mock()])
    monkeypatch.setattr(onnx, "create_ort_session", create)
    selection = OnnxSelection("gpu", adapter, "discrete_gpu", "dml")
    onnx.ort_session("det.onnx", model_kind=kind, selection=selection, sess_options=options)
    attempts = [call.kwargs.get("adapter") for call in create.call_args_list]
    expected = [replace(gpu, vulkan_device=(0x8086, 3))] if failure in ("init", "both") else []
    assert attempts == [*expected, adapter] + ([None] if failure == "both" else [])
    assert create.call_args.kwargs["sess_options"] is options
    if expected:
        plugin_options = create.call_args_list[0].kwargs["sess_options"]
        assert plugin_options is not options
        assert plugin_options.intra_op_num_threads == 3
    if failure == "both":
        save.assert_not_called()
    else:
        save.assert_called_once_with(selection)


def test_linux_models_share_webgpu_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """LynxTSR 切分复用已有 WebGPU 决策，合并头留在 CPU，两个阶段都不重新选型。"""
    from mineru.model.table.rec.lynxtsr.main import LynxTSR

    select = Mock(return_value=OnnxSelection("gpu", device(), backend="webgpu"))
    gpu = SimpleNamespace(get_providers=lambda: [webgpu.WEBGPU_PROVIDER, "CPUExecutionProvider"])
    cpu = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    factory = Mock(side_effect=lambda *args, **kwargs: gpu if kwargs["adapter"] is not None else cpu)
    monkeypatch.setattr(get_config().model, "small_backend", "onnx")
    monkeypatch.setattr(onnx_device, "resolve_onnx_device", select)
    monkeypatch.setattr(onnx, "create_ort_session", factory)
    for kind in ("layout", "mfr", "ocr_det", "table_det", "seal_det", "ocr_rec", "unet"):
        onnx.ort_session("test.onnx", model_kind=kind)
        assert factory.call_args.kwargs["adapter"] == device()
    assert select.call_count == 1
    monkeypatch.setenv("MINERU_TABLE_DEVICE", "cpu")
    lynx = LynxTSR("split.onnx", "head.onnx", None, small_backend="onnx")
    assert lynx.splitter is gpu and lynx.head is cpu
    assert factory.call_args_list[-2].kwargs["adapter"] == device()
    for kind in ("", "lynxtsr_head", "table", "mfr_tail_cpu"):
        onnx.ort_session("test.onnx", model_kind=kind)
        assert factory.call_args.kwargs["adapter"] is None
    assert select.call_count == 1


def test_webgpu_creation_and_two_session_runs_share_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    active = 0
    maximum = 0
    counter_lock = threading.Lock()

    def work(*args: object, **kwargs: object) -> list[int]:
        nonlocal active, maximum
        with counter_lock:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.01)
        with counter_lock:
            active -= 1
        return [1]

    native = SimpleNamespace(run=work, get_providers=lambda: [webgpu.WEBGPU_PROVIDER], disable_fallback=Mock())
    sessions = [onnx.WebGPUSession(native), onnx.WebGPUSession(native)]
    monkeypatch.setattr(onnx, "attach_webgpu_provider", work)
    monkeypatch.setattr(onnx.ort, "InferenceSession", lambda *args, **kwargs: native)

    def task(index: int) -> None:
        if index % 3 == 0:
            onnx.create_ort_session("rec.onnx", adapter=device())
        else:
            assert sessions[index % 2].run(None, {}) == [1]

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(task, range(12)))
    assert maximum == 1


@pytest.mark.parametrize("provider", ["CPUExecutionProvider", "DmlExecutionProvider", webgpu.WEBGPU_PROVIDER])
def test_mfr_tail_policy_uses_actual_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider: str) -> None:
    from mineru.model.mfr import pp_formulanet_plus_m_onnx as mfr

    config = tmp_path / "model.yml"
    config.write_text("PostProcess:\n  character_dict: []\n")
    session = SimpleNamespace(get_providers=lambda: [provider], get_inputs=lambda: [SimpleNamespace(name="image")])
    monkeypatch.setattr(mfr, "ort_session", Mock(return_value=session))
    for name in ("UniMERNetDecode", "UniMERNetImgDecode", "UniMERNetTestTransform", "LatexImageFormat"):
        monkeypatch.setattr(mfr, name, Mock())
    model = mfr.PPFormulaNetPlusMONNX("mfr.onnx", str(config))
    assert model.cpu_tail_enabled is (provider != "CPUExecutionProvider")


@pytest.mark.parametrize(("lang", "kind"), [("ch", "ocr_det"), ("seal", "seal_det")])
def test_normal_and_seal_detectors_are_explicit(monkeypatch: pytest.MonkeyPatch, lang: str, kind: str) -> None:
    from mineru.model.ocr import pp_ocr_v6_onnx as ocr

    detector = Mock()
    monkeypatch.setattr(ocr, "TextDetectorONNX", detector)
    monkeypatch.setattr(ocr, "TextRecognizerONNX", Mock())
    ocr.PPOCRv6ONNX("det.onnx", "rec.onnx", "dict.txt", lang=lang)
    assert detector.call_args.kwargs["model_kind"] == kind
