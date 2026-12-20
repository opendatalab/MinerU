"""表格推理后端的自动选择、显式覆盖、回退与 CPU 模型边界。"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from mineru.config import get_config
from mineru.model.runtime import device_state, onnx, onnx_device
from mineru.model.runtime.device_types import RuntimeDevice, TorchDeviceSelection
from mineru.model.runtime.gpu import classify_d3d12_gpu, with_gpu_classification


@pytest.fixture(autouse=True)
def clear_thread_environment(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> None:
    """隔离开发机线程配置、设备偏好和动态库预加载状态。"""
    monkeypatch.delenv("MINERU_INTRA_OP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MINERU_INTER_OP_NUM_THREADS", raising=False)
    monkeypatch.delenv("MINERU_TABLE_DEVICE", raising=False)
    monkeypatch.setattr(onnx.ort, "preload_dlls", Mock())
    onnx._preload_table_cuda.cache_clear()
    request.addfinalizer(onnx._preload_table_cuda.cache_clear)


@pytest.mark.parametrize("table", [False, True])
@pytest.mark.parametrize(
    ("intra", "inter", "expected"),
    [
        (None, None, (4, 1)),
        ("", "invalid", (4, 1)),
        ("0", "-1", (4, 1)),
        ("-2", "1.5", (4, 1)),
        ("8", "2", (8, 2)),
        ("2", None, (2, 1)),
        (None, "3", (4, 3)),
    ],
)
def test_session_thread_defaults_and_environment(
    monkeypatch: pytest.MonkeyPatch,
    table: bool,
    intra: str | None,
    inter: str | None,
    expected: tuple[int, int],
) -> None:
    """两个会话入口都必须显式设置线程，非法环境值不能退回 ORT 自动扩张。"""
    monkeypatch.setenv("MINERU_TABLE_DEVICE", "cpu")
    if intra is not None:
        monkeypatch.setenv("MINERU_INTRA_OP_NUM_THREADS", intra)
    if inter is not None:
        monkeypatch.setenv("MINERU_INTER_OP_NUM_THREADS", inter)
    factory = Mock(return_value=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    if table:
        onnx.table_ort_session("table.onnx")
    else:
        onnx.ort_session("model.onnx")
    opts = factory.call_args.kwargs["sess_options"]
    assert (opts.intra_op_num_threads, opts.inter_op_num_threads) == expected
    assert opts.execution_mode == onnx.ort.ExecutionMode.ORT_SEQUENTIAL


@pytest.mark.parametrize(("explicit", "expected"), [(2, 2), (0, 8), (-1, 8)])
def test_explicit_intra_threads_take_precedence(monkeypatch: pytest.MonkeyPatch, explicit: int, expected: int) -> None:
    """显式正数优先于环境变量，非正数参数沿用统一回退规则。"""
    monkeypatch.setenv("MINERU_INTRA_OP_NUM_THREADS", "8")
    factory = Mock()
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    onnx.ort_session("model.onnx", intra_op_num_threads=explicit)
    opts = factory.call_args.kwargs["sess_options"]
    assert (opts.intra_op_num_threads, opts.inter_op_num_threads) == (expected, 1)


def test_explicit_table_session_options_are_preserved(monkeypatch: pytest.MonkeyPatch) -> None:
    """表格工厂保留显式线程和内存配置，仅补齐未指定的线程设置。"""
    monkeypatch.setenv("MINERU_TABLE_DEVICE", "cpu")
    monkeypatch.setenv("MINERU_INTRA_OP_NUM_THREADS", "8")
    monkeypatch.setenv("MINERU_INTER_OP_NUM_THREADS", "3")
    opts = onnx.ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.enable_cpu_mem_arena = False
    factory = Mock(return_value=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    onnx.table_ort_session("table.onnx", sess_options=opts)
    assert factory.call_args.kwargs["sess_options"] is opts
    assert (opts.intra_op_num_threads, opts.inter_op_num_threads) == (2, 3)
    assert opts.enable_cpu_mem_arena is False


def test_table_default_uses_cpu_without_cuda_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU ORT 包保持 CPU 执行，Torch 设备不参与表格 provider 决策。"""
    monkeypatch.delenv("MINERU_TABLE_DEVICE", raising=False)
    monkeypatch.setenv("MINERU_DEVICE_MODE", "cuda")
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    factory = Mock(return_value=session)
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    assert onnx.table_ort_session("model.onnx") is session
    assert factory.call_args.kwargs["providers"] == onnx.ort_providers()


@pytest.mark.parametrize("device", [None, "auto", "cuda"])
def test_cuda_selection_and_other_onnx_models_stay_cpu(monkeypatch: pytest.MonkeyPatch, device: str | None) -> None:
    """默认自动和显式 CUDA 都选择 GPU，但 OCR/Layout ONNX 仍保留 CPU 策略。"""
    if device is None:
        monkeypatch.delenv("MINERU_TABLE_DEVICE", raising=False)
    else:
        monkeypatch.setenv("MINERU_TABLE_DEVICE", device)
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    factory = Mock(return_value=SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]))
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    onnx.table_ort_session("model.onnx", small_backend="torch")
    call = factory.call_args.kwargs
    assert call["providers"][0][0] == "CUDAExecutionProvider"
    assert call["providers"][0][1]["cudnn_conv_algo_search"] == "HEURISTIC"
    assert call["sess_options"].intra_op_num_threads == 4
    assert call["sess_options"].inter_op_num_threads == 1
    onnx.ort_session("ocr.onnx", device="cuda")
    assert factory.call_args.kwargs["providers"] == onnx.ort_providers()


@pytest.mark.parametrize(("device", "index"), [("cuda:1", 1), ("cuda", 0), ("cpu", 0)])
@pytest.mark.parametrize("kind", ["unet", "lynxtsr_splitter", "lynxtsr_head"])
def test_table_cuda_follows_model_device(monkeypatch: pytest.MonkeyPatch, device: str, index: int, kind: str) -> None:
    """三个 CUDA 会话都使用当前模型的逻辑卡号，其他设备不改变默认卡号。"""
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: ["CUDAExecutionProvider"])
    factory = Mock(return_value=SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"]))
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    with device_state.model_device_scope(RuntimeDevice(TorchDeviceSelection(device))):
        onnx.table_ort_session("table.onnx", small_backend="torch", model_kind=kind)
    provider, options = factory.call_args.kwargs["providers"][0]
    assert provider == "CUDAExecutionProvider" and options["device_id"] == index


@pytest.mark.parametrize("backend", ["torch", "onnx"])
@pytest.mark.parametrize("kind", ["unet", "lynxtsr_splitter", "lynxtsr_head"])
def test_explicit_cpu_overrides_available_cuda_provider(monkeypatch: pytest.MonkeyPatch, backend: str, kind: str) -> None:
    """Space 的显式 CPU 配置不能因安装 GPU ORT 包而申请 CUDA 会话。"""
    monkeypatch.setenv("MINERU_TABLE_DEVICE", "cpu")
    monkeypatch.setattr(get_config().model, "onnx_device", "auto")
    monkeypatch.setattr(onnx_device, "resolve_onnx_device", Mock(return_value=onnx_device.OnnxSelection()))
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    factory = Mock(return_value=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    onnx.table_ort_session("table.onnx", small_backend=backend, model_kind=kind)
    assert factory.call_args.kwargs["providers"] == onnx.ort_providers()
    onnx.ort.preload_dlls.assert_not_called()


@pytest.mark.parametrize("kind", ["unet", "lynxtsr_splitter", "lynxtsr_head"])
def test_onnx_cpu_config_skips_table_cuda(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """显式指定 ONNX CPU 时不预加载 CUDA 库，也不创建 CUDA 会话。"""
    monkeypatch.setattr(get_config().model, "onnx_device", "cpu")
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    session = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    factory = Mock(return_value=session)
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    assert onnx.table_ort_session("table.onnx", small_backend="onnx", model_kind=kind) is session
    assert factory.call_args.kwargs["providers"] == onnx.ort_providers()
    onnx.ort.preload_dlls.assert_not_called()


@pytest.mark.parametrize("mode", ["preload", "exception", "silent"])
@pytest.mark.parametrize("kind", ["unet", "lynxtsr_splitter"])
def test_onnx_cuda_failure_preserves_adapter_route(monkeypatch: pytest.MonkeyPatch, mode: str, kind: str) -> None:
    """CUDA 不可用时仍按原有设备决策创建切分和 UNet 会话，保留调用者的线程配置。"""
    monkeypatch.setattr(get_config().model, "onnx_device", "auto")
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"])
    if mode == "preload":
        onnx.ort.preload_dlls.side_effect = OSError("missing library")
    cpu = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    factory = Mock(side_effect=RuntimeError("CUDA init failed") if mode == "exception" else None, return_value=cpu)
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    fallback = Mock()
    monkeypatch.setattr(onnx, "ort_session", fallback)
    opts = onnx.ort.SessionOptions()
    opts.intra_op_num_threads = 2
    assert (
        onnx.table_ort_session("table.onnx", small_backend="onnx", model_kind=kind, sess_options=opts) is fallback.return_value
    )
    fallback.assert_called_once_with("table.onnx", model_kind=kind, sess_options=opts)
    assert opts.intra_op_num_threads == 2
    assert factory.call_count == (0 if mode == "preload" else 1)


@pytest.mark.parametrize("device", ["auto", "cuda"])
@pytest.mark.parametrize("mode", ["unavailable", "exception", "silent"])
def test_cuda_failure_is_reported_and_cpu_remains_available(monkeypatch: pytest.MonkeyPatch, mode: str, device: str) -> None:
    """覆盖未安装 CUDA、动态库失败以及 ORT 自动降级，不能把回退误报为 GPU。"""
    monkeypatch.setenv("MINERU_TABLE_DEVICE", device)
    monkeypatch.setattr(
        onnx.ort,
        "get_available_providers",
        lambda: ["CPUExecutionProvider"] if mode == "unavailable" else ["CUDAExecutionProvider"],
    )
    cpu = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    factory = Mock(side_effect=[RuntimeError("missing CUDA library"), cpu] if mode == "exception" else None, return_value=cpu)
    warning = Mock()
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    monkeypatch.setattr(onnx.logger, "warning", warning)
    assert onnx.table_ort_session("table.onnx", small_backend="torch") is cpu
    assert warning.called == (mode != "unavailable" or device == "cuda")
    for call in factory.call_args_list:
        opts = call.kwargs["sess_options"]
        assert (opts.intra_op_num_threads, opts.inter_op_num_threads) == (4, 1)
    if mode in {"unavailable", "exception"}:
        assert factory.call_args.kwargs["providers"] == onnx.ort_providers()


def test_invalid_device_fails_before_session_creation(monkeypatch: pytest.MonkeyPatch) -> None:
    """设备拼写错误不能静默退化成 CPU。"""
    monkeypatch.setenv("MINERU_TABLE_DEVICE", "cdua")
    factory = Mock()
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    with pytest.raises(ValueError, match="MINERU_TABLE_DEVICE"):
        onnx.table_ort_session("model.onnx")
    factory.assert_not_called()


def test_all_table_wrappers_use_shared_factory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """三个会话复用表格工厂，显式区分模型角色，不依赖权重文件名。"""
    from mineru.model.table.rec.lynxtsr import main as lynx
    from mineru.model.table.rec.unet_table import utils

    path = tmp_path / "table.onnx"
    path.touch()
    factory = Mock()
    for module in (lynx, utils):
        monkeypatch.setattr(module, "table_ort_session", factory)
    lynx.LynxTSR(str(path), str(path), None)
    utils.OrtInferSession({"model_path": str(path)})
    assert factory.call_count == 3
    assert all(call.args == (str(path),) for call in factory.call_args_list)
    assert [call.kwargs["model_kind"] for call in factory.call_args_list] == ["lynxtsr_splitter", "lynxtsr_head", "unet"]


@pytest.mark.parametrize(
    ("device", "cores", "mac", "arm", "expected"),
    [
        ("mps", 12, True, True, 8),
        ("mps:0", 16, True, True, 8),
        ("mps", 10, True, True, 4),
        ("mps", 12, True, False, 4),
        ("mps", 12, False, True, 4),
        ("cpu", 12, True, True, 4),
        ("cuda:0", 12, True, True, 4),
    ],
)
def test_table_threads_follow_model_device(
    monkeypatch: pytest.MonkeyPatch, device: str, cores: int, mac: bool, arm: bool, expected: int
) -> None:
    """只按当前模型的实际设备调整两个结构会话，不继承进程的另一种设备。"""
    from mineru.model.table.rec.lynxtsr.main import LynxTSR
    from mineru.model.table.rec.unet_table.utils import OrtInferSession

    monkeypatch.setenv("MINERU_TABLE_DEVICE", "cpu")
    monkeypatch.setattr(onnx, "effective_cpu_count", lambda: cores)
    monkeypatch.setattr(onnx, "is_mac_environment", lambda: mac)
    monkeypatch.setattr(onnx, "is_apple_silicon_cpu", lambda: arm)
    default = RuntimeDevice(TorchDeviceSelection("cpu" if device.startswith("mps") else "mps"))
    monkeypatch.setattr(device_state, "cached_runtime_device", lambda: default)
    factory = Mock(return_value=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    with device_state.model_device_scope(RuntimeDevice(TorchDeviceSelection(device))):
        OrtInferSession({"model_path": "unet.onnx", "small_backend": "torch"})
        LynxTSR("splitter.onnx", "head.onnx", None, small_backend="torch")
    opts = [call.kwargs["sess_options"] for call in factory.call_args_list]
    assert [o.intra_op_num_threads for o in opts] == [expected, expected, 4]
    assert all(o.inter_op_num_threads == 1 for o in opts)
    for option in opts:
        if option.intra_op_num_threads == 8:
            assert option.get_session_config_entry("session.intra_op.allow_spinning") == "0"
        else:
            with pytest.raises(RuntimeError):
                option.get_session_config_entry("session.intra_op.allow_spinning")
    assert device_state.current_model_device() is default


@pytest.mark.parametrize(
    ("device", "arm", "override", "version", "enabled"),
    [
        ("mps", True, "auto", "1.30.0", True),
        ("mps:0", True, "auto", "1.29.0", True),
        ("mps", True, "cpu", "1.30.0", False),
        ("mps", True, "cuda", "1.30.0", False),
        ("mps", True, "auto", "1.31.1", False),
        ("mps", False, "auto", "1.30.0", False),
        ("cpu", True, "auto", "1.30.0", False),
    ],
)
def test_mps_table_webgpu_selection(
    monkeypatch: pytest.MonkeyPatch, device: str, arm: bool, override: str, version: str, enabled: bool
) -> None:
    """按实际 MPS 路由两个结构模型，线程覆盖和低核数不禁用 GPU，合并头始终留在 CPU。"""
    monkeypatch.setenv("MINERU_TABLE_DEVICE", override)
    monkeypatch.setenv("MINERU_INTRA_OP_NUM_THREADS", "2")
    monkeypatch.setattr(onnx, "effective_cpu_count", lambda: 8)
    monkeypatch.setattr(onnx, "is_mac_environment", lambda: True)
    monkeypatch.setattr(onnx, "is_apple_silicon_cpu", lambda: arm)
    monkeypatch.setattr(onnx.ort, "__version__", version)
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    adapter = onnx.WebGPUDevice(0x106B, 0)
    discover = Mock(return_value=(adapter,))
    monkeypatch.setattr(onnx, "discover_webgpu_devices", discover)
    monkeypatch.setattr(onnx, "select_webgpu_device", lambda devices: devices[0])
    resolve = Mock()
    monkeypatch.setattr(onnx, "resolve_model_device", resolve)
    factory = Mock()
    monkeypatch.setattr(onnx, "create_ort_session", factory)
    with device_state.model_device_scope(RuntimeDevice(TorchDeviceSelection(device))):
        for kind in ("lynxtsr_head", "unet", "lynxtsr_splitter"):
            onnx.table_ort_session("table.onnx", model_kind=kind, small_backend="torch")
    calls = factory.call_args_list
    assert [call.kwargs["adapter"] for call in calls] == ([None, adapter, adapter] if enabled else [None] * 3)
    assert all(call.kwargs["sess_options"].intra_op_num_threads == 2 for call in calls)
    assert discover.call_count == (2 if enabled else 0)
    resolve.assert_not_called()


@pytest.mark.parametrize("failure", ["missing", "empty", "init"])
def test_mps_webgpu_failure_preserves_cpu_settings(monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """插件或会话不可用时保留 MPS 的 CPU 等待策略，隔离插件绑定。"""
    monkeypatch.setattr(onnx, "effective_cpu_count", lambda: 12)
    monkeypatch.setattr(onnx, "is_mac_environment", lambda: True)
    monkeypatch.setattr(onnx, "is_apple_silicon_cpu", lambda: True)
    monkeypatch.setattr(onnx.ort, "__version__", "1.30.0")
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    adapter = onnx.WebGPUDevice(0x106B, 0)
    discover = Mock(
        side_effect=ImportError("missing") if failure == "missing" else None,
        return_value=() if failure == "empty" else (adapter,),
    )
    monkeypatch.setattr(onnx, "discover_webgpu_devices", discover)
    monkeypatch.setattr(onnx, "select_webgpu_device", lambda devices: next(iter(devices), None))
    cpu = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
    create = Mock(side_effect=[RuntimeError("WebGPU init"), cpu] if failure == "init" else [cpu])
    monkeypatch.setattr(onnx, "create_ort_session", create)
    opts = onnx.ort.SessionOptions()
    opts.enable_cpu_mem_arena = False
    with device_state.model_device_scope(RuntimeDevice(TorchDeviceSelection("mps"))):
        assert onnx.table_ort_session("table.onnx", model_kind="unet", sess_options=opts) is cpu
    assert [call.kwargs.get("adapter") for call in create.call_args_list] == ([adapter, None] if failure == "init" else [None])
    fallback = create.call_args.kwargs["sess_options"]
    assert (fallback is opts) == (failure != "init")
    assert fallback.intra_op_num_threads == 8 and not fallback.enable_cpu_mem_arena
    assert fallback.get_session_config_entry("session.intra_op.allow_spinning") == "0"


def test_mps_table_threads_respect_overrides_and_onnx_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """显式参数和环境配置继续优先，嵌套的 ONNX 后端不能沿用 MPS 线程策略。"""
    from mineru.model.table.rec.unet_table.utils import OrtInferSession

    monkeypatch.setenv("MINERU_TABLE_DEVICE", "cpu")
    monkeypatch.setattr(onnx, "effective_cpu_count", lambda: 12)
    monkeypatch.setattr(onnx, "is_mac_environment", lambda: True)
    monkeypatch.setattr(onnx, "is_apple_silicon_cpu", lambda: True)
    factory = Mock(return_value=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    monkeypatch.setattr(onnx, "resolve_model_device", Mock(return_value=RuntimeDevice(onnx_device.OnnxSelection())))
    with device_state.model_device_scope(RuntimeDevice(TorchDeviceSelection("mps"))):
        onnx.table_ort_session("splitter.onnx", model_kind="lynxtsr_splitter", small_backend="onnx")
        explicit = onnx.ort.SessionOptions()
        explicit.add_session_config_entry("session.intra_op.allow_spinning", "1")
        onnx.table_ort_session("splitter.onnx", model_kind="lynxtsr_splitter", sess_options=explicit)
        assert explicit.get_session_config_entry("session.intra_op.allow_spinning") == "1"
        monkeypatch.setenv("MINERU_INTER_OP_NUM_THREADS", "3")
        monkeypatch.setenv("MINERU_INTRA_OP_NUM_THREADS", "invalid")
        OrtInferSession({"model_path": "unet.onnx"})
        monkeypatch.setenv("MINERU_INTRA_OP_NUM_THREADS", "2")
        onnx.table_ort_session("splitter.onnx", model_kind="lynxtsr_splitter")
        OrtInferSession({"model_path": "unet.onnx", "intra_op_num_threads": 4})
    opts = [call.kwargs["sess_options"] for call in factory.call_args_list]
    assert [(o.intra_op_num_threads, o.inter_op_num_threads) for o in opts] == [(4, 1), (8, 1), (8, 3), (2, 3), (4, 3)]
    for option in opts[-2:]:
        with pytest.raises(RuntimeError):
            option.get_session_config_entry("session.intra_op.allow_spinning")


@pytest.mark.parametrize("explicit", [False, True])
def test_table_structure_entrypoints_use_shared_threads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, explicit: bool
) -> None:
    """UNet 入口保留配置字典和显式线程。"""
    from mineru.model.table.rec.unet_table.table_structure_unet import TSRUnet

    monkeypatch.setenv("MINERU_TABLE_DEVICE", "cpu")
    monkeypatch.setenv("MINERU_INTRA_OP_NUM_THREADS", "8")
    monkeypatch.setenv("MINERU_INTER_OP_NUM_THREADS", "3")
    model = tmp_path / "table.onnx"
    model.touch()
    config = {"model_path": str(model), "small_backend": "onnx"}
    if explicit:
        config.update(intra_op_num_threads=2, inter_op_num_threads=1)
    original = config.copy()
    session = SimpleNamespace(
        get_providers=lambda: ["CPUExecutionProvider"],
        get_modelmeta=lambda: SimpleNamespace(custom_metadata_map={"character": "<td>\n</td>"}),
    )
    factory = Mock(return_value=session)
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    TSRUnet(config)
    assert config == original
    assert factory.call_count == 1
    for call in factory.call_args_list:
        opts = call.kwargs["sess_options"]
        assert (opts.intra_op_num_threads, opts.inter_op_num_threads) == ((2, 1) if explicit else (8, 3))
        assert opts.enable_cpu_mem_arena is False


def test_onnx_unet_preserves_options_profile_and_dml_lock(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from mineru.model.runtime.onnx_device import OnnxSelection
    from mineru.model.runtime.windows_gpu import GpuAdapter
    from mineru.model.table.rec.unet_table.table_structure_unet import TSRUnet

    monkeypatch.setenv("MINERU_TABLE_DEVICE", "cpu")
    monkeypatch.setenv("MINERU_ONNX_PROFILE_DIR", str(tmp_path / "profiles"))
    monkeypatch.setenv("MINERU_INTRA_OP_NUM_THREADS", "8")
    select = Mock(
        return_value=OnnxSelection(
            "gpu", with_gpu_classification(GpuAdapter(7, "id", "intel", 0x8086, 1, 0), classify_d3d12_gpu(True)), backend="dml"
        )
    )
    monkeypatch.setattr(get_config().model, "small_backend", "onnx")
    monkeypatch.setattr(get_config().model, "onnx_device", "auto")
    monkeypatch.setattr(onnx_device, "resolve_onnx_device", select)
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    native = SimpleNamespace(get_providers=lambda: ["DmlExecutionProvider", "CPUExecutionProvider"], disable_fallback=Mock())
    factory = Mock(return_value=native)
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    model = TSRUnet({"model_path": "unet.onnx", "small_backend": "onnx", "intra_op_num_threads": 2})
    assert isinstance(model.session.session, onnx.DirectMLSession)
    select.assert_called_once_with(allow_download=True, intra_op_num_threads=2, inter_op_num_threads=1)
    opts = factory.call_args.kwargs["sess_options"]
    assert (opts.intra_op_num_threads, opts.inter_op_num_threads) == (2, 1)
    assert not opts.enable_cpu_mem_arena and not opts.enable_mem_pattern
    assert opts.execution_mode == onnx.ort.ExecutionMode.ORT_SEQUENTIAL
    assert opts.enable_profiling and Path(opts.profile_file_prefix).parent == tmp_path / "profiles"
    assert factory.call_args.kwargs["providers"][0] == (
        "DmlExecutionProvider",
        {"device_id": 7, "disable_metacommands": "true"},
    )
    native.disable_fallback.assert_called_once()


@pytest.mark.parametrize("backend", ["torch", "onnx"])
@pytest.mark.parametrize("device", [None, "auto", "cuda"])
def test_both_backends_use_table_cuda_without_tf32(monkeypatch: pytest.MonkeyPatch, backend: str, device: str | None) -> None:
    """三个会话均优先用真实可用的 CUDA，关闭 TF32，不触发 DML 或 WebGPU 校准。"""
    if device is not None:
        monkeypatch.setenv("MINERU_TABLE_DEVICE", device)
    monkeypatch.setattr(get_config().model, "onnx_device", "auto")
    monkeypatch.setenv("MINERU_DEVICE_MODE", "cpu")
    monkeypatch.setattr(onnx_device, "resolve_onnx_device", Mock(side_effect=AssertionError("ONNX selection")))
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setattr(onnx.ort, "get_available_providers", lambda: providers)
    session = SimpleNamespace(get_providers=lambda: providers)
    factory = Mock(return_value=session)
    monkeypatch.setattr(onnx.ort, "InferenceSession", factory)
    for kind in ("unet", "lynxtsr_splitter", "lynxtsr_head"):
        assert onnx.table_ort_session("table.onnx", small_backend=backend, model_kind=kind) is session
        cuda, cpu = factory.call_args.kwargs["providers"]
        assert cuda[0] == "CUDAExecutionProvider"
        assert cuda[1]["use_tf32"] == 0
        assert cpu == onnx.ort_providers()[0]
    assert factory.call_count == 3
    onnx.ort.preload_dlls.assert_called_once_with()
