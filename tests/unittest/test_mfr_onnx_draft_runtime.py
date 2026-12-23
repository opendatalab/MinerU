"""验证 Plus-M 草稿包的原位缓存、运行时选型和整批重试。"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from onnx import TensorProto as T
from onnx import helper as h

from mineru.model.mfr import onnx_gpu_decoder, plus_m_lite
from mineru.model.mfr import pp_formulanet_plus_m_onnx as mfr
from mineru.model.mfr.onnx_draft import CPUBlockDecoder
from mineru.model.runtime import cpu_threads, onnx_mfr, webgpu
from mineru.model.runtime.device_types import OnnxSelection, RuntimeDevice
from mineru.model.runtime.onnx import create_ort_session
from mineru.model.runtime.webgpu import WebGPUDevice
from mineru.model.runtime.windows_gpu import GpuAdapter
from tools.mfr_onnx_draft.graph import Ops


def _counter(k: int) -> CPUBlockDecoder:
    """构造真实 ScatterND 图，每行都从缓存首列读标记，奇数行全命中，偶数行每步拒绝。"""
    keys = [f"{i}_{j}" for i in range(6) for j in range(2)]
    shape = ["batch", 16, "capacity", 32]
    inputs = [h.make_tensor_value_info("end", T.INT64, ["batch", 1])]
    inputs += [h.make_tensor_value_info(f"past_{key}", T.FLOAT, shape) for key in keys]
    for key, width in (("cursor", 1), ("current_token", 1), ("proposals", k)):
        inputs.append(h.make_tensor_value_info(key, T.INT64, ["batch", width]))
    outputs = [h.make_tensor_value_info(f"decoder/present_{key}", T.FLOAT, shape) for key in keys]
    outputs += [
        h.make_tensor_value_info("lite_argmax", T.INT64, ["batch", k + 1]),
        h.make_tensor_value_info("next_proposals", T.INT64, ["batch", k]),
    ]
    graph = h.make_graph([], "counter", inputs, outputs)
    op = Ops(graph, "counter")
    c = op.const
    size = op("Gather", op("Shape", "end"), c(0))
    row = op("Unsqueeze", op("Range", c(0), size, c(1)), c([1]))
    zero = op("Mul", row, c(0))
    index = op("Concat", row, zero, "cursor", zero, axis=1)
    value = op("Squeeze", op("Cast", "end", to=T.FLOAT), c([1]))
    cache = op("ScatterND", "past_0_0", index, value, out="decoder/present_0_0")
    for key in keys[1:]:
        op("Identity", f"past_{key}", out=f"decoder/present_{key}")
    first = op("Concat", row, zero, zero, zero, axis=1)
    marker = op("Unsqueeze", op("Cast", op("GatherND", cache, first), to=T.INT64), c([1]))
    current = op("Where", op("Equal", "cursor", c(0)), op("Mul", marker, c(1000)), "current_token")
    # 除了校验每轮的输入词，也让后续结果依赖首列标记，丢失历史时输出立刻变化。
    current = op("Where", op("Equal", marker, "end"), current, c(99))
    offsets = c(list(range(1, k + 2)))
    stopped = op("GreaterOrEqual", op("Add", "cursor", offsets), "end")
    op("Where", stopped, c(2), op("Add", current, offsets), out="lite_argmax")
    length = op("Where", op("Equal", "cursor", c(0)), c(1), c(k + 1))
    future = op("Add", op("Add", current, length), c(list(range(1, k + 1))))
    odd = op("Equal", op("Mod", "end", c(2)), c(1))
    op("Where", odd, future, op("Mul", "proposals", c(0)), out="next_proposals")
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    session = create_ort_session(model.SerializeToString(), intra_op_num_threads=1)
    return CPUBlockDecoder(session, ["end"], np.tile([[6, 7], [7, 6]], (1, 128)))


@pytest.mark.parametrize("k", [2, 4])
def test_cpu_cache_grows_compacts_and_isolates_calls(k: int) -> None:
    """交替尾批和整批，跨越两次扩容，验证并发时每个调用只操作自己的缓存和行号。"""
    decoder = _counter(k)
    lengths = [[1, 7, 4, 2, 271, 131, 130, 5], [3, 11, 6], [260], [8, 7, 2, 151, 154, 1, 3]]
    feeds = [{"end": np.asarray(seq, np.int64)[:, None]} for seq in lengths]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for results, ends in zip(pool.map(decoder.decode, feeds), lengths, strict=True):
            for row, end in zip(results, ends, strict=True):
                assert row[: end + 1].tolist() == [0, *(1000 * end + i for i in range(1, end)), 2]
                assert np.all(row[end + 1 :] == 1)
    for count in (0, 9):
        with pytest.raises(ValueError, match="one to eight"):
            decoder.decode({"end": np.ones((count, 1), np.int64)})
    with pytest.raises(ValueError, match="interface"):
        CPUBlockDecoder(decoder.session, ["other"], np.zeros((2, 256)))


def _selection(vendor: int) -> OnnxSelection:
    """故意使用不对应厂商的名称，确认选型只依赖 PCI 证据。"""
    return OnnxSelection("gpu", GpuAdapter(1, "luid", "Unknown", vendor, 3, 0), "configured_gpu", "dml")


def test_draft_prefers_same_nvidia_adapter_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """手动设备和其他厂商保持原选择，指定 NVIDIA 卡无法映射时仍使用同卡 DML。"""
    monkeypatch.setattr(onnx_mfr, "sys", SimpleNamespace(platform="win32"))
    adapter = WebGPUDevice(0x10DE, 3, vulkan_device=(0x10DE, 3))
    resolve = Mock(return_value=adapter)
    monkeypatch.setattr(webgpu, "windows_webgpu_device", resolve)
    nvidia = _selection(0x10DE)
    selected = onnx_mfr.preferred_draft_device(nvidia)
    assert selected.adapter is adapter and selected.backend == "webgpu"
    forced = OnnxSelection("gpu", nvidia.adapter, "explicit_backend", "dml")
    for fixed in (OnnxSelection(), forced, selected, _selection(0x8086), _selection(0x1002)):
        assert onnx_mfr.preferred_draft_device(fixed) is fixed
    resolve.assert_called_once_with(nvidia.adapter)
    resolve.side_effect = RuntimeError("ambiguous LUID")
    assert onnx_mfr.preferred_draft_device(nvidia) is nvidia
    monkeypatch.setattr(onnx_mfr, "sys", SimpleNamespace(platform="linux"))
    assert onnx_mfr.preferred_draft_device(nvidia) is nvidia


@pytest.mark.parametrize("vendor", [0x1002, 0x8086, 0x10DE])
def test_draft_gpu_has_separate_graphs(vendor: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Intel 和 AMD 始终走 CPU 验证；NVIDIA 两个 EP 各用各自的图，Linux 还要求物理设备约束。"""
    make = Mock()
    monkeypatch.setattr(onnx_gpu_decoder, "FP16BlockDecoder", make)
    monkeypatch.setattr(onnx_mfr, "sys", SimpleNamespace(platform="linux"))
    lite = plus_m_lite.LiteVocabulary(np.arange(25600, dtype=np.int32))
    device = WebGPUDevice(vendor, 3, vulkan_device=(vendor, 3))
    for selection, expected in (
        (_selection(vendor), "decoder.dml.draft.onnx"),
        (OnnxSelection("gpu", device, "configured_gpu", "webgpu"), "decoder.draft.fp16.onnx"),
    ):
        obj = onnx_mfr.try_create_gpu_decoder("decoder.draft.onnx", selection, lite=lite, draft=True)
        if vendor == 0x10DE:
            assert obj is make.return_value
            assert make.call_args.args == (Path(expected), selection.adapter)
        else:
            assert obj is None
            make.assert_not_called()
    unbound = OnnxSelection("gpu", WebGPUDevice(vendor, 3), "configured_gpu", "webgpu")
    assert onnx_mfr.try_create_gpu_decoder("decoder.draft.onnx", unbound, lite=lite, draft=True) is None


def test_draft_threads_respect_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """进程配额、用户更小的显式预算优先，大于四核的环境变量或构造参数都不会放宽上限。"""
    monkeypatch.delenv("MINERU_INTRA_OP_NUM_THREADS", raising=False)
    monkeypatch.setattr(cpu_threads, "effective_cpu_count", lambda: 32)
    assert onnx_mfr.draft_cpu_threads(0) == 4
    assert onnx_mfr.draft_cpu_threads(8) == 4
    monkeypatch.setenv("MINERU_INTRA_OP_NUM_THREADS", "2")
    assert onnx_mfr.draft_cpu_threads(0) == 2
    assert onnx_mfr.draft_cpu_threads(3) == 3
    monkeypatch.setenv("MINERU_INTRA_OP_NUM_THREADS", "12")
    assert onnx_mfr.draft_cpu_threads(0) == 4
    monkeypatch.setattr(cpu_threads, "effective_cpu_count", lambda: 2)
    assert onnx_mfr.draft_cpu_threads(0) == 2
    assert onnx_mfr.draft_cpu_threads(1) == 1
    options = onnx_mfr.draft_cpu_options()
    assert options.inter_op_num_threads == 1
    assert options.get_session_config_entry("session.force_spinning_stop") == "1"


@pytest.mark.parametrize("failure", ["init", "decode", "both", "unavailable", "run"])
def test_draft_gpu_retries_original_batch_once(failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """优选失败后原批重做 DML 编码，两组 GPU 会话均失败时拒绝以 CPU 编码继续。"""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"PostProcess": {"character_dict": []}}))
    initial = _selection(0x10DE)
    preferred = OnnxSelection("gpu", WebGPUDevice(0x10DE, 3), "configured_gpu", "webgpu")
    calls = []
    encoders = []
    gpu_web, gpu_dml = Mock(), Mock()
    gpu_web.decode.side_effect = RuntimeError("WebGPU dispatch")
    gpu_dml.decode.return_value = np.array([[0, 55, 2]])
    if failure == "both":
        gpu_dml.decode.side_effect = RuntimeError("DirectML dispatch")

    def session(ep: str) -> Mock:
        """记录实际精度和补位前后的形状，模拟交叉注意力编码器。"""
        s = Mock()
        s.get_providers.return_value = [ep]
        s.get_inputs.return_value = [SimpleNamespace(name="x")]
        s.get_outputs.return_value = [SimpleNamespace(name="cross")]

        def run(_: object, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
            """每次编码保留独立输入副本以核对整批重试。"""
            calls.append((ep, inputs["x"].copy()))
            return [inputs["x"]]

        s.run.side_effect = run
        return s

    def half(_: str, route: OnnxSelection, threads: int, *, lite: bool, draft: bool) -> tuple[Mock, Mock] | None:
        """只对指定的优选初始化失败注入空结果。"""
        assert lite and draft and threads == 1
        encoders.append(route)
        if failure == "unavailable" or (failure == "init" and route == preferred):
            return None
        return session("DmlExecutionProvider" if route == initial else "WebGpuExecutionProvider"), Mock()

    monkeypatch.setattr(mfr, "resolve_model_device", Mock(return_value=RuntimeDevice(initial)))
    monkeypatch.setattr(mfr, "UniMERNetDecode", Mock())
    monkeypatch.setattr(mfr, "preferred_draft_device", Mock(return_value=preferred))
    monkeypatch.setattr(mfr, "try_create_fp16_encoder", half)
    decoders = [gpu_dml] if failure == "init" else [None if failure == "decode" else gpu_web, gpu_dml]
    monkeypatch.setattr(mfr, "try_create_gpu_decoder", Mock(side_effect=decoders))
    make_cpu = Mock(side_effect=AssertionError("GPU 路径不得切换到 CPU 编码"))
    monkeypatch.setattr(mfr, "ort_session", make_cpu)
    monkeypatch.setattr(mfr, "create_ort_session", make_cpu)

    def load() -> mfr.PPFormulaNetPlusMONNX:
        """从原先选定的同卡 DML 启动一次真实的草稿路由选择。"""
        return mfr.PPFormulaNetPlusMONNX(
            "encoder.onnx",
            str(config),
            decoder_path="decoder.draft.onnx",
            lite=plus_m_lite.LiteVocabulary(np.arange(25600, dtype=np.int32)),
            draft=True,
        )

    if failure == "unavailable":
        with pytest.raises(RuntimeError, match="GPU encoder"):
            load()
        assert encoders == [preferred, initial]
        make_cpu.assert_not_called()
        return
    model = load()
    inputs = np.full((1, 1, 1, 1), 1.0001, np.float32)
    if failure == "both":
        with pytest.raises(RuntimeError, match="CPU encoding is disabled") as exc:
            model._run_batch(inputs, 8)
        assert str(exc.value.__cause__) == "DirectML dispatch"
        with pytest.raises(RuntimeError, match="GPU encoder"):
            model._run_batch(inputs, 8)
        gpu_web.decode.assert_called_once()
        gpu_dml.decode.assert_called_once()
        make_cpu.assert_not_called()
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        batches = list(pool.map(lambda _: model._run_batch(inputs, 8), range(2)))
    assert encoders == [preferred, initial]
    assert model._selection is initial and not model._prefer_webgpu
    assert sum(ep == "WebGpuExecutionProvider" for ep, _ in calls) == int(failure == "run")
    assert all(len(x) == 8 and x.dtype == np.float16 for ep, x in calls if ep == "DmlExecutionProvider")
    assert all(batch.tolist() == [[0, 55, 2]] for batch in batches)
    make_cpu.assert_not_called()
    assert gpu_dml.decode.call_count == 2
    assert gpu_dml.decode.call_args.args[0]["cross"].shape == inputs.shape


def test_cpu_draft_variant_is_vendor_specific() -> None:
    """两种 AMD 编码走四步解码，Intel 和 NVIDIA 的 CPU 回退保持两步。"""
    name = "decoder.draft.onnx"
    k4 = "decoder.draft.k4.onnx"
    for vendor in (0x1002, 0x8086, 0x10DE):
        device = OnnxSelection("gpu", WebGPUDevice(vendor, 3), "configured_gpu", "webgpu")
        for selection in (_selection(vendor), device):
            assert onnx_mfr.draft_cpu_path(name, selection) == (k4 if vendor == 0x1002 else name)


def test_draft_manifest_rejects_incomplete_or_mixed_files(tmp_path: Path) -> None:
    """只接受完整的独立草稿图组合，错误清单必须先于路径访问和建图失败。"""
    root = tmp_path / "onnx"
    root.mkdir()
    expected = plus_m_lite._DRAFT_FILES
    for files in (expected - {"draft.data"}, expected - {"decoder.draft.k4.onnx"}, expected | {"decoder.onnx"}):
        (root / "sha256.json").write_text(json.dumps(dict.fromkeys(files, "wrong")))
        with pytest.raises(ValueError, match="manifest"):
            plus_m_lite.load_plus_m_lite(str(tmp_path), "onnx")


def test_shared_weights_restore_every_graph(tmp_path: Path) -> None:
    """按实际内容去重，验证同名但数值不同的权重和不同名称的相同参数都能还原。"""
    import onnx
    from onnx import numpy_helper

    from tools.mfr_onnx_draft.export_pack import share_draft_data

    paths = []
    for i in range(2):
        src = h.make_tensor_value_info("input", T.FLOAT, [1, 256])
        dst = h.make_tensor_value_info("output", T.FLOAT, [1, 256])
        first = numpy_helper.from_array(np.ones((1, 256), dtype=np.float32), f"common{i}")
        second = numpy_helper.from_array(np.full((1, 256), i + 2, dtype=np.float32), "branch")
        graph = h.make_graph(
            [h.make_node("Sum", ["input", first.name, second.name], ["output"])], "shared", [src], [dst], [first, second]
        )
        path = tmp_path / f"decoder{i}.onnx"
        onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path)
        paths.append(path)
    data = share_draft_data(paths)
    assert data.stat().st_size == 3 * 1024
    for i, path in enumerate(paths):
        out = create_ort_session(str(path)).run(None, {"input": np.ones((1, 256), np.float32)})
        assert np.all(out[0] == i + 4)


@pytest.mark.parametrize("mac,limit", [(True, 12), (True, 2), (True, 1), (False, 12), (False, 2)])
def test_cpu_budget_shared_across_encoding_and_decoding(
    mac: bool,
    limit: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """单图并行时每个会话请求只有一个线程，合批解码保留原序，两个阶段不重叠。"""
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"PostProcess": {"character_dict": []}}))
    monkeypatch.setattr(cpu_threads, "effective_cpu_count", lambda: 32)
    monkeypatch.setattr(mfr, "is_mac_environment", lambda: mac)
    monkeypatch.setattr(mfr, "is_apple_silicon_cpu", lambda: mac)
    monkeypatch.setattr(mfr, "resolve_model_device", Mock(return_value=RuntimeDevice(OnnxSelection())))
    monkeypatch.setattr(mfr, "UniMERNetDecode", Mock())
    monkeypatch.setattr(mfr, "try_create_fp16_encoder", Mock(return_value=None))
    cap = min(4, limit)
    encoder = Mock()
    encoder.get_inputs.return_value = [SimpleNamespace(name="x")]
    encoder.get_outputs.return_value = [SimpleNamespace(name="cross")]
    encoder.get_providers.return_value = ["CPUExecutionProvider"]
    barrier = Barrier(cap if mac else 1)

    def encode(_: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """同步首组请求，确保代码使用设定的并行度，且每份结果来自对应的输入。"""
        barrier.wait(timeout=5)
        return [feeds["x"] + 33]

    encoder.run.side_effect = encode
    make_encoder = Mock(return_value=encoder)
    make_decoder = Mock()
    monkeypatch.setattr(mfr, "ort_session", make_encoder)
    monkeypatch.setattr(mfr, "create_ort_session", make_decoder)
    monkeypatch.setattr(mfr, "CPUBlockDecoder", Mock())
    model = mfr.PPFormulaNetPlusMONNX(
        "encoder.onnx",
        str(config),
        intra_op_num_threads=limit,
        decoder_path="decoder.draft.onnx",
        lite=plus_m_lite.LiteVocabulary(np.arange(25600, dtype=np.int32)),
        draft=True,
    )
    assert model._encoder_workers * make_encoder.call_args.kwargs["intra_op_num_threads"] == cap
    assert make_decoder.call_args.kwargs["intra_op_num_threads"] == cap
    assert not model._can_pipeline()
    x = np.arange(4, dtype=np.float32).reshape(4, 1, 1, 1)
    np.testing.assert_array_equal(model._encode(x, 8)["cross"], x + 33)
    assert encoder.run.call_count == (4 if mac else 1)


def test_draft_gpu_uploads_stay_single_threaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """在非默认 DML 卡上，上传图和主验证图都不能从环境继承过大的线程池。"""
    from mineru.model.runtime.onnx import DirectMLSession

    adapter = GpuAdapter(1, "luid", "RTX", 0x10DE, 4, 0)
    native = Mock()
    native.get_inputs.return_value = [SimpleNamespace(shape=[8, 2]), SimpleNamespace(shape=[8, 2])]
    native.get_outputs.return_value = [SimpleNamespace(name="draft", shape=[8, 2, 1])]
    sessions = Mock(side_effect=[DirectMLSession(native) for _ in range(3)])
    monkeypatch.setattr(onnx_gpu_decoder, "create_ort_session", sessions)
    decoder = onnx_gpu_decoder.FP16BlockDecoder(Path("decoder.dml.draft.onnx"), adapter, spacing=None)
    assert decoder.width == 2 and sessions.call_count == 3
    for call in sessions.call_args_list:
        assert call.kwargs["adapter"] is adapter
        assert call.kwargs["intra_op_num_threads"] == call.kwargs["inter_op_num_threads"] == 1


@pytest.mark.parametrize("vendor,steps", [(0x8086, 2), (0x1002, 4), (0x1234, 2)])
@pytest.mark.parametrize("ep", ["dml", "webgpu"])
@pytest.mark.parametrize("budget", [2, 16])
def test_draft_gpu_prefetch_with_four_thread_cpu_decode(
    vendor: int, steps: int, ep: str, budget: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """仅已验证的四线程路径允许跨批预取，GPU 失效时仍禁止 CPU 编码。"""
    from mineru.model.runtime import onnx, onnx_device

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"PostProcess": {"character_dict": []}}))
    route = _selection(vendor)
    if ep == "webgpu":
        route = OnnxSelection("gpu", WebGPUDevice(vendor, 3), "configured_gpu", ep)
    provider = "DmlExecutionProvider" if ep == "dml" else "WebGpuExecutionProvider"
    monkeypatch.setattr(cpu_threads, "effective_cpu_count", lambda: budget)
    monkeypatch.setenv("MINERU_INTRA_OP_NUM_THREADS", "12")
    monkeypatch.setenv("MINERU_INTER_OP_NUM_THREADS", "12")
    monkeypatch.setattr(mfr, "resolve_model_device", Mock(return_value=RuntimeDevice(route)))
    monkeypatch.setattr(mfr, "UniMERNetDecode", Mock())
    monkeypatch.setattr(onnx_device, "confirm_gpu_session", Mock())
    cpu_encoder = Mock(side_effect=AssertionError("不可调用 CPU 编码器"))
    monkeypatch.setattr(mfr, "ort_session", cpu_encoder)
    encoder, cast, cpu_session = Mock(), Mock(), Mock()
    encoder.get_outputs.return_value = [SimpleNamespace(name="cross")]
    encoder.get_inputs.return_value = [SimpleNamespace(name="image")]
    encoder.get_providers.return_value = [provider]
    cpu_session.get_providers.return_value = ["CPUExecutionProvider"]
    make_gpu = Mock(side_effect=[cast, encoder])
    monkeypatch.setattr(onnx, "create_ort_session", make_gpu)
    make_decoder = Mock(return_value=cpu_session)
    monkeypatch.setattr(mfr, "create_ort_session", make_decoder)
    decoder = Mock()
    monkeypatch.setattr(mfr, "CPUBlockDecoder", Mock(return_value=decoder))
    calls = []
    threads = min(budget, 4)
    overlap = threads == 4 and vendor in {0x8086, 0x1002}
    barrier = Barrier(2, timeout=5)

    def encode(_: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """只允许选定的半精度设备做编码，最后一个 DirectML 批次需要补位。"""
        calls.append("gpu")
        if overlap and calls.count("gpu") == 2:
            barrier.wait()
        assert feeds["image"].dtype == np.float16
        return [feeds["image"]]

    def promote(_: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """交叉注意力缓存只转换精度，保持真实行数。"""
        calls.append("cast")
        return [feeds["cross"].astype(np.float32)]

    def decode(feeds: dict[str, np.ndarray]) -> np.ndarray:
        """预取时首批解码必须遇到第二批编码，尾批只处理有效行。"""
        calls.append("cpu")
        if overlap and len(feeds["cross"]) == 8:
            barrier.wait()
        return np.tile([[0, 55, 2]], (len(feeds["cross"]), 1))

    encoder.run.side_effect = encode
    cast.run.side_effect = promote
    decoder.decode.side_effect = decode
    model = mfr.PPFormulaNetPlusMONNX(
        "encoder.onnx",
        str(config),
        decoder_path="decoder.draft.onnx",
        lite=plus_m_lite.LiteVocabulary(np.arange(25600, dtype=np.int32)),
        draft=True,
    )
    for call in make_gpu.call_args_list:
        assert call.kwargs["intra_op_num_threads"] == call.kwargs["inter_op_num_threads"] == 1
    assert make_gpu.call_args.kwargs["adapter"] is route.adapter
    assert make_decoder.call_args.args[0] == ("decoder.draft.k4.onnx" if steps == 4 else "decoder.draft.onnx")
    assert make_decoder.call_args.kwargs["intra_op_num_threads"] == threads
    assert make_decoder.call_args.kwargs["sess_options"].inter_op_num_threads == 1
    assert model._can_pipeline() is overlap
    model._preprocess = Mock(return_value=np.ones((1, 1, 1, 1), np.float32))
    model._decode_tokens = Mock(return_value="x")
    assert model._infer_batch([np.ones((5, 5))] * 9) == ["x"] * 9
    if overlap:
        assert calls[:2] == ["gpu", "cast"] and calls[-2:] == ["cast", "cpu"]
    else:
        assert calls == ["gpu", "cast", "cpu"] * 2
    assert len(encoder.run.call_args.args[1]["image"]) == (8 if ep == "dml" else 1)
    assert len(decoder.decode.call_args.args[0]["cross"]) == 1
    encoder.run.side_effect = ArithmeticError("device lost")
    with pytest.raises(RuntimeError, match="CPU encoding is disabled"):
        model._run_batch(np.ones((1, 1, 1, 1)), 8)
    cpu_encoder.assert_not_called()
    assert decoder.decode.call_count == 2
