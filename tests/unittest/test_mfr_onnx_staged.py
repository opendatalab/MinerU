"""用小型真实 ONNX Loop 覆盖分段、缓存、原行号及跨设备接口。"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import onnx
import pytest
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper

from mineru.model.mfr import onnx_gpu_decoder, onnx_graph
from mineru.model.mfr import pp_formulanet_plus_m_onnx as mfr
from mineru.model.runtime import onnx as runtime_onnx
from mineru.model.runtime import onnx_device, onnx_mfr
from mineru.model.runtime.device_types import OnnxSelection, RuntimeDevice
from mineru.model.runtime.onnx import create_ort_session
from mineru.model.runtime.webgpu import WebGPUDevice
from mineru.model.runtime.windows_gpu import GpuAdapter


def _source(path: Path) -> Path:
    """构造与导出脚本同契约的单步图。每行像素值指定终止位置，负数产生循环。"""
    info, node = h.make_tensor_value_info, h.make_node
    cross = [f"encoder/cross_{i}_{j}" for i in range(6) for j in range(2)]
    values = {
        "initial_condition": True,
        "zero_index": [0],
        "one_dim": [1],
        "cache_dims": [16, 0, 32],
        "axes_one": [1],
        "pad": 1,
        "eos": 2,
        "trip_count": 2560,
        "forced_iteration": 1535,
        "time_axis": 2,
        "first": 3,
        "cycle_token": 7,
        "negative": 0,
    }
    cache = [f"kv_{i}" for i in range(12)]
    body = h.make_graph(
        [
            node("Shape", [cache[0]], ["size"]),
            node("Gather", ["size", "time_axis"], ["past"]),
            node("Add", ["past", "pad"], ["step"]),
            node("ReduceMean", [cross[0]], ["lengths"], axes=[1, 2, 3], keepdims=0),
            node("Cast", ["lengths"], ["ends"], to=T.INT64),
            node("Equal", ["step", "ends"], ["natural"]),
            node("Equal", ["iteration", "forced_iteration"], ["forced"]),
            node("Or", ["natural", "forced"], ["done"]),
            node("Less", ["ends", "negative"], ["cycle"]),
            node("Add", ["step", "first"], ["next_id"]),
            node("Where", ["cycle", "cycle_token", "next_id"], ["value"]),
            node("Where", ["done", "eos", "value"], ["predicted"]),
            node("Where", ["active", "predicted", "pad"], ["ids"]),
            node("Unsqueeze", ["ids", "axes_one"], ["next_token"]),
            node("Concat", ["history", "next_token"], ["next_history"], axis=1),
            node("Not", ["done"], ["incomplete"]),
            node("And", ["active", "incomplete"], ["live"]),
            node("Cast", ["live"], ["mask"], to=T.INT64),
            node("ReduceMax", ["mask"], ["any_live"], keepdims=0),
            node("Cast", ["any_live"], ["continue"], to=T.BOOL),
            node("Concat", [cache[0], cross[0]], ["grown"], axis=2),
            *[node("Identity", ["grown"], [f"out_{i}"]) for i in range(12)],
        ],
        "step",
        [
            info("iteration", T.INT64, []),
            info("condition", T.BOOL, []),
            info("token", T.INT64, ["batch", 1]),
            info("history", T.INT64, ["batch", "length"]),
            info("active", T.BOOL, ["batch"]),
            *[info(key, T.FLOAT, ["batch", 16, "past", 32]) for key in cache],
        ],
        [
            info("continue", T.BOOL, []),
            info("next_token", T.INT64, ["batch", 1]),
            info("next_history", T.INT64, ["batch", "next_length"]),
            info("live", T.BOOL, ["batch"]),
            *[info(f"out_{i}", T.FLOAT, ["batch", 16, "next_past", 32]) for i in range(12)],
        ],
    )
    graph = h.make_graph(
        [
            *[node("Identity", ["encoder/image"], [name]) for name in cross],
            node("Shape", ["encoder/image"], ["image_shape"]),
            node("Gather", ["image_shape", "zero_index"], ["batch_dim"]),
            node("Concat", ["batch_dim", "one_dim"], ["token_shape"], axis=0),
            node("Concat", ["batch_dim", "cache_dims"], ["cache_shape"], axis=0),
            node("ConstantOfShape", ["token_shape"], ["bos"], value=numpy_helper.from_array(np.array([0], np.int64))),
            node("ConstantOfShape", ["batch_dim"], ["unfinished"], value=numpy_helper.from_array(np.array([True]))),
            node("ConstantOfShape", ["cache_shape"], ["empty_cache"]),
            node(
                "Loop",
                ["trip_count", "initial_condition", "bos", "bos", "unfinished", *(["empty_cache"] * 12)],
                ["last_token", "token_ids", "final_active", *[f"final_{i}" for i in range(12)]],
                body=body,
            ),
        ],
        "PP-FormulaNet_plus-M_from_torch",
        [info("encoder/image", T.FLOAT, ["batch", 16, 1, 32])],
        [info("token_ids", T.INT64, ["batch", "length"])],
        [numpy_helper.from_array(np.asarray(value), key) for key, value in values.items()],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


def test_attention_uses_selected_rows_for_both_cross_caches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """选取非连续行续写，确认 K、V 同时缩批，且各头的注意力与独立计算一致。"""
    base = "decoder//decoder/decoder/layers.0/"
    q = base + "encoder_attn/Mul_output_0"
    result = base + "encoder_attn/Reshape_5_output_0"
    info = h.make_tensor_value_info
    cross = [f"encoder/cross_{i}_{j}" for i in range(6) for j in range(2)]
    body = h.make_graph(
        [h.make_node("Identity", [q], [result])],
        "step",
        [info(q, T.FLOAT, ["batch", 1, 512])],
        [info(result, T.FLOAT, ["batch", 1, 512])],
    )
    graph = h.make_graph([], "test", [], [])
    # 未识别的导出版本必须保持原样。只在本测试中允许改写这个最小的单层投影。
    original = body.SerializeToString(deterministic=True)
    onnx_graph._simplify_attention(graph, body)
    assert body.SerializeToString(deterministic=True) == original and not graph.initializer
    monkeypatch.setattr(onnx_graph, "_STEP_SHA256", hashlib.sha256(original).hexdigest())
    onnx_graph._simplify_attention(graph, body)
    selected = ["s512_" + name for name in cross]
    stage = onnx_graph._stage_body(body, "s512_", selected)
    stage.initializer.extend(graph.initializer)
    stage.input.extend(info(name, T.FLOAT, ["s512_batch", 16, 3, 32]) for name in selected[:2])
    path = tmp_path / "attention.onnx"
    onnx.save(h.make_model(stage, opset_imports=[h.make_opsetid("", 17)], ir_version=8), path)
    onnx.checker.check_model(str(path))
    session = create_ort_session(str(path), intra_op_num_threads=1)
    rng = np.random.default_rng(23)
    query = rng.standard_normal((2, 1, 512), dtype=np.float32)
    k, v = rng.standard_normal((2, 4, 16, 3, 32), dtype=np.float32)[:, [1, 3]]
    actual = session.run(None, {q: query, selected[0]: k, selected[1]: v})[0]
    scores = query.reshape(2, 16, 1, 32) @ k.swapaxes(2, 3)
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    expected = weights / weights.sum(axis=-1, keepdims=True) @ v
    np.testing.assert_allclose(actual, expected.reshape(2, 1, 512), atol=2e-6)


def test_segmented_loop_keeps_rows_history_and_limits(tmp_path: Path) -> None:
    """跨越四处分段边界，包含中间退出、精确重复、强制结束和全批提前结束。"""
    source = _source(tmp_path / "mfr.onnx")
    first, second = tmp_path / "encoder.onnx", tmp_path / "decoder.onnx"
    assert onnx_graph.split_formula_model(source, first, second)
    encoder = create_ort_session(str(first), intra_op_num_threads=1)
    decoder = create_ort_session(str(second), intra_op_num_threads=1)
    assert sum(n.op_type == "Loop" for n in onnx.load(second).graph.node) == 5
    for lengths in ([1, 10], [-1], [1537, 512, -1, 1024, 2049, 513, 3000, 1536], [257]):
        inputs = np.broadcast_to(np.asarray(lengths, dtype=np.float32)[:, None, None, None], (len(lengths), 16, 1, 32))
        cross = encoder.run(None, {"encoder/image": inputs})
        result = decoder.run(None, {item.name: kv for item, kv in zip(decoder.get_inputs(), cross, strict=True)})[0]
        ends = [512 if n < 0 else min(n, 2560) for n in lengths]
        assert result.shape == (len(lengths), max(ends) + 1)
        for row, n, end in zip(result, lengths, ends, strict=True):
            assert row[0] == 0 and row[end] == 2 and np.all(row[end + 1 :] == 1)
            np.testing.assert_array_equal(row[1:end], 7 if n < 0 else np.arange(4, end + 3))


@pytest.mark.parametrize("provider", ["DmlExecutionProvider", "WebGpuExecutionProvider", "CPUExecutionProvider"])
@pytest.mark.parametrize(("count", "batch_size"), [(1, 8), (7, 8), (8, 8), (11, 8), (7, 4), (9, 32)])
def test_encoder_tail_decodes_only_valid_rows(
    provider: str, count: int, batch_size: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """使用实际会话提供方决定补位。GPU 回退 CPU 后不补位，解码器也不处理空图。"""
    config = tmp_path / "mfr.yml"
    config.write_text("PostProcess:\n  character_dict: []\n")
    names = [SimpleNamespace(name=f"cross_{i}") for i in range(12)]
    encoded, decoded = [], []

    def encode(_: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """每个缓存都保留输入行号和层标记，便于验证回填。"""
        values = feeds["image"][:, 0, 0, 0]
        encoded.append(values.tolist())
        return [values[:, None] + i for i in range(len(names))]

    def decode(_: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """解码器的每一份输入都必须剔除零值占位行。"""
        values = feeds["cross_0"]
        assert np.all(values > 0)
        for i, entry in enumerate(names):
            np.testing.assert_array_equal(feeds[entry.name], values + i)
        decoded.append(len(values))
        return [values.astype(np.int64)]

    encoder = SimpleNamespace(
        get_providers=lambda: [provider],
        get_inputs=lambda: [SimpleNamespace(name="image")],
        get_outputs=lambda: names,
        run=encode,
    )
    decoder = SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"], get_inputs=lambda: names, run=decode)
    monkeypatch.setattr(mfr, "resolve_model_device", Mock(return_value=RuntimeDevice(OnnxSelection())))
    monkeypatch.setattr(mfr, "ort_session", Mock(return_value=encoder))
    create_cpu = Mock(return_value=decoder)
    monkeypatch.setattr(mfr, "create_ort_session", create_cpu)
    monkeypatch.setattr(mfr, "UniMERNetDecode", Mock())
    progress = MagicMock()
    monkeypatch.setattr(mfr, "tqdm", progress)
    model = mfr.PPFormulaNetPlusMONNX("encoder.onnx", str(config), decoder_path="decoder.onnx", intra_op_num_threads=2)
    monkeypatch.setattr(model, "_preprocess", lambda img: np.full((1, 1, 2, 2), img.shape[0]) if img.size else None)
    monkeypatch.setattr(model, "_decode_tokens", lambda row: str(row[0]))
    crops = [np.ones((n, n, 3)) for n in range(count, -1, -1)]
    assert model._infer_batch(crops, batch_size) == [str(i) for i in range(count, 0, -1)] + [""]
    step = min(batch_size, 8)
    assert decoded == [min(count - i, step) for i in range(0, count, step)]
    assert [len(ids) for ids in encoded] == ([step] * len(decoded) if provider == "DmlExecutionProvider" else decoded)
    assert [i for ids in encoded for i in ids if i] == list(range(1, count + 1))
    create_cpu.assert_called_once_with("decoder.onnx", intra_op_num_threads=2)
    assert model._cpu_tail_session is None
    updates = progress.return_value.__enter__.return_value.update.call_args_list
    assert [call.args[0] for call in updates] == decoded


def test_fp16_cache_only_accepts_verified_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只派生已知编码器，并发命中、损坏重建和生成失败均保留原始 FP32 文件。"""
    from mineru.model import _release, registry

    source = tmp_path / "encoder.onnx"
    graph = h.make_graph(
        [h.make_node("Add", ["image", "bias"], ["output"])],
        "encoder",
        [h.make_tensor_value_info("image", T.FLOAT, ["batch", 2])],
        [h.make_tensor_value_info("output", T.FLOAT, ["batch", 2])],
        [numpy_helper.from_array(np.array([0.125, -1], np.float32), "bias")],
    )
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9), source)
    original = source.read_bytes()
    monkeypatch.setattr(onnx_mfr.get_config().model, "base_dir", str(tmp_path))
    assert onnx_mfr._prepare_fp16_encoder(source) is None
    assert not (tmp_path / ".derived").exists()
    expected = tmp_path / "expected.onnx"
    onnx_graph.convert_fp16_encoder(source, expected)
    half = onnx.load(expected).graph
    assert half.input[0].type.tensor_type.elem_type == half.output[0].type.tensor_type.elem_type == T.FLOAT16
    assert half.initializer[0].data_type == T.FLOAT16
    np.testing.assert_array_equal(numpy_helper.to_array(half.initializer[0]), [0.125, -1])
    raw = np.array([0.125, -1], np.float32)
    prefix, suffix = expected.read_bytes().split(raw.astype("<f2").tobytes())
    template = onnx_mfr.GraphTemplate(
        source.name,
        hashlib.sha256(original).hexdigest(),
        hashlib.sha256(expected.read_bytes()).hexdigest(),
        True,
        [(len(prefix), original.index(raw.tobytes()), raw.nbytes)],
        prefix + suffix,
    )
    load = Mock(return_value=template)
    monkeypatch.setattr(onnx_mfr.GraphTemplate, "load", load)
    from dataclasses import replace

    load.return_value = replace(template, target_sha="0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        onnx_mfr._prepare_fp16_encoder(source)
    assert not list(tmp_path.rglob("encoder.fp16.onnx"))
    load.return_value = template
    convert = Mock(wraps=template.write)
    monkeypatch.setattr(onnx_mfr.GraphTemplate, "write", convert)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(onnx_mfr._prepare_fp16_encoder, [source] * 3))
    target = results[0]
    assert target and target.is_relative_to(tmp_path / ".derived/mfr") and results == [target] * 3
    assert convert.call_count == 1
    installed = registry.MINERU_4_MODELS_ONNX.pp_formulanet_plus_m_encoder
    installed.local_path().parent.mkdir(parents=True)
    installed.local_path().write_bytes(original)
    monkeypatch.setattr(_release, "manifest", lambda _: {installed.relative_path: (len(original), template.source_sha)})
    with monkeypatch.context() as ctx:
        ctx.setattr(onnx_mfr, "digest", Mock(side_effect=AssertionError("缓存命中不应读取 FP32 或 FP16 权重")))
        assert onnx_mfr._prepare_fp16_encoder(installed.local_path()) == target
    source.write_bytes(b"!" * len(original))
    assert onnx_mfr._prepare_fp16_encoder(source) is None
    source.write_bytes(original)
    target.write_bytes(b"broken")
    assert onnx_mfr._prepare_fp16_encoder(source) == target
    assert convert.call_count == 2 and target.read_bytes() == expected.read_bytes()
    assert source.read_bytes() == original


def test_fp16_only_for_recognized_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU 和无法确认的适配器都不生成半精度缓存或创建额外会话。"""
    prepare = Mock()
    monkeypatch.setattr(onnx_mfr, "_prepare_fp16_encoder", prepare)
    for route in (OnnxSelection(), OnnxSelection("gpu", Mock(), "configured_gpu", "webgpu")):
        assert onnx_mfr.try_create_fp16_encoder("encoder.onnx", route, 2) is None
    prepare.assert_not_called()


@pytest.mark.parametrize("failure", ["none", "prepare", "init", "encode", "nonfinite", "cast", "decoder"])
def test_fp16_dml_uses_cpu_cast_and_retries_only_encoder(failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """仅替身设备及带权重的图，真实 ORT Cast 验证多层顺序、尾批、回退范围和并发切换。"""
    config = tmp_path / "mfr.yml"
    config.write_text("PostProcess:\n  character_dict: []\n")
    names = [f"encoder/cross_{i}_{j}" for i in range(6) for j in range(2)]
    kv = [SimpleNamespace(name=k) for k in names]
    adapter = GpuAdapter(2, "luid", "GPU", 0x1002, 1, 0)
    selection = OnnxSelection("gpu", adapter, "configured_gpu", "dml")
    confirm = Mock()
    monkeypatch.setattr(onnx_device, "confirm_gpu_session", confirm)
    monkeypatch.setattr(mfr, "resolve_model_device", Mock(return_value=RuntimeDevice(selection)))
    monkeypatch.setattr(mfr, "UniMERNetDecode", Mock())
    prepare = Mock(return_value=Path("encoder.fp16.onnx"), side_effect=OSError("read-only") if failure == "prepare" else None)
    monkeypatch.setattr(onnx_mfr, "_prepare_fp16_encoder", prepare)
    seen = []

    def encode(_: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """半精度模拟真实的 12 路 KV，FP32 回退必须从未补位、未损失精度的原输入重跑。"""
        x = feeds["image"]
        seen.append((x.dtype, len(x)))
        if x.dtype == np.float16 and failure == "encode":
            raise RuntimeError("DML dispatch failed")
        values = [np.broadcast_to(x + i, (len(x), 16, 144, 32)) for i in range(12)]
        if x.dtype == np.float16 and failure == "nonfinite":
            values[-1] = np.full_like(values[-1], np.nan)
        return values

    def encoder(provider: str) -> SimpleNamespace:
        """使用与 ORT 相同的输入输出名及实际执行提供方。"""
        return SimpleNamespace(
            get_providers=lambda: [provider],
            get_inputs=lambda: [SimpleNamespace(name="image")],
            get_outputs=lambda: kv,
            run=encode,
        )

    def create(path: str | bytes, **options: object) -> object:
        """保留真实的 CPU 转型，只有选中原始适配器才允许创建 FP16 编码会话。"""
        if isinstance(path, bytes):
            assert options == {"intra_op_num_threads": 1, "inter_op_num_threads": 1}
            if failure == "cast":
                return SimpleNamespace(run=Mock(side_effect=RuntimeError("cast failed")))
            return create_ort_session(path, intra_op_num_threads=1, inter_op_num_threads=1)
        assert path == "encoder.fp16.onnx"
        assert options == {"adapter": adapter, "intra_op_num_threads": 2, "model_kind": "mfr"}
        if failure == "init":
            raise RuntimeError("FP16 unavailable")
        return encoder("DmlExecutionProvider")

    def decode(_: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """解码仅接收裁掉占位后的单行 FP32，并且异常不能触发精度切换。"""
        if failure == "decoder":
            raise RuntimeError("decoder failure")
        assert list(feeds) == names
        for i, value in enumerate(feeds.values()):
            assert value.dtype == np.float32 and value.shape == (1, 16, 144, 32)
            assert np.all(value == (1 if failure == "none" else np.float32(1.0001)) + i)
        return [np.array([[0, 2]], np.int64)]

    fallback = Mock(return_value=encoder("CPUExecutionProvider"))
    monkeypatch.setattr(runtime_onnx, "create_ort_session", create)
    monkeypatch.setattr(mfr, "ort_session", fallback)
    monkeypatch.setattr(mfr, "create_ort_session", Mock(return_value=SimpleNamespace(get_inputs=lambda: kv, run=decode)))
    model = mfr.PPFormulaNetPlusMONNX("encoder.onnx", str(config), decoder_path="decoder.onnx", intra_op_num_threads=2)
    inputs = np.full((1, 1, 1, 1), 1.0001, dtype=np.float32)
    if failure == "decoder":
        with pytest.raises(RuntimeError, match="decoder failure"):
            model._run_batch(inputs, 8)
        fallback.assert_not_called()
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(lambda _: model._run_batch(inputs, 8), range(2)))
    assert all(out.tolist() == [[0, 2]] for out in outputs)
    if failure == "none":
        fallback.assert_not_called()
        assert seen == [(np.float16, 8)] * 2
    else:
        fallback.assert_called_once_with("encoder.onnx", intra_op_num_threads=2, model_kind="mfr", selection=selection)
        assert model._kv_cast is None
        assert seen == ([] if failure in ("prepare", "init") else [(np.float16, 8)]) + [(np.float32, 1)] * 2
    if failure in ("prepare", "init"):
        confirm.assert_not_called()
    else:
        confirm.assert_called_once_with(selection)


@pytest.mark.parametrize("backend", ["dml", "webgpu"])
def test_decoder_uses_selected_adapter_only(backend: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """名称与厂商相反，验证只认选中设备的 PCI 厂商号，Linux 还要有对应的物理设备约束。"""
    monkeypatch.setattr(onnx_mfr, "sys", SimpleNamespace(platform="linux" if backend == "webgpu" else "win32"))
    prepare = Mock(return_value=Path("step.onnx"))
    create = Mock()
    monkeypatch.setattr(onnx_mfr, "_prepare_fp16_graph", prepare)
    monkeypatch.setattr(onnx_gpu_decoder, "FP16Decoder", create)
    for vendor in (0x1002, 0x8086, 0, 0x10DE):
        adapter = (
            GpuAdapter(2, "luid", "NVIDIA" if vendor != 0x10DE else "Intel", vendor, 4, 0)
            if backend == "dml"
            else WebGPUDevice(vendor, 4, vulkan_device=(vendor, 4))
        )
        selection = OnnxSelection("gpu", adapter, "configured_gpu", backend)
        result = onnx_mfr.try_create_gpu_decoder("decoder.onnx", selection)
        if vendor != 0x10DE:
            assert result is None
            prepare.assert_not_called()
        else:
            assert result is create.return_value
            create.assert_called_once_with(Path("step.onnx"), adapter)
    unbound = OnnxSelection("gpu", WebGPUDevice(0x10DE, 4), "configured_gpu", "webgpu")
    monkeypatch.setattr(onnx_mfr, "sys", SimpleNamespace(platform="linux"))
    assert onnx_mfr.try_create_gpu_decoder("decoder.onnx", unbound) is None
    prepare.assert_called_once()
    create.side_effect = RuntimeError("unsupported attention")
    assert onnx_mfr.try_create_gpu_decoder("decoder.onnx", selection) is None


@pytest.mark.parametrize("backend", ["dml", "webgpu"])
@pytest.mark.parametrize("failure", [False, True])
def test_gpu_decoder_retry_and_tail(backend: str, failure: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """半精度直传有效行，GPU 异常只切换一次，原批与后续批均走 FP32 编码及 CPU 解码。"""
    config = tmp_path / "config.yml"
    config.write_text("PostProcess:\n  character_dict: []\n")
    adapter = (
        GpuAdapter(1, "luid", "GPU", 0x10DE, 4, 0) if backend == "dml" else WebGPUDevice(0x10DE, 4, vulkan_device=(0x10DE, 4))
    )
    selection = OnnxSelection("gpu", adapter, "configured_gpu", backend)
    name = "encoder/cross_0_0"
    fields = [SimpleNamespace(name=name)]
    calls = []

    def run(_: object, inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        """保留原图输入及填充行数，验证重试没有重复使用低精度数据。"""
        x = inputs["image"]
        calls.append((x.dtype, len(x)))
        return [x]

    def encoder(provider: str) -> SimpleNamespace:
        """用输入值代替特征，便于验证同批原始数据。"""
        return SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="image")],
            get_outputs=lambda: fields,
            get_providers=lambda: [provider],
            run=run,
        )

    provider = "DmlExecutionProvider" if backend == "dml" else "WebGpuExecutionProvider"
    gpu = Mock()
    gpu.decode.return_value = np.array([[0, 2]])
    if failure:
        gpu.decode.side_effect = RuntimeError("dispatch")
    cpu = Mock()
    cpu.get_inputs.return_value = fields
    cpu.run.return_value = [np.array([[0, 3, 2]])]
    create = Mock(return_value=cpu)
    cast = Mock()
    monkeypatch.setattr(mfr, "resolve_model_device", Mock(return_value=RuntimeDevice(selection)))
    monkeypatch.setattr(mfr, "UniMERNetDecode", Mock())
    monkeypatch.setattr(onnx_mfr, "_prepare_fp16_encoder", Mock(return_value=Path("encoder.fp16.onnx")))
    monkeypatch.setattr(onnx_device, "confirm_gpu_session", Mock())
    sessions = Mock(side_effect=[cast, encoder(provider)])
    monkeypatch.setattr(runtime_onnx, "create_ort_session", sessions)
    monkeypatch.setattr(mfr, "try_create_gpu_decoder", Mock(return_value=gpu))
    monkeypatch.setattr(mfr, "create_ort_session", create)
    monkeypatch.setattr(mfr, "ort_session", Mock(return_value=encoder("CPUExecutionProvider")))
    model = mfr.PPFormulaNetPlusMONNX("encoder.onnx", str(config), decoder_path="decoder.onnx")
    assert sessions.call_args.kwargs["adapter"] is adapter
    assert model._decoder_session is None and not model.cpu_tail_enabled
    x = np.full((1, 1, 1, 1), 1.0001, np.float32)
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda _: model._run_batch(x, 8), range(2)))
    assert all(row.tolist() == ([[0, 3, 2]] if failure else [[0, 2]]) for row in rows)
    first = gpu.decode.call_args.args[0][name]
    assert first.shape == x.shape and first.dtype == np.float16
    cast.run.assert_not_called()
    half = (np.float16, 8 if backend == "dml" else 1)
    if failure:
        gpu.decode.assert_called_once()
        create.assert_called_once()
        assert calls == [half, (np.float32, 1), (np.float32, 1)]
        np.testing.assert_array_equal(cpu.run.call_args.args[1][name], x)
    else:
        assert calls == [half, half]
        create.assert_not_called()


def test_gpu_loop_limits_padding_and_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """以真实 ORT I/O 绑定重放提前结束、周期重复和触顶三行，复用会话再跑单行尾批。"""
    info = h.make_tensor_value_info
    graph = h.make_graph(
        [
            h.make_node("Mul", ["pos", "slope"], ["scaled"]),
            h.make_node("Add", ["scaled", "offset"], ["ids"]),
            h.make_node("Identity", ["past_0_0"], ["decoder/present_0_0"]),
        ],
        "test_step",
        [
            info("token", T.INT64, [8, 1]),
            info("pos", T.INT64, [1, 1]),
            info("lens", T.INT32, [8]),
            info("total", T.INT32, [1]),
            info("past_0_0", T.FLOAT16, [1]),
            info("encoder/cross_0_0_mem", T.FLOAT16, [1]),
        ],
        [info("ids", T.INT64, [8, 1]), info("decoder/present_0_0", T.FLOAT16, [1])],
        [
            numpy_helper.from_array(np.array([0, 0, 1, 0, 0, 0, 0, 0], np.int64)[:, None], "slope"),
            numpy_helper.from_array(np.array([2, 5, 7, 2, 2, 2, 2, 2], np.int64)[:, None], "offset"),
        ],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    native = create_ort_session(model.SerializeToString())
    monkeypatch.setattr(onnx_gpu_decoder, "create_ort_session", Mock(return_value=runtime_onnx.WebGPUSession(native)))
    decoder = onnx_gpu_decoder.FP16Decoder(Path("step.onnx"), WebGPUDevice(0x10DE, 4))
    decoder.names = ["0_0"]

    def upload(_: np.ndarray) -> runtime_onnx.ort.OrtValue:
        """缩小测试图的缓存张量，数据和绑定都留在 CPU。"""
        return runtime_onnx.ort.OrtValue.ortvalue_from_numpy(np.zeros(1, np.float16))

    device = Mock(side_effect=upload)
    monkeypatch.setattr(decoder, "_device", device)
    x = np.zeros((3, 16, 144, 32), np.float16)
    ids = decoder.decode({"encoder/cross_0_0": x})
    assert ids.shape == (3, 2561)
    assert ids[0, 1] == 2 and (ids[0, 2:] == 1).all()
    assert (ids[1, 1:512] == 5).all() and ids[1, 512] == 2 and (ids[1, 513:] == 1).all()
    assert ids[2, 1] == 9 and ids[2, -2] == 2567 and ids[2, -1] == 2
    assert decoder.decode({"encoder/cross_0_0": x[:1]}).tolist() == [[0, 2]]
    assert device.call_count == 3


def test_dml_secondary_adapter_owns_uploads(monkeypatch: pytest.MonkeyPatch) -> None:
    """非默认卡的解码、交叉 KV 和自注意力缓存都要在同一 DXGI 适配器上创建。"""
    adapter = GpuAdapter(1, "luid", "GPU", 0x10DE, 4, 0)
    native = [Mock() for _ in range(3)]
    sessions = Mock(side_effect=[runtime_onnx.DirectMLSession(s) for s in native])
    monkeypatch.setattr(onnx_gpu_decoder, "create_ort_session", sessions)
    decoder = onnx_gpu_decoder.FP16Decoder(Path("step.onnx"), adapter)
    assert sessions.call_count == 3
    assert all(call.kwargs == {"adapter": adapter, "model_kind": "mfr"} for call in sessions.call_args_list)
    for index, rank in enumerate((3, 4), start=1):
        transfer = onnx.load_from_string(sessions.call_args_list[index].args[0])
        onnx.checker.check_model(transfer)
        assert len(transfer.graph.input[0].type.tensor_type.shape.dim) == rank
        binding = native[index].io_binding.return_value
        output = Mock()
        output.device_name.return_value = "DML"
        binding.get_outputs.return_value = [output]
        assert decoder._device(np.zeros((1,) * rank, np.float16)) is output
        native[index].run_with_iobinding.assert_called_once_with(binding)
        binding.synchronize_outputs.assert_called_once()


def test_pipeline_across_decoder_segments(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """真实 ORT 分段图跨批执行，模拟 DML 批宽，检查所有 token、终止符和末批补位。"""
    source = _source(tmp_path / "mfr.onnx")
    first, second = tmp_path / "encoder.onnx", tmp_path / "decoder.onnx"
    assert onnx_graph.split_formula_model(source, first, second)
    encoder = create_ort_session(str(first), intra_op_num_threads=1)
    decoder = create_ort_session(str(second), intra_op_num_threads=1)
    model = object.__new__(mfr.PPFormulaNetPlusMONNX)
    model.session = SimpleNamespace(get_providers=lambda: ["DmlExecutionProvider"], run=encoder.run)
    model._decoder_path = str(second)
    model._decoder_session = decoder
    model._kv_cast = None
    model._cross_names = [item.name for item in encoder.get_outputs()]
    model.input_name = encoder.get_inputs()[0].name
    monkeypatch.setattr(model, "_preprocess", lambda value: value)
    monkeypatch.setattr(model, "_decode_tokens", lambda row: row.tobytes().hex())
    lengths = [1, 513, 1025, -1, 1537, 2049, 3000]
    inputs = [np.full((1, 16, 1, 32), length, dtype=np.float32) for length in lengths]
    expected = []
    for start in range(0, len(inputs), 2):
        tokens = model._run_batch(np.concatenate(inputs[start : start + 2]), 2)
        expected.extend(row.tobytes().hex() for row in tokens)
    assert model._infer_batch(inputs, 2) == expected
