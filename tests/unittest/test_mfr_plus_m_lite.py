"""验证轻量 Plus-M 的双词表、模型导出、按需加载与长公式保护。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import onnx
import pytest
from onnx import TensorProto as T, helper, numpy_helper
from tokenizers import Tokenizer, models

from mineru.config import get_config, load_config
from mineru.model.mfr import onnx_gpu_decoder, plus_m_lite
from mineru.model.mfr.pp_formulanet.processors import (
    LatexImageFormat,
    UniMERNetDecode,
    UniMERNetImgDecode,
    UniMERNetTestTransform,
)
from mineru.model.runtime import hybrid
from mineru.model.runtime.contracts import AtomicModelName
from mineru.model.runtime.onnx import WebGPUSession, create_ort_session
from mineru.model.runtime.webgpu import WebGPUDevice
from scripts.export_plus_m_lite import (
    _export_config,
    _guard_spacing,
    _original_ids,
    _reduce_logits_copy,
    _share_weights,
    export,
    pack_channels,
)


def test_frozen_vocabulary_protects_special_tokens_and_chinese() -> None:
    """原表中特殊标记与“资”的两个字节级词条都要保留，防止误用前缀或另一版同长映射。"""
    ids = _original_ids()
    assert ids.shape == (25600,) and ids.dtype == np.int32
    np.testing.assert_array_equal(ids[:23], np.arange(23))
    assert np.all(np.diff(ids) > 0) and 25600 < ids[-1] < 50000
    np.testing.assert_array_equal(ids[np.searchsorted(ids, [187, 12139])], [187, 12139])
    ids[24:26] = ids[24:26][::-1]
    with pytest.raises(ValueError, match="mapping"):
        plus_m_lite.validate_original_ids(ids)


def test_decode_restores_original_ids_once() -> None:
    """紧凑编号只映射预测结果，原表标签、首个 EOS 和整批 padding 不随之改变。"""
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "y": 3, "x": 4, "资": 5}
    tokenizer = Tokenizer(models.WordLevel(vocab))
    tokenizer.add_special_tokens(["<s>", "<pad>", "</s>"])
    config = {"fast_tokenizer_file": json.loads(tokenizer.to_str())}
    full = UniMERNetDecode(config)
    compact = UniMERNetDecode(config, original_ids=np.array([0, 1, 2, 4, 5], np.int32))
    tokens = np.array([[0, 3, 2, 4], [0, 4, 2, 1]])
    labels = np.array([[0, 4, 2, 5], [0, 5, 2, 1]])
    assert full(tokens) == ["y", "x"]
    assert compact(tokens, labels) == (["x", "资"], ["x", "资"])
    for invalid in (-1, 5):
        with pytest.raises(ValueError, match="out of range"):
            compact(np.array([[0, invalid, 2]]))


def test_continuation_only_stops_unbroken_spacing() -> None:
    """用真实 ORT 验证两个起始相位、矩阵零行、中间插入数字、正常结束和已完成行。"""
    patterns = plus_m_lite.LiteVocabulary(_original_ids()).spacing_patterns()
    assert patterns is not None
    assert plus_m_lite.LiteVocabulary(None).spacing_patterns() is None
    matrix = np.resize(np.array([100, 32, 100, 32, 82, 82], np.int64), 256)
    rows = np.stack([*patterns, matrix, patterns[0], patterns[0], patterns[0]])
    rows[3, 128] = 17
    rows[4, -1] = 2
    info = helper.make_tensor_value_info
    graph = helper.make_graph(
        [helper.make_node("Where", ["active", "predicted", "pad"], ["next_ids"])],
        "guard",
        [
            info("iteration", T.INT64, []),
            info("history", T.INT64, [None, None]),
            info("predicted", T.INT64, [None]),
            info("active", T.BOOL, [None]),
        ],
        [info("next_ids", T.INT64, [None])],
        [
            numpy_helper.from_array(np.array(value, np.int64), name)
            for name, value in (("pad", 1), ("eos", 2), ("axes_one", [1]), ("tail_end", [2**63 - 1]))
        ],
    )
    _guard_spacing(graph, patterns)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    session = create_ort_session(model.SerializeToString(), intra_op_num_threads=1)
    for iteration in (254, 255, 256):
        feeds = {
            "iteration": np.array(iteration, np.int64),
            "history": rows[:, :-1],
            "predicted": rows[:, -1],
            "active": np.array([True] * 5 + [False]),
        }
        expected = rows[:, -1].copy()
        expected[-1] = 1
        if iteration == 255:
            expected[:2] = 2
        np.testing.assert_array_equal(session.run(None, feeds)[0], expected)


def test_gpu_loop_spacing_and_matrix_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    """用 CPU 上的真实 ORT 绑定回放单步 GPU 循环，只有间距行提前结束，矩阵随后自然结束。"""
    patterns = plus_m_lite.LiteVocabulary(_original_ids()).spacing_patterns()
    assert patterns is not None
    plan = np.broadcast_to(np.arange(805, dtype=np.int64)[:, None] + 3, (805, 8)).copy()
    # 第一步传给位置嵌入的下标是 2。前 512 步正常，之后两行循环、一行重复矩阵单元格。
    plan[514:770, :2] = patterns.T
    plan[514:770, 2] = np.resize([38, 243, 28, 243], 256)
    plan[804] = 2
    info = helper.make_tensor_value_info
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["plan", "pos"], ["row"], axis=0),
            helper.make_node("Reshape", ["row", "shape"], ["ids"]),
        ],
        "replay",
        [
            info("token", T.INT64, [8, 1]),
            info("pos", T.INT64, [1, 1]),
            info("lens", T.INT32, [8]),
            info("total", T.INT32, [1]),
        ],
        [info("ids", T.INT64, [8, 1])],
        [numpy_helper.from_array(plan, "plan"), numpy_helper.from_array(np.array([8, 1], np.int64), "shape")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    session = create_ort_session(model.SerializeToString(), intra_op_num_threads=1)
    monkeypatch.setattr(onnx_gpu_decoder, "create_ort_session", Mock(return_value=WebGPUSession(session)))
    for spacing in (None, patterns):
        decoder = onnx_gpu_decoder.FP16Decoder(Path("step.onnx"), WebGPUDevice(0x10DE, 4), spacing=spacing)
        decoder.names = []
        tokens = decoder.decode({"encoder/cross_0_0": np.zeros((3, 1))})
        expected = plan[2:, :3].T.copy()
        if spacing is not None:
            expected[:2, 767] = 2
            expected[:2, 768:] = 1
        np.testing.assert_array_equal(tokens[:, 1:], expected)


def _conv() -> np.ndarray:
    """两轴均含不连续的零通道，并保留最小非零半精度数。"""
    weights = np.zeros((64, 32, 3, 3), dtype=np.float16)
    weights[3::7, 2::5, 1, 1] = 0.25
    weights[-1, -1, 0, 0] = 2**-24
    return weights


def test_config_requires_all_token_ids(tmp_path: Path) -> None:
    """即使词条数量正确，最高 ID 被重排成重复值也应拒绝导出。"""
    metadata = {"model": {"vocab": {str(i): i for i in range(50000)}}}
    config = {"PostProcess": {"character_dict": {"fast_tokenizer_file": metadata}}, "note": "保留全部配置"}
    source = tmp_path / "PP-FormulaNet_plus-M_inference.yml"
    source.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    _export_config(tmp_path, tmp_path)
    assert json.loads(source.with_suffix(".json").read_bytes()) == config
    metadata["model"]["vocab"]["49999"] = 0
    source.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="vocabulary"):
        _export_config(tmp_path, tmp_path)


def test_channel_roundtrip_and_unmodified_vocabulary() -> None:
    """仅折叠卷积零通道，词表即使有重复行也不重新编号。"""
    weights = _conv()
    packed, indices = pack_channels(weights)
    assert set(indices) == {0, 1}
    assert packed.nbytes + sum(v.nbytes for v in indices.values()) < weights.nbytes
    for axis in (1, 0):
        packed = np.take(packed, indices[axis], axis=axis)
    np.testing.assert_array_equal(packed, weights)
    vocab = np.zeros((50000, 4), dtype=np.float16)
    vocab[49999, 0] = 1
    for value in (vocab, vocab.T):
        packed, indices = pack_channels(value)
        assert packed is value and not indices


def _conv_graph(dtype: int) -> onnx.ModelProto:
    """用小型卷积模拟浮点回退图和 GPU 半精度图。"""
    info = helper.make_tensor_value_info
    weights = _conv().astype(helper.tensor_dtype_to_np_dtype(dtype))
    graph = helper.make_graph(
        [helper.make_node("Conv", ["image", "kernel"], ["output"])],
        "fixture",
        [info("image", dtype, [1, 32, 4, 4])],
        [info("output", dtype, [1, 64, 2, 2])],
        [numpy_helper.from_array(weights, "kernel")],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def test_onnx_graphs_share_one_external_weight(tmp_path: Path) -> None:
    """真实 ORT 执行两张图，检查图间共用数据文件且没有重复写入。"""
    locations = {}
    data = tmp_path / "encoder.data"
    for dtype in (T.FLOAT, T.FLOAT16):
        name = tmp_path / ("encoder.onnx" if dtype == T.FLOAT else "encoder.fp16.onnx")
        model = _conv_graph(dtype)
        image = np.ones((1, 32, 4, 4), dtype=helper.tensor_dtype_to_np_dtype(dtype))
        expected = create_ort_session(model.SerializeToString(), intra_op_num_threads=1).run(None, {"image": image})[0]
        _share_weights(model, data, locations)
        onnx.save(model, name)
        onnx.checker.check_model(str(name))
        actual = create_ort_session(str(name), intra_op_num_threads=1).run(None, {"image": image})[0]
        np.testing.assert_array_equal(actual, expected)
        assert data.stat().st_size == pack_channels(_conv())[0].nbytes


def test_fp16_zero_signs_survive_constant_folding(tmp_path: Path) -> None:
    """AMD 编码依赖正负零的原始位型，数值相等不足以证明卷积还原正确。"""
    kernel = _conv()
    kernel[1:-1:2, :, 0, 0] = -0.0
    kernel[:, 1::3, 2, 0] = -0.0
    model = _conv_graph(T.FLOAT16)
    graph = model.graph
    graph.initializer[0].CopyFrom(numpy_helper.from_array(kernel, "kernel"))
    del graph.input[:]
    del graph.node[:]
    graph.output[0].CopyFrom(helper.make_tensor_value_info("kernel", T.FLOAT16, kernel.shape))
    _share_weights(model, tmp_path / "encoder.data", {})
    path = tmp_path / "encoder.fp16.onnx"
    onnx.save(model, path)
    onnx.checker.check_model(str(path), full_check=True)
    restored = create_ort_session(str(path), intra_op_num_threads=1).run(None, {})[0]
    assert restored.dtype == kernel.dtype
    np.testing.assert_array_equal(restored.view(np.uint16), kernel.view(np.uint16))


@pytest.mark.parametrize("ulp", [False, True])
@pytest.mark.parametrize("shape", [(4, 50000), (50000, 4), (64, 32, 3, 3), (255, 257)])
def test_cpu_rounding_residual(tmp_path: Path, shape: tuple[int, ...], ulp: bool) -> None:
    """在真实 ORT 中还原投影、嵌入和压缩卷积，验证两种四位舍入修正的精度。"""
    source = np.random.default_rng(6).normal(0, 0.01, shape).astype(np.float32)
    if source.ndim == 4:
        source[1::2] = 1e-10
        source[:, 2::3] = 0
    actual = _restore_matrix(tmp_path, source, ulp=ulp)
    half = source.astype(np.float16).astype(np.float32)
    if ulp:
        step = np.spacing(np.maximum(np.abs(half), 2.0**-14)) * 512
        expected = half + np.clip(np.rint((source - half) / step), -8, 7) * step
    else:
        delta = np.divide(source - half, half, out=np.zeros_like(half), where=half != 0)
        expected = half * (1 + np.clip(np.rint(delta * 16384), -8, 7) / 16384)
    np.testing.assert_array_equal(actual, expected)
    assert np.linalg.norm(actual - source) < np.linalg.norm(half - source) / 10
    if source.ndim == 4:
        assert not np.any(actual[1::2]) and not np.any(actual[:, 2::3])


def test_cpu_spacing_covers_finite_fp16(tmp_path: Path) -> None:
    """穷举有限半精度数的两个符号，包括零、次正规数、二次幂边界及最大值。"""
    base = np.arange(0x7C00, dtype=np.uint16).view(np.float16).astype(np.float32)
    step = np.spacing(np.maximum(base, 2.0**-14)) * 512
    source = np.stack([base + 5 * step, -base - 5 * step])
    np.testing.assert_array_equal(_restore_matrix(tmp_path, source, ulp=True), source)


def _restore_matrix(tmp_path: Path, source: np.ndarray, *, ulp: bool) -> np.ndarray:
    """让 ORT 加载含外部数据的图，直接取出运行时还原的权重。"""
    graph = helper.make_graph(
        [helper.make_node("Identity", ["weight"], ["result"])],
        "roundtrip",
        [],
        [helper.make_tensor_value_info("result", T.FLOAT, source.shape)],
        [numpy_helper.from_array(source, "weight")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    _share_weights(model, tmp_path / "weight.data", {}, ulp=ulp)
    path = tmp_path / "cpu.onnx"
    onnx.save(model, path)
    onnx.checker.check_model(str(path), full_check=True)
    return create_ort_session(str(path), intra_op_num_threads=1).run(None, {})[0]


def test_argmax_with_full_vocabulary() -> None:
    """直接检验最大 ID 及相同分数的优先级，避免调整拷贝顺序后改变解码。"""
    graph = helper.make_graph(
        [
            helper.make_node("Gather", ["logits", "index"], ["scores"], axis=1),
            helper.make_node("ArgMax", ["scores"], ["ids"], axis=-1, keepdims=0),
        ],
        "projection",
        [helper.make_tensor_value_info("logits", T.FLOAT, [2, 1, 50000])],
        [helper.make_tensor_value_info("ids", T.INT64, [2])],
        [numpy_helper.from_array(np.array(0, dtype=np.int64), "index")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    scores = np.zeros((2, 1, 50000), dtype=np.float32)
    scores[:, :, -1] = 1
    scores[1, 0, 43549] = 1
    for optimized in (False, True):
        if optimized:
            _reduce_logits_copy(model.graph)
        session = create_ort_session(model.SerializeToString(), intra_op_num_threads=1)
        ids = session.run(None, {"logits": scores})[0]
        np.testing.assert_array_equal(ids, [49999, 43549])


@pytest.mark.torch
def test_safetensors_only_restores_conv_weights(tmp_path: Path) -> None:
    """读取真实 safetensors，检查两轴索引、整数状态和格式标识。"""
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    from mineru.model.mfr.pp_formulanet.predict_formula import _load_lite_weights

    path = tmp_path / "test.safetensors"
    packed, indices = pack_channels(_conv())
    values = {"kernel": torch.from_numpy(packed), "count": torch.tensor(3)}
    values.update({f"kernel.index{k}": torch.from_numpy(v) for k, v in indices.items()})
    save_file(values, path)
    with pytest.raises(ValueError, match="format"):
        _load_lite_weights(str(path))
    save_file(values, path, metadata={"format": "mineru-plus-m-v1"})
    with pytest.raises(ValueError, match="format"):
        _load_lite_weights(str(path), compact=True)
    result = _load_lite_weights(str(path))
    assert result.keys() == {"kernel", "count"} and result["count"].dtype == torch.int64
    assert torch.equal(result["kernel"], torch.from_numpy(_conv()))
    save_file(values, path, metadata={"format": "mineru-plus-m-v2"})
    with pytest.raises(ValueError, match="format"):
        _load_lite_weights(str(path))
    assert torch.equal(_load_lite_weights(str(path), compact=True)["kernel"], result["kernel"])


@pytest.mark.parametrize("color", [False, True])
def test_gray_path_exact_model_input(color: bool) -> None:
    """灰度查表与 RGB 原流程逐像素一致，有一个彩色像素也保留 RGB。"""
    rng = np.random.default_rng(39)
    gray = rng.integers(0, 256, size=(47, 253, 1), dtype=np.uint8)
    rgb = np.repeat(gray, 3, axis=2)[:, ::-1]
    if color:
        rgb[20, 128, 1] ^= 1
    base = UniMERNetImgDecode((384, 384)).img_decode(rgb)
    lite = UniMERNetImgDecode((384, 384), keep_gray=True).img_decode(rgb)
    assert base is not None and lite is not None and lite.ndim == (3 if color else 2)
    transform = UniMERNetTestTransform()
    fmt = LatexImageFormat()
    np.testing.assert_array_equal(fmt.format(transform.transform(lite)), fmt.format(transform.transform(base)))


def test_lite_rejects_wrong_or_partial_package(tmp_path: Path) -> None:
    """缺件、配置被替换及非指定源权重均在创建会话之前报错。"""
    folder = tmp_path / "onnx"
    folder.mkdir()
    checks = folder / "sha256.json"
    checks.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest"):
        plus_m_lite.load_plus_m_lite(str(tmp_path), "onnx")
    files = {name: hashlib.sha256(b"test").hexdigest() for name in plus_m_lite._FILES["onnx"]}
    checks.write_text(json.dumps(files), encoding="utf-8")
    for name in files:
        (folder / name).write_bytes(b"test")
    (folder / "decoder.data").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        plus_m_lite.load_plus_m_lite(str(tmp_path), "onnx")
    with pytest.raises(ValueError, match="source"):
        export(folder, tmp_path / "out", "onnx")
    assert not (tmp_path / "out").exists()


def test_lite_rejects_mixed_mapping_even_with_updated_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """摘要本身正确仍需绑定词表与共享权重，漏带映射和错用同长映射都要明确失败。"""
    folder = tmp_path / "onnx"
    folder.mkdir()
    files = {name: hashlib.sha256(b"test").hexdigest() for name in plus_m_lite._FILES["onnx"]}
    for name in files:
        (folder / name).write_bytes(b"test")
    checks = folder / "sha256.json"
    checks.write_text(json.dumps(files), encoding="utf-8")
    monkeypatch.setattr(plus_m_lite, "_DECODER_SHA", files["decoder.data"])
    with pytest.raises(ValueError, match="do not match"):
        plus_m_lite.load_plus_m_lite(str(tmp_path), "onnx")
    mapping = folder / "original_ids.npy"
    np.save(mapping, np.arange(25600, dtype=np.int32))
    files[mapping.name] = hashlib.sha256(mapping.read_bytes()).hexdigest()
    checks.write_text(json.dumps(files), encoding="utf-8")
    with pytest.raises(ValueError, match="vocabulary mapping"):
        plus_m_lite.load_plus_m_lite(str(tmp_path), "onnx")


def test_local_lite_option_skips_original_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """通过实际环境变量与 MFR 原子模型入口验证独立目录选择。"""
    monkeypatch.setenv("MINERU_MODEL_MFR_LITE_DIR", str(tmp_path))
    root = load_config().config.model.mfr_lite_dir
    assert root == str(tmp_path)
    monkeypatch.setattr(get_config().model, "mfr_lite_dir", root)
    loader = Mock()
    monkeypatch.setattr(plus_m_lite, "load_plus_m_lite", loader)
    model = hybrid._create_atom_model(AtomicModelName.MFR, small_backend="onnx", device="cpu")
    loader.assert_called_once_with(root, "onnx", "cpu")
    assert model is loader.return_value
