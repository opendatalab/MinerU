"""验证轻量 Plus-M 的词表映射、灰度预处理与双文件加载。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import onnx
import pytest
from onnx import TensorProto as T, helper, numpy_helper
from tokenizers import Tokenizer, models

from mineru.model.mfr import plus_m_lite
from mineru.model.mfr.pp_formulanet.processors import (
    LatexImageFormat,
    UniMERNetDecode,
    UniMERNetImgDecode,
    UniMERNetTestTransform,
)


def test_rejects_different_mapping_with_same_row_count() -> None:
    """行数相同但词条不同的映射不得用于正式模型。"""
    with pytest.raises(ValueError, match="mapping"):
        plus_m_lite.validate_original_ids(np.arange(25600, dtype=np.int32))


def test_decode_restores_original_ids_once() -> None:
    """紧凑编号只映射预测结果，原表标签、首个 EOS 和整批 padding 不随之改变。"""
    vocab = {"<s>": 0, "<pad>": 1, "</s>": 2, "y": 3, "x": 4, "资": 5}
    tokenizer = Tokenizer(models.WordLevel(vocab))
    tokenizer.add_special_tokens(["<s>", "<pad>", "</s>"])
    config = {"fast_tokenizer_file": json.loads(tokenizer.to_str())}
    compact = UniMERNetDecode(config, original_ids=np.array([0, 1, 2, 4, 5], np.int32))
    tokens = np.array([[0, 3, 2, 4], [0, 4, 2, 1]])
    labels = np.array([[0, 4, 2, 5], [0, 5, 2, 1]])
    assert compact.token2str(tokens) == ["y", "x"]
    assert compact(tokens, labels) == (["x", "资"], ["x", "资"])
    for invalid in (-1, 5):
        with pytest.raises(ValueError, match="out of range"):
            compact(np.array([[0, invalid, 2]]))


@pytest.mark.torch
def test_safetensors_only_restores_conv_weights(tmp_path: Path) -> None:
    """读取真实 safetensors，检查两轴索引、整数状态和格式标识。"""
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    from mineru.model.mfr.pp_formulanet.predict_formula import _load_lite_weights

    path = tmp_path / "test.safetensors"
    values = {
        "kernel": torch.tensor([1.0, 0.0]).reshape(1, 2, 1, 1),
        "kernel.index1": torch.tensor([1, 0, 1]),
        "kernel.index0": torch.tensor([0, 0]),
        "count": torch.tensor(3),
    }
    save_file(values, path, metadata={"format": "mineru-plus-m-v1"})
    with pytest.raises(ValueError, match="format"):
        _load_lite_weights(str(path))
    save_file(values, path, metadata={"format": "mineru-plus-m-v2"})
    result = _load_lite_weights(str(path))
    assert result.keys() == {"kernel", "count"} and result["count"].dtype == torch.int64
    assert torch.equal(result["kernel"], torch.tensor([[0.0, 1.0, 0.0]] * 2).reshape(2, 3, 1, 1))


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


def test_r4_uses_packaged_graphs_without_standalone_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """正式目录无需独立清单，必须启用草稿、只读映射和配套图。"""
    from mineru.model.mfr import pp_formulanet_plus_m_onnx as mfr

    ids = np.arange(25600, dtype=np.int32)
    monkeypatch.setattr(plus_m_lite, "_IDS_SHA", hashlib.sha256(ids).hexdigest())
    np.save(tmp_path / "original_ids.npy", ids)
    archive = tmp_path / "graphs.zip"
    with ZipFile(archive, "w") as graphs:
        for name in plus_m_lite.GRAPH_MEMBERS:
            if name == "original_ids.npy":
                graphs.write(tmp_path / name, name)
            else:
                graphs.writestr(name, b"{}")
    # 即使目录残留旧版映射和 JSON，运行时也必须只读图包内的内容。
    (tmp_path / "original_ids.npy").write_bytes(b"obsolete")
    constructor = Mock()
    monkeypatch.setattr(mfr, "PPFormulaNetPlusMONNX", constructor)
    model = plus_m_lite.load_plus_m_lite(tmp_path, "onnx", "cpu")
    assert model is constructor.return_value
    kwargs = constructor.call_args.kwargs
    assert constructor.call_args.args == (str(archive / "encoder.onnx"), b"{}")
    assert kwargs["decoder_path"] == str(archive / "decoder.draft.onnx")
    assert not kwargs["lite"].original_ids.flags.writeable
    np.save(tmp_path / "original_ids.npy", ids)
    (tmp_path / plus_m_lite.DRAFT_FILE).write_bytes(b"wrong head")
    with pytest.raises(ValueError, match="draft head"):
        plus_m_lite.load_plus_m_lite(tmp_path, "torch", "cpu")


def test_r4_requires_complete_graph_archive(tmp_path: Path) -> None:
    """即使有同名散件，缺少某个设备图的归档也应在初始化前报错。"""
    (tmp_path / "decoder.dml.draft.onnx").write_bytes(b"old")
    with ZipFile(tmp_path / "graphs.zip", "w") as graphs:
        for name in plus_m_lite.GRAPH_MEMBERS - {"decoder.dml.draft.onnx"}:
            graphs.writestr(name, b"unused")
    with pytest.raises(ValueError, match="graph archive"):
        plus_m_lite.load_plus_m_lite(tmp_path, "onnx")


def test_graphs_share_external_weights_without_extraction(tmp_path: Path) -> None:
    """在非英文目录中用真实 ORT 校验多个图对同一权重文件偏移量的读取。"""
    import onnxruntime as ort

    from mineru.model.runtime.onnx_mfr import read_draft_graph

    dest = tmp_path / "公式 模型"
    dest.mkdir()
    layers = []
    with (dest / "weights.data").open("wb") as stream:
        for i in range(1, 4):
            weight = numpy_helper.from_array(np.array([i], dtype=np.float32), f"w{i}")
            stream.write(bytes(4 * i))
            onnx.external_data_helper.set_external_data(weight, location="weights.data", offset=stream.tell(), length=4)
            stream.write(weight.raw_data)
            weight.ClearField("raw_data")
            layers.append(weight)
    x = helper.make_tensor_value_info("x", T.FLOAT, [1])
    y = helper.make_tensor_value_info("y", T.FLOAT, [1])
    graph = helper.make_graph([helper.make_node("Sum", ["x", "w1", "w2", "w3"], ["y"])], "sum", [x], [y], layers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    with ZipFile(dest / "graphs.zip", "w") as graphs:
        for name in plus_m_lite.GRAPH_MEMBERS:
            graphs.writestr(name, model.SerializeToString() if name.endswith(".onnx") else b"metadata")
    for name in plus_m_lite.GRAPH_MEMBERS:
        if name.endswith(".onnx"):
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            data = read_draft_graph(str(dest / "graphs.zip" / name), opts)
            session = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
            assert session.run(None, {"x": np.array([4], np.float32)})[0].item() == 10
    assert {item.name for item in dest.iterdir()} == {"weights.data", "graphs.zip"}
