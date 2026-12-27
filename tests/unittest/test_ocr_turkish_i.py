"""验证 OCR 解码恢复被误识为 i/I 的土耳其语 ı/İ。"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pytest

from mineru.model.ocr.pp_ocr_v6_onnx import TextRecognizerONNX
from mineru.model.ocr.resources import PPOCRV6_DICT_PATH
from mineru.model.ocr.turkish_i import restore_turkish_i, turkish_i_class_ids
from mineru.model.runtime import onnx_rec

CHARACTERS = ["blank", "i", "I", "ı", "İ", "l", " "]
CLASS_IDS = (1, 2, 3, 4)


def test_class_ids_require_all_letters() -> None:
    """内置字符表支持消歧，缺字的字符表保持原有解码。"""
    bundled = ["blank", *Path(PPOCRV6_DICT_PATH).read_text(encoding="utf-8").splitlines()]
    assert [bundled[i] for i in turkish_i_class_ids(bundled)] == ["i", "I", "ı", "İ"]
    assert turkish_i_class_ids(CHARACTERS) == CLASS_IDS
    assert turkish_i_class_ids(["blank", "i", "I"]) == ()


@pytest.mark.parametrize(
    ("top", "probs", "expected"),
    [
        (1, [0.7, 0.0, 0.2, 0.0], 3),  # ı 被误识为 i
        (1, [0.9, 0.0, 0.001, 0.02], 4),  # İ 被误识为 i
        (1, [0.9, 0.0, 0.004, 1e-5], 1),  # 扫描件中点粘连的真实 i
        (2, [0.0, 0.9, 0.0, 0.002], 4),  # İ 的门槛更低
        (2, [0.0, 0.9, 0.0, 0.02], 4),  # İ 被误识为 I
        (1, [0.99, 0.0, 1e-5, 1e-6], 1),  # 真实 i
        (2, [0.0, 0.99, 1e-2, 1e-6], 2),  # I 不因 ı 改写，两者大小写不同
        (5, [0.0, 0.0, 0.4, 0.0], 5),  # 其他字符不参与
    ],
)
def test_restore_uses_probability_ratio(top: int, probs: list[float], expected: int) -> None:
    """仅在土耳其语字母概率接近首选时改写，输入数组保持不变。"""
    ids = np.array([0, top, 0], dtype=np.int64)
    class_probs = np.zeros((3, 4), dtype=np.float32)
    class_probs[1] = probs
    assert restore_turkish_i(ids, class_probs, CLASS_IDS).tolist() == [0, expected, 0]
    assert ids.tolist() == [0, top, 0]


def test_restore_rewrites_whole_run() -> None:
    """同一连续段仅一帧有证据时整段改写，不产生重复字符，相邻段互不影响。"""
    ids = np.array([1, 1, 1, 0, 1], dtype=np.int64)
    class_probs = np.array([[0.9, 0, 1e-6, 0], [0.8, 0, 0.1, 0], [0.9, 0, 1e-6, 0], [0, 0, 0, 0], [0.9, 0, 1e-6, 0]])
    assert restore_turkish_i(ids, class_probs, CLASS_IDS).tolist() == [3, 3, 3, 0, 1]


def _line_probabilities() -> np.ndarray:
    """构造读作 “lıi İ” 的一行，其中 ı 和 İ 的首选均为拉丁字母。"""
    rows = [
        [0, 0, 0, 0, 0, 1, 0],
        [0, 0.7, 0, 0.3, 0, 0, 0],
        [0, 0.9, 0, 0.1, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 1],
        [0, 0, 0.95, 0, 0.05, 0, 0],
    ]
    probs = np.array([rows], dtype=np.float32) + 1e-7
    return probs / probs.sum(-1, keepdims=True)


def test_onnx_recognizer_restores_turkish_i(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """用真实派生图走完整识别入口，输出文字恢复而置信度仍取首选概率。"""
    probs = _line_probabilities()
    graph = helper.make_graph(
        [
            helper.make_node("ReduceMean", ["x"], ["zero"], axes=[1, 2, 3], keepdims=0),
            helper.make_node("Shape", ["zero"], ["batch"]),
            helper.make_node("Concat", ["batch", "tail"], ["repeats"], axis=0),
            helper.make_node("Tile", ["line", "repeats"], ["probs"]),
        ],
        "rec",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 3, 48, "W"])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["B", probs.shape[1], probs.shape[2]])],
        [helper.make_tensor("tail", TensorProto.INT64, [2], [1, 1]), onnx.numpy_helper.from_array(probs, "line")],
    )
    source = tmp_path / "rec.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), source)
    dictionary = tmp_path / "dict.txt"
    dictionary.write_text("\n".join(CHARACTERS[1:-1]), encoding="utf-8")
    prepare = onnx_rec.prepare_rec_model
    monkeypatch.setattr(
        "mineru.model.ocr.pp_ocr_v6_onnx.prepare_rec_model",
        lambda path, **kwargs: prepare(path, cache_dir=tmp_path / "cache", **kwargs),
    )
    monkeypatch.setattr(
        "mineru.model.ocr.pp_ocr_v6_onnx.ort_session",
        lambda path, *args, **kwargs: ort.InferenceSession(path, providers=["CPUExecutionProvider"]),
    )
    rec = TextRecognizerONNX(str(source), str(dictionary))
    result, _ = rec([np.zeros((48, 100, 3), dtype=np.uint8)] * 2)
    assert [text for text, _ in result] == ["lıi İ"] * 2
    assert result[0][1] == pytest.approx((1 + 0.7 + 1 + 1 + 0.95) / 5, abs=1e-4)


def test_extra_output_has_separate_cache(tmp_path: Path) -> None:
    """附加类别概率的派生图与普通派生图分别缓存，越界编号须拒绝。"""
    graph = helper.make_graph(
        [helper.make_node("Softmax", ["x"], ["probs"], axis=2)],
        "rec",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", "T", 7])],
        [helper.make_tensor_value_info("probs", TensorProto.FLOAT, ["B", "T", 7])],
    )
    source = tmp_path / "rec.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8), source)
    plain = onnx_rec.prepare_rec_model(str(source), cache_dir=tmp_path)
    extra = onnx_rec.prepare_rec_model(str(source), class_ids=CLASS_IDS, cache_dir=tmp_path)
    assert plain.path != extra.path
    session = ort.InferenceSession(extra.path, providers=["CPUExecutionProvider"])
    values = np.random.default_rng(0).normal(size=(2, 5, 7)).astype(np.float32)
    dense = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"]).run(None, {"x": values})[0]
    ids, _, class_probs = session.run(None, {"x": values})
    onnx_rec.validate_rec_class_probs(class_probs, ids=ids, num_selected=4)
    np.testing.assert_array_equal(class_probs, dense[:, :, list(CLASS_IDS)])
    with pytest.raises(ValueError, match="outside the model output"):
        onnx_rec.prepare_rec_model(str(source), class_ids=(7,), cache_dir=tmp_path)


@pytest.mark.torch
@pytest.mark.parametrize("kind", ["torch_logits", "numpy_logits", "probabilities"])
def test_torch_decoder_restores_turkish_i(tmp_path: Path, kind: str) -> None:
    """三种 CTC 输入路径与 ONNX 得到相同文字和置信度。"""
    torch = pytest.importorskip("torch")
    from mineru.model._internal.pytorchocr.postprocess.rec_postprocess import CTCLabelDecode

    dictionary = tmp_path / "dict.txt"
    dictionary.write_text("\n".join(CHARACTERS[1:-1]), encoding="utf-8")
    decoder = CTCLabelDecode(str(dictionary), use_space_char=True)
    probs = _line_probabilities()
    # 平移 logits 以确认比值不依赖归一化常数。
    logits = np.log(probs) + 3
    inputs = {
        "torch_logits": {"ctc_use_raw_logits": True, "ctc_logits": torch.from_numpy(logits)},
        "numpy_logits": {"ctc_use_raw_logits": True, "ctc_logits": logits},
        "probabilities": torch.from_numpy(probs),
    }
    ((text, score),) = decoder(inputs[kind])
    assert text == "lıi İ"
    assert score == pytest.approx((1 + 0.7 + 1 + 1 + 0.95) / 5, abs=1e-4)


@pytest.mark.torch
def test_torch_deferred_readback_restores_turkish_i(tmp_path: Path) -> None:
    """GPU 延迟回读使用的归约结果同样携带消歧证据。"""
    torch = pytest.importorskip("torch")
    from mineru.model._internal.pytorchocr.postprocess.rec_postprocess import CTCLabelDecode

    dictionary = tmp_path / "dict.txt"
    dictionary.write_text("\n".join(CHARACTERS[1:-1]), encoding="utf-8")
    decoder = CTCLabelDecode(str(dictionary), use_space_char=True)
    logits = torch.from_numpy(np.log(_line_probabilities()))
    probs, ids, class_probs = decoder.reduce_logits(logits)
    restored = decoder.restore_ids(ids.numpy(), class_probs.numpy())
    result = decoder.decode(restored, probs.numpy(), is_remove_duplicate=True)
    assert result == decoder({"ctc_use_raw_logits": True, "ctc_logits": logits})
    assert result[0][0] == "lıi İ"
