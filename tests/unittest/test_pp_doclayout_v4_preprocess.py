"""验证两种 PP-DocLayoutV4 后端的模型输入与 Pillow Lanczos 一致。"""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from mineru.model.layout import pp_doclayout_v4_onnx
from mineru.model.layout.pp_doclayout_v4_base import preprocess_layout_image


@pytest.fixture
def onnx_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> pp_doclayout_v4_onnx.PPDocLayoutV4LayoutModelONNX:
    """读取含非方形目标尺寸和旧插值配置的模型文件，仅替换推理会话。"""
    config = tmp_path / "layout.yml"
    config.write_text("Preprocess:\n  - type: Resize\n    target_size: [13, 27]\n    interp: 2\n", encoding="utf-8")
    session = Mock()
    session.get_inputs.return_value = [Mock()]
    session.get_outputs.return_value = [Mock()]
    monkeypatch.setattr(pp_doclayout_v4_onnx, "ort_session", Mock(return_value=session))
    return pp_doclayout_v4_onnx.PPDocLayoutV4LayoutModelONNX(str(tmp_path / "layout.onnx"))


@pytest.mark.parametrize("backend", ["onnx", pytest.param("torch", marks=pytest.mark.torch)])
@pytest.mark.parametrize("source", ["pil", "ndarray", "grayscale", "rgba"])
def test_layout_pixels_match_pillow_lanczos(
    backend: str, source: str, onnx_layout: pp_doclayout_v4_onnx.PPDocLayoutV4LayoutModelONNX
) -> None:
    """用彩色高频图验证采样核、数组通道约定、原页高宽及 float32 归一化。"""
    rgb = np.random.default_rng(42).integers(0, 256, (53, 71, 3), dtype=np.uint8)
    image = Image.fromarray(rgb)
    if source == "grayscale":
        image = image.convert("L")
    elif source == "rgba":
        image.putalpha(99)
    size = (27, 13)
    reference = np.asarray(image.convert("RGB").resize(size, Image.Resampling.LANCZOS), dtype=np.float32).transpose(2, 0, 1)
    if backend == "torch":
        pytest.importorskip("torch")
        pytest.importorskip("transformers", minversion="5.25.1")
        from mineru.model.layout.pp_doclayout_v4 import PPDocLayoutV4LayoutModel

        torch_model = object.__new__(PPDocLayoutV4LayoutModel)
        torch_model.imgsz = size
        torch_model.rescale_factor = 1.0 / 255.0
        tensor, original_size = torch_model._preprocess_single_image(rgb if source == "ndarray" else image)
        pixels = tensor.numpy()
    else:
        pixels, original_size = onnx_layout._preprocess_single_image(rgb[:, :, ::-1] if source == "ndarray" else image)

    assert original_size == (53, 71)
    assert pixels.dtype == np.float32
    np.testing.assert_array_equal(pixels, reference * np.float32(1.0 / 255.0))


@pytest.mark.parametrize("dtype", [np.uint16, np.float32])
def test_onnx_lanczos_preserves_array_precision(
    dtype: type, onnx_layout: pp_doclayout_v4_onnx.PPDocLayoutV4LayoutModelONNX
) -> None:
    """高位深 BGR 数组保留通道顺序和动态范围，缩放时不量化为八位。"""
    bgr = np.arange(20 * 40 * 3, dtype=dtype).reshape(20, 40, 3)
    pixels, original_size = onnx_layout._preprocess_single_image(bgr)
    expected = np.stack(
        [np.asarray(Image.fromarray(bgr[:, :, i]).resize((27, 13), Image.Resampling.LANCZOS)) for i in (2, 1, 0)]
    )
    assert original_size == (20, 40)
    np.testing.assert_array_equal(pixels, expected.astype(np.float32) * np.float32(1 / 255))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_layout_preprocess_reuses_out(dtype: type) -> None:
    """非方形目标下，直接写入预分配数组的结果与默认分配路径逐元素一致。"""
    image = np.arange(20 * 40 * 3).reshape(20, 40, 3).astype(dtype)
    expected, _ = preprocess_layout_image(image, (27, 13), 1 / 255)
    out = np.empty((3, 13, 27), dtype=np.float32)
    pixels, original_size = preprocess_layout_image(image, (27, 13), 1 / 255, out=out)

    assert pixels is out
    assert pixels.dtype == np.float32 and pixels.flags.c_contiguous
    assert original_size == (20, 40)
    np.testing.assert_array_equal(pixels, expected)


def test_layout_preprocess_rejects_invalid_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """在缩放和写入前拒绝类型、精度、内存布局、形状或写权限不符的缓冲区。"""
    image = Image.new("RGB", (40, 20))
    resize = Mock(wraps=image.resize)
    monkeypatch.setattr(image, "resize", resize)
    with pytest.raises(TypeError, match="Unsupported out buffer type"):
        preprocess_layout_image(image, (27, 13), 1 / 255, out=[])

    shape = (3, 13, 27)
    readonly = np.ones(shape, dtype=np.float32)
    readonly.flags.writeable = False
    for out in (
        np.ones(shape, dtype=np.float64),
        np.ones(shape, dtype=np.float32, order="F"),
        np.ones((3, 27, 13), dtype=np.float32),
        readonly,
    ):
        with pytest.raises(ValueError, match="out must be a writeable C-contiguous float32 ndarray"):
            preprocess_layout_image(image, (27, 13), 1 / 255, out=out)
        np.testing.assert_array_equal(out, 1)
    resize.assert_not_called()


def test_onnx_batch_copies_separately_returned_pixels(
    onnx_layout: pp_doclayout_v4_onnx.PPDocLayoutV4LayoutModelONNX, monkeypatch: pytest.MonkeyPatch
) -> None:
    """预处理忽略 out 并返回新数组时，推理仍应收到各页实际返回的像素。"""
    pages = [np.full((3, 13, 27), value, dtype=np.float32) for value in (1, 2)]
    preprocess = Mock(side_effect=[(page, (20, 40)) for page in pages])
    infer = Mock(return_value=[{"scores": [], "labels": [], "boxes": []} for _ in pages])
    monkeypatch.setattr(onnx_layout, "_preprocess_single_image", preprocess)
    monkeypatch.setattr(onnx_layout, "_run_session", infer)

    onnx_layout.batch_predict([Image.new("RGB", (40, 20)) for _ in pages], batch_size=2)

    infer.assert_called_once()
    np.testing.assert_array_equal(infer.call_args.args[0], np.stack(pages))
