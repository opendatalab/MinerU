"""验证两种 PP-DocLayoutV4 后端的模型输入与 Pillow Lanczos 一致。"""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from mineru.model.layout import pp_doclayout_v4_onnx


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
