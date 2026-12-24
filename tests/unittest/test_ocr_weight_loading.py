"""验证 Torch OCR 只读取 safetensors，并兼容两种参数命名。"""

from pathlib import Path
from unittest.mock import Mock

import pytest

pytestmark = pytest.mark.torch

torch = pytest.importorskip("torch")

from safetensors.torch import save_file  # noqa: E402

from mineru.model._internal.pytorchocr.base_ocr_v20 import BaseOCRV20  # noqa: E402


@pytest.mark.parametrize("prefix", ["", "model."], ids=["seal-v4", "ocr-v6"])
def test_read_ocr_safetensors(tmp_path: Path, prefix: str) -> None:
    """真实读写印章和 PP-OCRv6 两种格式，确保参数名、数值和设备正确。"""
    path = tmp_path / "weights.safetensors"
    expected = {"backbone.weight": torch.arange(6, dtype=torch.float32).reshape(2, 3), "head.bias": torch.ones(2)}
    save_file({prefix + key: value for key, value in expected.items()}, str(path))

    weights = BaseOCRV20({"model_type": "det"}).read_pytorch_weights(path)
    torch.testing.assert_close(weights, expected, rtol=0, atol=0)


def test_ocr_rejects_pth_without_torch_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """旧权重即使存在也必须在反序列化之前被拒绝。"""
    path = tmp_path / "seal_PP-OCRv4_det_infer.pth"
    path.touch()
    load = Mock(side_effect=AssertionError("unexpected torch.load"))
    monkeypatch.setattr(torch, "load", load)
    with pytest.raises(ValueError, match=r"\.safetensors"):
        BaseOCRV20({"model_type": "det"}).read_pytorch_weights(path)
    load.assert_not_called()


def test_missing_ocr_weights_raise_before_format_check(tmp_path: Path) -> None:
    """文件不存在时优先报告路径缺失，即使后缀也不受支持。"""
    with pytest.raises(FileNotFoundError, match="missing.pth"):
        BaseOCRV20({"model_type": "det"}).read_pytorch_weights(tmp_path / "missing.pth")
