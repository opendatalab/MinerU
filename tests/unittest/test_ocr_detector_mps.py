"""PP-OCRv6 检测器的 MPS 卷积和边界行为，不依赖下载权重。"""

# ruff: noqa: E402
from copy import deepcopy

import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from mineru.model._internal.pytorchocr.modeling.backbones.rec_lcnetv4 import PPLCNetV4LargeStem
from mineru.model._internal.pytorchocr.modeling.det_mps import prepare_mps_detector
from mineru.model._internal.pytorchocr.modeling.heads.det_db_head import PPOCRV6DBConvBatchnormLayer


def test_mps_stem_boundaries_and_unsupported_convolutions() -> None:
    """在 CPU 上核对负值边界的补零和池化，未支持的分组、非方核及重叠反卷积应按原路径执行。"""
    stem = PPLCNetV4LargeStem([3, 16, 32]).eval()
    inputs = -torch.arange(1, 1 + 2 * 3 * 5 * 7, dtype=torch.float32).reshape(2, 3, 5, 7)
    padded = stem.pad(inputs)
    pooled = stem.pool(padded)
    other = [torch.nn.Conv2d(8, 8, 3, groups=2), torch.nn.Conv2d(8, 8, (1, 3)), torch.nn.ConvTranspose2d(8, 4, 3, 2)]
    net = torch.nn.ModuleList([stem, *other]).eval()
    prepare_mps_detector(net)
    torch.testing.assert_close(stem.pad(inputs), padded, rtol=0, atol=0)
    torch.testing.assert_close(stem.pool(padded), pooled, rtol=0, atol=0)
    assert list(net)[1:] == other
    assert not any(isinstance(layer, (torch.nn.Conv2d, torch.nn.BatchNorm2d)) for layer in stem.modules())


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="需要真实 Apple GPU")
def test_mps_detector_layers_match_fp32_with_dynamic_shapes() -> None:
    """覆盖 tiny/small 的卷积、非整组通道、非连续输入、奇数边界和多图反卷积，逐层对比原始 FP32 输出。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        reference = torch.nn.ModuleList(
            [
                PPLCNetV4LargeStem([3, 16, 32]),
                torch.nn.Conv2d(24, 6, 1),
                torch.nn.Conv2d(32, 64, 1, bias=False),
                torch.nn.Conv2d(32, 32, 3, stride=2, padding=1, groups=32),
                torch.nn.Conv2d(64, 64, 5, padding=2, groups=64),
                torch.nn.Conv2d(96, 96, 7, padding=3, groups=96),
                PPOCRV6DBConvBatchnormLayer(16, 16, 2, stride=2, convolution_transpose=True),
                torch.nn.ConvTranspose2d(24, 1, 2, stride=2),
            ]
        ).eval()
        for layer in reference.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.running_mean.normal_()
                layer.running_var.uniform_(0.1, 2.0)
        optimized = deepcopy(reference)
        prepare_mps_detector(optimized)
        optimized.to("mps:0")
        assert not any(isinstance(layer, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)) for layer in optimized.modules())
        with torch.inference_mode():
            for batch, height, width in ((1, 17, 35), (3, 13, 9), (2, 1, 1)):
                for channels, original, converted in zip((3, 24, 32, 32, 64, 96, 16, 24), reference, optimized, strict=True):
                    inputs = torch.randn(batch, channels, width, height).transpose(2, 3)
                    actual = converted(inputs.to("mps"))
                    assert actual.device.type == "mps" and actual.dtype == torch.float32
                    torch.testing.assert_close(actual.cpu(), original(inputs), rtol=1e-5, atol=1e-5)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="需要真实 Apple GPU")
def test_pointwise_matches_original_metal_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """同权重逐位对比原核，覆盖跨行向量、多批、未对齐切片和非连续输入。"""
    from types import SimpleNamespace
    from unittest.mock import Mock

    from mineru.model._internal.pytorchocr.modeling import det_mps

    kernels = det_mps._kernels()
    dispatch = SimpleNamespace(pointwise=Mock(wraps=kernels.pointwise), convolution=Mock(wraps=kernels.convolution))
    monkeypatch.setattr(det_mps, "_kernels", lambda: dispatch)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(23)
        optimized = det_mps._MPSConv(torch.nn.Conv2d(12, 20, 1)).to("mps")
        reference = deepcopy(optimized)
        reference.pointwise = False
        for data, vectorized in (
            (torch.randn(3, 12, 4, 7).to("mps"), True),
            (torch.randn(1, 12, 8, 16).to("mps").transpose(2, 3), True),
            (torch.randn(1, 12, 3, 7).to("mps"), False),
            (torch.randn(12 * 8 + 1).to("mps")[1:].view(1, 12, 2, 4), False),
        ):
            dispatch.pointwise.reset_mock()
            torch.testing.assert_close(optimized(data).cpu(), reference(data).cpu(), rtol=0, atol=0)
            assert dispatch.pointwise.call_count == int(vectorized)
