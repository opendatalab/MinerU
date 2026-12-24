"""验证 Small Rec 卷积右边界和 CTC 延迟回读。"""

from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from mineru.model._internal.pytorchocr.infer.predict_rec import TextRecognizer  # noqa: E402
from mineru.model._internal.pytorchocr.modeling.backbones.rec_lcnetv4 import PPLCNetV4  # noqa: E402
from mineru.model._internal.pytorchocr.postprocess.rec_postprocess import CTCLabelDecode  # noqa: E402


def test_rec_alignment_preserves_boundaries() -> None:
    """在 CPU 上覆盖两次下采样的奇偶组合，验证卷积、SE 全局均值和尾部池化。"""
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(42)
        model = PPLCNetV4().eval()
        for layer in model.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.bias.uniform_(-0.5, 0.5)
        for width in (321, 322, 323, 324, 383, 385):
            x = torch.randn(2, 3, 48, width)
            padded = torch.nn.functional.pad(x, (0, -width % 64))
            actual = model.encoder(padded, width)[-1]
            expected = model.encoder(x)[-1]
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(torch.nn.functional.avg_pool2d(actual, [3, 2]), model(x), atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps", marks=[pytest.mark.accelerator, pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS")]
        ),
        pytest.param(
            "cuda:0", marks=[pytest.mark.accelerator, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA")]
        ),
    ],
)
def test_ctc_readback_order(device: str) -> None:
    """验证四批回读、非整批尾部、重复字符、空白行和共享进度条。"""
    rec = TextRecognizer.__new__(TextRecognizer)
    rec.device = device
    rec.rec_batch_num = 2
    rec.rec_algorithm = "CRNN"
    rec.rec_image_shape = [3, 48, 320]
    rec.limited_min_width = 16
    rec.limited_max_width = 2560
    rec.postprocess_op = CTCLabelDecode()
    progress = Mock()
    updates = []
    labels = [1, 0, 2, 3, 0, 4, 5, 6, 7]
    inputs = [np.full((10, width, 3), 12, dtype=np.uint8) for width in range(19, 10, -1)]

    def predict(x: torch.Tensor) -> dict[str, torch.Tensor | bool]:
        """仅替换网络权重，保留真实张量传输、CTC 归约和解码。"""
        updates.append(progress.update.call_count)
        assert x.device.type == device.partition(":")[0]
        start = (len(updates) - 1) * rec.rec_batch_num
        ids = torch.tensor([[k, k, 0, k] for k in labels[start : start + len(x)]])
        logits = torch.nn.functional.one_hot(ids, 8).float().mul(32).to(device)
        return {"ctc_use_raw_logits": True, "ctc_logits": logits}

    rec.net = Mock(side_effect=predict, head=SimpleNamespace(use_light_svtr_head=True, training=False))
    result, _ = rec(inputs, tqdm_progress_bar=progress)
    assert result == [((str(k - 1) * 2 if k else ""), 1.0) for k in reversed(labels)]
    assert updates == ([0, 1, 2, 3, 4] if device == "cpu" else [0, 0, 0, 0, 4])
    assert progress.update.call_args_list == [call(2)] * 4 + [call(1)]
    progress.close.assert_not_called()


def test_torch_rec_split_preserves_input_order() -> None:
    """宽行与短行拆分后，按原索引将不等长的批次写回同一请求。"""
    rec = TextRecognizer.__new__(TextRecognizer)
    rec.device = "cpu"
    rec.rec_batch_num = 6
    rec.rec_algorithm = "CRNN"
    rec.rec_image_shape = [3, 48, 320]
    rec.limited_min_width = 16
    rec.limited_max_width = 2560
    rec.postprocess_op = CTCLabelDecode()
    shapes = []

    def predict(x: torch.Tensor) -> dict[str, torch.Tensor | bool]:
        """从输入首像素还原行标识，同时检查真正进入网络的画布大小。"""
        shapes.append((len(x), x.shape[-1]))
        labels = torch.round((x[:, 0, 0, :1] + 1) * 127.5).long()
        return {"ctc_use_raw_logits": True, "ctc_logits": torch.nn.functional.one_hot(labels, 4).float().mul(32)}

    rec.net = Mock(side_effect=predict)
    items = [np.full((48, width, 3), label, dtype=np.uint8) for label, width in enumerate((1029, 247, 507), 1)]
    result, _ = rec(items, split_wide_batches=True)
    assert shapes == [(1, 320), (2, 1029)]
    assert result == [("0", 1.0), ("1", 1.0), ("2", 1.0)]
