"""验证 PP-DocLayoutV4 的真实构图、四边形和本机权重加载。"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

pytestmark = pytest.mark.torch

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers", minversion="5.25.1")


def test_layout_configuration_constructs_the_inference_graph() -> None:
    """构造官方 V4 推理图，覆盖仅运行后处理无法发现的类和配置变更。"""
    config = transformers.PPDocLayoutV4Config()
    with torch.device("meta"):
        model = transformers.PPDocLayoutV4ForObjectDetection(config)
    assert model.config.model_type == "pp_doclayout_v4"
    assert any(True for _ in model.parameters())


@pytest.mark.parametrize("device", ["cpu", "cuda", "cuda:1", "mps", "xpu", "xpu:1"])
def test_layout_loader_uses_only_v4_safetensors(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    """检查离线、设备、权重格式和标签校验，不允许下载远端自定义内核。"""
    from mineru.model.layout import pp_doclayout_v4 as layout

    model = Mock()
    model.eval.return_value = model
    model.config.id2label = dict(enumerate(layout.PP_DOCLAYOUT_V4_LABELS))
    load = Mock(return_value=model)
    monkeypatch.setattr(layout.PPDocLayoutV4ForObjectDetection, "from_pretrained", load)
    loaded = layout.PPDocLayoutV4LayoutModel("local-checkpoint", device=device)
    assert loaded.model is model
    load.assert_called_once_with(
        "local-checkpoint",
        device_map={"": device},
        dtype=torch.float32,
        local_files_only=True,
        use_safetensors=True,
        use_kernels=False,
    )
    model.eval.assert_called_once_with()
    model.config.id2label[21] = "other"
    with pytest.raises(ValueError, match="label mapping"):
        layout.PPDocLayoutV4LayoutModel("local-checkpoint", device=device)


@pytest.mark.parametrize("minor", [11, 12, 13, 14])
def test_layout_warms_mps_before_parallel_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, minor: int) -> None:
    """各支持的 Python 版本都应在并行加载前完成 safetensors 0.8 的首次 MPS 切片读取。"""
    import safetensors

    from mineru.model.layout import pp_doclayout_v4 as layout

    monkeypatch.setattr(layout, "sys", SimpleNamespace(platform="darwin", version_info=(3, minor)))
    monkeypatch.setattr(safetensors, "__version__", "0.8.0")
    checkpoint = tmp_path / "model.safetensors"
    checkpoint.touch()
    safe_open = MagicMock()
    monkeypatch.setattr(safetensors, "safe_open", safe_open)
    weights = safe_open.return_value.__enter__.return_value
    weights.keys.return_value = ["weight"]
    view = weights.get_slice.return_value
    view.get_dtype.return_value = "F32"
    view.get_shape.return_value = [32, 8]

    def load(*args: object, **kwargs: object) -> Mock:
        """在 Transformers 接管权重前检查已预读一个元素。"""
        safe_open.assert_called_once_with(checkpoint, framework="pt", device="mps", backend="pread")
        view.__getitem__.assert_called_once_with((slice(0, 1), slice(0, 1)))
        model = Mock()
        model.eval.return_value.config.id2label = dict(enumerate(layout.PP_DOCLAYOUT_V4_LABELS))
        return model

    monkeypatch.setattr(layout.PPDocLayoutV4ForObjectDetection, "from_pretrained", load)
    layout.PPDocLayoutV4LayoutModel(str(tmp_path), device="mps")


def test_official_reading_order_parity() -> None:
    """用含环与共享查询的头输出核对官方顺序及四角外接框。"""

    from mineru.model.layout.pp_doclayout_v4 import PPDocLayoutV4LayoutModel
    from mineru.model.layout.pp_doclayout_v4_base import DEFAULT_CLASS_THRESHOLDS

    pytest.importorskip("scipy")
    processor = transformers.PPDocLayoutV4ImageProcessor()
    rng = torch.Generator().manual_seed(83)
    shape = (2, 19, 19)
    sample = SimpleNamespace(
        logits=torch.randn((2, 19, 25), generator=rng),
        pred_boxes=torch.rand((2, 19, 10), generator=rng),
        relative_order_logits=torch.randn(shape, generator=rng),
        successor_order_logits=torch.randn(shape, generator=rng) - 1,
        warp_params=None,
    )
    sizes = [(120, 310), (460, 230)]
    expected = processor.post_process_object_detection(sample, threshold=0.4, target_sizes=sizes)
    actual = PPDocLayoutV4LayoutModel._post_process_object_detection(sample, sizes)
    for ref, res in zip(expected, actual, strict=True):
        keep = ref["scores"].numpy() >= np.float32(DEFAULT_CLASS_THRESHOLDS)[ref["labels"].numpy()]
        for key in ("order_seq", "labels", "boxes", "scores"):
            np.testing.assert_allclose(res[key], ref[key].numpy()[keep], atol=1e-4)
