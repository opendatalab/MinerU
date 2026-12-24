"""校验轻量公式跨设备的缓存转换。"""

from unittest.mock import Mock
import numpy as np
import pytest

from mineru.model.mfr import onnx_graph
from mineru.model.runtime import onnx as runtime_onnx
from mineru.model.runtime import onnx_mfr
from mineru.model.runtime.device_types import OnnxSelection
from mineru.model.runtime.onnx import create_ort_session


def test_cross_cache_preserves_all_rows() -> None:
    """用真实 ORT 校验十二路 K/V 的名字、顺序和精度。"""
    session = create_ort_session(onnx_graph.build_cross_kv_cast(), intra_op_num_threads=1)
    feeds = {f"encoder/cross_{i}_{j}": np.full((2, 16, 144, 32), i * 2 + j, np.float16) for i in range(6) for j in range(2)}
    for source, output in zip(feeds.values(), session.run(None, feeds), strict=True):
        assert output.dtype == np.float32
        np.testing.assert_array_equal(output, source)


def test_fp16_only_for_recognized_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU 和无法确认的适配器都不创建半精度会话。"""
    create = Mock()
    monkeypatch.setattr(runtime_onnx, "create_ort_session", create)
    for route in (OnnxSelection(), OnnxSelection("gpu", Mock(), "configured_gpu", "webgpu")):
        assert onnx_mfr.try_create_fp16_encoder("encoder.onnx", route) is None
    create.assert_not_called()
