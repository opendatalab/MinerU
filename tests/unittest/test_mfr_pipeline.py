"""校验 GPU 公式编码与 CPU 公式解码的跨批次调度和异常边界。"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from mineru.model.mfr import pp_formulanet_plus_m_onnx as mfr


def _model(provider: str) -> mfr.PPFormulaNetPlusMONNX:
    """使用最小的双图会话协议，以输入行号代替 token。"""
    model = object.__new__(mfr.PPFormulaNetPlusMONNX)
    model._decoder_path = "decoder.onnx"
    model._encoder_lock = threading.Lock()
    model._kv_cast = None
    model.input_name = "image"
    model._cross_names = ["cross"]
    model.session = SimpleNamespace(
        get_providers=lambda: [provider],
        run=Mock(side_effect=lambda _, feeds: [feeds["image"][:, 0, 0, :]]),
    )
    model._decoder_session = SimpleNamespace(
        get_providers=lambda: ["CPUExecutionProvider"],
        run=Mock(side_effect=lambda _, feeds: [feeds["cross"].astype(np.int64)]),
    )
    model._preprocess = lambda x: x
    model._decode_tokens = lambda ids: str(int(ids[0]))
    return model


def _rows(n: int, start: int = 1) -> list[np.ndarray]:
    """为每一行保留独立标记，检查尾批和不同窗口的回填。"""
    return [np.full((1, 1, 1, 1), i, dtype=np.float32) for i in range(start, start + n)]


@pytest.mark.parametrize("provider", ["DmlExecutionProvider", "WebGpuExecutionProvider"])
def test_overlap_order_and_limit(provider: str) -> None:
    """要求第二批编码和第一批解码实际相遇，第三批必须等第一批解码结束。"""
    model = _model(provider)
    barrier = threading.Barrier(2, timeout=5)
    first_done = threading.Event()
    caller = threading.get_ident()
    threads = []

    def encode(_: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """验证原编码线程和最多一批的预取深度。"""
        x = feeds["image"][:, 0, 0, :]
        assert threading.get_ident() == caller
        if x[0, 0] == 3:
            barrier.wait()
        elif x[0, 0] == 5:
            assert first_done.is_set()
        return [x]

    def decode(_: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """等待第二批实际进入编码后才允许第一批结束，验证 CPU 解码没有并发排队。"""
        x = feeds["cross"]
        threads.append(threading.get_ident())
        if x[0, 0] == 1:
            barrier.wait()
            first_done.set()
        return [x.astype(np.int64)]

    model.session.run.side_effect = encode
    model._decoder_session.run.side_effect = decode
    assert model._infer_batch(_rows(5), 2) == ["1", "2", "3", "4", "5"]
    assert threads[0] == threads[1] != caller and threads[-1] == caller
    assert not any(t.name.startswith("mfr-cpu") for t in threading.enumerate())


def test_no_pipeline_for_serial_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    """单批、纯 CPU、GPU 解码和旧单图推理不创建后台工作线程。"""
    pool = Mock(side_effect=AssertionError("unexpected worker"))
    monkeypatch.setattr(mfr, "ThreadPoolExecutor", pool)
    model = _model("CPUExecutionProvider")
    assert model._infer_batch(_rows(3), 2) == ["1", "2", "3"]
    model = _model("DmlExecutionProvider")
    assert model._infer_batch(_rows(2), 2) == ["1", "2"]
    model._kv_cast = Mock()
    model._gpu_decoder = SimpleNamespace(decode=lambda feeds: feeds["cross"].astype(np.int64))
    model._decoder_session = None
    assert model._infer_batch(_rows(3), 2) == ["1", "2", "3"]
    model = _model("WebGpuExecutionProvider")
    model._decoder_path = None
    model.cpu_tail_enabled = False
    assert model._infer_batch(_rows(3), 2) == ["1", "2", "3"]
    pool.assert_not_called()


@pytest.mark.parametrize("provider", ["CPUExecutionProvider", "DmlExecutionProvider", "WebGpuExecutionProvider"])
def test_midstream_fallback(provider: str) -> None:
    """第二批半精度失败仅重算本批，回退到纯 CPU 后停止提交后台解码。"""
    model = _model("DmlExecutionProvider")
    model._kv_cast = SimpleNamespace(run=lambda _, feeds: [feeds["cross"].astype(np.float32)])
    replacement = _model(provider).session
    model._fp32_encoder = Mock(return_value=replacement)
    original = model.session
    original.run.side_effect = [[np.array([[1], [2]], dtype=np.float16)], RuntimeError("half failed")]
    called = []

    def decode(_: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """检查回退前后的解码线程和有效行数。"""
        called.append(threading.get_ident() == threading.main_thread().ident)
        return [feeds["cross"].astype(np.int64)]

    model._decoder_session.run.side_effect = decode
    assert model._infer_batch(_rows(7), 2) == list("1234567")
    assert original.run.call_count == 2 and replacement.run.call_count == 3
    assert called == [False, provider == "CPUExecutionProvider", provider == "CPUExecutionProvider", True]
    model._fp32_encoder.assert_called_once_with()
    assert all(c.args[1]["image"].dtype == np.float32 for c in replacement.run.call_args_list)
    assert model._infer_batch(_rows(3), 2) == list("123")


@pytest.mark.parametrize("failure", ["bad_rows", "decode", "encode", "both", "tail"])
def test_first_error_propagates_and_workers_exit(failure: str) -> None:
    """先提交的解码异常优先传播，后续编码失败同样等待在途任务完成。"""
    model = _model("WebGpuExecutionProvider")
    if failure in ("encode", "both"):
        model.session.run.side_effect = [[np.array([[1], [2]])], RuntimeError("encode")]
    if failure == "bad_rows":
        model._decoder_session.run.side_effect = [[np.array([[1]])]]
    elif failure in ("decode", "both"):
        model._decoder_session.run.side_effect = ValueError("decode")
    elif failure == "tail":
        model._decoder_session.run.side_effect = [[np.array([[1], [2]])], ValueError("tail")]
    message = {"bad_rows": "does not match", "both": "decode"}.get(failure, failure)
    with pytest.raises(RuntimeError if failure == "encode" else ValueError, match=message):
        model._infer_batch(_rows(3 if failure == "tail" else 5), 2)
    assert model._decoder_session.run.call_count == (2 if failure == "tail" else 1)
    assert model.session.run.call_count == 2
    assert not any(t.name.startswith("mfr-cpu") for t in threading.enumerate())


def test_two_callers_keep_independent_inputs() -> None:
    """两路请求共享同一模型的 CPU 会话，只回填各自的公式。"""
    model = _model("WebGpuExecutionProvider")
    meet = threading.Barrier(2, timeout=5)

    def decode(_: object, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        """两路解码同时到达，避免只验证两个依次结束的请求。"""
        meet.wait()
        return [feeds["cross"].astype(np.int64)]

    model._decoder_session.run.side_effect = decode
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(model._infer_batch, _rows(5, start), 2) for start in (1, 7)]
        assert [f.result(timeout=10) for f in futures] == [list("12345"), ["7", "8", "9", "10", "11"]]
