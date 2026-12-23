"""验证 ONNX 识别调度选择和异常传播。"""

import threading
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from mineru.model.ocr.pp_ocr_v6_onnx import TextRecognizerONNX
from mineru.model.runtime.onnx import DirectMLSession, WebGPUSession
from mineru.model.runtime.onnx_rec import REC_IDS_OUTPUT, REC_SCORES_OUTPUT
from mineru.model.runtime.webgpu import WEBGPU_PROVIDER


def test_onnx_rec_split_preserves_input_order() -> None:
    """正文一批拆成两批时，校验实际张量、原始行顺序和进度。"""
    rec = TextRecognizerONNX.__new__(TextRecognizerONNX)
    rec.rec_batch_num = 6
    rec.input_name = "x"
    rec.img_c, rec.img_h, rec.img_w = 3, 48, 320
    rec.character = ["", "A", "B", "C"]
    shapes = []

    def run(names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        """以有效区首像素作为字符编号，避免依赖并发调度顺序。"""
        x = feed["x"]
        shapes.append((len(x), x.shape[-1]))
        ids = np.rint((x[:, 0, 0, :1] + 1) * 127.5).astype(np.int64)
        return [ids, np.full_like(ids, 0.75, dtype=np.float32)]

    rec.session = SimpleNamespace(run=run, get_providers=lambda: ["CPUExecutionProvider"])
    items = [np.full((48, width, 3), label, dtype=np.uint8) for label, width in enumerate((1029, 247, 507), 1)]
    progress = Mock()
    result, _ = rec(items, split_wide_batches=True, tqdm_progress_bar=progress)
    assert sorted(shapes) == [(1, 320), (2, 1029)]
    assert result == [("A", 0.75), ("B", 0.75), ("C", 0.75)]
    assert progress.update.call_args_list == [call(1), call(2)]


@pytest.mark.parametrize(
    ("wrapper", "providers"),
    [
        (DirectMLSession, ["DmlExecutionProvider", "CPUExecutionProvider"]),
        (WebGPUSession, [WEBGPU_PROVIDER, "CPUExecutionProvider"]),
        (None, ["CPUExecutionProvider"]),
        (None, ["CUDAExecutionProvider", "CPUExecutionProvider"]),
    ],
)
def test_onnx_rec_schedule(wrapper: type | None, providers: list[str]) -> None:
    """CPU 两批必须能并发进入同一会话，GPU 串行，单批均在调用线程执行。"""
    owner = threading.current_thread()
    cpu_only = providers == ["CPUExecutionProvider"]
    barrier = threading.Barrier(2, timeout=5)
    threads = []
    progress = Mock()
    rec = TextRecognizerONNX.__new__(TextRecognizerONNX)
    rec.rec_batch_num = 2
    rec.input_name = "x"
    rec.character = ["", "A", "B", "C"]
    rec.img_c, rec.img_h, rec.img_w = 3, 48, 320

    def run(names: list[str], feed: dict[str, np.ndarray], options: object = None) -> list[np.ndarray]:
        """模拟原生会话的紧凑 CTC 输出，记录执行线程和排序后的行标。"""
        assert names == [REC_IDS_OUTPUT, REC_SCORES_OUTPUT]
        assert feed["x"].dtype == np.float32 and feed["x"].flags.c_contiguous
        threads.append(threading.current_thread())
        if len(feed["x"]) == 1:
            # 第五批必须等前四批都已回填，避免无界提交。
            assert progress.update.call_count == 4
        elif cpu_only and threading.current_thread() is not owner:
            barrier.wait()
        labels = np.rint((feed["x"][:, 0, 0, 0] + 1) * 127.5).astype(np.int64)
        ids = np.stack([labels, labels, np.zeros_like(labels), labels], axis=1)
        return [ids, np.full_like(ids, 0.75, dtype=np.float32)]

    session = SimpleNamespace(run=run, get_providers=Mock(return_value=providers))
    rec.session = wrapper(session) if wrapper else session
    labels = [1, 2, 3, 0, 2, 1, 3, 0, 1]
    inputs = [np.full((10, 30 - i, 3), k, dtype=np.uint8) for i, k in enumerate(labels)]
    assert rec([]) == ([], 0.0)
    assert rec(inputs[:2])[0] == [("AA", 0.75), ("BB", 0.75)]
    assert threads.pop() is owner
    output, _ = rec(inputs, tqdm_progress_bar=progress)
    assert output == [(rec.character[k] * 2, 0.75 if k else 1.0) for k in labels]
    assert len(threads) == 5 and len(set(threads)) == (2 if cpu_only else 1)
    if wrapper or cpu_only:
        assert owner not in threads and all(not thread.is_alive() for thread in threads)
    else:
        assert set(threads) == {owner}
    assert progress.update.call_args_list == [call(2)] * 4 + [call(1)]
    progress.close.assert_not_called()


@pytest.mark.parametrize("wrapper", [DirectMLSession, WebGPUSession, None])
def test_onnx_rec_worker_failure(wrapper: type | None) -> None:
    """工作线程异常须原样传回，释放线程且保留外部进度条。"""
    rec = TextRecognizerONNX.__new__(TextRecognizerONNX)
    rec.rec_batch_num = 1
    rec.input_name = "x"
    rec.img_c, rec.img_h, rec.img_w = 3, 48, 320
    threads = []

    def fail(*args: object) -> None:
        """模拟真实会话在执行时抛出的异常。"""
        threads.append(threading.current_thread())
        raise RuntimeError("failed inside session.run")

    session = SimpleNamespace(run=fail, get_providers=Mock(return_value=["CPUExecutionProvider"]))
    rec.session = wrapper(session) if wrapper else session
    progress = Mock()
    with pytest.raises(RuntimeError, match="failed inside session.run"):
        rec([np.zeros((10, 12, 3), dtype=np.uint8)] * 6, tqdm_progress_bar=progress)
    assert threads and all(not thread.is_alive() for thread in threads)
    progress.update.assert_not_called()
    progress.close.assert_not_called()


@pytest.mark.parametrize("wrapper", [DirectMLSession, WebGPUSession])
def test_onnx_rec_gpu_reports_first_batch_error(wrapper: type) -> None:
    """后批四通道图片的预处理错误不能掩盖首批推理失败。"""
    rec = TextRecognizerONNX.__new__(TextRecognizerONNX)
    rec.rec_batch_num = 1
    rec.input_name = "x"
    rec.img_c, rec.img_h, rec.img_w = 3, 48, 320
    run = Mock(side_effect=RuntimeError("first batch failed"))
    rec.session = wrapper(SimpleNamespace(run=run))
    images = [np.zeros((10, 12, 3), dtype=np.uint8), np.zeros((10, 15, 4), dtype=np.uint8)]
    with pytest.raises(RuntimeError, match="first batch failed"):
        rec(images)
    run.assert_called_once()
