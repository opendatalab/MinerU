"""核对同页多表调度的设备范围、数据归属、共享模型和异常传播。"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from mineru.backend.analysis.pdf import tables
from mineru.model.runtime.device_types import OnnxSelection, RuntimeDevice, TorchDeviceSelection
from mineru.model.runtime.ownership import RuntimeOwner, current_runtime_owner, runtime_document_scope, runtime_owner
from mineru.model.table import selection


@pytest.mark.parametrize(
    ("device", "enabled"),
    [
        (TorchDeviceSelection("cuda:1"), True),
        (TorchDeviceSelection("mps"), True),
        (TorchDeviceSelection("cpu"), False),
        (TorchDeviceSelection("npu"), False),
        (OnnxSelection(), True),
        (OnnxSelection("gpu", backend="dml"), False),
        (OnnxSelection("gpu", backend="webgpu"), False),
        (OnnxSelection("gpu"), False),
    ],
)
def test_table_overlap_devices(device: OnnxSelection | TorchDeviceSelection, enabled: bool) -> None:
    """ONNX 包装器的 model_device 总是 cpu，必须按实际选型分流。"""
    assert RuntimeDevice(device).supports_table_overlap is enabled


def _blocks(count: int) -> list[dict[str, Any]]:
    """生成同一页从左到右的独立表格。"""
    return [{"type": "table", "bbox": (i * 60, 0, (i + 1) * 60, 50)} for i in range(count)]


@pytest.mark.parametrize(("enabled", "counts"), [(False, [2]), (True, [1]), (True, [1, 1]), (True, [0, 1, 0])])
def test_serial_table_path(monkeypatch: pytest.MonkeyPatch, enabled: bool, counts: list[int]) -> None:
    """同一窗口不同页的单表不交叠，禁用交叠的设备继续先做整批 OCR。"""
    pool = Mock(side_effect=AssertionError("串行路径无需创建线程池"))
    monkeypatch.setattr(tables, "ThreadPoolExecutor", pool)
    order = []
    ctx = SimpleNamespace(enable_table_overlap=enabled, table_ocr_model=SimpleNamespace(ocr=lambda image: order.append("ocr")))
    monkeypatch.setattr(selection, "recognize_table", lambda *args, **kwargs: order.append("render"))
    tables._apply_medium_table_recognition(
        ctx, [_blocks(n) for n in counts], [[] for _ in counts], [np.zeros((50, 120, 3), np.uint8) for _ in counts]
    )
    assert order == ["ocr"] * sum(counts) + ["render"] * sum(counts)
    pool.assert_not_called()


def test_adjacent_tables_keep_masks_and_document_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """在实际裁图和回填路径验证交叠、文档租约、遮罩、方向框、页界和线程退出。"""
    first, second = _blocks(2)
    third = _blocks(1)[0]
    pages = [[first, second, {"type": "image", "bbox": (65, 5, 85, 25)}], [third]]
    formulas = [[{"bbox": (90, 10, 105, 25), "latex": "a+b"}], []]
    images = [np.zeros((50, 120, 3), np.uint8), np.full((50, 60, 3), 5, np.uint8)]
    images[0][:, 60:] = 2
    boxes = np.zeros((1, 4, 2), np.float32)
    detections = {(0, block["bbox"], 0): boxes for block in [first, second]}
    owner = RuntimeOwner()
    entered, ready = threading.Event(), threading.Event()
    workers = []
    seen = []

    def ocr(image: np.ndarray, *, det_boxes: np.ndarray | None = None) -> list[None]:
        """在第二张 OCR 内与首张结构任务握手，避免依赖固定延时。"""
        marker = int(image[0, 0, 0])
        if marker == 2:
            ready.set()
            masked = np.all(image[5:25, 5:25] == 255) and np.all(image[10:25, 30:45] == 255)
            seen.append((entered.wait(5), det_boxes is None, bool(masked)))
            raise ValueError("仅此表 OCR 失败")
        seen.append((marker, det_boxes is boxes, "content" in second))
        return [None]

    def recognize(ctx: Any, rgb: np.ndarray, tokens: list, atomic: frozenset[int], *, image_boxes: dict) -> str:
        """首张结构结果与次张的原子对象分开校验，下一页不能提前进入。"""
        marker = int(rgb[0, 0, 0])
        assert current_runtime_owner() is owner
        if marker == 0:
            workers.append(threading.current_thread())
            entered.set()
            assert ready.wait(5)
        elif marker == 2:
            assert first["content"] == "<table>0</table>"
            assert atomic == {0, 1} and list(image_boxes.values()) == [(5, 5, 25, 25)]
            assert any("a+b" in token[1] for token in tokens)
            assert any("<img" in token[1] for token in tokens)
        return f"prefix<table>{marker}</table>suffix"

    ctx = SimpleNamespace(enable_table_overlap=True, table_ocr_model=SimpleNamespace(ocr=ocr))
    monkeypatch.setattr(selection, "recognize_table", recognize)
    token = runtime_owner.set(owner)
    try:
        with runtime_document_scope():
            tables._apply_medium_table_recognition(ctx, pages, formulas, images, detections)
    finally:
        runtime_owner.reset(token)
    assert len(workers) == 1 and not workers[0].is_alive()
    assert seen == [(0, True, False), (True, True, True), (5, False, True)]
    assert pages == [[first, second], [third]] and formulas == [[], []]
    assert [b["content"] for b in (first, second, third)] == ["<table>0</table>", "<table>2</table>", "<table>5</table>"]


def test_table_structure_failure_joins_worker(monkeypatch: pytest.MonkeyPatch) -> None:
    """结构异常原样传回，不继续排队或重跑失败表，只有下一张 OCR 可以在途。"""
    blocks = _blocks(3)
    engine = Mock()
    engine.ocr.return_value = [None]
    ctx = SimpleNamespace(enable_table_overlap=True, table_ocr_model=engine)
    workers = []
    error = RuntimeError("结构检测异常")

    def fail(*args: Any, **kwargs: Any) -> str:
        """标记发生异常的真实线程。"""
        workers.append(threading.current_thread())
        raise error

    monkeypatch.setattr(selection, "recognize_table", fail)
    with pytest.raises(RuntimeError) as failure:
        tables._apply_medium_table_recognition(ctx, [blocks], [[]], [np.zeros((50, 180, 3), np.uint8)])
    assert failure.value is error
    assert engine.ocr.call_count == 2 and not any("content" in block for block in blocks)
    assert len(workers) == 1 and not workers[0].is_alive()


@pytest.mark.parametrize("backend", ["onnx", pytest.param("torch", marks=pytest.mark.torch)])
def test_table_model_lock_covers_detection_and_rereading(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    """用原子工厂验证主 OCR、方向批量检测和单元格补读持有同一把锁，异常后可以重入。"""
    from mineru.model.runtime import hybrid
    from mineru.model.runtime.device_state import model_device_scope
    from mineru.model.table.rec.cell_ocr import recognize_lines

    if backend == "onnx":
        from mineru.model.ocr.pp_ocr_v6_onnx import PPOCRv6ONNX

        engine = object.__new__(PPOCRv6ONNX)
        device = RuntimeDevice(OnnxSelection())
    else:
        pytest.importorskip("torch")
        from mineru.model.ocr.pytorch_paddle import PytorchPaddleOCR

        engine = object.__new__(PytorchPaddleOCR)
        device = RuntimeDevice(TorchDeviceSelection("cuda"))

    monkeypatch.setattr(hybrid, "_create_atom_model", Mock(return_value=engine))
    with model_device_scope(device):
        ocr = hybrid.atom_model_init(hybrid.AtomicModelName.TableOCR, small_backend=backend)
    monkeypatch.setattr(hybrid.AtomModelSingleton, "get_atom_model", Mock(return_value=ocr))
    orientation = hybrid.table_orientation_cls_model_init()
    lock = ocr.table_ocr_lock
    calls = []

    def check_lock(*args: Any, **kwargs: Any) -> None:
        """在进入原生模型的边界记录锁状态。"""
        calls.append(lock.locked())
        raise RuntimeError("注入推理失败")

    image = np.zeros((32, 64, 3), np.uint8)
    ocr.is_seal = False
    ocr.text_detector = Mock(side_effect=check_lock)
    ocr.text_detector.batch_predict.side_effect = check_lock
    ocr.text_recognizer = Mock(side_effect=check_lock)
    with pytest.raises(RuntimeError, match="注入推理失败"):
        tables._run_table_ocr(ocr, image, None)
    assert not lock.locked()
    with pytest.raises(RuntimeError, match="注入推理失败"):
        orientation._batch_detect_text_boxes([image], 1)
    assert not lock.locked()
    assert recognize_lines(image, [(0, 0, 20, 20)], ocr) is None
    assert calls == [True, True, True] and not lock.locked()
