"""核对窗口内表格调度的设备范围、数据归属、共享模型和异常传播。"""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, PropertyMock

import numpy as np
import pytest

from mineru.backend.analysis.pdf import tables
from mineru.model.runtime.device_types import OnnxSelection, RuntimeDevice, TorchDeviceSelection
from mineru.model.runtime.ownership import RuntimeOwner, current_runtime_owner, runtime_document_scope, runtime_owner
from mineru.model.table import selection
from mineru.model.table.rec.lynxtsr.main import LynxTSR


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


@pytest.mark.parametrize(("enabled", "counts"), [(False, [2]), (False, [1]), (False, [1, 1]), (True, [0, 0])])
def test_serial_table_path(monkeypatch: pytest.MonkeyPatch, enabled: bool, counts: list[int]) -> None:
    """没有待处理表格时不创建线程，禁用交叠的设备继续先完成整批 OCR。"""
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


@pytest.mark.parametrize("overlap", [False, True])
def test_single_table_on_joint_page_skips_unet(overlap: bool) -> None:
    """单表预取和串行识别都按实际页号选型，单条强横线不会触发 UNet。"""
    page = np.full((120, 180, 3), 255, np.uint8)
    page[:, [1, 70, 178]] = 0
    page[60] = 0
    assert selection.first_choice(selection.LineMap.prepare(page), 0)[0] == "UNet"
    table = {"type": "table", "bbox": (0, 0, 180, 120)}
    lynx, wired = Mock(), Mock()
    lynx.render.return_value = "<table>L</table>"
    ctx = SimpleNamespace(
        enable_table_overlap=overlap,
        table_ocr_model=Mock(ocr=Mock(return_value=[None])),
        lynx_table_model=lynx,
        wired_table_model=wired,
    )
    tables._apply_medium_table_recognition(ctx, [[], [table]], [[], []], [page, page], joint_pages=frozenset({1}))
    assert table["content"] == "<table>L</table>"
    assert lynx.detect_grid.call_count == int(overlap)
    lynx.detect.assert_called_once()
    wired.detect.assert_not_called()


def test_table_ocr_init_failure_stops_before_structure(monkeypatch: pytest.MonkeyPatch) -> None:
    """共享 OCR 初始化失败时原样抛出，不进入会再次请求该模型的结构识别。"""
    ctx = Mock(enable_table_overlap=True)
    error = RuntimeError("TableOCR 初始化失败")
    getter = PropertyMock(side_effect=error)
    type(ctx).table_ocr_model = getter
    render = Mock()
    monkeypatch.setattr(selection, "recognize_table", render)
    with pytest.raises(RuntimeError) as failure:
        tables._apply_medium_table_recognition(ctx, [_blocks(2)], [[]], [np.zeros((50, 120, 3), np.uint8)])
    assert failure.value is error
    getter.assert_called_once()
    render.assert_not_called()


def test_table_overlap_keeps_primary_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """后台结构和下一张表的准备同时失败时，退出线程池后保留准备阶段的主异常。"""
    ctx = SimpleNamespace(enable_table_overlap=True, table_ocr_model=Mock())
    workers = []
    error = ValueError("下一张表准备失败")

    def fail(*args: Any, **kwargs: Any) -> str:
        """记录工作线程并模拟后台结构异常。"""
        workers.append(threading.current_thread())
        raise RuntimeError("结构异常")

    monkeypatch.setattr(selection, "recognize_table", fail)
    monkeypatch.setattr(tables, "mask_formula_regions_for_ocr_det", Mock(side_effect=[np.zeros((1, 1, 3)), error]))
    ctx.table_ocr_model.ocr.return_value = [None]
    with pytest.raises(ValueError) as failure:
        tables._apply_medium_table_recognition(ctx, [_blocks(2)], [[]], [np.zeros((50, 120, 3), np.uint8)])
    assert failure.value is error
    assert len(workers) == 1 and not workers[0].is_alive()


def test_adjacent_tables_keep_masks_and_document_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """在实际裁图和回填路径验证交叠、文档租约、遮罩、方向框、页界和线程退出。"""
    first, second = _blocks(2)
    third = _blocks(1)[0]
    pages = [[first, second, {"type": "image", "bbox": (65, 5, 85, 25)}], [], [third]]
    formulas = [[{"bbox": (90, 10, 105, 25), "latex": "a+b"}], [], []]
    images = [np.full((50, 120, 3), marker, np.uint8) for marker in (0, 1, 5)]
    images[0][:, 60:] = 2
    boxes = np.zeros((1, 4, 2), np.float32)
    detections = {(0, block["bbox"], 0): boxes for block in [first, second]}
    owner = RuntimeOwner()
    entered, ready = threading.Event(), threading.Event()
    next_page = threading.Event()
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
        if marker == 5:
            next_page.set()
        return [None]

    def recognize(
        ctx: Any,
        rgb: np.ndarray,
        tokens: list,
        atomic: frozenset[int],
        *,
        image_boxes: dict,
        prepared: selection.PreparedTable | None,
        joint: bool,
    ) -> str:
        """首张回填后第二张结构与第三页 OCR 交叠，原子对象只属于第二张。"""
        marker = int(rgb[0, 0, 0])
        assert prepared is None
        assert joint == (marker == 5)
        assert current_runtime_owner() is owner
        if marker == 0:
            workers.append(threading.current_thread())
            entered.set()
            assert ready.wait(5)
        elif marker == 2:
            assert threading.current_thread() is workers[0]
            assert next_page.wait(5)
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
            tables._apply_medium_table_recognition(ctx, pages, formulas, images, detections, joint_pages=frozenset({2}))
    finally:
        runtime_owner.reset(token)
    assert len(workers) == 1 and not workers[0].is_alive()
    assert seen == [(0, True, False), (True, True, True), (5, False, False)]
    assert pages == [[first, second], [], [third]] and formulas == [[], [], []]
    assert [b["content"] for b in (first, second, third)] == ["<table>0</table>", "<table>2</table>", "<table>5</table>"]


def test_single_pending_table_reuses_grid_after_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    """已回填表不占待处理名额。单表网格和 OCR 同时运行，识别后才进行文字归格。"""
    done, pending = _blocks(1)[0], _blocks(1)[0]
    done["content"] = "existing"
    entered, ready = threading.Event(), threading.Event()
    workers = []
    owner = RuntimeOwner()
    calls = []

    def grid(rgb: np.ndarray) -> tuple[np.ndarray, list[float], list[float]]:
        """用真实网格协议返回一个单元格，并等待主线程进入 OCR。"""
        assert current_runtime_owner() is owner
        workers.append(threading.current_thread())
        entered.set()
        assert ready.wait(5)
        return np.zeros((1, 1), np.int64), [0, 50], [0, 60]

    def ocr(image: np.ndarray) -> list:
        """在 OCR 被捕获的异常边界之外校验交叠结果。"""
        ready.set()
        calls.append(entered.wait(5))
        return [[[[[5, 5], [40, 5], [40, 25], [5, 25]], ("A&B", 0.99)]]]

    lynx = object.__new__(LynxTSR)
    monkeypatch.setattr(lynx, "detect_grid", grid)
    lynx.ocr_engine = SimpleNamespace(ocr=ocr)
    ctx = SimpleNamespace(enable_table_overlap=True, table_ocr_model=lynx.ocr_engine, lynx_table_model=lynx)
    token = runtime_owner.set(owner)
    try:
        with runtime_document_scope():
            tables._apply_medium_table_recognition(
                ctx, [[done], [], [pending]], [[], [], []], [np.full((50, 60, 3), 255, np.uint8) for _ in range(3)]
            )
    finally:
        runtime_owner.reset(token)
    assert calls == [True] and len(workers) == 1 and not workers[0].is_alive()
    assert done["content"] == "existing"
    assert pending["content"] == "<table><tr><td>A&amp;B</td></tr></table>"


@pytest.mark.parametrize("counts", [[1], [3], [1, 0, 1, 1]])
def test_table_structure_failure_joins_worker(monkeypatch: pytest.MonkeyPatch, counts: list[int]) -> None:
    """单表、同页和跨页均原样传回结构异常，最多允许下一张 OCR 在途。"""
    pages = [_blocks(n) for n in counts]
    engine = Mock()
    engine.ocr.return_value = [None]
    ctx = SimpleNamespace(enable_table_overlap=True, table_ocr_model=engine)
    workers = []
    error = RuntimeError("结构检测异常")

    def fail(*args: Any, **kwargs: Any) -> str:
        """标记发生异常的真实线程。"""
        workers.append(threading.current_thread())
        raise error

    monkeypatch.setattr(selection, "prepare_table_structure" if sum(counts) == 1 else "recognize_table", fail)
    with pytest.raises(RuntimeError) as failure:
        tables._apply_medium_table_recognition(
            ctx, pages, [[] for _ in pages], [np.zeros((50, 180, 3), np.uint8) for _ in pages]
        )
    assert failure.value is error
    assert engine.ocr.call_count == min(2, sum(counts))
    assert not any("content" in block for page in pages for block in page)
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
