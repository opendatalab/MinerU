"""Basic OCR 双窗口的分窗、资源租约、互斥与取消。"""

from __future__ import annotations

import asyncio
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from mineru.backend.analysis.pdf import pipeline, window
from mineru.model.runtime import device_state, execution, hybrid, memory, ownership, window_memory
from mineru.model.runtime.device_types import OnnxSelection, RuntimeDevice, TorchDeviceSelection
from mineru.utils.async_utils import run_sync

_MPS = RuntimeDevice(TorchDeviceSelection("mps"))
_CUDA = RuntimeDevice(TorchDeviceSelection("cuda:0"))


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    """用独立设备状态运行真实调度器，不触发宿主机模型探测。"""
    monkeypatch.setenv("MINERU_MAX_CONCURRENT_WINDOWS", "2")
    monkeypatch.delenv("MINERU_PROCESSING_WINDOW_SIZE", raising=False)
    monkeypatch.setattr(execution, "_devices", {})
    monkeypatch.setattr(device_state, "cached_runtime_device", lambda: _MPS)
    monkeypatch.setattr(window_memory, "has_window_headroom", lambda *_: True)


class _PDF:
    """区分文档和窗口的句柄，记录实际关闭位置。"""

    def __init__(self, source: bytes) -> None:
        """把页数编码在测试输入中。"""
        self.page_count = int(source)
        self.closed = False

    def page_size(self, index: int) -> tuple[float, float]:
        """测试预算只能读取真实页范围。"""
        assert not self.closed and 0 <= index < self.page_count
        return 600, 800

    def classify(self) -> str:
        """模拟扫描文档的自动分类。"""
        return "ocr"

    def close(self) -> None:
        """检测重复关闭。"""
        assert not self.closed
        self.closed = True

    def __enter__(self) -> _PDF:
        """返回本窗口独有的文档。"""
        return self

    def __exit__(self, *_args: Any) -> None:
        """正常和异常路径均应关闭。"""
        self.close()


def _parse(count: int, **kwargs: Any) -> list[Any]:
    """从 PDF 分窗入口验证 Basic OCR 及原有分支。"""
    source = str(count).encode()
    return window.process_pdf_windows(
        source,
        _PDF(source),
        effort=kwargs.pop("effort", "medium"),
        parse_mode=kwargs.pop("parse_mode", "ocr"),
        image_analysis=True,
        flash_txt_mode=False,
        hybrid_model=SimpleNamespace(device="mps"),
        vlm_predictor=None,
        **kwargs,
    )


def test_original_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """显式关闭时即使在 MPS 上也复用原文档，保留按窗处理。"""
    monkeypatch.setattr(execution, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setenv("MINERU_MAX_CONCURRENT_WINDOWS", "1")
    process = Mock(return_value=[[]])
    monkeypatch.setattr(window, "_process_pdf_window", process)
    _parse(65)
    assert process.call_count == 2
    assert process.call_args_list[0].args[1] is process.call_args_list[1].args[1]


@pytest.mark.parametrize("mode", [None, "auto", " AUTO ", "invalid"])
def test_default_mps_policy(monkeypatch: pytest.MonkeyPatch, mode: str | None) -> None:
    """缺省、显式 auto 和非法值的回退遵循同一策略。"""
    monkeypatch.setattr(execution, "sys", SimpleNamespace(platform="darwin"))
    if mode is None:
        monkeypatch.delenv("MINERU_MAX_CONCURRENT_WINDOWS")
    else:
        monkeypatch.setenv("MINERU_MAX_CONCURRENT_WINDOWS", mode)
    assert execution.basic_window_device() == _MPS


@pytest.mark.parametrize(("platform", "backend"), [("win32", "dml"), ("win32", "webgpu"), ("linux", "webgpu")])
@pytest.mark.parametrize(("vendor", "enabled"), [(0x10DE, True), (0x1002, True), (0x8086, False), (0, False)])
def test_auto_onnx_uses_selected_adapter(
    monkeypatch: pytest.MonkeyPatch, platform: str, backend: str, vendor: int, enabled: bool
) -> None:
    """两类 ONNX 适配器都按实际 PCI 厂商判断，不重新选卡、加载 Torch 或匹配显示名称。"""
    from mineru.model.runtime.webgpu import WebGPUDevice
    from mineru.model.runtime.windows_gpu import GpuAdapter

    monkeypatch.delenv("MINERU_MAX_CONCURRENT_WINDOWS")
    monkeypatch.setattr(execution, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setitem(sys.modules, "torch", None)
    adapter = GpuAdapter(1, "selected", "GPU", vendor, 1, 0) if backend == "dml" else WebGPUDevice(vendor, 1)
    gpu = RuntimeDevice(OnnxSelection("gpu", adapter, backend=backend))
    monkeypatch.setattr(device_state, "cached_runtime_device", lambda: gpu)
    assert execution.basic_window_device() == (gpu if enabled else None)
    monkeypatch.setenv("MINERU_MAX_CONCURRENT_WINDOWS", "2")
    assert execution.basic_window_device() == gpu


@pytest.mark.parametrize("platform", ["win32", "linux"])
@pytest.mark.parametrize(
    ("name", "enabled"),
    [
        ("NVIDIA GeForce RTX 3060 Ti", True),
        ("Tesla T4", True),
        ("AMD Instinct MI300X", True),
        ("Intel Arc", False),
        ("", False),
    ],
)
def test_auto_torch_uses_logical_device(monkeypatch: pytest.MonkeyPatch, platform: str, name: str, enabled: bool) -> None:
    """按逻辑卡号区分 CUDA 与 ROCm 的实际设备，未知卡和读取失败保留原调度。"""
    monkeypatch.delenv("MINERU_MAX_CONCURRENT_WINDOWS")
    monkeypatch.setattr(execution, "sys", SimpleNamespace(platform=platform))
    gpu = RuntimeDevice(TorchDeviceSelection("cuda:1"))
    monkeypatch.setattr(device_state, "cached_runtime_device", lambda: gpu)
    probe = Mock(return_value=name)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(get_device_name=probe)))
    assert execution.basic_window_device() == (gpu if enabled else None)
    probe.assert_called_once_with("cuda:1")
    probe.side_effect = RuntimeError("unavailable")
    assert execution.basic_window_device() is None


@pytest.mark.parametrize(("platform", "device"), [("linux", "mps"), ("darwin", "cuda"), ("win32", "xpu"), ("linux", "cpu")])
def test_auto_excludes_other_devices(monkeypatch: pytest.MonkeyPatch, platform: str, device: str) -> None:
    """非支持平台组合和 CPU 不自动进入双窗口。"""
    monkeypatch.delenv("MINERU_MAX_CONCURRENT_WINDOWS")
    monkeypatch.setattr(execution, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(device_state, "cached_runtime_device", lambda: RuntimeDevice(TorchDeviceSelection(device)))
    assert execution.basic_window_device() is None


@pytest.mark.parametrize(
    ("effort", "mode"),
    [("flash", "ocr"), ("flash", "txt"), ("high", "ocr"), ("high", "txt"), ("xhigh", "ocr"), ("xhigh", "txt")],
)
def test_only_basic_uses_dual_windows(monkeypatch: pytest.MonkeyPatch, effort: str, mode: str) -> None:
    """Basic 以外的档位不检查双窗口，也不创建线程池。"""
    monkeypatch.setattr(window, "basic_window_device", Mock(side_effect=AssertionError))
    monkeypatch.setattr(window, "_process_pdf_window", Mock(return_value=[[]]))
    assert _parse(65, effort=effort, parse_mode=mode) == [[], []]


def test_basic_txt_uses_dual_windows_and_shares_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Basic 原生文本同样启用双窗口并共享双槽并发，透传 parse_mode='txt'。"""
    state = execution._device_execution("mps")
    guard = threading.Lock()
    gate = threading.Barrier(2, timeout=5)
    observed: list[int] = []
    modes: list[str] = []

    def process(_source: bytes, _doc: _PDF, part: window._ProcessingWindow, **opts: Any) -> list[Any]:
        """核对 Basic TXT 并发进入两窗并保留页序。"""
        with guard:
            observed.append(len(state.active))
            modes.append(opts["parse_mode"])
            first_pair = len(observed) <= 2
        if first_pair:
            gate.wait()
        return [[part.index]]

    monkeypatch.setattr(window, "PDFDocument", _PDF)
    monkeypatch.setattr(window, "_process_pdf_window", process)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_parse, 65, parse_mode="txt") for _ in range(2)]
        assert [f.result(timeout=10) for f in futures] == [[[0], [1]], [[0], [1]]]
    assert max(observed) == 2
    assert set(modes) == {"txt"}
    assert not state.active and not state.waiting


@pytest.mark.parametrize("count", [1, 64, 65, 128, 129, 257])
def test_window_order_geometry_and_handles(monkeypatch: pytest.MonkeyPatch, count: int) -> None:
    """强制第二窗先完成，核对滚动上限、完整页序、独立句柄和几何归并。"""
    second_done = threading.Event()
    handles: dict[int, _PDF] = {}
    merged = {}
    owner = ownership.RuntimeOwner()

    def process(_source: bytes, doc: _PDF, part: window._ProcessingWindow, **options: Any) -> list[Any]:
        """核对工作线程继承文档租约，前两窗归并前不启动第三窗。"""
        assert ownership.current_runtime_owner() is owner
        assert part.start == part.index * 64 and part.end == min(count, part.start + 64) - 1
        handles[part.index] = doc
        assert not doc.closed
        if part.index == 0 and count > 64:
            assert second_done.wait(5)
            assert set(handles) == {0, 1}
        elif part.index == 1:
            second_done.set()
        elif part.index > 1:
            assert handles[part.index - 2].closed
        options["rectified_pages"][part.start] = part.index
        return [[i] for i in range(part.start, part.end + 1)]

    monkeypatch.setattr(window, "PDFDocument", _PDF)
    monkeypatch.setattr(window, "_process_pdf_window", process)
    token = ownership.runtime_owner.set(owner)
    try:
        with ownership.runtime_document_scope():
            assert _parse(count, rectified_pages=merged) == [[i] for i in range(count)]
    finally:
        ownership.runtime_owner.reset(token)
    assert list(merged.items()) == [(i, i // 64) for i in range(0, count, 64)]
    assert len(set(handles.values())) == len(merged) and all(doc.closed for doc in handles.values())


def test_cuda_workers_keep_callers_current_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """未编号的 cuda 要继承调用者选中的逻辑卡，准入探测与两窗推理必须一致。"""
    from mineru.model.runtime import cpu_threads

    local = threading.local()
    local.index = 1
    cuda = SimpleNamespace(
        current_device=lambda: getattr(local, "index", 0),
        set_device=lambda index: setattr(local, "index", index),
        get_device_name=lambda _device: "NVIDIA GPU",
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(cpu_threads, "prepare_torch_thread", lambda: None)
    monkeypatch.setattr(execution, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.delenv("MINERU_MAX_CONCURRENT_WINDOWS")
    decision = RuntimeDevice(TorchDeviceSelection("cuda"))
    monkeypatch.setattr(device_state, "cached_runtime_device", lambda: decision)
    monkeypatch.setattr(window, "PDFDocument", _PDF)
    ready = threading.Barrier(2, timeout=5)
    probes = []

    def budget(_device: RuntimeDevice, _size: int) -> bool:
        """记录第二窗准入时的逻辑卡。"""
        probes.append(cuda.current_device())
        return True

    def process(*_args: Any, **_opts: Any) -> list[list[int]]:
        """同时进入推理，避免单个工作线程依次完成两窗。"""
        ready.wait()
        return [[cuda.current_device()]]

    monkeypatch.setattr(window_memory, "has_window_headroom", budget)
    monkeypatch.setattr(window, "_process_pdf_window", process)
    result = window.process_pdf_windows(
        b"65",
        _PDF(b"65"),
        effort="medium",
        parse_mode="ocr",
        image_analysis=True,
        flash_txt_mode=False,
        hybrid_model=SimpleNamespace(device="cuda"),
        vlm_predictor=None,
    )
    assert (probes, result) == ([1], [[1], [1]])


def test_auto_ocr_and_memory_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """自动 OCR 的预算不足时等待、保持页界和设备，整份文档只汇总和回收一次。"""
    monkeypatch.delenv("MINERU_MAX_CONCURRENT_WINDOWS")
    monkeypatch.setattr(execution, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setenv("MINERU_PROCESSING_WINDOW_SIZE", "3")
    monkeypatch.setattr(pipeline, "PDFDocument", _PDF)
    monkeypatch.setattr(window, "PDFDocument", _PDF)
    model = SimpleNamespace(device="mps")
    monkeypatch.setattr(hybrid, "HybridLocalModelContextSingleton", lambda: SimpleNamespace(get_model=lambda: model))
    checked = threading.Event()
    cleanup = Mock()
    finish = Mock(return_value="complete")
    seen = []

    def budget(device: RuntimeDevice, total: int) -> bool:
        """在首窗结束之前强制拒绝第二窗。"""
        assert device == _MPS and total > 0
        checked.set()
        return False

    def process(_source: bytes, _doc: _PDF, part: window._ProcessingWindow, **opts: Any) -> list[Any]:
        """在处理期间检查没有并发回收。"""
        assert opts["parse_mode"] == "ocr" and opts["hybrid_model"] is model
        seen.append((part.start, part.end))
        if part.index == 0:
            assert checked.wait(5)
        assert len(execution._device_execution("mps").active) == 1
        execution.complete_intermediate_window("mps")
        cleanup.assert_not_called()
        return [[] for _ in range(part.start, part.end + 1)]

    monkeypatch.setattr(window_memory, "has_window_headroom", budget)
    monkeypatch.setattr(window, "_process_pdf_window", process)
    monkeypatch.setattr(memory, "clean_memory", cleanup)
    monkeypatch.setattr(pipeline, "clean_memory", cleanup)
    monkeypatch.setattr(pipeline, "_build_pdf_analysis_result", finish)
    assert pipeline.analyze_pdf(b"7", effort="medium", parse_mode="auto") == "complete"
    assert seen == [(0, 2), (3, 5), (6, 6)]
    finish.assert_called_once()
    cleanup.assert_called_once_with("mps")
    assert not execution._device_execution("mps:0").documents


def test_failed_sibling_stops_dispatch_and_drains(monkeypatch: pytest.MonkeyPatch) -> None:
    """第二窗异常在第一窗退出前被感知，保留具体异常且不再分配第三窗。"""
    handles = []
    ready = threading.Barrier(2, timeout=5)
    error = ValueError("failed second window")
    state = execution._device_execution("mps")

    def process(_source: bytes, doc: _PDF, part: window._ProcessingWindow, **_opts: Any) -> list[Any]:
        """第一窗等待第二窗失败后释放资源。"""
        handles.append(doc)
        ready.wait()
        if part.index == 1:
            raise error
        with state.lock:
            assert state.lock.wait_for(lambda: len(state.active) == 1, timeout=5)
        return [[]]

    monkeypatch.setattr(window, "PDFDocument", _PDF)
    monkeypatch.setattr(window, "_process_pdf_window", process)
    with pytest.raises(ValueError) as raised:
        _parse(257)
    assert raised.value is error
    assert len(handles) == 2 and all(doc.closed for doc in handles)
    assert not state.waiting and not state.active


@pytest.mark.parametrize("concurrent", [False, True])
def test_cancel_in_queue_and_in_flight(monkeypatch: pytest.MonkeyPatch, concurrent: bool) -> None:
    """取消时撤销等待名额的窗口，等待已执行的窗口自然退出，后续窗口不再启动。"""
    state = execution._device_execution("mps")
    ready = threading.Event()
    release = threading.Event()
    handles = []

    def budget(*_args: Any) -> bool:
        """仅在两个窗口均到达准入点后触发取消测试。"""
        if not concurrent:
            ready.set()
        return concurrent

    def process(_source: bytes, doc: _PDF, *_args: Any, **_opts: Any) -> list[Any]:
        """已经开始的同步执行不能被提前关闭。"""
        handles.append(doc)
        if len(handles) == 2:
            ready.set()
        assert release.wait(5)
        assert not doc.closed
        return [[]]

    async def scenario() -> None:
        """使用与 SDK 和 Tasks 相同的同步线程取消边界。"""
        task = asyncio.create_task(run_sync(_parse, 257))
        try:
            assert await asyncio.to_thread(ready.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            if not concurrent:
                with state.lock:
                    assert state.lock.wait_for(lambda: not state.waiting, timeout=5)
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    monkeypatch.setattr(window_memory, "has_window_headroom", budget)
    monkeypatch.setattr(window, "PDFDocument", _PDF)
    monkeypatch.setattr(window, "_process_pdf_window", process)
    asyncio.run(scenario())
    assert len(handles) == (2 if concurrent else 1) and all(doc.closed for doc in handles)
    assert not state.waiting and not state.active


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_multiple_documents_share_capacity(monkeypatch: pytest.MonkeyPatch, workers: int) -> None:
    """模拟 API 接纳一至四份文档，单文档可用两窗，全设备不能超过两窗。"""
    state = execution._device_execution("mps")
    guard = threading.Lock()
    gate = threading.Barrier(2, timeout=5)
    observed = []

    def process(_source: bytes, _doc: _PDF, part: window._ProcessingWindow, **_opts: Any) -> list[Any]:
        """让首次两窗相遇，记录所有实际执行的窗口数。"""
        with guard:
            observed.append(len(state.active))
            first_pair = len(observed) <= 2
        if first_pair:
            gate.wait()
        return [[part.index]]

    monkeypatch.setattr(window, "PDFDocument", _PDF)
    monkeypatch.setattr(window, "_process_pdf_window", process)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_parse, 129) for _ in range(workers)]
        assert all(f.result(timeout=10) == [[0], [1], [2]] for f in futures)
    assert max(observed) == 2
    assert not state.active and not state.waiting


def test_waiting_document_precedes_second_window() -> None:
    """已有窗口运行时，排队中的另一份文档先于本任务的第二窗获得空位。"""
    state = execution._device_execution("mps")
    first, second = threading.Event(), threading.Event()
    order = []

    def enter(document: threading.Event) -> None:
        """记录同一设备真实取得名额的顺序。"""
        with execution.basic_window_slot(_MPS, document, 1) as admitted:
            assert admitted
            order.append(document)

    with ThreadPoolExecutor(max_workers=2) as pool:
        with execution.basic_window_slot(_MPS, first, 1):
            with execution.basic_window_slot(_MPS, threading.Event(), 1):
                own = pool.submit(enter, first)
                with state.lock:
                    assert state.lock.wait_for(lambda: len(state.waiting) == 1, 5)
                other = pool.submit(enter, second)
                with state.lock:
                    assert state.lock.wait_for(lambda: len(state.waiting) == 2, 5)
            other.result(timeout=5)
            own.result(timeout=5)
    assert order == [second, first]


def test_model_exclusion_and_original_stage() -> None:
    """CUDA 不同模型可交错，编号与正文共用识别锁，原调度等两窗都退出才能进入。"""
    detecting, recognizing, legacy = threading.Event(), threading.Event(), threading.Event()

    def second_window() -> None:
        """先执行独立检测，再请求同一个识别模型。"""
        with execution.basic_window_slot(_CUDA, threading.Event(), 1), execution.local_model_stage("cuda:0"):
            with execution.basic_model_lock("det"):
                detecting.set()
            with execution.basic_model_lock("rec"):
                recognizing.set()

    def original() -> None:
        """模拟原有其他档位调用共享实例。"""
        with execution.local_model_stage("cuda"):
            legacy.set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        with execution.basic_window_slot(_CUDA, threading.Event(), 1):
            with execution.basic_model_lock("rec"):
                worker = pool.submit(second_window)
                assert detecting.wait(5) and not recognizing.is_set()
                other = pool.submit(original)
            worker.result(timeout=5)
            assert recognizing.is_set() and not legacy.is_set()
        other.result(timeout=5)
    assert legacy.is_set()


def test_mps_windows_share_metal_execution_lock() -> None:
    """两窗可以同时准备页图，但表格和版面不能同时编码到 MPS 命令缓冲区。"""
    admitted, entered = threading.Event(), threading.Event()

    def table() -> None:
        """第二窗已获得名额，等待第一窗结束版面推理。"""
        with execution.basic_window_slot(_MPS, threading.Event(), 1):
            admitted.set()
            with execution.basic_model_lock("table"):
                entered.set()

    with ThreadPoolExecutor(max_workers=1) as pool, execution.basic_window_slot(_MPS, threading.Event(), 1):
        with execution.basic_model_lock("layout"):
            worker = pool.submit(table)
            assert admitted.wait(5) and not entered.wait(0.05)
        worker.result(timeout=5)
        assert entered.is_set()


def test_inline_image_recheck_uses_ocr_locks(monkeypatch: pytest.MonkeyPatch) -> None:
    """行内图片复核绕开窗口主流程，实际检测和识别仍须各自持有正文模型锁。"""
    import numpy as np
    from PIL import Image

    from mineru.backend.analysis.pdf.text.inline_images import _locate_masked_images
    from mineru.backend.analysis.pdf.text.models import _AnalyzeSpan

    state = execution._device_execution("cuda:0")
    det, rec = threading.Lock(), threading.Lock()
    monkeypatch.setitem(state.models, "det", det)
    monkeypatch.setitem(state.models, "rec", rec)

    def detect(*_args: Any, **_options: Any) -> list[tuple[np.ndarray, float]]:
        """返回遮罩前的一小段文字，触发真实裁图和后续识别。"""
        assert det.locked() and not rec.locked()
        return [(np.array([[[51, 52], [66, 52], [66, 64], [51, 64]]], dtype=np.float32), 0.0)]

    def recognize(*_args: Any, **_options: Any) -> list[list[tuple[str, float]]]:
        """检测锁应已归还，识别与另一窗的正文和公式编号互斥。"""
        assert rec.locked() and not det.locked()
        return [[("3)", 0.99)]]

    context = Mock()
    context.ocr_model.text_detector.batch_predict.side_effect = detect
    context.ocr_model.ocr.side_effect = recognize
    original = _AnalyzeSpan(type="text", bbox=(0, 0, 100, 20), content="3)比多?")
    boxes = ((0.2, 0.0, 0.3, 0.2), (0.5, 0.0, 0.6, 0.2))
    with execution.basic_window_slot(_CUDA, threading.Event(), 1), Image.new("RGB", (100, 100)) as image:
        _locate_masked_images({"type": "text", "bbox": (0, 0, 1, 0.2)}, boxes, image, context, original)
    context.ocr_model.ocr.assert_called_once()
    assert not det.locked() and not rec.locked()


@pytest.mark.parametrize("backend", ["webgpu", "dml"])
def test_onnx_gpu_selected_despite_cpu_wrapper(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    """GPU 选型优先于 ONNX 模型包装器的 cpu 字符串。"""
    from mineru.model.runtime.webgpu import WebGPUDevice

    gpu = RuntimeDevice(OnnxSelection("gpu", WebGPUDevice(1, 2), backend=backend))
    monkeypatch.setattr(device_state, "cached_runtime_device", lambda: gpu)
    assert gpu.model_device == "cpu" and execution.basic_window_device() == gpu
    for decision in (
        RuntimeDevice(OnnxSelection()),
        RuntimeDevice(TorchDeviceSelection()),
        RuntimeDevice(TorchDeviceSelection("xpu")),
    ):
        monkeypatch.setattr(device_state, "cached_runtime_device", lambda: decision)
        assert execution.basic_window_device() is None


def test_dml_decoder_upload_and_webgpu_are_mutually_exclusive() -> None:
    """DML 持有 I/O 绑定锁时可重入上传，新 WebGPU Run 必须等待读回结束。"""
    from mineru.model.runtime.onnx import DirectMLSession, WebGPUSession

    started = threading.Event()
    called = threading.Event()
    decode = DirectMLSession(Mock())
    upload = DirectMLSession(Mock())
    web = WebGPUSession(SimpleNamespace(run=lambda *_args: called.set()))

    def web_run() -> None:
        """另一个工作线程尝试跨提供程序进入推理。"""
        started.set()
        web.run(None, {})

    with ThreadPoolExecutor(max_workers=1) as pool:
        with decode.locked_session(), upload.locked_session():
            worker = pool.submit(web_run)
            assert started.wait(5) and not called.wait(0.05)
        worker.result(timeout=5)
    assert called.is_set()


def test_local_model_stage_does_not_block_document_lifecycle() -> None:
    """独占推理阶段不阻塞其他文档登记与非终态释放，同时保持同线程重入和跨线程互斥。"""
    cleanup = Mock()
    acquired = threading.Event()
    released = threading.Event()
    second_stage_entered = threading.Event()

    def lifecycle() -> None:
        """其他文档在独占阶段期间仍可完成 acquire/release，不触发回收。"""
        execution.acquire_document("mps")
        acquired.set()
        execution.release_document("mps", cleanup)
        released.set()

    def competing_stage() -> None:
        """另一线程的独占阶段必须等待原持有者完全退出。"""
        with execution.local_model_stage("mps"):
            second_stage_entered.set()

    execution.acquire_document("mps")
    with ThreadPoolExecutor(max_workers=2) as pool:
        with execution.local_model_stage("mps"):
            with execution.local_model_stage("mps"):
                doc_future = pool.submit(lifecycle)
                assert acquired.wait(5) and released.wait(5)
                doc_future.result(timeout=5)
                stage_future = pool.submit(competing_stage)
                assert not second_stage_entered.wait(0.05)
            assert not second_stage_entered.wait(0.05)
        stage_future.result(timeout=5)
        assert second_stage_entered.is_set()
    cleanup.assert_not_called()
    execution.release_document("mps", cleanup)
    cleanup.assert_called_once_with("mps")


def test_release_document_cleanup_serializes_acquire_and_recovers_on_error() -> None:
    """终态回收释放状态锁并阻止新文档交错，即使清理抛错也能恢复可登记状态。"""
    cleanup_started = threading.Event()
    allow_cleanup_finish = threading.Event()
    acquired = threading.Event()

    def failing_cleanup(_device: str) -> None:
        cleanup_started.set()
        assert allow_cleanup_finish.wait(5)
        raise RuntimeError("cleanup boom")

    def next_doc() -> None:
        execution.acquire_document("mps")
        acquired.set()

    execution.acquire_document("mps")
    with ThreadPoolExecutor(max_workers=2) as pool:
        rel_future = pool.submit(execution.release_document, "mps", failing_cleanup)
        assert cleanup_started.wait(5)
        acq_future = pool.submit(next_doc)
        assert not acquired.wait(0.05)
        allow_cleanup_finish.set()
        with pytest.raises(RuntimeError, match="cleanup boom"):
            rel_future.result(timeout=5)
        acq_future.result(timeout=5)
        assert acquired.is_set()
    execution.release_document("mps", lambda _device: None)


def test_window_post_ocr_uses_rec_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Basic TXT 窗口后置 OCR 在双窗口并发下必须持有正文识别锁。"""
    import numpy as np

    from mineru.backend.analysis.pdf.text.content import _apply_window_post_ocr
    from mineru.backend.analysis.pdf.text.models import _AnalyzeLine, _AnalyzeSpan

    state = execution._device_execution("cuda:0")
    rec = threading.Lock()
    monkeypatch.setitem(state.models, "rec", rec)

    def recognize(*_args: Any, **_kwargs: Any) -> list[list[tuple[str, float]]]:
        assert rec.locked()
        return [[("ok", 0.99)]]

    context = Mock()
    context.ocr_model.ocr.side_effect = recognize
    span = _AnalyzeSpan(type="text", bbox=(0, 0, 40, 16), content="", image=np.zeros((16, 40, 3), dtype=np.uint8))
    page_lines = {0: [_AnalyzeLine(bbox=(0, 0, 40, 16), spans=[span])]}
    with execution.basic_window_slot(_CUDA, threading.Event(), 1):
        _apply_window_post_ocr(context, [page_lines])
    context.ocr_model.ocr.assert_called_once()
    assert span.content == "ok" and not rec.locked()


def test_formula_number_ocr_crops_before_bgr_and_uses_rec_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """公式编号识别跳过无编号页、先裁图再转通道，且仅在实际 OCR 阶段持有 rec 锁。"""
    import numpy as np

    from mineru.backend.analysis.pdf import formulas
    from mineru.types import RAW_FORMULA_NUMBER

    state = execution._device_execution("cuda:0")
    rec = threading.Lock()
    monkeypatch.setitem(state.models, "rec", rec)

    bgr_shapes: list[tuple[int, ...]] = []
    real_rgb_to_bgr = formulas.rgb_to_bgr

    def tracking_rgb_to_bgr(img: np.ndarray) -> np.ndarray:
        assert not rec.locked()
        bgr_shapes.append(img.shape)
        return real_rgb_to_bgr(img)

    monkeypatch.setattr(formulas, "rgb_to_bgr", tracking_rgb_to_bgr)

    received_crops: list[np.ndarray] = []

    def recognize(crops: list[np.ndarray], **_kwargs: Any) -> list[list[tuple[str, float]]]:
        assert rec.locked()
        received_crops.extend(crops)
        return [[("(1)", 0.99)]]

    context = Mock()
    context.ocr_model.ocr.side_effect = recognize

    empty_page = np.zeros((200, 150, 3), dtype=np.uint8)
    page_with_num = np.zeros((200, 150, 3), dtype=np.uint8)
    page_with_num[20:40, 90:120] = [10, 20, 30]
    block = {"type": RAW_FORMULA_NUMBER, "bbox": [0.6, 0.1, 0.8, 0.2]}

    with execution.basic_window_slot(_CUDA, threading.Event(), 1):
        formulas._apply_medium_formula_number_ocr(context, [[], [block]], [empty_page, page_with_num])

    assert bgr_shapes == [(20, 30, 3)]
    assert len(received_crops) == 1 and tuple(received_crops[0][0, 0]) == (30, 20, 10)
    assert block["content"] == "(1)" and not rec.locked()


def test_seal_ocr_skips_lock_when_empty_and_locks_when_present(monkeypatch: pytest.MonkeyPatch) -> None:
    """无印章时不申请 seal 锁也不触发模型懒加载，有印章时仅在推理期间持有 seal 锁。"""
    import numpy as np

    from mineru.backend.analysis.pdf.ocr import _apply_seal_ocr
    from mineru.types import BlockType

    state = execution._device_execution("cuda:0")
    seal_lock = threading.Lock()
    monkeypatch.setitem(state.models, "seal", seal_lock)

    class _NoSealContext:
        @property
        def seal_model(self) -> Any:
            raise AssertionError("seal_model should not be loaded when there are no seals")

    page = np.zeros((100, 100, 3), dtype=np.uint8)
    with execution.basic_window_slot(_CUDA, threading.Event(), 1):
        _apply_seal_ocr(_NoSealContext(), [[{"type": BlockType.TEXT, "bbox": [0.1, 0.1, 0.5, 0.2]}]], [page])
    assert not seal_lock.locked()

    def seal_ocr(_img: np.ndarray) -> list[list[tuple[Any, tuple[str, float]]]]:
        assert seal_lock.locked()
        return [[(None, ("SEAL", 0.99))]]

    context = Mock()
    context.seal_model.ocr.side_effect = seal_ocr
    seal_block = {"type": BlockType.IMAGE, "sub_type": "seal", "bbox": [0.1, 0.1, 0.4, 0.4]}
    with execution.basic_window_slot(_CUDA, threading.Event(), 1):
        _apply_seal_ocr(context, [[seal_block]], [page])
    assert seal_block["content"] == "SEAL" and not seal_lock.locked()


@pytest.mark.torch
def test_layout_mfr_det_hold_basic_model_lock_only_around_device_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    """Torch 版面、公式与检测在双窗口下只在设备前向和回读期间持锁，预处理和后处理均在锁外。"""
    import numpy as np

    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers", minversion="5.25.1")
    from PIL import Image

    from mineru.model._internal.pytorchocr.infer.predict_det import TextDetector
    from mineru.model.layout.pp_doclayout_v4 import PPDocLayoutV4LayoutModel
    from mineru.model.mfr.pp_formulanet.predict_formula import FormulaRecognizer

    state = execution._device_execution("cuda:0")
    layout_lock, formula_lock, det_lock = threading.Lock(), threading.Lock(), threading.Lock()
    monkeypatch.setitem(state.models, "layout", layout_lock)
    monkeypatch.setitem(state.models, "formula", formula_lock)
    monkeypatch.setitem(state.models, "det", det_lock)

    # 1. PPDocLayoutV4LayoutModel
    layout = object.__new__(PPDocLayoutV4LayoutModel)
    layout.device = "cpu"
    layout.use_paddlex_filter_boxes = False

    def fake_pre(_img: Any) -> tuple[Any, tuple[int, int]]:
        assert not layout_lock.locked()
        return torch.zeros((3, 8, 8)), (100, 100)

    def fake_forward(*, pixel_values: Any) -> Any:
        assert layout_lock.locked()
        batch = pixel_values.shape[0]
        return SimpleNamespace(
            logits=torch.full((batch, 1, 25), -10.0),
            pred_boxes=torch.zeros((batch, 1, 10)),
            relative_order_logits=torch.zeros((batch, 1, 1)),
            successor_order_logits=torch.zeros((batch, 1, 1)),
            warp_params=None,
        )

    def fake_build(prediction: dict[str, Any], image_size: tuple[int, int], **_kwargs: Any) -> Any:
        assert not layout_lock.locked()
        return SimpleNamespace(boxes=[], raw_prediction=prediction, warp_params=None)

    layout.model = fake_forward
    monkeypatch.setattr(layout, "_preprocess_single_image", fake_pre)
    monkeypatch.setattr(layout, "_build_page_prediction", fake_build)

    # 2. FormulaRecognizer
    mfr = object.__new__(FormulaRecognizer)
    mfr.device = torch.device("cpu")
    mfr.ocr_inference_dtype = torch.float32

    def fake_decode(*, imgs: list[np.ndarray]) -> list[np.ndarray]:
        assert not formula_lock.locked()
        return imgs

    def fake_to_batch(*, imgs: list[np.ndarray]) -> list[np.ndarray]:
        assert not formula_lock.locked()
        return [np.zeros((len(imgs), 1, 16, 16), dtype=np.float32)]

    mfr.pre_tfs = {
        "UniMERNetImgDecode": fake_decode,
        "UniMERNetTestTransform": fake_decode,
        "LatexImageFormat": fake_decode,
        "ToBatch": fake_to_batch,
    }

    def fake_mfr_net(batch_data: Any) -> Any:
        assert formula_lock.locked()
        return torch.zeros((batch_data.shape[0], 2), dtype=torch.int64)

    def fake_mfr_post(preds: np.ndarray) -> list[str]:
        assert not formula_lock.locked()
        return ["x" for _ in range(len(preds))]

    mfr.net = fake_mfr_net
    mfr.post_op = fake_mfr_post

    # 3. TextDetector
    det = object.__new__(TextDetector)
    det.device = "cpu"
    det.det_algorithm = "DB"
    det._to_inference_dtype = lambda tensor: tensor

    def fake_det_net(inp: Any) -> dict[str, Any]:
        assert det_lock.locked()
        return {"maps": torch.zeros((inp.shape[0], 1, 4, 4))}

    def fake_det_post(preds: dict[str, np.ndarray], *_args: Any) -> list[np.ndarray]:
        assert not det_lock.locked()
        return [np.zeros((0, 4, 2), dtype=np.float32) for _ in range(len(preds["maps"]))]

    det.net = fake_det_net
    monkeypatch.setattr(det, "_postprocess_det_batch", fake_det_post)

    with execution.basic_window_slot(_CUDA, threading.Event(), 1), Image.new("RGB", (100, 100)) as img:
        assert len(layout.batch_predict_with_geometry([img, img], batch_size=1)) == 2
        page_img = np.zeros((32, 32, 3), dtype=np.uint8)
        mfr_out = mfr.batch_predict(
            [[{"label": "inline_formula", "bbox": [0, 0, 16, 16]}, {"label": "inline_formula", "bbox": [1, 1, 17, 17]}]],
            [page_img],
            batch_size=1,
        )
        assert [item["latex"] for item in mfr_out[0]] == ["x", "x"]
        det_items = [(0, np.zeros((3, 4, 4), dtype=np.float32), np.array([4, 4, 1.0, 1.0]), (4, 4, 3))]
        det_out, _ = det._batch_process_preprocessed(det_items)
        assert len(det_out) == 1
    assert not layout_lock.locked() and not formula_lock.locked() and not det_lock.locked()


@pytest.mark.torch
def test_cold_lazy_mfr_model_init_holds_mps_lock_and_warm_batches_narrow_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """冷启动惰性加载 mfr_model 必须持有 MPS 执行锁，缓存命中后预处理与后处理保持在锁外。"""
    from functools import cached_property

    import numpy as np
    from PIL import Image

    torch = pytest.importorskip("torch")
    from mineru.backend.analysis.pdf.text import content as text_content
    from mineru.model.mfr.pp_formulanet.predict_formula import FormulaRecognizer

    state = execution._device_execution("mps")
    mps_lock = threading.Lock()
    monkeypatch.setitem(state.models, "mps", mps_lock)
    monkeypatch.setattr(text_content, "_fill_window_block_content_and_lines", lambda *_args, **_kwargs: [[]])

    init_locked: list[bool] = []
    pre_locked: list[bool] = []
    net_locked: list[bool] = []
    post_locked: list[bool] = []

    class _LazyMfrContext:
        @cached_property
        def mfr_model(self) -> FormulaRecognizer:
            init_locked.append(mps_lock.locked())
            model = object.__new__(FormulaRecognizer)
            model.device = torch.device("cpu")
            model.ocr_inference_dtype = torch.float32

            def fake_decode(*, imgs: list[np.ndarray]) -> list[np.ndarray]:
                pre_locked.append(mps_lock.locked())
                return imgs

            def fake_identity(*, imgs: list[np.ndarray]) -> list[np.ndarray]:
                return imgs

            def fake_to_batch(*, imgs: list[np.ndarray]) -> list[np.ndarray]:
                return [np.zeros((len(imgs), 1, 16, 16), dtype=np.float32)]

            model.pre_tfs = {
                "UniMERNetImgDecode": fake_decode,
                "UniMERNetTestTransform": fake_identity,
                "LatexImageFormat": fake_identity,
                "ToBatch": fake_to_batch,
            }

            def fake_net(batch_data: Any) -> Any:
                net_locked.append(mps_lock.locked())
                return torch.zeros((batch_data.shape[0], 2), dtype=torch.int64)

            def fake_post(preds: np.ndarray) -> list[str]:
                post_locked.append(mps_lock.locked())
                return ["x" for _ in range(len(preds))]

            model.net = fake_net
            model.post_op = fake_post
            return model

    context = _LazyMfrContext()
    layout_res = [[{"label": "inline_formula", "bbox": [0, 0, 16, 16]}]]
    with execution.basic_window_slot(_MPS, threading.Event(), 1), Image.new("RGB", (32, 32)) as pil_img:
        page_img = np.zeros((32, 32, 3), dtype=np.uint8)
        for _ in range(2):
            window._process_text_and_formulas(
                [{"img_pil": pil_img, "scale": 1.0}],
                [None],
                [[]],
                "txt",
                "medium",
                context,
                layout_res,
                np_images=[page_img],
            )

    assert init_locked == [True]
    assert pre_locked == [False, False]
    assert net_locked == [True, True]
    assert post_locked == [False, False]
    assert not mps_lock.locked()


@pytest.mark.parametrize("self_locking", [True, False])
def test_weak_ocr_recovery_respects_det_and_rec_mps_locks(monkeypatch: pytest.MonkeyPatch, self_locking: bool) -> None:
    """弱 OCR 复核在 MPS 双窗口下按检测器锁能力窄化 det 锁，并始终持 rec 锁识别。"""
    import numpy as np

    from mineru.backend.analysis.pdf import ocr_recovery
    from mineru.model.layout.pp_doclayout_v4_base import PP_DOCLAYOUT_V4_LABEL_TO_ID

    state = execution._device_execution("mps")
    mps_lock = threading.Lock()
    monkeypatch.setitem(state.models, "mps", mps_lock)

    det_entry_locked: list[bool] = []
    det_forward_locked: list[bool] = []
    rec_locked: list[bool] = []

    def _box_points() -> np.ndarray:
        return np.array([[[22, 22], [44, 22], [44, 34], [22, 34]]], dtype=np.float32)

    class _SelfLockingDetector:
        _manages_basic_lock = True

        def batch_predict(self, crops: list[np.ndarray], _batch_size: int, **_kwargs: Any) -> list[tuple[np.ndarray, float]]:
            det_entry_locked.append(mps_lock.locked())
            with execution.basic_model_lock("det"):
                det_forward_locked.append(mps_lock.locked())
            return [(_box_points(), 0.0) for _ in crops]

    class _ExternalLockDetector:
        def batch_predict(self, crops: list[np.ndarray], _batch_size: int, **_kwargs: Any) -> list[tuple[np.ndarray, float]]:
            det_entry_locked.append(mps_lock.locked())
            det_forward_locked.append(mps_lock.locked())
            return [(_box_points(), 0.0) for _ in crops]

    def recognize(lines: list[np.ndarray], **_kwargs: Any) -> list[list[tuple[str, float]]]:
        rec_locked.append(mps_lock.locked())
        return [[("AB", 0.95) for _ in lines]]

    detector = _SelfLockingDetector() if self_locking else _ExternalLockDetector()
    context = SimpleNamespace(ocr_model=SimpleNamespace(text_detector=detector, ocr=recognize))
    quad = np.array([[[10.0, 10.0], [60.0, 10.0], [60.0, 40.0], [10.0, 40.0]]], dtype=np.float32)
    raw = {
        "candidate_labels": np.array([PP_DOCLAYOUT_V4_LABEL_TO_ID["text"]], dtype=np.int64),
        "candidate_scores": np.array([0.3], dtype=np.float32),
        "candidate_quads": quad,
    }
    pages: list[list[dict[str, Any]]] = [[]]
    image = np.full((100, 100, 3), 255, dtype=np.uint8)

    with execution.basic_window_slot(_MPS, threading.Event(), 1):
        ocr_recovery.recover_weak_ocr_text_blocks(pages, [raw], [image], context)

    assert det_entry_locked == [not self_locking]
    assert det_forward_locked == [True]
    assert rec_locked == [True]
    assert len(pages[0]) == 1 and pages[0][0]["label"] == "text"
    assert not mps_lock.locked()


def test_mixed_orientation_block_crops_holds_mps_rec_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """直角旋转页码回取仅在 OCR 识别阶段持有 MPS rec 锁，并释放候选引用。"""
    import numpy as np

    from mineru.backend.analysis.pdf.block_crops import BlockCrop, MixedOrientationCandidate

    state = execution._device_execution("mps")
    mps_lock = threading.Lock()
    monkeypatch.setitem(state.models, "mps", mps_lock)

    rec_locked: list[bool] = []

    def recognize(_batch: list[np.ndarray], **_kwargs: Any) -> list[list[tuple[str, float]]]:
        rec_locked.append(mps_lock.locked())
        return [[("?", 0.2), ("12", 0.98)]]

    plan = BlockCrop(np.eye(3, dtype=np.float64), (20, 10), np.full((10, 20, 3), 255, dtype=np.uint8))
    candidates = [MixedOrientationCandidate(0, (0, 0, 10, 20), np.full((20, 10, 3), 255, dtype=np.uint8), plan)]
    images_list: list[dict[str, Any]] = [{}]
    context = SimpleNamespace(ocr_model=SimpleNamespace(ocr=recognize))

    with execution.basic_window_slot(_MPS, threading.Event(), 1):
        window._apply_mixed_orientation_block_crops(candidates, images_list, context)

    assert rec_locked == [True]
    assert candidates == []
    assert images_list[0]["block_crops"][(0, 0, 10, 20)] is plan
    assert not mps_lock.locked()
