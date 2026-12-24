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


@pytest.mark.parametrize(("effort", "mode"), [("flash", "ocr"), ("high", "ocr"), ("xhigh", "ocr"), ("medium", "txt")])
def test_only_basic_ocr(monkeypatch: pytest.MonkeyPatch, effort: str, mode: str) -> None:
    """其他档位和 Basic 原生文本不检查双窗口，也不创建线程池。"""
    monkeypatch.setattr(window, "basic_window_device", Mock(side_effect=AssertionError))
    monkeypatch.setattr(window, "_process_pdf_window", Mock(return_value=[[]]))
    assert _parse(65, effort=effort, parse_mode=mode) == [[], []]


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
