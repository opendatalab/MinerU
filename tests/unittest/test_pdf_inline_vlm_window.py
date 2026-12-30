"""验证真实窗口编排的最终表格归属、模型锁和切片生命周期。"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from mineru.backend.analysis.pdf import ocr, window


@pytest.mark.parametrize("effort", ["high", "xhigh"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
def test_window_inline_inference_runs_outside_local_lock(
    monkeypatch: pytest.MonkeyPatch, effort: str, is_async: bool, fallback: bool
) -> None:
    """同步与异步入口在最终版面过滤后识别，仅失败片段在本地模型锁内回退。"""
    locked = []
    observed_crops = []
    observed_results = []
    layouts = [[{"label": "inline_formula", "bbox": box} for box in [[50, 50, 60, 60], [10, 10, 15, 15], [20, 10, 25, 15]]]]
    # 本地 table 故意覆盖外侧公式，实际归属必须由最终 VLM 表格决定。
    layouts[0].append({"label": "table", "bbox": [0, 0, 30, 30]})
    final_blocks = [[{"type": "text", "bbox": [0, 0, 0.3, 0.3]}, {"type": "table", "bbox": [0.4, 0.4, 0.8, 0.8]}]]

    @contextmanager
    def stage(_device: str) -> Iterator[None]:
        """显式观察本地模型锁，不依赖线程重入锁的实现细节。"""
        assert not locked
        locked.append(True)
        try:
            yield
        finally:
            locked.pop()

    def prepare(*args: Any, **kwargs: Any) -> window._WindowInputs:
        """只替代渲染与 layout，继续使用真实窗口转换、推理和资源关闭。"""
        assert locked
        picture = Image.new("RGB", (100, 100))
        return window._WindowInputs(
            window._ProcessingWindow(0, 1, 0, 0),
            [{"img_pil": picture, "scale": 1}],
            [object()],
            [picture],
            [np.asarray(picture).copy()],
            deepcopy(layouts),
            [[]],
            [[]],
            [[]],
            None,
        )

    def main_infer(**kwargs: Any) -> list[list[dict[str, Any]]]:
        """主 VLM 也必须在本地模型锁之外执行。"""
        assert not locked
        return deepcopy(final_blocks)

    def inline_infer(images: list[Image.Image]) -> list[str | None]:
        """最终表格内公式不得进入 VLM，并保存切片引用核对关闭时机。"""
        assert not locked
        assert len(images) == 2
        observed_crops.extend(images)
        assert all(image.getpixel((0, 0)) == (0, 0, 0) for image in images)
        return ["α", None if fallback else r"\(x\) . (D)"]

    async def async_main(**kwargs: Any) -> list[list[dict[str, Any]]]:
        """异步主推理复用同一版面及锁断言。"""
        return main_infer(**kwargs)

    async def async_inline(images: list[Image.Image]) -> list[str | None]:
        """让真实异步窗口经过一次等待，再验证图片仍可读取。"""
        await asyncio.sleep(0)
        return inline_infer(images)

    def mfr_predict(inputs: list[list[dict[str, Any]]], *args: Any, **kwargs: Any) -> list[list[dict[str, Any]]]:
        """回退必须持有本地模型锁，且只接收第二个表外切片。"""
        assert locked
        assert [item["bbox"] for item in inputs[0]] == [[20, 10, 25, 15]]
        return [[{**item, "latex": "x"} for item in inputs[0]]]

    def fill(*args: Any, **kwargs: Any) -> list[list[dict[str, Any]]]:
        """正文阶段观察按原顺序合并后的 VLM 与 MFR 结果。"""
        assert locked
        observed_results.extend(kwargs["recognized_inline_formulas"][0])
        return args[2]

    model = SimpleNamespace(device="cpu")
    if fallback:
        model.mfr_model = SimpleNamespace(batch_predict=mfr_predict)
    predictor = SimpleNamespace(
        batch_extract_with_layout=main_infer,
        batch_two_step_extract=main_infer,
        aio_batch_extract_with_layout=async_main,
        aio_batch_two_step_extract=async_main,
        batch_recognize_text=inline_infer,
        aio_batch_recognize_text=async_inline,
    )
    monkeypatch.setattr(window, "local_model_stage", stage)
    monkeypatch.setattr(window, "_prepare_pdf_window", prepare)
    monkeypatch.setattr(window, "_process_text_and_formulas", fill)
    monkeypatch.setattr(window, "_attach_visual_block_images", MagicMock())
    monkeypatch.setattr(window, "_supplement_missing_image_block_containers", MagicMock())
    monkeypatch.setattr(window, "get_document_render_session", lambda document: None)
    monkeypatch.setattr(ocr, "_apply_seal_ocr", MagicMock())
    options = {
        "effort": effort,
        "parse_mode": "txt",
        "image_analysis": False,
        "hybrid_model": model,
        "vlm_predictor": predictor,
    }
    if is_async:
        result = asyncio.run(window.aio_process_pdf_windows(b"", SimpleNamespace(page_count=1), **options))
    else:
        result = window._process_pdf_window(
            b"", SimpleNamespace(page_count=1), window._ProcessingWindow(0, 1, 0, 0), page_count=1, **options
        )
    assert len(result) == 1
    assert observed_results[0]["content"] == "α"
    assert observed_results[1].get("latex") == ("x" if fallback else "")
    assert [item["bbox"] for item in observed_results] == [[10, 10, 15, 15], [20, 10, 25, 15]]
    for image in observed_crops:
        with pytest.raises(ValueError, match="closed image"):
            image.getpixel((0, 0))


def test_predictor_concurrency_capability_flags() -> None:
    """验证各 VLM 运行时的并发能力声明：多槽位放开，串行锁与单并发保持关闭。"""
    from mineru.model.vlm.async_runtime import AsyncVlmPredictor
    from mineru.model.vlm.handles import RuntimeHandle

    llama_handle = RuntimeHandle(SimpleNamespace(), backend="llama-cpp-engine")
    mlx_handle = RuntimeHandle(SimpleNamespace(), backend="mlx-engine")
    transformers_handle = RuntimeHandle(SimpleNamespace(), backend="transformers")
    assert llama_handle.supports_concurrent_requests is True
    assert mlx_handle.supports_concurrent_requests is False
    assert transformers_handle.supports_concurrent_requests is False

    async def noop_aclose() -> None:
        return None

    async_multi = AsyncVlmPredictor(
        lambda: RuntimeHandle(SimpleNamespace(aclose=noop_aclose), backend="http-client"),
        backend="http-client",
        max_concurrency=4,
    )
    async_single = AsyncVlmPredictor(
        lambda: RuntimeHandle(SimpleNamespace(aclose=noop_aclose), backend="http-client"),
        backend="http-client",
        max_concurrency=1,
    )
    try:
        async_multi.wait_ready()
        async_single.wait_ready()
        assert async_multi.supports_concurrent_requests is True
        assert async_single.supports_concurrent_requests is False
    finally:
        async_multi.shutdown()
        async_single.shutdown()


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("fallback", [False, True])
def test_standard_overlapped_vlm_tables_first_and_parity(
    monkeypatch: pytest.MonkeyPatch, is_async: bool, fallback: bool
) -> None:
    """多槽位 Standard TXT 同时推进主抽取与行内识别，按表格面积降序送入并还原原页序。"""
    import threading

    monkeypatch.setattr(window, "_TABLES_FIRST_HEADSTART_SECONDS", 0.0)
    locked: list[bool] = []
    main_entered = threading.Event()
    inline_entered = threading.Event()
    observed_page_colors: list[tuple[int, int, int]] = []
    observed_inline_results: list[list[dict[str, Any]]] = []
    observed_crops: list[Image.Image] = []

    # 3 页：页 0 无表、页 1 小表(0.2x0.2=0.04)、页 2 大表(0.6x0.5=0.30)，预期调用顺序 [2, 1, 0]。
    page_colors = [(10, 0, 0), (20, 0, 0), (30, 0, 0)]
    layouts = [
        [{"label": "inline_formula", "bbox": [10, 10, 20, 20]}],
        [{"label": "inline_formula", "bbox": [10, 10, 20, 20]}, {"label": "table", "bbox": [50, 50, 70, 70]}],
        [{"label": "inline_formula", "bbox": [10, 10, 20, 20]}, {"label": "table", "bbox": [10, 10, 70, 60]}],
    ]
    vl_blocks = [
        [{"type": "equation", "bbox": [0.1, 0.4, 0.5, 0.5]}],
        [{"type": "table", "bbox": [0.5, 0.5, 0.7, 0.7]}],
        [{"type": "table", "bbox": [0.1, 0.1, 0.7, 0.6]}],
    ]

    @contextmanager
    def stage(_device: str) -> Iterator[None]:
        assert not locked
        locked.append(True)
        try:
            yield
        finally:
            locked.pop()

    def prepare(*args: Any, **kwargs: Any) -> window._WindowInputs:
        pictures = [Image.new("RGB", (100, 100), color) for color in page_colors]
        return window._WindowInputs(
            window._ProcessingWindow(0, 1, 0, 2),
            [{"img_pil": pic, "scale": 1} for pic in pictures],
            [object() for _ in pictures],
            pictures,
            [np.asarray(pic).copy() for pic in pictures],
            deepcopy(layouts),
            deepcopy(vl_blocks),
            deepcopy(vl_blocks),
            [[], [], []],
            None,
        )

    def main_infer(
        *, images: list[Image.Image], blocks_list: list[list[dict[str, Any]]], **kwargs: Any
    ) -> list[list[dict[str, Any]]]:
        assert not locked
        observed_page_colors.extend(img.getpixel((0, 0)) for img in images)
        main_entered.set()
        assert inline_entered.wait(2.0), "inline recognition did not overlap concurrently with main extraction"
        return [deepcopy(blocks) for blocks in blocks_list]

    def inline_infer(images: list[Image.Image]) -> list[str | None]:
        assert not locked
        # 页 2 的公式在表格 [0.1,0.1,0.7,0.6] 内，因此只应识别页 0 和页 1 的 2 个表外公式。
        assert len(images) == 2
        observed_crops.extend(images)
        inline_entered.set()
        assert main_entered.wait(2.0), "main extraction did not overlap concurrently with inline recognition"
        return ["α", None if fallback else r"\(\beta\)"]

    async def async_main(**kwargs: Any) -> list[list[dict[str, Any]]]:
        return await asyncio.to_thread(main_infer, **kwargs)

    async def async_inline(images: list[Image.Image]) -> list[str | None]:
        return await asyncio.to_thread(inline_infer, images)

    def mfr_predict(inputs: list[list[dict[str, Any]]], *args: Any, **kwargs: Any) -> list[list[dict[str, Any]]]:
        assert locked
        return [[{**item, "latex": "beta"} for item in page] for page in inputs]

    def fill(*args: Any, **kwargs: Any) -> list[list[dict[str, Any]]]:
        assert locked
        observed_inline_results.extend(kwargs["recognized_inline_formulas"])
        return args[2]

    model = SimpleNamespace(device="cpu")
    if fallback:
        model.mfr_model = SimpleNamespace(batch_predict=mfr_predict)
    predictor = SimpleNamespace(
        supports_concurrent_requests=True,
        batch_extract_with_layout=main_infer,
        aio_batch_extract_with_layout=async_main,
        batch_recognize_text=inline_infer,
        aio_batch_recognize_text=async_inline,
    )
    monkeypatch.setattr(window, "local_model_stage", stage)
    monkeypatch.setattr(window, "_prepare_pdf_window", prepare)
    monkeypatch.setattr(window, "_process_text_and_formulas", fill)
    monkeypatch.setattr(window, "_attach_visual_block_images", MagicMock())
    monkeypatch.setattr(window, "get_document_render_session", lambda document: None)
    monkeypatch.setattr(ocr, "_apply_seal_ocr", MagicMock())

    options = {
        "effort": "high",
        "parse_mode": "txt",
        "image_analysis": False,
        "hybrid_model": model,
        "vlm_predictor": predictor,
    }
    if is_async:
        result = asyncio.run(window.aio_process_pdf_windows(b"", SimpleNamespace(page_count=3), **options))
    else:
        result = window._process_pdf_window(
            b"", SimpleNamespace(page_count=3), window._ProcessingWindow(0, 1, 0, 2), page_count=3, **options
        )
    # 送入顺序按大表 -> 小表 -> 无表，结果按原始页序 [0, 1, 2] 回填。
    assert observed_page_colors == [(30, 0, 0), (20, 0, 0), (10, 0, 0)]
    assert [page[0]["type"] for page in result] == ["equation", "table", "table"]
    assert observed_inline_results[0][0]["content"] == "α"
    if fallback:
        assert observed_inline_results[1][0]["latex"] == "beta"
    else:
        assert observed_inline_results[1][0]["content"] == r"\(\beta\)"
    assert observed_inline_results[2] == []
    for crop in observed_crops:
        with pytest.raises(ValueError, match="closed image"):
            crop.getpixel((0, 0))


@pytest.mark.parametrize("is_async", [False, True])
def test_overlapped_vlm_reconciles_when_final_tables_differ(
    monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    """若主 VLM 返回的表格框与预估不一致，防御性丢弃预识别切片并按最终版面重做。"""
    monkeypatch.setattr(window, "_TABLES_FIRST_HEADSTART_SECONDS", 0.0)
    inline_calls: list[int] = []
    observed_results: list[dict[str, Any]] = []
    layouts = [[{"label": "inline_formula", "bbox": [50, 50, 60, 60]}, {"label": "inline_formula", "bbox": [10, 10, 15, 15]}]]

    @contextmanager
    def stage(_device: str) -> Iterator[None]:
        yield

    def prepare(*args: Any, **kwargs: Any) -> window._WindowInputs:
        picture = Image.new("RGB", (100, 100))
        return window._WindowInputs(
            window._ProcessingWindow(0, 1, 0, 0),
            [{"img_pil": picture, "scale": 1}],
            [object()],
            [picture],
            [np.asarray(picture).copy()],
            deepcopy(layouts),
            [[]],
            [[]],
            [[]],
            None,
        )

    def main_infer(**kwargs: Any) -> list[list[dict[str, Any]]]:
        return [[{"type": "table", "bbox": [0.4, 0.4, 0.8, 0.8]}]]

    def inline_infer(images: list[Image.Image]) -> list[str]:
        inline_calls.append(len(images))
        return [f"v{i}" for i in range(len(images))]

    async def async_main(**kwargs: Any) -> list[list[dict[str, Any]]]:
        return main_infer(**kwargs)

    async def async_inline(images: list[Image.Image]) -> list[str]:
        return inline_infer(images)

    def fill(*args: Any, **kwargs: Any) -> list[list[dict[str, Any]]]:
        observed_results.extend(kwargs["recognized_inline_formulas"][0])
        return args[2]

    predictor = SimpleNamespace(
        supports_concurrent_requests=True,
        batch_extract_with_layout=main_infer,
        aio_batch_extract_with_layout=async_main,
        batch_recognize_text=inline_infer,
        aio_batch_recognize_text=async_inline,
    )
    monkeypatch.setattr(window, "local_model_stage", stage)
    monkeypatch.setattr(window, "_prepare_pdf_window", prepare)
    monkeypatch.setattr(window, "_process_text_and_formulas", fill)
    monkeypatch.setattr(window, "_attach_visual_block_images", MagicMock())
    monkeypatch.setattr(window, "get_document_render_session", lambda document: None)
    monkeypatch.setattr(ocr, "_apply_seal_ocr", MagicMock())

    options = {
        "effort": "high",
        "parse_mode": "txt",
        "image_analysis": False,
        "hybrid_model": SimpleNamespace(device="cpu"),
        "vlm_predictor": predictor,
    }
    if is_async:
        asyncio.run(window.aio_process_pdf_windows(b"", SimpleNamespace(page_count=1), **options))
    else:
        window._process_pdf_window(
            b"", SimpleNamespace(page_count=1), window._ProcessingWindow(0, 1, 0, 0), page_count=1, **options
        )
    # 首次预识别按空表看到 2 个切片，核验不一致后按最终表只识别 1 个表外切片。
    assert inline_calls == [2, 1]
    assert [item["bbox"] for item in observed_results] == [[10, 10, 15, 15]]
    assert observed_results[0]["content"] == "v0"


@pytest.mark.parametrize("is_async", [False, True])
def test_overlapped_vlm_drains_in_flight_work_before_closing_images(
    monkeypatch: pytest.MonkeyPatch, is_async: bool
) -> None:
    """并发推理失败或取消时必须排空对端任务，再关闭页面与切片 PIL 图片，并优先传播致命引擎故障。"""
    import threading
    from mineru.model.vlm.errors import EngineDeadError

    monkeypatch.setattr(window, "_TABLES_FIRST_HEADSTART_SECONDS", 0.0)
    main_started = threading.Event()
    main_finished = threading.Event()
    main_saw_open_image = False

    @contextmanager
    def stage(_device: str) -> Iterator[None]:
        yield

    def prepare(*args: Any, **kwargs: Any) -> window._WindowInputs:
        picture = Image.new("RGB", (64, 64), (5, 6, 7))
        return window._WindowInputs(
            window._ProcessingWindow(0, 1, 0, 0),
            [{"img_pil": picture, "scale": 1}],
            [object()],
            [picture],
            [np.asarray(picture).copy()],
            [[{"label": "inline_formula", "bbox": [10, 10, 20, 20]}]],
            [[]],
            [[]],
            [[]],
            None,
        )

    def main_infer(*, images: list[Image.Image], **kwargs: Any) -> list[list[dict[str, Any]]]:
        nonlocal main_saw_open_image
        main_started.set()
        threading.Event().wait(0.05)
        main_saw_open_image = images[0].getpixel((0, 0)) == (5, 6, 7)
        main_finished.set()
        raise EngineDeadError("engine crashed")

    def inline_infer(images: list[Image.Image]) -> list[str]:
        assert main_started.wait(2.0)
        raise ValueError("non-fatal inline failure")

    async def async_main(**kwargs: Any) -> list[list[dict[str, Any]]]:
        """对齐生产异步引擎契约：取消时先排空在途线程，且致命引擎死亡优先上报。"""
        work = asyncio.create_task(asyncio.to_thread(main_infer, **kwargs))
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            await asyncio.wait((work,))
            return work.result()

    async def async_inline(images: list[Image.Image]) -> list[str]:
        return await asyncio.to_thread(inline_infer, images)

    predictor = SimpleNamespace(
        supports_concurrent_requests=True,
        batch_extract_with_layout=main_infer,
        aio_batch_extract_with_layout=async_main,
        batch_recognize_text=inline_infer,
        aio_batch_recognize_text=async_inline,
    )
    monkeypatch.setattr(window, "local_model_stage", stage)
    monkeypatch.setattr(window, "_prepare_pdf_window", prepare)
    monkeypatch.setattr(window, "get_document_render_session", lambda document: None)

    options = {
        "effort": "high",
        "parse_mode": "txt",
        "image_analysis": False,
        "hybrid_model": SimpleNamespace(device="cpu"),
        "vlm_predictor": predictor,
    }
    with pytest.raises(EngineDeadError, match="engine crashed"):
        if is_async:
            asyncio.run(window.aio_process_pdf_windows(b"", SimpleNamespace(page_count=1), **options))
        else:
            window._process_pdf_window(
                b"", SimpleNamespace(page_count=1), window._ProcessingWindow(0, 1, 0, 0), page_count=1, **options
            )
    assert main_finished.is_set()
    assert main_saw_open_image is True


def test_overlapped_async_repeated_cancellation_drains_both_tasks(monkeypatch: pytest.MonkeyPatch) -> None:
    """异步并发阶段遭遇重复取消时，必须等待主推理和行内推理都清理完毕再关闭页面与切片。"""
    monkeypatch.setattr(window, "_TABLES_FIRST_HEADSTART_SECONDS", 0.0)
    both_entered = asyncio.Event()
    entered_count = 0
    cleanup_flags = {"main": False, "inline": False}

    @contextmanager
    def stage(_device: str) -> Iterator[None]:
        yield

    def prepare(*args: Any, **kwargs: Any) -> window._WindowInputs:
        picture = Image.new("RGB", (64, 64), (1, 2, 3))
        return window._WindowInputs(
            window._ProcessingWindow(0, 1, 0, 0),
            [{"img_pil": picture, "scale": 1}],
            [object()],
            [picture],
            [np.asarray(picture).copy()],
            [[{"label": "inline_formula", "bbox": [10, 10, 20, 20]}]],
            [[]],
            [[]],
            [[]],
            None,
        )

    async def async_main(*, images: list[Image.Image], **kwargs: Any) -> list[list[dict[str, Any]]]:
        nonlocal entered_count
        entered_count += 1
        if entered_count == 2:
            both_entered.set()
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.03)
            assert images[0].getpixel((0, 0)) == (1, 2, 3)
            cleanup_flags["main"] = True
        return [[]]

    async def async_inline(images: list[Image.Image]) -> list[str]:
        nonlocal entered_count
        entered_count += 1
        if entered_count == 2:
            both_entered.set()
        try:
            await asyncio.sleep(60)
        finally:
            await asyncio.sleep(0.03)
            assert images[0].getpixel((0, 0)) == (1, 2, 3)
            cleanup_flags["inline"] = True
        return ["x"]

    predictor = SimpleNamespace(
        supports_concurrent_requests=True,
        aio_batch_extract_with_layout=async_main,
        aio_batch_recognize_text=async_inline,
    )
    monkeypatch.setattr(window, "local_model_stage", stage)
    monkeypatch.setattr(window, "_prepare_pdf_window", prepare)
    monkeypatch.setattr(window, "get_document_render_session", lambda document: None)

    async def run() -> None:
        task = asyncio.create_task(
            window.aio_process_pdf_windows(
                b"",
                SimpleNamespace(page_count=1),
                effort="high",
                parse_mode="txt",
                image_analysis=False,
                hybrid_model=SimpleNamespace(device="cpu"),
                vlm_predictor=predictor,
            )
        )
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        task.cancel()
        await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert cleanup_flags == {"main": True, "inline": True}


def test_tables_first_reordering_preserves_table_seal_masks_alignment(monkeypatch: pytest.MonkeyPatch) -> None:
    """表格页提前重排后，table_seal_masks 仍作用于原页对应的副本图像。"""
    p0 = Image.new("RGB", (40, 40), (10, 10, 10))
    p1 = Image.new("RGB", (40, 40), (20, 20, 20))
    state = window._WindowInputs(
        window._ProcessingWindow(0, 1, 0, 1),
        [{"img_pil": p0, "scale": 1}, {"img_pil": p1, "scale": 1}],
        [object(), object()],
        [p0, p1],
        [np.asarray(p0).copy(), np.asarray(p1).copy()],
        [[], []],
        [[], [{"type": "table", "bbox": [0.0, 0.0, 0.5, 0.5]}]],
        [[], [{"type": "table", "bbox": [0.0, 0.0, 0.5, 0.5]}]],
        [[{"type": "seal"}], []],
        None,
    )

    def fake_masks(blocks: list[dict[str, Any]], np_img: np.ndarray) -> dict[tuple[int, int, int, int], np.ndarray]:
        # 只对页 0（像素 10）返回左上角白色遮罩。
        assert int(np_img[0, 0, 0]) == 10
        return {(0, 0, 10, 10): np.full((10, 10), 255, dtype=np.uint8)}

    monkeypatch.setattr(window, "table_seal_masks", fake_masks)
    masked_copy: Image.Image | None = None
    try:
        # 非并发后端默认保留原始页序。
        for indices, use_local, _options in window._inference_batches(state, "high", "txt", False):
            assert indices == [0, 1]
            assert use_local is True
        seen = 0
        for indices, use_local, options in window._inference_batches(state, "high", "txt", False, tables_first=True):
            seen += 1
            # 页 1 含表格应排在 offset=0，页 0 在 offset=1 且左上角被遮罩成白色、原页保持不变。
            assert indices == [1, 0]
            assert use_local is True
            assert options["images"][0].getpixel((0, 0)) == (20, 20, 20)
            assert options["images"][1].getpixel((0, 0)) == (255, 255, 255)
            assert p0.getpixel((0, 0)) == (10, 10, 10)
            masked_copy = options["images"][1]
        assert seen == 1
        assert masked_copy is not None
        with pytest.raises(ValueError, match="closed image"):
            masked_copy.getpixel((0, 0))
    finally:
        state.close()


def test_vlm_concurrent_flag_rejects_magic_mock_and_non_bool() -> None:
    """MagicMock 等非显式 True 替身不得被误判为多槽位并发 VLM 后端。"""
    assert window._vlm_supports_concurrent_requests(None) is False
    assert window._vlm_supports_concurrent_requests(MagicMock()) is False
    assert window._vlm_supports_concurrent_requests(SimpleNamespace()) is False
    assert window._vlm_supports_concurrent_requests(SimpleNamespace(supports_concurrent_requests=False)) is False
    assert window._vlm_supports_concurrent_requests(SimpleNamespace(supports_concurrent_requests=True)) is True


def test_table_bboxes_match_rejects_malformed_coordinates() -> None:
    """异常非数值或残缺表格框应返回 False 触发重算，而非抛出转换异常。"""
    valid = [[{"type": "table", "bbox": [0.1, 0.2, 0.5, 0.6]}]]
    non_numeric = [[{"type": "table", "bbox": ["bad", 0.2, 0.5, 0.6]}]]
    short_box = [[{"type": "table", "bbox": [0.1, 0.2]}]]
    assert window._table_bboxes_match(valid, valid) is True
    assert window._table_bboxes_match(valid, non_numeric) is False
    assert window._table_bboxes_match(valid, short_box) is False


def test_overlapped_async_cancel_during_inline_prepare_closes_crops(monkeypatch: pytest.MonkeyPatch) -> None:
    """异步预裁切片阶段被取消时仍应交接所有权并关闭已创建的切片图片。"""
    import threading
    from mineru.backend.analysis.pdf import inline_recognition

    started = threading.Event()
    release = threading.Event()
    created_crops: list[Image.Image] = []
    real_prepare = inline_recognition.prepare_inline_recognition

    def blocking_prepare(*args: Any, **kwargs: Any) -> Any:
        started.set()
        release.wait(2.0)
        batch = real_prepare(*args, **kwargs)
        created_crops.extend(batch.images)
        return batch

    @contextmanager
    def stage(_device: str) -> Iterator[None]:
        yield

    def prepare(*args: Any, **kwargs: Any) -> window._WindowInputs:
        picture = Image.new("RGB", (64, 64), (7, 8, 9))
        return window._WindowInputs(
            window._ProcessingWindow(0, 1, 0, 0),
            [{"img_pil": picture, "scale": 1}],
            [object()],
            [picture],
            [np.asarray(picture).copy()],
            [[{"label": "inline_formula", "bbox": [10, 10, 20, 20]}]],
            [[]],
            [[]],
            [[]],
            None,
        )

    predictor = SimpleNamespace(
        supports_concurrent_requests=True,
        aio_batch_extract_with_layout=MagicMock(),
        aio_batch_recognize_text=MagicMock(),
    )
    monkeypatch.setattr(inline_recognition, "prepare_inline_recognition", blocking_prepare)
    monkeypatch.setattr(window, "local_model_stage", stage)
    monkeypatch.setattr(window, "_prepare_pdf_window", prepare)
    monkeypatch.setattr(window, "get_document_render_session", lambda document: None)

    async def run() -> None:
        task = asyncio.create_task(
            window.aio_process_pdf_windows(
                b"",
                SimpleNamespace(page_count=1),
                effort="high",
                parse_mode="txt",
                image_analysis=False,
                hybrid_model=SimpleNamespace(device="cpu"),
                vlm_predictor=predictor,
            )
        )
        while not started.is_set():
            await asyncio.sleep(0.005)
        task.cancel()
        await asyncio.sleep(0.005)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert len(created_crops) == 1
    with pytest.raises(ValueError, match="closed image"):
        created_crops[0].getpixel((0, 0))
