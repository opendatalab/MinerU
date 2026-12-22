"""宽幅单图的正文像素选择、推理分工与生命周期。"""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from docvortex.document import image_pagination
from docvortex.document.pdf import PDFDocument
from PIL import Image, ImageDraw

from mineru.backend.analysis.pdf import wide_text, window


def _wide_pdf() -> bytes:
    """生成带可定位色块的单图 PDF，避免外部模型和样本依赖。"""
    with Image.new("RGB", (1200, 500), "white") as image, BytesIO() as data:
        ImageDraw.Draw(image).rectangle((120, 50, 359, 149), fill="navy")
        image.save(data, format="PNG")
        return image_pagination.prepare_image_pdf(
            data.getvalue(), pagination=image_pagination.ImagePaginationOptions()
        ).pdf_bytes


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("failed", [False, True])
@pytest.mark.skipif(not hasattr(image_pagination, "read_single_image_rgb"), reason="requires DocVortex source pixels")
def test_wide_text_inference(monkeypatch: pytest.MonkeyPatch, asynchronous: bool, failed: bool) -> None:
    """真实窗口只预识别正文，批次失败不部分写回，同步和异步路径均关闭切片。"""
    pdf = _wide_pdf()
    render = Image.new("RGB", (600, 250), "white")
    layout = [
        {"label": "text", "bbox": [60, 25, 180, 75]},
        {"label": "doc_title", "bbox": [20, 5, 150, 20]},
        {"label": "text", "bbox": [300, 50, 480, 90]},
    ]
    monkeypatch.setattr(window, "get_document_render_session", Mock(return_value=None))
    monkeypatch.setattr(window, "local_model_stage", Mock(side_effect=nullcontext))
    monkeypatch.setattr(window, "basic_model_lock", Mock(side_effect=nullcontext))
    monkeypatch.setattr(window, "load_images_from_pdf_bytes_range", Mock(return_value=[{"img_pil": render, "scale": 1}]))
    monkeypatch.setattr(window, "_predict_window_layout_and_rectify", Mock(return_value=[layout]))
    monkeypatch.setattr(window, "_finish_pdf_window", Mock(return_value=[[]]))
    crops = []

    def recognize(images: list[Image.Image]) -> list[str | Exception]:
        """通过实际颜色和尺寸区分源图重取与放大预览。"""
        crops.extend(images)
        assert [im.size for im in images] == [(240, 100), (360, 80)]
        assert images[0].getpixel((5, 5)) == (0, 0, 128)
        return ["first", ValueError("bad crop") if failed else "second"]

    def extract(*, images: list, blocks_list: list, image_analysis: bool, not_extract_list: list | None = None) -> list:
        """页面仍用原始版面，只有完整回填的正文被跳过。"""
        assert images == [render] and not image_analysis
        assert not_extract_list == (None if failed else ["text"])
        assert [b.get("content") for b in blocks_list[0]] == ([None] * 3 if failed else ["first", None, "second"])
        return blocks_list

    predictor = SimpleNamespace(
        batch_recognize_text=recognize,
        batch_extract_with_layout=extract,
        aio_batch_recognize_text=AsyncMock(side_effect=recognize),
        aio_batch_extract_with_layout=AsyncMock(side_effect=extract),
    )
    options = {
        "effort": "high",
        "parse_mode": "ocr",
        "image_analysis": False,
        "hybrid_model": SimpleNamespace(device="cpu", layout_model=None),
        "vlm_predictor": predictor,
    }
    with PDFDocument(pdf) as document:
        if asynchronous:
            asyncio.run(window.aio_process_pdf_windows(pdf, document, **options))
        else:
            window._process_pdf_window(pdf, document, window._ProcessingWindow(0, 1, 0, 0), page_count=1, **options)
    assert len(crops) == 2
    for image in [render, *crops]:
        with pytest.raises(ValueError, match="closed image"):
            image.getpixel((0, 0))


def test_wide_text_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """源像素增益不足、预算不足和方向不可靠时保留原有页面推理。"""
    data = _wide_pdf()
    block = {"type": "text", "bbox": [0.1, 0.1, 0.3, 0.3]}
    with Image.new("RGB", (1100, 460)) as image:
        assert wide_text.prepare_wide_text(data, image, [block]) is None
    with Image.new("RGB", (600, 250)) as page:
        assert wide_text.prepare_wide_text(data, page, [dict(block, angle=90)]) is None
        monkeypatch.setattr(wide_text, "_MAX_BATCH_PIXELS", 100)
        assert wide_text.prepare_wide_text(data, page, [block]) is None


def test_wide_text_missing_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """旧版依赖没有源图接口时保持页面推理，不伪造高分辨率输入。"""
    monkeypatch.delattr(image_pagination, "read_single_image_rgb", raising=False)
    with Image.new("RGB", (600, 250)) as page:
        assert wide_text.prepare_wide_text(b"", page, [{"type": "text", "bbox": [0, 0, 1, 1]}]) is None
