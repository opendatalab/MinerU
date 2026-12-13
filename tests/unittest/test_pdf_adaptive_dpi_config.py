"""MinerU 自适应 DPI 配置优先级与旧版 DocVortex 调用协议。"""

from io import BytesIO

import pytest
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf import images


@pytest.mark.parametrize(
    "host_values, expected",
    [
        ((None, None), (110, False)),
        (("150", " YES "), (150, True)),
        (("0", "bad"), (110, False)),
        (("bad", " Off "), (110, False)),
    ],
)
def test_configuration_precedence(
    monkeypatch: pytest.MonkeyPatch, host_values: tuple[str | None, ...], expected: tuple[int, bool]
) -> None:
    """未设置或非法的宿主值继承引擎配置，有效值优先。"""
    for name, engine, host in zip(("RENDER_DPI", "AUTO_UPSCALE"), ("110", "0"), host_values):
        monkeypatch.setenv(f"DOCVORTEX_PDF_{name}", engine)
        if host is None:
            monkeypatch.delenv(f"MINERU_PDF_{name}", raising=False)
        else:
            monkeypatch.setenv(f"MINERU_PDF_{name}", host)
    assert (images.get_load_images_dpi(), images.get_load_images_auto_upscale()) == expected


def test_forward_keywords_and_explicit_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """支持关键字的引擎收到宿主默认值；显式传入的 False 和 DPI 确实覆盖配置。"""
    monkeypatch.setenv("MINERU_PDF_RENDER_DPI", "150")
    monkeypatch.setenv("MINERU_PDF_AUTO_UPSCALE", "yes")
    monkeypatch.setenv("MINERU_PDF_MAX_UPSCALE_DPI", "290")

    def load(data: bytes, **kwargs: object) -> dict[str, object]:
        """回传实际传入的参数供断言。"""
        return kwargs

    monkeypatch.setattr(images._images, "load_images_from_pdf_bytes_range", load)
    for options, expected in [
        ({}, (150, True, None)),
        ({"dpi": 96, "auto_upscale": False, "max_upscale_dpi": 250}, (96, False, 250)),
    ]:
        received = images.load_images_from_pdf_bytes_range(b"pdf", **options)
        assert (received["dpi"], received["auto_upscale"], received.get("max_upscale_dpi")) == expected


@pytest.mark.parametrize("backend", ["session", "legacy"])
def test_small_page_ignores_retired_limits(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    """真实页图跨进程复用时忽略两端旧环境变量，仍允许 Python 显式限高。"""
    from docvortex.document.pdf import PDFDocument

    monkeypatch.setenv("DOCVORTEX_PDF_RENDER_BACKEND", backend)
    monkeypatch.setenv("MINERU_PDF_RENDER_DPI", "200")
    monkeypatch.setenv("MINERU_PDF_AUTO_UPSCALE", "true")
    monkeypatch.setenv("MINERU_PDF_MAX_UPSCALE_DPI", "320")
    monkeypatch.setenv("DOCVORTEX_PDF_MAX_UPSCALE_DPI", "420")
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(41, 65))
    canvas.drawString(3, 30, "Test")
    canvas.save()
    data = stream.getvalue()
    try:
        with PDFDocument(data) as document:
            for cap, expected in [(None, (1010, 1600)), (320, (183, 289)), (600, (342, 542)), (None, (1010, 1600))]:
                (result,) = images.load_images_from_pdf_bytes_range(data, document=document, max_upscale_dpi=cap)
                with result["img_pil"] as rendered:
                    assert rendered.size == expected
                    assert result["scale"] == pytest.approx(cap / 72 if cap else 1600 / 65)
    finally:
        if backend == "legacy":
            images.shutdown_pdf_render_executor()


def test_compatible_renderer_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    """旧版及只接收部分新参数的函数均只收到签名支持的选项。"""

    def old(data: bytes, dpi: int, start_page_id: int, end_page_id: int, image_type: str, timeout: int, threads: int) -> int:
        """模拟尚未提供自适应选项的旧引擎。"""
        return dpi

    def partial(
        data: bytes,
        dpi: int,
        start_page_id: int,
        end_page_id: int,
        image_type: str,
        timeout: int,
        threads: int,
        *,
        auto_upscale: bool,
    ) -> tuple[int, bool]:
        """模拟仅支持自适应开关的渲染函数。"""
        return dpi, auto_upscale

    for name in ("get_default_pdf_render_dpi", "get_pdf_auto_upscale"):
        monkeypatch.delattr(images._raster, name, raising=False)
    for name in ("RENDER_DPI", "AUTO_UPSCALE"):
        monkeypatch.delenv(f"MINERU_PDF_{name}", raising=False)
    for renderer, expected in [(old, 200), (partial, (200, True))]:
        monkeypatch.setattr(images._images, "load_images_from_pdf_bytes_range", renderer)
        assert images.load_images_from_pdf_bytes_range(b"pdf") == expected
