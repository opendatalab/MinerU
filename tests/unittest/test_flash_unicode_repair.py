"""验证 Flash 局部识别的惰性生命周期、方向、页级隔离与 PP 页图复用。"""

from collections.abc import Sequence
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from _span_test_utils import inline_text, visible_content
from docvortex.analyzers.pdf import PDFTextLine
from docvortex.document.pdf import PDFDocument
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf import flash_layout, flash_layout_fill, flash_unicode_repair as repair, window


def _candidate(index: int, page: int = 0, angle: int = 0) -> SimpleNamespace:
    """构造覆盖左上角的候选行，用于检查裁图及页序。"""
    return SimpleNamespace(candidate_id=index, page_index=page, bbox=(0, 0, 6, 4), angle=angle, text="bad")


def test_repairer_is_lazy_and_warns_once_on_missing_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    """空输入全程不取资源，加载失败后另一页和借图入口也不会重试。"""
    load = Mock(side_effect=RuntimeError("missing weights"))
    render, acquire, release, warning = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(repair, "_load_ocr_model", load)
    monkeypatch.setattr(repair, "acquire_document", acquire)
    monkeypatch.setattr(repair, "release_document", release)
    monkeypatch.setattr(repair, "load_images_from_pdf_bytes_range", render)
    monkeypatch.setattr(repair.logger, "warning", warning)
    with repair.FlashUnicodeLineRepairer(MagicMock()) as fix, Image.new("RGB", (8, 8)) as image:
        assert fix([]) == fix.repair_page_candidates([], image, 1, (8, 8)) == {}
        load.assert_not_called()
        assert fix([_candidate(0)]) == fix.repair_page_candidates([_candidate(1)], image, 1, (8, 8)) == {}
    load.assert_called_once()
    warning.assert_called_once()
    render.assert_not_called()
    acquire.assert_not_called()
    release.assert_not_called()


def test_sparse_pages_close_before_recognition_and_isolate_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """混合页按首次出现顺序分批，渲染、结果数或识别异常各自仅影响一页。"""
    model = Mock()
    load = Mock(return_value=("cpu", model))
    acquire, release = Mock(), Mock()
    monkeypatch.setattr(repair, "_load_ocr_model", load)
    monkeypatch.setattr(repair, "acquire_document", acquire)
    monkeypatch.setattr(repair, "release_document", release)
    monkeypatch.setattr(repair, "calculate_contrast", lambda *a, **k: 0.17)
    document = MagicMock()
    document.__getitem__.return_value.size = (8, 8)
    pages = []
    rendered = []

    def render(data: bytes, *, document: PDFDocument, start_page_id: int, end_page_id: int) -> list[dict]:
        """只渲染所需物理页，用可检查的 Pillow 资源模拟单页故障。"""
        assert start_page_id == end_page_id
        pages.append(start_page_id)
        if start_page_id == 2:
            raise RuntimeError("render failure")
        image = Image.new("RGB", (8, 8))
        rendered.append(image)
        return [{"img_pil": image, "scale": 1}]

    def recognize(images: list[np.ndarray], *, det: bool, tqdm_enable: bool) -> list[list[tuple[str, float]]]:
        """推理开始时整页必须已关闭，只有独立裁图仍可读。"""
        assert not det and not tqdm_enable
        with pytest.raises(ValueError, match="closed"):
            rendered[-1].getpixel((0, 0))
        if pages[-1] == 1:
            return [[]]
        if pages[-1] == 4:
            raise RuntimeError("rec failure")
        return [[("  first\nline ", 0.501), ("rejected", 0.5), (" \n ", 1.0)][: len(images)]]

    model.ocr.side_effect = recognize
    monkeypatch.setattr(repair, "load_images_from_pdf_bytes_range", render)
    with pytest.raises(RuntimeError, match="caller failure"):
        with repair.FlashUnicodeLineRepairer(document) as fix:
            candidates = [_candidate(i, page) for i, page in enumerate([3, 2, 1, 3, 4, 3, 0])]
            assert fix(candidates) == {0: "first line", 6: "first line"}
            raise RuntimeError("caller failure")
    assert pages == [3, 2, 1, 4, 0]
    load.assert_called_once()
    acquire.assert_called_once_with("cpu")
    release.assert_called_once_with("cpu", repair.clean_memory)


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_borrowed_image_padding_and_orientation(angle: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """用非对称彩色像素逐点核验四向回正、边界夹紧及借用页图的生命周期。"""
    pixels = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    model = Mock()
    model.ocr.return_value = [[("ok", 1)]]
    monkeypatch.setattr(repair, "_load_ocr_model", lambda: ("cpu", model))
    render = Mock()
    monkeypatch.setattr(repair, "load_images_from_pdf_bytes_range", render)
    with Image.fromarray(pixels) as image, repair.FlashUnicodeLineRepairer(MagicMock()) as fix:
        assert fix.repair_page_candidates([_candidate(5, angle=angle)], image, 1, (8, 8)) == {5: "ok"}
        expected = np.rot90(pixels[:5, :7, ::-1], angle // 90)
        np.testing.assert_array_equal(model.ocr.call_args.args[0][0], expected)
        with Image.new("RGB", (8, 8), "white") as blank:
            assert fix.repair_page_candidates([_candidate(6)], blank, 1, (8, 8)) == {}
        assert image.getpixel((0, 0)) == (0, 1, 2)
    model.ocr.assert_called_once()
    render.assert_not_called()


@pytest.mark.parametrize("borrowed", [False, True], ids=["docvortex", "borrowed-page"])
@pytest.mark.parametrize(("recognized", "expected"), [("ABC", {}), ("مرحبا", {5: "مرحبا"})])
def test_repair_without_preserved_text_protects_arabic(
    borrowed: bool, recognized: str, expected: dict[int, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """候选未提供完好文字时，两个入口均按整行检查文字系统。"""
    model, mark = Mock(), Mock()
    model.ocr.return_value = [[(recognized, 0.99)]]
    monkeypatch.setattr(repair, "_load_ocr_model", lambda: ("cpu", model))
    monkeypatch.setattr(repair, "mark_unsupported_ocr", mark)
    document = MagicMock()
    document.__getitem__.return_value.size = (8, 8)
    pixels = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    with Image.fromarray(pixels) as image, repair.FlashUnicodeLineRepairer(document) as fix:
        if borrowed:
            candidate = repair.FlashUnicodeLineCandidate(5, 0, (0, 0, 6, 4), 0, "مرحباX")
            assert fix.repair_page_candidates([candidate], image, 1, image.size) == expected
        else:
            legacy = _candidate(5)
            legacy.text = "مرحباX"
            render = Mock(return_value=[{"img_pil": image, "scale": 1}])
            monkeypatch.setattr(repair, "load_images_from_pdf_bytes_range", render)
            assert fix([legacy]) == expected
    model.ocr.assert_called_once()
    mark.assert_called_once()


@pytest.mark.parametrize(
    ("original", "recognized", "expected", "marked"),
    [("مرحباX", "ABC", "مرحباX", True), ("Section ب", "Section V", "Section V", False), ("ب", "V", "V", False)],
)
def test_pp_repair_protects_only_intact_scripts(
    original: str, recognized: str, expected: str, marked: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PP 行片段排除末尾坏字，避免错误映射出的阿拉伯字母误阻止修复。"""
    box = (0, 0, 6, 4)
    region = flash_layout_fill._LayoutRegion({"type": "text"}, box, False, [])
    chars = tuple({"char_idx": i + 10, "char": ch} for i, ch in enumerate(original))
    line = PDFTextLine(box, 0, original, chars, 0)
    errors = frozenset({chars[-1]["char_idx"]})
    model, mark = Mock(), Mock()
    model.ocr.return_value = [[(recognized, 0.99)]]
    monkeypatch.setattr(repair, "_load_ocr_model", lambda: ("cpu", model))
    monkeypatch.setattr(repair, "mark_unsupported_ocr", mark)
    pixels = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    with Image.fromarray(pixels) as image, repair.FlashUnicodeLineRepairer(MagicMock()) as fix:

        def repair_page(candidates: Sequence[repair.FlashUnicodeLineCandidate]) -> dict[int, str]:
            """检查 PP 交给识别器的原文与未损坏部分。"""
            (candidate,) = candidates
            assert candidate.text == original and candidate.preserved_text == original[:-1]
            return fix.repair_page_candidates(candidates, image, 1, image.size)

        [(_, result)] = flash_layout_fill._repair_region_lines([(region, line)], errors, 0, repair_page, [region], [], [])
    assert result.text == expected
    model.ocr.assert_called_once()
    assert mark.call_count == int(marked)


@pytest.mark.parametrize("dirty", [None, False, True])
def test_pp_refill_repairs_only_owned_fragment_using_rendered_page(dirty: bool | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """同一原生行进入相邻正文与代码框，只识别含错字的片段，并直接复用 PP 页图。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(260, 200))
    canvas.drawString(15, 160, "Alpha Bravo")
    canvas.save()
    pp = Mock()
    pp.batch_predict.return_value = [
        [{"label": "algorithm", "bbox": [90, 40, 196, 120]}, {"label": "text", "bbox": [20, 40, 90, 120]}]
    ]
    monkeypatch.setattr(flash_layout, "_load_layout_model", lambda: ("cpu", pp))
    page_image = Image.new("RGB", (520, 400))
    render = Mock(return_value=[{"img_pil": page_image, "scale": 2}])
    monkeypatch.setattr(flash_layout, "load_images_from_pdf_bytes_range", render)
    borrowed = Mock()

    def repair_candidates(
        candidates: Sequence[repair.FlashUnicodeLineCandidate],
        page_image: Image.Image,
        scale: float,
        page_size: tuple[float, float],
    ) -> dict[int, str]:
        """确认传入的是出错片段及本次 PP 推理页图，不再按整行裁剪。"""
        (item,) = candidates
        assert isinstance(item, repair.FlashUnicodeLineCandidate)
        assert item.text == " Bravo" and item.page_index == 0
        assert page_image is pp.batch_predict.call_args.args[0][0] and scale == 2 and page_size == (260, 200)
        return {item.candidate_id: "Beta"}

    borrowed.repair_page_candidates.side_effect = repair_candidates
    with PDFDocument(stream.getvalue()) as doc:
        idx = next(c["char_idx"] for c in doc[0].get_chars() if c["char"] == "B")
        errors = None if dirty is None else frozenset({idx} if dirty else ())
        monkeypatch.setattr(
            type(doc[0].get_snapshot()), "unicode_map_error_indices", property(lambda self: errors), raising=False
        )
        read_text = Mock(side_effect=AssertionError("回填只应读取可见快照"))
        monkeypatch.setattr(type(doc[0]), "get_text_snapshot", read_text)
        pages = [[]]
        assert flash_layout.replace_flash_layout_pages(doc, pages, [0], 1, unicode_error_line_repairer=borrowed) == {0}
    assert pages[0][0]["content"] == (" Beta" if dirty else " Bravo")
    assert pages[0][1]["content"] == [{"type": "text", "content": "Alpha"}]
    read_text.assert_not_called()
    assert borrowed.repair_page_candidates.call_count == int(bool(dirty))
    assert render.call_count == 1


def test_predict_requires_explicit_repair_parameter() -> None:
    """仅向显式声明回调的预测器传参，兼容只接受文档的旧模型替身。"""
    legacy = MagicMock(spec=["predict"])
    legacy.predict.side_effect = lambda document: document
    assert not window._supports_unicode_error_line_repairer(legacy.predict)

    def predict(document: PDFDocument, *, unicode_error_line_repairer: object) -> None:
        """模拟支持关键字回调的新版模型接口。"""

    assert window._supports_unicode_error_line_repairer(predict)


def test_upright_narrow_glyph_keeps_its_orientation(monkeypatch: pytest.MonkeyPatch) -> None:
    """高窄的正向字符按原像素送入 OCR，不走竖图启发式。"""
    pixels = np.arange(40 * 12 * 3, dtype=np.uint8).reshape(40, 12, 3)
    glyph = _candidate(0)
    glyph.bbox = (5, 4, 7, 34)
    model = Mock()
    model.ocr.return_value = [[("I", 1.0)]]
    monkeypatch.setattr(repair, "_load_ocr_model", lambda: ("cpu", model))
    with Image.fromarray(pixels) as image, repair.FlashUnicodeLineRepairer(MagicMock()) as fix:
        assert fix.repair_page_candidates([glyph], image, 1, image.size) == {0: "I"}
        with repair.get_crop_img((0.5, 0.4, 11.5, 37.6), image, 1) as expected:
            np.testing.assert_array_equal(model.ocr.call_args.args[0][0], np.array(expected)[:, :, ::-1])


@pytest.mark.parametrize("inner_label", ["text", "image", "chart"])
def test_split_fragment_excludes_foreign_pp_text(inner_label: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """外框同时包含内框左右两段时，禁止裁图把内框文字复制到外框。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(200, 100))
    canvas.setFont("Courier", 10)
    canvas.drawString(10, 60, "AAAA BBBB CCCC")
    canvas.save()
    layout = [{"label": "text", "bbox": [0, 10, 120, 60]}, {"label": inner_label, "bbox": [39, 25, 65, 50]}]
    recognize = Mock(side_effect=AssertionError("跨区域片段不能送入 OCR"))
    with PDFDocument(stream.getvalue()) as doc:
        page = doc[0]
        monkeypatch.setattr(type(page.get_snapshot()), "unicode_map_error_indices", property(lambda self: {0}), raising=False)
        blocks, _ = flash_layout_fill.fill_flash_layout_page_with_coverage(
            page, layout, (200, 100), measure_text_loss=False, repair_page=recognize
        )
    outer, inner = blocks
    assert inline_text(outer["content"]).split() == ["AAAA", "CCCC"]
    assert inner["type"] == inner_label
    assert visible_content(inner["content"]) == ("BBBB" if inner_label == "text" else "")
    recognize.assert_not_called()


@pytest.mark.parametrize(
    ("scope", "replacement"),
    [("full", "Section V"), ("full", "Section VIII"), ("partial", "Section V"), ("multiple", "Section V")],
)
def test_linked_fragment_retains_its_url(scope: str, replacement: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """整行链接随文字更新；局部及多个链接保留原始锚文本与目标。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(180, 100))
    canvas.setFont("Courier", 10)
    canvas.drawString(10, 60, "Section X")
    url = "https://example.org/section"
    canvas.linkURL(url, (10, 55, 70 if scope == "full" else 52, 72))
    if scope == "multiple":
        canvas.linkURL(url + "/x", (58, 55, 66, 72))
    canvas.save()
    recognize = Mock(return_value={0: replacement})
    with PDFDocument(stream.getvalue()) as doc:
        page = doc[0]
        monkeypatch.setattr(type(page.get_snapshot()), "unicode_map_error_indices", property(lambda self: {8}), raising=False)
        (block,), _ = flash_layout_fill.fill_flash_layout_page_with_coverage(
            page, [{"label": "text", "bbox": [0, 10, 90, 60]}], (180, 100), measure_text_loss=False, repair_page=recognize
        )
    links = [(part["url"], inline_text(part["content"])) for part in block["content"] if part["type"] == "hyperlink"]

    if scope == "full":
        recognize.assert_called_once()
        assert links == [(url, replacement)]
        assert inline_text(block["content"]) == replacement
    else:
        recognize.assert_not_called()
        assert inline_text(block["content"]) == "Section X"
        assert links == ([(url, "Section"), (url + "/x", "X")] if scope == "multiple" else [(url, "Section")])


@pytest.mark.parametrize("scope", ["full", "partial", "multiple"])
def test_linked_fragment_retains_its_styles(scope: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """改变整行链接的文字长度时保留粗体和删除线；非整行样式保留原文。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(180, 100))
    canvas.setFont("Courier" if scope == "partial" else "Courier-Bold", 10)
    canvas.drawString(10, 60, "Section X")
    canvas.line(10, 63, 64 if scope == "full" else 52, 63)
    url = "https://example.org/section"
    canvas.linkURL(url, (10, 55, 70, 72))
    canvas.save()
    recognize = Mock(return_value={0: "Section VIII"})
    with PDFDocument(stream.getvalue()) as doc:
        page = doc[0]
        monkeypatch.setattr(type(page.get_snapshot()), "unicode_map_error_indices", property(lambda self: {8}), raising=False)
        (block,), _ = flash_layout_fill.fill_flash_layout_page_with_coverage(
            page, [{"label": "text", "bbox": [0, 10, 90, 60]}], (180, 100), measure_text_loss=False, repair_page=recognize
        )
    (link,) = block["content"]
    assert (link["type"], link["url"]) == ("hyperlink", url)
    spans = link["content"]
    if scope == "full":
        recognize.assert_called_once()
        assert spans == [{"type": "text", "content": "Section VIII", "styles": ["bold", "strikethrough"]}]
    else:
        recognize.assert_not_called()
        assert inline_text(spans) == "Section X"
        assert "strikethrough" in spans[0]["styles"]
        assert "strikethrough" not in spans[-1].get("styles", [])
