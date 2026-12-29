"""验证 Basic 原生表格补读、稀疏正文保护和文档级文字告警。"""

from __future__ import annotations

import threading
from io import BytesIO
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from docvortex.document.pdf import PDFDocument, PDFPageTextGeometry
from docvortex.geometry import bbox_to_quad, rotate_bbox
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf import tables
from mineru.backend.analysis.pdf.native_table import NativeTableOcrEngine
from mineru.backend.analysis.pdf.text import content, diagnostics, native
from mineru.backend.analysis.pdf.text.models import _AnalyzeLine, _AnalyzeSpan
from mineru.model.table import selection
from mineru.model.table.rec.lynxtsr.main import LynxTSR
from mineru.model.table.rec.unet_table.main import WiredTableRecognition
from mineru.types import BlockType, ContentType


def _geometry(*runs: tuple[int, int, str]) -> PDFPageTextGeometry:
    """用固定字宽和递增索引生成可分别归属检测框的字符。"""
    chars = []
    for left, y, text in runs:
        for i, char in enumerate(text):
            x = left + 5 * i
            chars.append({"char_idx": len(chars), "char": char, "bbox": (x, y, x + 5, y + 10)})
    return PDFPageTextGeometry(chars, {}, {})


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_native_rotated_cached_boxes(angle: int) -> None:
    """非方形裁图逆旋转、偏移、缩放和 HTML 转义都只做一次，命中缓存无需 OCR。"""
    model = SimpleNamespace(ocr=Mock(), enable_merge_det_boxes=True)
    size = (60, 140) if angle in {90, 270} else (140, 60)
    engine = NativeTableOcrEngine(_geometry((16, 25, "Я<&")), frozenset(), (20, 40, 160, 100), angle, 2, size, model)
    quad = bbox_to_quad(rotate_bbox((10, 8, 44, 32), 140, 60, angle))
    image = np.zeros((*size[::-1], 3), np.uint8)
    tokens = engine.tokens(image, np.array([quad]))
    assert len(tokens) == 1 and tokens[0][1:] == ["Я&lt;&amp;", 1.0]
    np.testing.assert_array_equal(tokens[0][0], quad)
    model.ocr.assert_not_called()


def test_vertical_full_line_keeps_both_ends() -> None:
    """九十度旋转后，PDF 纵向长行两端的字不能被正文中轴阈值排除。"""
    geometry = _geometry(*[(5, 10 * i, char) for i, char in enumerate("Привет")])
    model = SimpleNamespace(ocr=Mock())
    engine = NativeTableOcrEngine(geometry, frozenset(), (0, 0, 20, 60), 90, 1, (60, 20), model)
    assert engine.recognize_boxes(np.zeros((20, 60, 3), np.uint8), [(0, 0, 60, 20)]) == [("Привет", 1.0)]
    model.ocr.assert_not_called()


def _table_pdf(*, watermark: bool = False) -> bytes:
    """生成含横排数值和竖排表头的 PDF，可叠加穿过数值的斜向水印。"""
    output = BytesIO()
    pdf = Canvas(output, pagesize=(240, 200))
    pdf.rect(10, 20, 220, 160)
    pdf.line(130, 20, 130, 180)
    pdf.drawString(40, 100, "123456.78")
    pdf.saveState()
    pdf.translate(180, 170)
    pdf.rotate(-90)
    pdf.drawString(0, 0, "Main frequency (MHz)")
    pdf.restoreState()
    if watermark:
        pdf.setFillGray(0.7)
        pdf.translate(45, 75)
        pdf.rotate(45)
        pdf.drawString(0, 0, "CONFIDENTIAL")
    pdf.save()
    return output.getvalue()


@pytest.mark.parametrize("watermark", [False, True])
def test_mixed_header_and_diagonal_watermark(watermark: bool) -> None:
    """正常方向表格按框匹配，竖排首尾完整，横排数值不混入斜向水印。"""
    with PDFDocument(_table_pdf(watermark=watermark)) as document:
        geometry = document[0].get_chars_with_geometry(visible_only=True)
    model = SimpleNamespace(ocr=Mock())
    engine = NativeTableOcrEngine(geometry, frozenset(), (0, 0, 240, 200), 0, 1, (240, 200), model)
    boxes = np.array([bbox_to_quad((35, 86, 105, 105)), bbox_to_quad((174, 26, 194, 160))])
    tokens = engine.tokens(np.zeros((200, 240, 3), np.uint8), boxes)
    assert [token[1:] for token in tokens] == [["Main frequency (MHz)", 1.0], ["123456.78", 1.0]]
    model.ocr.assert_not_called()


def test_clean_whitespace_skips_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    """在回填边界保留额外空白，单纯去除首尾空格不应触发 OCR。"""

    def fill(spans: list[_AnalyzeSpan], *args: Any, **kwargs: Any) -> None:
        """模拟带首尾及连续空格的原文回填结果。"""
        spans[0].content = "  привет  мир  "

    monkeypatch.setattr("mineru.backend.analysis.pdf.native_table.fill_char_in_spans", fill)
    model = SimpleNamespace(ocr=Mock())
    engine = NativeTableOcrEngine(_geometry(), frozenset(), (0, 0, 100, 20), 0, 1, (100, 20), model)
    assert engine.recognize_boxes(np.zeros((20, 100, 3), np.uint8), [(0, 0, 100, 20)]) == [("привет  мир", 1.0)]
    model.ocr.assert_not_called()


def test_partial_cyrillic_preserved_on_ocr_script_loss() -> None:
    """同批坏字补读仅接受保留原文文字系统的结果，满分 OCR 仍可区分。"""
    geometry = _geometry((2, 4, "Я\ue123"), (42, 4, "Б\ue123"))
    model = SimpleNamespace(ocr=Mock(return_value=[[("A", 1.0), ("БВ", 1.0)]]))
    engine = NativeTableOcrEngine(geometry, frozenset(), (0, 0, 80, 20), 0, 1, (80, 20), model)
    results = engine.recognize_boxes(np.zeros((20, 80, 3), np.uint8), [(0, 0, 38, 20), (40, 0, 78, 20)])
    assert results == [("Я", 1.0), ("БВ", 0.999)]
    model.ocr.assert_called_once()


def test_native_boxes_batch_only_missing_or_damaged_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """仅坏字、空框发往识别器，低分只恢复可读部分，页面和同批干净文字不受影响。"""
    geometry = _geometry((2, 4, "Я"), (42, 4, "Б\ue123"), (82, 4, "ВX"))
    boxes = [bbox_to_quad((x, 0, x + 38, 20)) for x in range(0, 160, 40)]
    ocr = Mock(side_effect=[[boxes], [[("bad", 0.59), ("", 0.9), ("A&B", 0.6)]]])
    engine = NativeTableOcrEngine(
        geometry, frozenset({4}), (0, 0, 160, 20), 0, 1, (160, 20), SimpleNamespace(ocr=ocr, drop_score=0.6)
    )
    warning = Mock()
    monkeypatch.setattr(diagnostics.logger, "warning", warning)
    with diagnostics.document_text_diagnostics():
        tokens = engine.tokens(np.zeros((20, 160, 3), np.uint8), None)
        diagnostics.warn_text_loss(Mock(), [], "txt")
    assert [t[1:] for t in tokens] == [["Я", 1.0], ["Б", 1.0], ["В", 1.0], ["A&amp;B", 0.6]]
    assert geometry.chars[4]["char"] == "X"
    assert [c.kwargs for c in ocr.call_args_list] == [{"det": True, "rec": False}, {"det": False, "rec": True}]
    assert len(ocr.call_args.args[0]) == 3
    warning.assert_called_once()
    assert "high/xhigh" in warning.call_args.args[0]


def test_overlap_materializes_on_caller_and_skips_joint_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """调度线程提取原文，工作线程只读几何；联合矫正页继续使用完整模型 OCR。"""
    caller = threading.current_thread()
    reads, renders = [], []

    def geometry() -> PDFPageTextGeometry:
        """记录真实读取线程。"""
        reads.append(threading.current_thread())
        return _geometry((5, 5, "Б"))

    def render(ctx: Any, image: np.ndarray, tokens: list, atomic: frozenset, **kwargs: Any) -> str:
        """在结构补读时验证同一适配器，联合页不传额外参数。"""
        renders.append(threading.current_thread())
        if kwargs["joint"]:
            assert "ocr_engine" not in kwargs
            return "<table>OCR</table>"
        assert tokens[0][1] == "Б"
        assert kwargs["ocr_engine"].recognize_boxes(image, [(0, 0, 35, 20)]) == [("Б", 1.0)]
        return "<table>Б</table>"

    monkeypatch.setattr(selection, "recognize_table", render)
    errors = Mock(return_value=frozenset())
    monkeypatch.setattr(tables, "get_page_unicode_map_errors", errors)
    ocr = Mock(return_value=[None])
    ctx = SimpleNamespace(table_ocr_model=SimpleNamespace(ocr=ocr), enable_table_overlap=True)
    page = SimpleNamespace(get_chars_with_geometry=geometry)
    bbox = (0, 0, 60, 40)
    blocks = [[{"type": "table", "bbox": bbox}] for _ in range(2)]
    boxes = np.array([bbox_to_quad((0, 0, 35, 20))])
    tables._apply_medium_table_recognition(
        ctx,
        blocks,
        [[], []],
        [np.zeros((40, 60, 3), np.uint8)] * 2,
        {(0, bbox, 0): boxes},
        joint_pages=frozenset({1}),
        parse_mode="txt",
        pdf_pages=[page, page],
        images_list=[{"scale": 1}] * 2,
    )
    assert reads == [caller] and renders[0] is not caller and renders[1] is caller
    assert [page[0]["content"] for page in blocks] == ["<table>Б</table>", "<table>OCR</table>"]
    errors.assert_called_once()
    ocr.assert_called_once()
    assert not ocr.call_args.kwargs


def _render_lynx_row(geometry: PDFPageTextGeometry, ocr: Mock, *, split: bool = True) -> str:
    """用单个跨列检测框走完原文回填、模型归格和两格补读。"""
    image = np.full((40, 120, 3), 255, np.uint8)
    image[12:25, 15:35] = image[12:25, 78:92] = 0
    if not split:
        image[12:25, 34:79] = 0
    model = object.__new__(LynxTSR)
    model.ocr_engine = SimpleNamespace(ocr=ocr, drop_score=0.5)
    engine = NativeTableOcrEngine(geometry, frozenset(), (0, 0, 120, 40), 0, 1, (120, 40), model.ocr_engine)
    tokens = engine.tokens(image, np.array([bbox_to_quad((10, 8, 100, 30))]))
    structure = model.detect(image, tokens, frozenset(), prepared_grid=(np.zeros((1, 2), np.int64), [0, 40], [0, 60, 120]))
    return model.render(image, structure, ocr_engine=engine)


@pytest.mark.parametrize("split", [True, False])
def test_lynx_split_or_keep_native_word(split: bool) -> None:
    """列间有间隔时按格取字，否则不在空格中补出重复的原文片段。"""
    ocr = Mock()
    result = _render_lynx_row(_geometry((20, 13, "Я&"), (80, 13, "Б")), ocr, split=split)
    assert result.count("Я&amp;") == result.count("Б") == 1
    assert ("Я&amp;</td><td>Б" in result) == split
    ocr.assert_not_called()


@pytest.mark.parametrize("score", [0.6, 1.0])
def test_lynx_splits_raster_token_on_native_page(score: float) -> None:
    """表外原文不应阻止图片表格按列纠正 OCR，即使首次识别返回满分。"""
    ocr = Mock(side_effect=[[[("128", score)]], [[("12", 0.95), ("3", 0.95)]]])
    assert "<td>12</td><td>3</td>" in _render_lynx_row(_geometry((10, 60, "Заголовок")), ocr)
    assert ocr.call_count == 2


def test_lynx_raster_token_allows_blank_cell_reread() -> None:
    """无列间留白时，跨列 OCR 框也不应阻止相邻空格补读。"""
    ocr = Mock(side_effect=[[[("12", 0.6)]], [[("3", 0.95)]]])
    assert "<td>12</td><td>3</td>" in _render_lynx_row(_geometry((10, 60, "Заголовок")), ocr, split=False)
    assert ocr.call_count == 2


def test_lynx_rejects_nonconserving_native_split() -> None:
    """跨列原文拆分时右格补出额外字符，应保留整串且不重复补读右格。"""
    ocr = Mock(return_value=[[("3", 0.95)]])
    assert "<td>ЯБ</td><td></td>" in _render_lynx_row(_geometry((20, 13, "ЯБ")), ocr)
    ocr.assert_called_once()


@pytest.mark.parametrize(("text", "expected"), [("Б&", "Б&amp;"), ("1", "1")])
def test_unet_blank_rec_uses_table_coordinates(text: str, expected: str) -> None:
    """UNet 空格回填保留原表偏移及单次转义。"""
    image = np.full((40, 120, 3), 255, np.uint8)
    image[12:25, 78:92] = 0
    model = object.__new__(WiredTableRecognition)
    model.ocr_engine = Mock()
    engine = NativeTableOcrEngine(_geometry((80, 13, text)), frozenset(), (0, 0, 120, 40), 0, 1, (120, 40), model.ocr_engine)
    cells = model.fill_blank_rec(image, np.array([bbox_to_quad((60, 0, 120, 40))]), {}, ocr_engine=engine)
    assert cells[0][0][1:] == [expected, 1.0]
    model.ocr_engine.ocr.assert_not_called()


@pytest.mark.parametrize(
    ("original", "ocr", "score", "expected"),
    [
        ("Я", "", 0.99, "Я"),
        ("Я", "A", 0.5, "Я"),
        ("Я", "HI!", 0.51, "Я"),
        ("ب", "Я", 0.96, "ب"),
        ("क", "中", 0.96, "क"),
        ("Я", "Як", 0.9, "Як"),
        ("A", "AB", 0.9, "AB"),
        ("中", "中文", 0.9, "中文"),
    ],
)
def test_low_density_post_ocr(original: str, ocr: str, score: float, expected: str) -> None:
    """走真实稀疏判定，区分丢失原文字母、有效修正和已有中英文替换路径。"""
    box = (0, 0, 100, 12)
    span = _AnalyzeSpan(ContentType.TEXT, box, score=0.75, metadata={"chars": [], "height": 12, "width": 100})
    assert native.fill_char_in_spans([span], _geometry((5, 1, original)).chars, 12, detect_scripts=False) == [span]
    assert span.metadata[native.POST_OCR_REASON_KEY] == "low_density_text"
    span.image = np.zeros((12, 100, 3), np.uint8)
    span.content, span.score = "", 1.0
    ctx = SimpleNamespace(ocr_model=SimpleNamespace(ocr=Mock(return_value=[[(ocr, score)]])))
    content._apply_window_post_ocr(ctx, [{0: [_AnalyzeLine(box, [span])]}])
    assert (span.content, span.score) == (expected, 0.75 if expected == original else score)
    assert span.metadata == {} and span.image is None


def test_native_coverage_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """校验页码、纯文本计数、缓存复用、视觉页豁免和零输出强制告警。"""
    warning = Mock()
    monkeypatch.setattr(diagnostics.logger, "warning", warning)
    document = Mock()
    document.page_char_count.return_value = 120
    document.get_page_chars.return_value = _geometry((0, 0, "Я" * 100 + " " * 20)).chars
    visual = {"type": "image", "bbox": [0, 0, 1, 0.9]}
    blocks = [
        {"type": "table", "content": "<table><td>&amp; Б</td></table>"},
        {"type": "text", "content": [{"type": "text", "content": "Я " * 20}]},
        {"type": "code", "content": " x "},
        {"type": "equation", "content": "y"},
    ]
    pages = [[], blocks, [*blocks, {"type": "footer", "content": "z"}], [visual, *blocks], [visual]]
    with diagnostics.document_text_diagnostics():
        diagnostics.record_window_text(0, pages, [_geometry((0, 0, "a" * 99))], None)
        diagnostics.warn_text_loss(document, pages, "txt")
    assert [call.args[1:] for call in warning.call_args_list] == [(2, 100, 24, 0.24), (5, 100, 0, 0)]
    assert all(call.kwargs == {"visible_only": True} for call in document.get_page_chars.call_args_list)


def test_native_coverage_skips_oversized_page(monkeypatch: pytest.MonkeyPatch) -> None:
    """诊断不得重新物化已超出原生文本上限的页面。"""
    with PDFDocument(_table_pdf()) as document:
        count = Mock(return_value=native.MAX_NATIVE_TEXT_CHARS_PER_PAGE + 1)
        read = Mock(return_value=[])
        monkeypatch.setattr(document, "page_char_count", count)
        monkeypatch.setattr(document, "get_page_chars", read)
        diagnostics.warn_text_loss(document, [[]], "txt")
        count.assert_called_once_with(0)
        read.assert_not_called()


@pytest.mark.parametrize("kind", [BlockType.LIST, BlockType.INDEX])
def test_native_coverage_counts_item_spans(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """列表和目录按子项的可见文本计数，避免纯列表页误报。"""
    warning = Mock()
    monkeypatch.setattr(diagnostics.logger, "warning", warning)
    items = [{"content": [{"type": "text", "content": "Я Б " * 10}]} for _ in range(5)]
    blocks = [{"type": kind, "content": items}]
    assert diagnostics._output_chars(blocks) == 100
    with diagnostics.document_text_diagnostics():
        diagnostics.record_window_text(0, [blocks], [_geometry((0, 0, "ЯБ" * 50))], None)
        diagnostics.warn_text_loss(Mock(), [blocks], "txt")
    warning.assert_not_called()


def test_local_ocr_warning_once_per_document(monkeypatch: pytest.MonkeyPatch) -> None:
    """仅在高对比度且近空的扫描页提示，跨窗口去重且不泄漏到下一份文档。"""
    warning = Mock()
    monkeypatch.setattr(diagnostics.logger, "warning", warning)
    image = np.full((40, 40, 3), 255, np.uint8)
    image[:20] = 0
    for pixels in [image, np.ones_like(image), image]:
        with diagnostics.document_text_diagnostics():
            for index in range(2):
                diagnostics.record_window_text(index, [[]], None, [pixels])
            diagnostics.warn_text_loss(Mock(), [[], []], "ocr")
    assert warning.call_count == 2
