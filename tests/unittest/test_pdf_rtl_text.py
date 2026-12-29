"""验证 PDF 同行的多个从右向左文字片段按阅读顺序回填。"""

from io import BytesIO
from unittest.mock import MagicMock

import pytest
from _span_test_utils import inline_text
from docvortex.analyzers.pdf import PDFTextLine
from docvortex.document.pdf import Bbox, Char, PDFDocument
from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject
from reportlab.pdfbase.ttfonts import makeToUnicodeCMap
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf.flash_layout_fill import _join_row_fragments, fill_flash_layout_page
from mineru.backend.analysis.pdf.text.content import _fill_window_block_content_and_lines, _lines_to_block_content
from mineru.backend.analysis.pdf.text.lines import group_spans_to_lines
from mineru.backend.analysis.pdf.text.models import _AnalyzeLine, _AnalyzeSpan
from mineru.types import BlockType, ContentType


def _arabic_pdf() -> bytes:
    """用 ToUnicode 模拟同一行左右两个字体片段，无需在 CI 安装阿拉伯文字体。"""
    source = BytesIO()
    pdf = Canvas(source, pagesize=(300, 120))
    pdf.drawString(80, 60, "ABCDEFG")
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(160, 60, "HIJKL")
    pdf.save()

    writer = PdfWriter()
    page = writer.add_page(PdfReader(source).pages[0])
    # PDF 中字形按视觉顺序存放，PDFium 返回各词的逻辑字符顺序。
    codes = list(range(128))
    codes[ord("A") : ord("M")] = map(ord, "بالعالم"[::-1] + "مرحبا"[::-1])
    cmap = DecodedStreamObject()
    cmap.set_data(makeToUnicodeCMap("Arabic", codes).encode("ascii"))
    mapping = writer._add_object(cmap)
    for font in page["/Resources"]["/Font"].values():
        font.get_object()[NameObject("/ToUnicode")] = mapping
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


@pytest.mark.parametrize("flash", [True, False])
def test_pdf_arabic_fragments_keep_reading_order(flash: bool) -> None:
    """两条原生文字路径均应先读右侧粗体词，保留字形、词界与样式。"""
    with PDFDocument(_arabic_pdf()) as document, Image.new("RGB", (300, 120)) as image:
        if flash:
            blocks = fill_flash_layout_page(document[0], [{"label": "text", "bbox": [0, 0, 300, 120]}], image.size)
        else:
            context = MagicMock()
            [blocks] = _fill_window_block_content_and_lines(
                [{"img_pil": image, "scale": 1}],
                [document[0]],
                [[{"type": "text", "bbox": [0, 0, 1, 1]}]],
                [[]],
                [[{"bbox": [72, 42, 145, 70]}, {"bbox": [155, 42, 220, 70]}]],
                "txt",
                "medium",
                {"text"},
                context,
            )
            context.ocr_model.ocr.assert_not_called()
    assert inline_text(blocks[0]["content"]) == "مرحبا بالعالم"
    assert blocks[0]["content"][0]["styles"] == ["bold"]
    assert len(blocks[0]["lines"]) == 1


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("العالم", "أهلاً", "أهلاً العالم"),
        ("עולם", "שלום", "שלום עולם"),
        ("مرحبا", "PDF", "مرحبا PDF"),
        ("A مرحبا", "العالم", "A مرحبا العالم"),
        ("123", "العالم", "123 العالم"),
        ("مرحبا", "١٢٣", "مرحبا ١٢٣"),
        ("第一", "second", "第一 second"),
    ],
)
def test_horizontal_text_fragment_order(left: str, right: str, expected: str) -> None:
    """只对方向明确的横排行调整片段顺序，混排或独立数字保留原顺序。"""
    spans = [
        _AnalyzeSpan(ContentType.TEXT, (60, 10, 100, 24), right),
        _AnalyzeSpan(ContentType.TEXT, (5, 10, 50, 24), left),
    ]
    lines = group_spans_to_lines(spans)
    assert _lines_to_block_content(lines, BlockType.TEXT) == expected
    assert [span.content for span in lines[0].spans] == [left, right]


def test_rtl_fragments_leave_code_vertical_text_and_equations_in_place() -> None:
    """代码按缩进投影，竖排按列阅读，行内公式不参与文字方向判断。"""
    left = _AnalyzeSpan(ContentType.TEXT, (0, 0, 40, 10), "كتاب")
    right = _AnalyzeSpan(ContentType.TEXT, (50, 0, 90, 10), "هذا")
    line = _AnalyzeLine((0, 0, 90, 10), [left, right])
    assert _lines_to_block_content([line], BlockType.CODE) == "كتاب هذا"
    line.is_vertical = True
    assert _lines_to_block_content([line], BlockType.TEXT) == "كتاب هذا"
    line.is_vertical = False
    left.type = ContentType.INLINE_EQUATION
    assert _lines_to_block_content([line], BlockType.TEXT) == r"\(كتاب\) هذا"


@pytest.mark.parametrize(("gap", "expected"), [(0, "من"), (10, "م ن")])
def test_flash_rtl_word_gap(gap: int, expected: str) -> None:
    """原生字符索引不连续时，按右侧片段的左边缘与左侧片段的右边缘确定词界。"""
    fragments = []
    for x, text, index in [(0, "ن", 2), (10 + gap, "م", 0)]:
        box = (x, 0, x + 10, 10)
        char = Char(char=text, char_idx=index, bbox=Bbox(list(box)), rotation=0.0, font={})
        fragments.append(PDFTextLine(box, 0, text, (char,), 0))
    assert _join_row_fragments(fragments, (100, 100), 0, code=False) == expected
