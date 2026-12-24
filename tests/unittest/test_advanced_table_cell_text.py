"""验证 Advanced 能利用 PDF 文字层区分同格多行型号与单个长编号。"""

from io import BytesIO
from typing import Literal
from unittest.mock import Mock

import pytest
from bs4 import BeautifulSoup
from docvortex.analyzers.pdf import prepare_text_evidence
from docvortex.document.pdf import PDFDocument
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf.window import process_pdf_windows


def _part_number_pdf(lines: tuple[str, ...], *, adjacent: str = "0.007 g", ruled: bool = True) -> bytes:
    """缩减 #5833 的表格，仅改变首个数据格中的原生文字行。"""
    stream = BytesIO()
    pdf = Canvas(stream, pagesize=(200, 120))
    if ruled:
        pdf.grid([20, 100, 180], [12, 72, 108])
    pdf.setFont("Helvetica", 10)
    pdf.drawString(30, 87, "No.")
    pdf.drawString(110, 87, "Weight")
    for index, line in enumerate(lines):
        pdf.drawString(30, 48 - index * 16, line)
    pdf.drawString(110, 40, adjacent)
    pdf.save()
    return stream.getvalue()


@pytest.mark.parametrize(
    ("lines", "mode", "expected"),
    [
        (("1582", "1582N"), "txt", "1582 1582N"),
        (("15821582N",), "txt", "15821582N"),
        (("1582", "1582N"), "ocr", "15821582N"),
    ],
    ids=["stacked", "single", "ocr"],
)
def test_advanced_table_preserves_part_number_boundaries(
    lines: tuple[str, ...], mode: Literal["txt", "ocr"], expected: str
) -> None:
    """相同的 VLM 输出只有在 TXT 模式下且原文确实分行时才应恢复分隔。"""
    source = _part_number_pdf(lines)
    local = Mock(device="cpu")
    local.layout_model.batch_predict.return_value = [[]]
    vlm = Mock()
    # 复放 aadad.pdf 的 Advanced 表格结果，省略插图和无关行列。
    vlm.batch_two_step_extract.return_value = [
        [
            {
                "type": "table",
                "bbox": [0.1, 0.1, 0.9, 0.9],
                "content": "<table><tr><td>No.</td><td>Weight</td></tr><tr><td>15821582N</td><td>0.007 g</td></tr></table>",
            }
        ]
    ]
    with PDFDocument(source) as document:
        pages = process_pdf_windows(
            source,
            document,
            effort="xhigh",
            parse_mode=mode,
            image_analysis=True,
            flash_txt_mode=False,
            hybrid_model=local,
            vlm_predictor=vlm,
        )

    table = BeautifulSoup(pages[0][0]["content"], "html.parser")
    number, weight = table.select("tr")[1].find_all("td")
    assert number.get_text() == expected
    assert weight.get_text(strip=True) == "0.007 g"


def _review(source: bytes, html: str) -> str:
    """从真实快照读取字符与矢量，在略有偏移的模型框中校验表格。"""
    from mineru.backend.analysis.pdf.text.table_cells import restore_table_cell_spaces

    with PDFDocument(source) as document:
        page = document[0]
        evidence = prepare_text_evidence(page, snapshot=page.get_snapshot(visible_only=True), include_lines=True)
    return restore_table_cell_spaces(html, (21, 13, 179, 107), evidence)


def test_identical_values_in_neighboring_cells_use_their_own_lines() -> None:
    """重复内容按格匹配，原文未分行的相邻编号保持不变。"""
    source = _part_number_pdf(("AB12", "CD34"), adjacent="AB12CD34")
    html = "<table><tr><td>No.</td><td>Ref.</td></tr><tr><td>AB12CD34</td><td>AB12CD34</td></tr></table>"
    assert _review(source, html) == html.replace("AB12CD34", "AB12 CD34", 1)


def test_multiple_lines_preserve_neighboring_image_and_existing_spacing() -> None:
    """保留相邻格的图片和表格结构，重复回填不增加空格。"""
    source = _part_number_pdf(("1001", "1001N", "4528"))
    html = '<table><tr><td>No.</td><td>Shape</td></tr><tr><td>10011001N4528</td><td><img src="part.png"/></td></tr></table>'
    expected = html.replace("10011001N4528", "1001 1001N 4528")
    assert _review(source, html) == expected
    assert _review(source, expected) == expected


@pytest.mark.parametrize(
    ("lines", "body"),
    [
        (("1582", "1582N"), "<td>15821582M</td><td>0.007 g</td>"),
        (("1582", "1582N"), "<td>1582 1582N</td><td>0.007 g</td>"),
        (("1582", "1582N"), "<td><b>15821582N</b></td><td>0.007 g</td>"),
        (("1582", "1582N"), "<td>15821582N</td>"),
        (("1582", "1582N"), '<td colspan="2">15821582N</td>'),
        (("12.", "34"), "<td>12.34</td><td>0.007 g</td>"),
        (("12.3", "4%"), "<td>12.34%</td><td>0.007 g</td>"),
        (("1e", "1"), "<td>1e1</td><td>0.007 g</td>"),
        (("978730", "2515077"), "<td>9787302515077</td><td>0.007 g</td>"),
        (("configu", "ration"), "<td>configuration</td><td>0.007 g</td>"),
        (("AB&shy;", "CD"), "<td>AB&amp;shy;CD</td><td>0.007 g</td>"),
        (("A1", "A1&shy;", "1"), "<td>A1A1&amp;shy;1</td><td>0.007 g</td>"),
    ],
    ids=[
        "mismatch",
        "already-spaced",
        "markup",
        "missing-cell",
        "merged-cell",
        "decimal",
        "percent",
        "exponent",
        "serial",
        "word",
        "entity",
        "entity-in-code",
    ],
)
def test_preserve_cells_without_unambiguous_boundaries(lines: tuple[str, ...], body: str) -> None:
    """缺失列、富内容、字符不一致和小数续行均不能触发改写。"""
    html = f"<table><tr><td>No.</td><td>Weight</td></tr><tr>{body}</tr></table>"
    assert _review(_part_number_pdf(lines), html) == html


def test_escaped_neighbor_preserves_its_original_source() -> None:
    """跨行 HTML 中相邻的引号实体不影响型号分隔，也不改变转义方式。"""
    html = "<table><tr><td>No.</td><td>Name</td></tr>\n<tr><td>15821582N</td><td>O&#x27;Brien</td></tr></table>"
    assert _review(_part_number_pdf(("1582", "1582N"), adjacent="O'Brien"), html) == html.replace("15821582N", "1582 1582N")


def test_no_grid_keeps_model_output() -> None:
    """缺少表格线时不能仅凭相邻文字行猜测所属单元格。"""
    html = "<table><tr><td>No.</td><td>Weight</td></tr><tr><td>15821582N</td><td>0.007 g</td></tr></table>"
    assert _review(_part_number_pdf(("1582", "1582N"), ruled=False), html) == html
