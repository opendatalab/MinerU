# Copyright (c) Opendatalab. All rights reserved.
"""Check exact financial cells in the native PDF table path with synthetic invoices and contracts."""

from __future__ import annotations

from io import BytesIO
from typing import Literal

from bs4 import BeautifulSoup
from docvortex.document.pdf import PDFDocument
from PIL import Image
import pytest
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf import tables
from mineru.types import BlockType

_PAGE_WIDTH = 440
_PAGE_HEIGHT = 300
_COLUMN_EDGES = (40, 200, 310, 410)
_ROW_EDGES = (240, 208, 176, 144)
_TABLE_BBOX = [
    _COLUMN_EDGES[0] / _PAGE_WIDTH,
    (_PAGE_HEIGHT - _ROW_EDGES[0]) / _PAGE_HEIGHT,
    _COLUMN_EDGES[-1] / _PAGE_WIDTH,
    (_PAGE_HEIGHT - _ROW_EDGES[-1]) / _PAGE_HEIGHT,
]


def _financial_pdf(document_kind: str) -> bytes:
    """Generate rows with aligned grid geometry and repeat the headers on page two."""
    buffer = BytesIO()
    document = Canvas(buffer, pagesize=(_PAGE_WIDTH, _PAGE_HEIGHT), invariant=True)
    if document_kind == "invoice":
        headers = ("Description", "Currency", "Amount")
        pages = (
            (("Onboarding", "USD", "1,234.50"), ("Service credit", "USD", "-34.50")),
            (("Implementation", "EUR", "2,450.07"), ("Billing adjustment", "EUR", "(50.07)")),
        )
    else:
        headers = ("Milestone", "Payment terms", "Amount")
        pages = (
            (("Contract start", "Net 30", "USD 8,000.01"), ("Acceptance", "Net 45", "USD 2,000.09")),
            (("Renewal", "Net 30", "EUR 9,000.55"), ("Training", "Net 15", "EUR 115.10")),
        )
    for page_number, rows in enumerate(pages, 1):
        document.drawString(40, 263, f"Example {document_kind} 001 (page {page_number})")
        for x in _COLUMN_EDGES:
            document.line(x, _ROW_EDGES[0], x, _ROW_EDGES[-1])
        for y in _ROW_EDGES:
            document.line(_COLUMN_EDGES[0], y, _COLUMN_EDGES[-1], y)
        for y, row in zip(_ROW_EDGES[:-1], (headers, *rows), strict=True):
            for left, right, value in zip(_COLUMN_EDGES[:-1], _COLUMN_EDGES[1:], row, strict=True):
                assert document.stringWidth(value, "Helvetica", 12) < right - left - 8
                document.drawString(left + 8, y - 20, value)
        document.showPage()
    document.save()
    return buffer.getvalue()


@pytest.mark.parametrize("effort", ["medium", "high"])
@pytest.mark.parametrize(
    ("document_kind", "expected_pages"),
    [
        pytest.param(
            "invoice",
            [
                [["Description", "Currency", "Amount"], ["Onboarding", "USD", "1,234.50"], ["Service credit", "USD", "-34.50"]],
                [
                    ["Description", "Currency", "Amount"],
                    ["Implementation", "EUR", "2,450.07"],
                    ["Billing adjustment", "EUR", "(50.07)"],
                ],
            ],
            id="invoice-credits",
        ),
        pytest.param(
            "contract",
            [
                [
                    ["Milestone", "Payment terms", "Amount"],
                    ["Contract start", "Net 30", "USD 8,000.01"],
                    ["Acceptance", "Net 45", "USD 2,000.09"],
                ],
                [
                    ["Milestone", "Payment terms", "Amount"],
                    ["Renewal", "Net 30", "EUR 9,000.55"],
                    ["Training", "Net 15", "EUR 115.10"],
                ],
            ],
            id="contract-milestones",
        ),
    ],
)
def test_native_pdf_preserves_financial_cells_across_pages(
    document_kind: str,
    expected_pages: list[list[list[str]]],
    effort: Literal["medium", "high"],
) -> None:
    page_blocks = [[{"type": BlockType.TABLE, "bbox": _TABLE_BBOX.copy(), "angle": 0}] for _ in expected_pages]
    with (
        PDFDocument(_financial_pdf(document_kind)) as document,
        Image.new("RGB", (_PAGE_WIDTH, _PAGE_HEIGHT), "white") as image,
    ):
        result = tables._apply_native_txt_table_priority(
            page_blocks,
            [[], []],
            [document[0], document[1]],
            [{"img_pil": image, "scale": 1.0}] * len(expected_pages),
            effort=effort,
        )

    assert result.total == len(expected_pages)
    assert result.accepted == len(expected_pages)

    for page_index, (blocks, expected_rows) in enumerate(zip(page_blocks, expected_pages, strict=True), 1):
        parsed = BeautifulSoup(blocks[0]["content"], "html.parser")
        actual_rows = [[cell.get_text(strip=True) for cell in row.find_all(["td", "th"])] for row in parsed.select("tr")]
        assert actual_rows == expected_rows, f"page {page_index}, {effort} effort"
