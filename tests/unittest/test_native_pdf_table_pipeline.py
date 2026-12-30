# Copyright (c) Opendatalab. All rights reserved.
"""验证 Native PDF 表格结构恢复和 Flash OCR 表格投影。"""

from __future__ import annotations

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import MagicMock

import numpy as np
import pytest
from docvortex.analyzers.pdf import PDFTablePage, PDFTableResult
from docvortex.document.pdf import PDFDocument, PDFPageTextGeometry, PDFPageVectorGeometry
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf import formulas as pdf_formulas
from mineru.backend.analysis.pdf import layout as pdf_layout
from mineru.backend.analysis.pdf import tables as pdf_tables
from mineru.backend.analysis.pdf import window as pdf_window
from mineru.types import RAW_FORMULA_NUMBER, BBox, BlockType

from mineru.backend.analysis.pdf import ocr as stage_ocr
from mineru.backend.analysis.pdf.text import content as stage_text_content
from mineru.model.runtime import hybrid as hybrid_runtime

_PROJECT_ROOT = Path(__file__).parents[2]


def _build_native_pdf_page(*, width: float = 100.0, height: float = 100.0) -> MagicMock:
    """构造带完整原生表格页面接口的测试替身。"""

    page = MagicMock()
    page.size = (width, height)
    page.get_chars.return_value = []
    page.get_chars_with_geometry.return_value = PDFPageTextGeometry(
        chars=[],
        tight_bboxes={},
        origins={},
    )
    page.get_drawing_lines.return_value = []
    page.get_path_infos.return_value = []
    page.get_vector_geometry.return_value = PDFPageVectorGeometry()
    return page


def test_flash_ocr_projects_table_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 Flash OCR 保持现有 OCR 空间投影路径。"""

    monkeypatch.setattr(hybrid_runtime, "run_ocr_inference", MagicMock(return_value=[[]]))
    monkeypatch.setattr(pdf_tables, "project_ocr_table_text", MagicMock(return_value="OCR TABLE"))
    context = MagicMock()
    context.table_ocr_model = SimpleNamespace(ocr=object())
    model_list = [[{"type": BlockType.TABLE, "bbox": [0.1, 0.1, 0.9, 0.9]}]]
    image = Image.new("RGB", (100, 100), "white")
    try:
        pdf_tables._fill_flash_ocr_table_contents(
            [{"img_pil": image}],
            model_list,
            context,
        )
    finally:
        image.close()

    assert model_list[0][0]["content"] == "OCR TABLE"
    assert hybrid_runtime.run_ocr_inference.call_args.args[0] is context.table_ocr_model.ocr
    context.get_ocr_model.assert_not_called()


def test_medium_native_table_priority_accepts_html_and_removes_internal_text_and_formulas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 Medium 原生命中后原子清理表内文本和公式并保留表外对象。"""

    html = "<table><tbody><tr><td>A</td></tr></tbody></table>"
    recover = MagicMock(return_value=SimpleNamespace(html=html, source="vector_grid", confidence=1.0))
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    table_block = {
        "type": BlockType.TABLE,
        "bbox": [0.1, 0.2, 0.9, 0.8],
        "angle": 0,
    }
    internal_text = {
        "type": BlockType.TEXT,
        "bbox": [0.2, 0.3, 0.8, 0.4],
    }
    internal_equation = {
        "type": BlockType.EQUATION,
        "bbox": [0.2, 0.45, 0.6, 0.55],
    }
    internal_formula_number = {
        "type": RAW_FORMULA_NUMBER,
        "bbox": [0.7, 0.45, 0.8, 0.55],
    }
    outside_equation = {
        "type": BlockType.EQUATION,
        "bbox": [0.01, 0.01, 0.08, 0.08],
    }
    caption = {
        "type": BlockType.TABLE_CAPTION,
        "bbox": [0.1, 0.1, 0.9, 0.18],
        "content": "caption",
    }
    footnote = {
        "type": BlockType.TABLE_FOOTNOTE,
        "bbox": [0.1, 0.82, 0.9, 0.9],
        "content": "footnote",
    }
    layout_res = [
        {"label": "table", "bbox": [10, 40, 90, 160]},
        {"label": "inline_formula", "bbox": [20, 70, 30, 80]},
        {"label": "display_formula", "bbox": [40, 90, 60, 110]},
        {"label": "formula_number", "bbox": [70, 90, 80, 110]},
        {"label": "inline_formula", "bbox": [1, 1, 5, 5]},
    ]
    model_list = [[outside_equation, caption, table_block, internal_text, internal_equation, internal_formula_number, footnote]]
    page = _build_native_pdf_page(width=100.0, height=200.0)
    image = Image.new("RGB", (100, 200), "white")
    try:
        summary = pdf_tables._apply_native_txt_table_priority(
            model_list,
            [layout_res],
            [page],
            [{"img_pil": image, "scale": 2.0}],
            effort="medium",
        )
    finally:
        image.close()

    assert table_block["content"] == html
    assert model_list == [[outside_equation, caption, table_block, footnote]]
    assert [item["label"] for item in layout_res] == ["table", "inline_formula"]
    assert pdf_formulas._build_formula_inputs([layout_res]) == [
        [
            {
                "label": "inline_formula",
                "bbox": [1, 1, 5, 5],
                "score": 0.0,
                "latex": "",
            }
        ]
    ]
    assert summary == pdf_tables._NativeTablePrioritySummary(
        total=1,
        accepted=1,
        removed_internal_text=1,
        removed_formula_blocks=2,
        removed_formula_layout_items=3,
    )
    table_page = recover.call_args.args[0]
    assert recover.call_args.args[1] == pytest.approx((10.0, 40.0, 90.0, 160.0))
    assert table_page.page_size == (100.0, 200.0)
    assert recover.call_args.kwargs["angle"] == 0
    page.get_chars_with_geometry.assert_called_once_with()
    page.get_vector_geometry.assert_called_once_with()
    page.get_drawing_lines.assert_not_called()
    page.get_path_infos.assert_not_called()


@pytest.mark.parametrize(
    ("extra_blocks", "layout_res"),
    [
        ([{"type": BlockType.IMAGE, "bbox": [0.2, 0.2, 0.4, 0.4]}], []),
        ([{"type": BlockType.CODE, "bbox": [0.2, 0.2, 0.4, 0.4]}], []),
    ],
)
def test_hybrid_native_table_priority_falls_back_for_complex_content(
    monkeypatch: pytest.MonkeyPatch,
    extra_blocks: list[dict[str, object]],
    layout_res: list[dict[str, object]],
) -> None:
    """验证 Medium 图片和代码复杂内容继续保留现有模型回落。"""

    recover = MagicMock()
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    table_block = {
        "type": BlockType.TABLE,
        "bbox": [0.1, 0.1, 0.9, 0.9],
        "angle": 0,
    }
    image = Image.new("RGB", (100, 100), "white")
    try:
        summary = pdf_tables._apply_native_txt_table_priority(
            [[table_block, *extra_blocks]],
            [[*layout_res]],
            [_build_native_pdf_page()],
            [{"img_pil": image, "scale": 1.0}],
            effort="medium",
        )
    finally:
        image.close()

    assert "content" not in table_block
    assert summary == pdf_tables._NativeTablePrioritySummary(
        total=1,
        complex_fallbacks=1,
    )
    recover.assert_not_called()


def test_high_native_table_priority_ignores_layout_formula_and_removes_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 High 不采信 layout 公式框，并在原生命中后移除重复对象。"""

    html = "<table><tbody><tr><td>T</td></tr></tbody></table>"
    recover = MagicMock(return_value=SimpleNamespace(html=html, source="vector_grid", confidence=1.0))
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    table_block = {"type": BlockType.TABLE, "bbox": [0.1, 0.1, 0.9, 0.9], "angle": 0}
    equation_block = {"type": BlockType.EQUATION, "bbox": [0.2, 0.2, 0.4, 0.4]}
    layout_res = [{"label": "inline_formula", "bbox": [20, 20, 40, 40]}]
    page_blocks = [table_block, equation_block]
    image = Image.new("RGB", (100, 100), "white")
    try:
        summary = pdf_tables._apply_native_txt_table_priority(
            [page_blocks],
            [layout_res],
            [_build_native_pdf_page()],
            [{"img_pil": image, "scale": 1.0}],
            effort="high",
        )
    finally:
        image.close()

    assert table_block["content"] == html
    assert page_blocks == [table_block]
    assert layout_res == []
    assert summary == pdf_tables._NativeTablePrioritySummary(
        total=1,
        accepted=1,
        removed_formula_blocks=1,
        removed_formula_layout_items=1,
    )
    vlm_blocks, accepted_tables = pdf_tables._split_vlm_input_blocks([page_blocks])
    assert vlm_blocks == [[]]
    assert accepted_tables == [[table_block]]
    recover.assert_called_once()


@pytest.mark.parametrize("effort", ["medium", "high"])
@pytest.mark.parametrize("angle", [90, 180, 270])
def test_hybrid_native_table_priority_attempts_rotated_table(
    monkeypatch: pytest.MonkeyPatch,
    effort: Literal["medium", "high"],
    angle: int,
) -> None:
    """验证 Medium/High 会把标准旋转角传入原生表格恢复器。"""

    html = "<table><tbody><tr><td>rotated</td></tr></tbody></table>"
    recover = MagicMock(return_value=SimpleNamespace(html=html, source="vector_grid", confidence=1.0))
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    table_block = {
        "type": BlockType.TABLE,
        "bbox": [0.1, 0.1, 0.9, 0.9],
        "angle": angle,
    }
    image = Image.new("RGB", (100, 100), "white")
    try:
        summary = pdf_tables._apply_native_txt_table_priority(
            [[table_block]],
            [[]],
            [_build_native_pdf_page()],
            [{"img_pil": image, "scale": 1.0}],
            effort=effort,
        )
    finally:
        image.close()

    assert table_block["content"] == html
    assert summary == pdf_tables._NativeTablePrioritySummary(
        total=1,
        accepted=1,
    )
    recover.assert_called_once()
    assert recover.call_args.kwargs["angle"] == angle


@pytest.mark.parametrize("effort", ["medium", "high"])
def test_hybrid_native_table_priority_accepts_real_rotated_table(
    effort: Literal["medium", "high"],
) -> None:
    """验证真实 270 度表格在 Medium/High 中都能直接生成原生 HTML。"""

    # 仅保留此宿主集成用例需要的真值，完整表格清单归 DocVortex 维护。
    target = {"page_index": 4, "bbox": [0.117, 0.125, 0.431, 0.891], "angle": 270, "rows": 11}
    pdf_path = _PROJECT_ROOT / "demo/pdfs/demo1.pdf"
    with PDFDocument(pdf_path.read_bytes()) as document:
        page = document[target["page_index"]]
        image = Image.new("RGB", (round(page.size[0]), round(page.size[1])), "white")
        table_block = {
            "type": BlockType.TABLE,
            "bbox": target["bbox"],
            "angle": target["angle"],
        }
        try:
            summary = pdf_tables._apply_native_txt_table_priority(
                [[table_block]],
                [[]],
                [page],
                [{"img_pil": image, "scale": 1.0}],
                effort=effort,
            )
        finally:
            image.close()

    assert summary == pdf_tables._NativeTablePrioritySummary(total=1, accepted=1)
    assert table_block["content"].count("<tr>") == target["rows"]
    assert table_block["content"].startswith("<table><tbody>")


def test_hybrid_native_table_priority_keeps_none_and_exception_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证规则拒绝或异常时逐表保留现有模型路径。"""

    recover = MagicMock(side_effect=[None, pdf_tables.PDFTableRecoveryError("broken")])
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    tables = [
        {"type": BlockType.TABLE, "bbox": [0.05, 0.1, 0.45, 0.9], "angle": 270},
        {"type": BlockType.TABLE, "bbox": [0.55, 0.1, 0.95, 0.9], "angle": 90},
    ]
    equation_block = {"type": BlockType.EQUATION, "bbox": [0.1, 0.2, 0.3, 0.4]}
    page_blocks = [tables[0], equation_block, tables[1]]
    layout_res = [{"label": "inline_formula", "bbox": [10, 20, 30, 40]}]
    page = _build_native_pdf_page()
    image = Image.new("RGB", (100, 100), "white")
    try:
        summary = pdf_tables._apply_native_txt_table_priority(
            [page_blocks],
            [layout_res],
            [page],
            [{"img_pil": image, "scale": 1.0}],
            effort="medium",
        )
    finally:
        image.close()

    assert all("content" not in block for block in tables)
    assert page_blocks == [tables[0], equation_block, tables[1]]
    assert layout_res == [{"label": "inline_formula", "bbox": [10, 20, 30, 40]}]
    assert summary == pdf_tables._NativeTablePrioritySummary(
        total=2,
        rejected=1,
        errors=1,
    )
    assert recover.call_count == 2
    assert [call.kwargs["angle"] for call in recover.call_args_list] == [270, 90]
    page.get_chars_with_geometry.assert_called_once_with()


def _missed_table_layout() -> list[dict[str, Any]]:
    """模拟财报两行标题跨列的版面，图题与首个正文块之间留出漏掉的表头。"""
    return [
        {"label": "inline_formula", "bbox": [10, 5, 20, 10]},
        {"label": "figure_title", "bbox": [10, 15, 50, 20]},
        {"label": "text", "bbox": [10, 30, 190, 50]},
        {"label": "paragraph_title", "bbox": [10, 60, 30, 80]},
        {"label": "paragraph_title", "bbox": [11, 60, 130, 72]},
        {"label": "text", "bbox": [35, 72, 190, 115]},
        {"label": "paragraph_title", "bbox": [10, 120, 30, 140]},
        {"label": "paragraph_title", "bbox": [11, 120, 130, 132]},
        {"label": "text", "bbox": [35, 132, 190, 170]},
        {"label": "vision_footnote", "bbox": [10, 180, 90, 190]},
    ]


@pytest.mark.parametrize("effort", ["medium", "high"])
def test_native_table_probe_replaces_only_confirmed_body(
    monkeypatch: pytest.MonkeyPatch, effort: Literal["medium", "high"]
) -> None:
    """只在成功后用表体替换区间内的文本，未生成块的公式不影响插入顺序。"""
    layout = _missed_table_layout()
    html = "<table><tr><td>名称</td><td>观点</td></tr><tr><td>A</td><td>B</td></tr></table>"
    recover = MagicMock(return_value=SimpleNamespace(html=html, confidence=1.0, source="sparse_multiline"))
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    with Image.new("RGB", (200, 200)) as image:
        blocks = pdf_layout._build_vl_style_layout_blocks([layout], [image])[0]
        caption, note = blocks[0], blocks[-1]
        summary = pdf_tables._apply_native_txt_table_priority(
            [blocks], [layout], [_build_native_pdf_page()], [{"img_pil": image, "scale": 2.0}], effort=effort
        )
    assert recover.call_args.args[1] == pytest.approx([5, 10, 95, 90])
    assert blocks == [caption, {"type": BlockType.TABLE, "bbox": [0.05, 0.1, 0.95, 0.9], "angle": 0, "content": html}, note]
    assert layout == _missed_table_layout()
    assert summary == pdf_tables._NativeTablePrioritySummary(total=1, accepted=1, removed_internal_text=7)


@pytest.mark.parametrize(
    "result",
    [
        None,
        pdf_tables.PDFTableRecoveryError("broken"),
        SimpleNamespace(html="<table><tr><td>A</td><td>B</td></tr></table>", confidence=1.0),
        SimpleNamespace(html="<table><tr><td>A</td></tr><tr><td>B</td></tr></table>", confidence=1.0),
        SimpleNamespace(html="<table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>", confidence=0.9),
    ],
)
def test_native_table_probe_rejection_preserves_blocks(monkeypatch: pytest.MonkeyPatch, result: Any) -> None:
    """拒绝、异常和结构证据不足时原块不变，临时表格也不向后传递。"""
    layout = _missed_table_layout()
    monkeypatch.setattr(pdf_tables, "recover_table_region", MagicMock(side_effect=[result]))
    with Image.new("RGB", (200, 200)) as image:
        blocks = pdf_layout._build_vl_style_layout_blocks([layout], [image])[0]
        original = deepcopy(blocks)
        summary = pdf_tables._apply_native_txt_table_priority(
            [blocks], [layout], [_build_native_pdf_page()], [{"img_pil": image}], effort="medium"
        )
    assert summary.total == summary.rejected + summary.errors == 1
    assert blocks == original
    assert layout == _missed_table_layout()


def test_native_table_probe_skips_ambiguous_layouts() -> None:
    """单个正文、缺失图注、已有表格或区间外的公式都不能构成无框表候选。"""
    layout = _missed_table_layout()
    for items in (
        layout[:3] + layout[-1:],
        layout[:-1],
        layout[:5] + [{"label": "table", "bbox": [35, 72, 190, 115]}] + layout[6:],
        layout + [{"label": "inline_formula", "bbox": [25, 40, 45, 50]}],
        layout[:2] + [dict(layout[2], bbox=[10, 18, 190, 58])] + layout[3:],
    ):
        with Image.new("RGB", (200, 200)) as image:
            blocks = pdf_layout._build_vl_style_layout_blocks([items], [image])[0]
            table_page = pdf_tables.prepare_table_page(_build_native_pdf_page())
            assert pdf_tables._native_table_probes(blocks, items, image.size, table_page) == []


@pytest.mark.parametrize("labels", [("text", "paragraph_title"), ("figure_title",), ("vision_footnote",)])
def test_native_probe_keeps_ordinary_pages_lazy(monkeypatch: pytest.MonkeyPatch, labels: tuple[str, ...]) -> None:
    """仅有正文或孤立标注时，不能提前打开原生字符、矢量或快照。"""
    layout = [{"label": label, "bbox": [10, 10, 90, 30]} for label in labels]
    page = _build_native_pdf_page()
    prepare = MagicMock()
    monkeypatch.setattr(pdf_tables, "prepare_table_page", prepare)
    with Image.new("RGB", (100, 100)) as image:
        blocks = pdf_layout._build_vl_style_layout_blocks([layout], [image])
        summary = pdf_tables._apply_native_txt_table_priority(blocks, [layout], [page], [{"img_pil": image}], effort="medium")
    assert summary == pdf_tables._NativeTablePrioritySummary()
    prepare.assert_not_called()
    page.get_vector_geometry.assert_not_called()
    page.get_chars_with_geometry.assert_not_called()
    page.get_snapshot.assert_not_called()


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_real_vector_table_precedes_bracket_at_any_dpi(scale: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """不同 DPI 下恢复框均包住越界正文，成功后不再尝试图题与图注之间的候选。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(200, 200))
    canvas.grid([20, 100, 180], [40, 100, 160])
    for y in (65, 125):
        canvas.drawString(30, y, "Hello")
        canvas.drawString(120, y, "World")
    canvas.save()
    layout = [
        {"label": label, "bbox": [v * scale for v in box]}
        for label, box in [
            ("figure_title", (20, 10, 180, 30)),
            ("text", (18, 50, 175, 85)),
            ("paragraph_title", (25, 110, 180, 150)),
            ("vision_footnote", (20, 170, 180, 190)),
        ]
    ]
    recover = MagicMock(wraps=pdf_tables.recover_table_region)
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    with PDFDocument(stream.getvalue()) as document, document.render_page(0, scale=scale).pil_image as image:
        blocks = pdf_layout._build_vl_style_layout_blocks([layout], [image])[0]
        caption, note = blocks[0], blocks[-1]
        summary = pdf_tables._apply_native_txt_table_priority(
            [blocks], [layout], [document[0]], [{"img_pil": image, "scale": scale}], effort="high"
        )
    recover.assert_called_once()
    assert recover.call_args.args[1] == pytest.approx((18, 39.5, 180, 160.5))
    assert recover.call_args.kwargs["angle"] == 0
    assert summary == pdf_tables._NativeTablePrioritySummary(total=1, accepted=1, removed_internal_text=2)
    assert len(blocks) == 3 and blocks[0] is caption and blocks[2] is note
    assert blocks[1]["bbox"] == [0.09, 0.198, 0.9, 0.802]
    assert blocks[1]["content"].count("<tr><td>Hello</td><td>World</td></tr>") == 2


@pytest.mark.parametrize("rules", [(40, 70, 160), (40, 70), (40, 95)], ids=["full", "one-row", "two-rows"])
def test_real_native_table_recovers_all_rows_and_sign(rules: tuple[int, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    """三线表须保留横线左侧的负号，横线仅包住前一行或两行时仍须优先恢复完整四行。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(200, 200))
    canvas.setFont("Helvetica", 9)
    for y in rules:
        canvas.line(20, 200 - y, 180, 200 - y)
    rows = [("Value", "Item", "Cost"), ("-1500", "Apple", "50"), ("1700", "Banana", "40"), ("1200", "Mango", "30")]
    layout = [{"label": "figure_title", "bbox": [20, 10, 180, 30]}]
    for i, row in enumerate(rows):
        y = 60 + i * 25
        for x, value in zip((18, 80, 140), row, strict=True):
            canvas.drawString(x, 200 - y, value)
        layout.append({"label": "text", "bbox": [18, y - 10, 180, y + 3]})
    layout.append({"label": "vision_footnote", "bbox": [20, 170, 180, 190]})
    canvas.save()

    recover = pdf_tables.recover_table_region
    attempts: list[tuple[BBox, PDFTableResult | None]] = []

    def record_recovery(page: PDFTablePage, bbox: BBox, *, angle: int) -> PDFTableResult | None:
        """记录真实恢复结果，核对候选顺序和最终置信度。"""
        result = recover(page, bbox, angle=angle)
        attempts.append((bbox, result))
        return result

    monkeypatch.setattr(pdf_tables, "recover_table_region", record_recovery)
    with PDFDocument(stream.getvalue()) as document, document.render_page(0, scale=1).pil_image as image:
        blocks = pdf_layout._build_vl_style_layout_blocks([layout], [image])[0]
        caption, note = blocks[0], blocks[-1]
        summary = pdf_tables._apply_native_txt_table_priority(
            [blocks], [layout], [document[0]], [{"img_pil": image}], effort="high"
        )
    assert summary == pdf_tables._NativeTablePrioritySummary(total=1, accepted=1, removed_internal_text=4)
    ((bbox, result),) = attempts
    assert bbox == pytest.approx((18, 39.5, 180, 160.5) if rules[-1] == 160 else (18, 30, 180, 170))
    assert result is not None and result.confidence == 1.0
    assert len(blocks) == 3 and blocks[0] is caption and blocks[-1] is note
    assert blocks[1]["type"] == BlockType.TABLE
    html = blocks[1]["content"]
    assert "<td>-1500</td>" in html
    assert html.count("<tr>") == len(rows)
    assert all(f"<td>{value}</td>" in html for row in rows for value in row)


def _rule_page(*ys: float) -> Any:
    """构造以点为单位的横线和空字符几何，便于独立验证探测约束。"""
    return SimpleNamespace(
        page_size=(200, 200),
        drawing_lines=[SimpleNamespace(orientation="horizontal", bbox=(20, y, 180, y)) for y in ys],
        geometry=PDFPageTextGeometry(chars=[], tight_bboxes={}, origins={}),
    )


def test_probe_recovery_covers_outward_rounding() -> None:
    """归一化向外取整时，恢复范围也必须覆盖最终用于删除正文的像素框。"""
    (probe,) = pdf_tables._native_table_probes([], [], (400, 400), _rule_page(40.05, 80, 119.95))
    assert probe["table_bbox"] == (40, 80, 360, 240)
    assert probe["point_bbox"] == (20, 40, 180, 120)


def test_rule_bands_exclude_margins_split_barriers_and_require_evidence() -> None:
    """重复描边不算第三条线，页边分隔线不入表，两线表需标注或至少十个未归属字符。"""
    page = _rule_page(10, 40, 41, 70, 110, 140, 160, 190)
    layout = [("image", (30, 80, 150, 100))]
    bands = pdf_tables._vector_table_bands
    assert bands(page, layout) == [(20, 110, 180, 160)]
    caption = ("figure_title", (30, 20, 150, 30))
    assert bands(page, [caption, *layout]) == [(20, 40, 180, 70), (20, 110, 180, 160)]
    margins = [("header_image", (0, 5, 200, 38)), ("number", (50, 163, 100, 175))]
    assert bands(page, [*margins, *layout]) == []
    page.geometry.chars.extend({"char": "A", "bbox": (30 + i, 45, 31 + i, 50)} for i in range(10))
    assert len(bands(page, [("text", (30, 45, 31, 50)), *layout])) == 1
    assert len(bands(page, layout)) == 2


@pytest.mark.parametrize(
    ("label", "box"),
    [
        ("inline_formula", (50, 60, 80, 80)),
        ("abstract", (50, 60, 80, 80)),
        ("text", (10, 60, 50, 80)),
        ("text", (5, 60, 170, 80)),
        ("figure_title", (20, 20, 140, 39)),
    ],
)
def test_rule_band_rejects_unsafe_replacement(label: str, box: tuple[int, int, int, int]) -> None:
    """不可替换对象、只覆盖局部的正文、超限扩张或扩张侵入图题时都不应探测。"""
    layout = [{"label": label, "bbox": box}, {"label": "text", "bbox": [20, 37, 180, 100]}]
    with Image.new("RGB", (200, 200)) as image:
        blocks = pdf_layout._build_vl_style_layout_blocks([layout], [image])[0]
        assert pdf_tables._native_table_probes(blocks, layout, image.size, _rule_page(40, 80, 120)) == []


def test_explicit_table_shares_page_with_missed_vector_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """无图题时也能借用显式表的页面原语，三线表插在漏检区域的阅读位置。"""
    layout = [
        {"label": "table", "bbox": [20, 10, 180, 50]},
        {"label": "text", "bbox": [20, 170, 180, 180]},
    ]
    html = "<table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>"
    prepare = MagicMock(return_value=_rule_page(80, 110, 140))
    recover = MagicMock(side_effect=[None, SimpleNamespace(html=html, confidence=1.0, source="vector_grid")])
    monkeypatch.setattr(pdf_tables, "prepare_table_page", prepare)
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    with Image.new("RGB", (200, 200)) as image:
        blocks = pdf_layout._build_vl_style_layout_blocks([layout], [image])[0]
        explicit, text = blocks
        summary = pdf_tables._apply_native_txt_table_priority(
            [blocks], [layout], [_build_native_pdf_page()], [{"img_pil": image}], effort="medium"
        )
    prepare.assert_called_once()
    assert summary == pdf_tables._NativeTablePrioritySummary(total=2, accepted=1, rejected=1)
    assert blocks == [explicit, {"type": BlockType.TABLE, "bbox": [0.1, 0.4, 0.9, 0.7], "content": html, "angle": 0}, text]
    assert "content" not in explicit


def test_probe_preparation_error_is_counted_without_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    """仅有标注候选时，原语读取异常也须计入统计并完整保留正文。"""
    layout = _missed_table_layout()
    monkeypatch.setattr(pdf_tables, "prepare_table_page", MagicMock(side_effect=ValueError("geometry")))
    with Image.new("RGB", (200, 200)) as image:
        blocks = pdf_layout._build_vl_style_layout_blocks([layout], [image])[0]
        original = deepcopy(blocks)
        summary = pdf_tables._apply_native_txt_table_priority(
            [blocks], [layout], [_build_native_pdf_page()], [{"img_pil": image}], effort="medium"
        )
    assert summary == pdf_tables._NativeTablePrioritySummary(total=1, errors=1)
    assert blocks == original and layout == _missed_table_layout()


def test_native_probe_inserts_multiple_tables_in_reading_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """版面顺序与横线顺序相反，漏掉整个表体时按图题插入，无框表按首个被替换块插入。"""
    layout = [
        {"label": "figure_title", "bbox": [20, 110, 180, 120]},
        {"label": "text", "bbox": [20, 130, 180, 145]},
        {"label": "text", "bbox": [20, 150, 180, 165]},
        {"label": "vision_footnote", "bbox": [20, 170, 180, 180]},
        {"label": "figure_title", "bbox": [20, 10, 180, 20]},
        {"label": "vision_footnote", "bbox": [20, 90, 180, 100]},
    ]
    html = "<table><tr><td>A</td><td>B</td></tr><tr><td>C</td><td>D</td></tr></table>"
    monkeypatch.setattr(pdf_tables, "prepare_table_page", MagicMock(return_value=_rule_page(30, 80)))
    recover = MagicMock(return_value=SimpleNamespace(html=html, confidence=1.0, source="vector_grid"))
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    with Image.new("RGB", (200, 200)) as image:
        blocks = pdf_layout._build_vl_style_layout_blocks([layout], [image])[0]
        first, note, second, source = blocks[0], blocks[3], blocks[4], blocks[5]
        summary = pdf_tables._apply_native_txt_table_priority(
            [blocks], [layout], [_build_native_pdf_page()], [{"img_pil": image}], effort="high"
        )
    assert summary == pdf_tables._NativeTablePrioritySummary(total=2, accepted=2, removed_internal_text=2)
    assert [block for block in blocks if block["type"] != BlockType.TABLE] == [first, note, second, source]
    assert [blocks[i]["bbox"] for i in (1, 4)] == [[0.1, 0.6, 0.9, 0.85], [0.1, 0.15, 0.9, 0.4]]


def test_medium_table_tasks_skip_native_html_and_keep_model_fallback() -> None:
    """验证 Medium 只为未命中的表格构造 OCR 和结构模型任务。"""

    native_table = {
        "type": BlockType.TABLE,
        "bbox": [0.0, 0.0, 0.4, 1.0],
        "angle": 0,
        "content": "<table><tbody><tr><td>native</td></tr></tbody></table>",
    }
    fallback_table = {
        "type": BlockType.TABLE,
        "bbox": [0.6, 0.0, 1.0, 1.0],
        "angle": 0,
    }

    tasks = pdf_tables._collect_medium_table_tasks(
        [[native_table, fallback_table]],
        [[]],
        [np.zeros((40, 100, 3), dtype=np.uint8)],
    )

    assert len(tasks) == 1
    assert tasks[0]["table_block"] is fallback_table
    assert native_table["content"].startswith("<table>")


@pytest.mark.parametrize("effort", ["medium", "high"])
def test_rejected_native_structure_keeps_table_members_for_model_fallback(
    monkeypatch: pytest.MonkeyPatch,
    effort: Literal["medium", "high"],
) -> None:
    """同页混合接受与拒绝时，被拒绝表的正文和公式必须完整留给现有模型路径。"""
    html = "<table><tbody><tr><td>accepted</td></tr></tbody></table>"
    recover = MagicMock(side_effect=[SimpleNamespace(html=html, source="sparse_multiline", confidence=1.0), None])
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    accepted_table = {"type": BlockType.TABLE, "bbox": [0.05, 0.1, 0.45, 0.9], "angle": 0}
    rejected_table = {"type": BlockType.TABLE, "bbox": [0.55, 0.1, 0.95, 0.9], "angle": 0}
    internal_text = {"type": BlockType.TEXT, "bbox": [0.6, 0.2, 0.9, 0.3]}
    internal_formula = {"type": BlockType.EQUATION, "bbox": [0.6, 0.4, 0.7, 0.5]}
    layout = [{"label": "inline_formula", "bbox": [60, 40, 70, 50]}]
    blocks = [[accepted_table, rejected_table, internal_text, internal_formula]]
    with Image.new("RGB", (100, 100), "white") as image:
        summary = pdf_tables._apply_native_txt_table_priority(
            blocks,
            [layout],
            [_build_native_pdf_page()],
            [{"img_pil": image, "scale": 1.0}],
            effort=effort,
        )

    assert summary == pdf_tables._NativeTablePrioritySummary(total=2, accepted=1, rejected=1)
    assert recover.call_count == 2
    assert blocks == [[accepted_table, rejected_table, internal_text, internal_formula]]
    assert layout == [{"label": "inline_formula", "bbox": [60, 40, 70, 50]}]
    assert accepted_table["content"] == html
    assert "content" not in rejected_table
    if effort == "high":
        vlm_blocks, accepted_tables = pdf_tables._split_vlm_input_blocks(blocks)
        assert vlm_blocks == [[rejected_table, internal_text, internal_formula]]
        assert accepted_tables == [[accepted_table]]
    else:
        tasks = pdf_tables._collect_medium_table_tasks(blocks, [layout], [np.zeros((100, 100, 3), dtype=np.uint8)])
        assert len(tasks) == 1
        assert tasks[0]["table_block"] is rejected_table


def test_medium_formula_processing_skips_mfr_after_native_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证原生命中清空公式输入后不再加载或调用 Medium MFR。"""

    native_table = {
        "type": BlockType.TABLE,
        "bbox": [0.1, 0.1, 0.9, 0.9],
        "content": "<table><tbody><tr><td>native formula text</td></tr></tbody></table>",
    }
    model_list = [[native_table]]
    image = Image.new("RGB", (100, 100), "white")
    local_model_context = MagicMock()
    local_model_context.mfr_model = MagicMock()
    medium_table_recognition = MagicMock()
    monkeypatch.setattr(pdf_tables, "_apply_medium_table_recognition", medium_table_recognition)
    monkeypatch.setattr(pdf_formulas, "_apply_medium_display_formula_results", MagicMock())
    monkeypatch.setattr(pdf_formulas, "_apply_medium_formula_number_ocr", MagicMock())
    monkeypatch.setattr(stage_ocr, "_ocr_det", MagicMock(return_value=[[]]))
    monkeypatch.setattr(
        stage_text_content,
        "_fill_window_block_content_and_lines",
        MagicMock(return_value=model_list),
    )

    try:
        result = pdf_window._process_text_and_formulas(
            [{"img_pil": image, "scale": 1.0}],
            [_build_native_pdf_page()],
            model_list,
            "txt",
            "medium",
            local_model_context,
            [[]],
        )
    finally:
        image.close()

    assert result is model_list
    local_model_context.mfr_model.batch_predict.assert_not_called()
    assert medium_table_recognition.call_args.args[2] == [[]]


def test_high_native_tables_restore_source_order_and_drop_private_marker() -> None:
    """验证 High 原生表格按源顺序回插且临时字段不进入 ModelJson。"""

    blocks = [
        {"type": BlockType.TEXT, "bbox": [0.0, 0.0, 1.0, 0.1]},
        {
            "type": BlockType.TABLE,
            "bbox": [0.0, 0.1, 1.0, 0.4],
            "content": "<table><tbody><tr><td>native</td></tr></tbody></table>",
        },
        {"type": BlockType.TABLE_CAPTION, "bbox": [0.0, 0.4, 1.0, 0.5]},
        {"type": BlockType.TABLE, "bbox": [0.0, 0.5, 1.0, 0.9]},
    ]

    vlm_blocks, accepted_tables = pdf_tables._split_vlm_input_blocks([blocks])
    assert [block["type"] for block in vlm_blocks[0]] == [
        BlockType.TEXT,
        BlockType.TABLE_CAPTION,
        BlockType.TABLE,
    ]

    vlm_blocks[0][-1]["content"] = "<table><tbody><tr><td>fallback</td></tr></tbody></table>"
    restored = pdf_tables._restore_local_blocks(vlm_blocks, accepted_tables)
    converted = pdf_layout._convert_vlm_results_to_model_list(restored)

    assert [block["type"] for block in converted[0]] == [
        BlockType.TEXT,
        BlockType.TABLE,
        BlockType.TABLE_CAPTION,
        BlockType.TABLE,
    ]
    assert converted[0][1]["content"].endswith("native</td></tr></tbody></table>")
    assert converted[0][3]["content"].endswith("fallback</td></tr></tbody></table>")
    assert all(pdf_tables._VLM_SOURCE_ORDER_KEY not in block for block in converted[0])


def test_vlm_restores_seals_after_absorbing_ordinary_images() -> None:
    """表内普通插图被吸收后，章与原生表仍各归原位，纯印章页不能丢失。"""
    seal = {"type": "image", "sub_type": "seal", "bbox": [0.4, 0.3, 0.6, 0.5]}
    native = {"type": "table", "content": "<table><tr><td>A</td></tr></table>"}
    page = [{"type": "table"}, {"type": "image"}, seal, native, {"type": "text"}, dict(seal)]
    inputs, held = pdf_tables._split_vlm_input_blocks([page, [dict(seal)]])
    assert [[b["type"] for b in blocks] for blocks in inputs] == [["table", "image", "text"], []]
    inputs[0].pop(1)
    restored = pdf_layout._convert_vlm_results_to_model_list(pdf_tables._restore_local_blocks(inputs, held))
    assert [[b.get("sub_type", b["type"]) for b in blocks] for blocks in restored] == [
        ["table", "seal", "table", "text", "seal"],
        ["seal"],
    ]
    assert all(pdf_tables._VLM_SOURCE_ORDER_KEY not in block for blocks in restored for block in blocks)


def test_high_txt_window_excludes_native_table_from_vlm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 High TXT 只把规则回落表送入 VLM，并原位保留命中表。"""

    native_html = "<table><tbody><tr><td>native</td></tr></tbody></table>"
    fallback_html = "<table><tbody><tr><td>fallback</td></tr></tbody></table>"
    layout_results = [
        [
            {"label": "table", "bbox": [0, 0, 40, 100], "angle": 0},
            {"label": "seal", "bbox": [63, 35, 87, 60]},
            {"label": "table", "bbox": [60, 0, 100, 100], "angle": 0},
        ]
    ]
    page_image = Image.new("RGB", (100, 100), "white")
    fake_document = MagicMock(page_count=1)
    fake_document.__getitem__.return_value = _build_native_pdf_page()
    hybrid_model = MagicMock()
    hybrid_model.layout_model.batch_predict.return_value = layout_results
    vlm_predictor = MagicMock()
    cached_geometry = PDFPageTextGeometry(chars=[], tight_bboxes={}, origins={})

    def fake_native_priority(
        model_list: list[list[dict[str, object]]],
        _images_layout_res: object,
        _pdf_pages: object,
        _images_list: object,
        *,
        effort: object,
        page_text_geometries: object,
        page_vector_geometries: object,
    ) -> object:
        """只命中首个表格，构造同页混合短路场景。"""

        assert effort == "high"
        assert model_list[0][1]["sub_type"] == "seal"
        assert isinstance(page_text_geometries, list)
        page_text_geometries[0] = cached_geometry
        model_list[0][0]["content"] = native_html
        return pdf_tables._NativeTablePrioritySummary(total=2, accepted=1, rejected=1)

    def fake_high_extract(*, blocks_list: list[list[dict[str, object]]], **_kwargs: object) -> object:
        """校验 VLM 只收到回落表，并模拟现有模型 HTML。"""

        assert len(blocks_list[0]) == 1
        assert blocks_list[0][0]["bbox"] == [0.6, 0.0, 1.0, 1.0]
        blocks_list[0][0]["content"] = fallback_html
        return blocks_list

    def keep_window_model_list(
        _images_list: object,
        _pdf_pages: object,
        model_list: list[list[dict[str, object]]],
        _parse_mode: object,
        _effort: object,
        _local_model_context: object,
        _images_layout_res: object,
        _page_text_geometries: object,
        *,
        page_vector_geometries: object,
        np_images: object,
        recognized_inline_formulas: object = None,
    ) -> list[list[dict[str, object]]]:
        """跳过与本测试无关的正文和公式回填。"""

        assert isinstance(_page_text_geometries, list)
        assert _page_text_geometries[0] is cached_geometry
        return model_list

    vlm_predictor.batch_extract_with_layout.side_effect = fake_high_extract
    monkeypatch.setattr(pdf_window, "_configured_window_size", lambda default: 1)
    monkeypatch.setattr(
        pdf_window,
        "load_images_from_pdf_bytes_range",
        MagicMock(return_value=[{"img_pil": page_image, "scale": 1.0}]),
    )
    monkeypatch.setattr(pdf_tables, "_apply_table_orientations", MagicMock())
    monkeypatch.setattr(pdf_tables, "_apply_native_txt_table_priority", fake_native_priority)
    monkeypatch.setattr(pdf_window, "_process_text_and_formulas", keep_window_model_list)
    hybrid_model.seal_model.ocr.return_value = [[[None, ("合同专用章", 1.0)]]]
    monkeypatch.setattr(pdf_window, "_attach_visual_block_images", MagicMock())

    result = pdf_window.process_pdf_windows(
        b"fake-pdf",
        fake_document,
        effort="high",
        parse_mode="txt",
        image_analysis=False,
        flash_txt_mode=False,
        hybrid_model=hybrid_model,
        vlm_predictor=vlm_predictor,
    )

    assert [block["content"] for block in result[0]] == [native_html, "合同专用章", fallback_html]
    hybrid_model.seal_model.ocr.assert_called_once()
    assert all(pdf_tables._VLM_SOURCE_ORDER_KEY not in block for block in result[0])
    vlm_predictor.batch_extract_with_layout.assert_called_once()
    with pytest.raises(ValueError, match="closed image"):
        page_image.getpixel((0, 0))


def test_table_materialization_failure_is_not_silently_downgraded(monkeypatch: pytest.MonkeyPatch) -> None:
    """保留原有边界：结构恢复失败可回退，HTML 物化异常仍向调用方传播。"""
    monkeypatch.setattr(pdf_tables, "recover_table_region", MagicMock(side_effect=ValueError("materialization")))
    with Image.new("RGB", (100, 100), "white") as image:
        with pytest.raises(ValueError, match="materialization"):
            pdf_tables._apply_native_txt_table_priority(
                [[{"type": BlockType.TABLE, "bbox": [0.1, 0.1, 0.9, 0.9]}]],
                [[]],
                [_build_native_pdf_page()],
                [{"img_pil": image, "scale": 1.0}],
                effort="medium",
            )


@pytest.mark.parametrize("filled", [True, False])
@pytest.mark.parametrize("effort", ["medium", "high"])
def test_native_split_real_pdf_requires_continuity(filled: bool, effort: Literal["medium", "high"]) -> None:
    """同列数且可整表恢复的两段，只有存在跨界填色单元格才合并，保留每个单元格和原始统计。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(200, 200))
    if filled:
        canvas.setFillGray(0.9)
        canvas.rect(20, 96, 160, 22, stroke=0, fill=1)
        canvas.setFillGray(0)
    canvas.setFont("Helvetica", 9)
    for i, y in enumerate((40, 60, 80, 120, 140, 160)):
        for x, name in zip((25, 85, 145), ("Abc", "Def", "Ghi"), strict=True):
            canvas.drawString(x, 200 - y, f"{name}{i}")
    canvas.save()
    layout = [{"label": "table", "bbox": [40, 40, 360, 184]}, {"label": "table", "bbox": [40, 212, 360, 360]}]
    with PDFDocument(stream.getvalue()) as doc, doc.render_page(0, scale=2).pil_image as image:
        blocks = pdf_layout._build_vl_style_layout_blocks([layout], [image])[0]
        first = blocks[0]
        stats = pdf_tables._apply_native_txt_table_priority(
            [blocks], [layout], [doc[0]], [{"img_pil": image, "scale": 2}], effort=effort
        )
    assert stats == pdf_tables._NativeTablePrioritySummary(total=2, accepted=2)
    assert blocks[0] is first
    assert [b["content"].count("<tr>") for b in blocks] == ([6] if filled else [3, 3])
    if filled:
        assert first["bbox"] == [0.1, 0.1, 0.9, 0.9]
    html = "".join(b["content"] for b in blocks)
    assert all(html.count(f"<td>{name}{i}</td>") == 1 for i in range(6) for name in ("Abc", "Def", "Ghi"))


@pytest.mark.parametrize("snapshot", [False, True])
@pytest.mark.parametrize("gray,bottom,expected", [(0.9, 90, [3, 3]), (1.0, 110, [3, 3]), (0.9, 110, [6])])
def test_native_split_requires_visible_shading_across_gap(
    gray: float, bottom: int, expected: list[int], snapshot: bool
) -> None:
    """末行底色未抵达下表或跨缝填色为白色时保持两表，只有跨缝灰底才合并。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(200, 200))
    canvas.setFillGray(gray)
    canvas.rect(20, 200 - bottom, 160, bottom - 70, stroke=0, fill=1)
    canvas.setFillGray(0)
    canvas.setFont("Helvetica", 9)
    rows = [
        ("Market", "Year", "Cost"),
        ("East", "2023", "100"),
        ("West", "2024", "200"),
        ("Name", "Age", "Grade"),
        ("Alice", "10", "A"),
        ("Bob", "11", "B"),
    ]
    for y, row in zip((40, 60, 80, 120, 140, 160), rows, strict=True):
        for x, value in zip((25, 85, 145), row, strict=True):
            canvas.drawString(x, 200 - y, value)
    canvas.save()
    layout = [{"label": "table", "bbox": [20, 20, 180, 88]}, {"label": "table", "bbox": [20, 107, 180, 178]}]
    with PDFDocument(stream.getvalue()) as doc, doc.render_page(0, scale=1).pil_image as image:
        blocks = pdf_layout._build_vl_style_layout_blocks([layout], [image])[0]
        stats = pdf_tables._apply_native_txt_table_priority(
            [blocks],
            [layout],
            [doc[0]],
            [{"img_pil": image, "scale": 1}],
            effort="medium",
            page_snapshots=[None] if snapshot else None,
        )
    assert stats == pdf_tables._NativeTablePrioritySummary(total=2, accepted=2)
    assert [b["content"].count("<tr>") for b in blocks] == expected
    assert "Market" in blocks[0]["content"] and "Name" in blocks[-1]["content"]


def test_native_split_rectangles_respect_fill_color_and_empty_paths() -> None:
    """无矢量信息时也排除透明和近白填充，空路径列表不能回退到无颜色的矩形。"""
    page = _rule_page()
    rect = SimpleNamespace(fill_visible=True, bbox=(20, 70, 180, 110))
    page.rectangles = [rect]
    bounds = (20, 20, 180, 88), (20, 107, 180, 178)
    assert pdf_tables._has_split_row_evidence(page, *bounds)
    assert not pdf_tables._has_split_row_evidence(page, *bounds, vector_geometry=PDFPageVectorGeometry((), ()))
    for rgba in ((0, 0, 0, 0), (248, 248, 248, 255)):
        rect.fill_rgba = rgba
        assert not pdf_tables._has_split_row_evidence(page, *bounds)


def _split_html(rows: int, cols: int = 2) -> str:
    """生成行列规模确定的原生表格 HTML。"""
    return "<table>" + ("<tr>" + "<td>cell</td>" * cols + "</tr>") * rows + "</table>"


def _split_entries(count: int = 2) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any]:
    """构造相隔十点、每处缝隙都有可见字符的表格，页图横纵缩放不同。"""
    page = _rule_page()
    page.rectangles = ()
    blocks = []
    entries = []
    for i in range(count):
        y = 10 + i * 60
        bounds = (20, y, 180, y + 50)
        block = {"type": BlockType.TABLE, "bbox": [v / 200 for v in bounds], "content": _split_html(2)}
        blocks.append(block)
        entries.append({"table_block": block, "point_bbox": bounds, "table_bbox": (40, 3 * y, 360, 3 * (y + 50))})
        if i:
            page.geometry.chars.append({"char": "X", "bbox": (30, y - 7, 35, y - 3)})
    return blocks, entries, page


def test_native_split_chains_with_rounding_and_visible_char(monkeypatch: pytest.MonkeyPatch) -> None:
    """逐次合并显式表和探测表，恢复范围同时包含向内及向外取整的边缘。"""
    blocks, entries, page = _split_entries(3)
    entries[0]["point_bbox"] = (19.95, 10.05, 180, 60)
    entries[1]["insert_at"] = 1
    entries[2]["point_bbox"] = (20, 130, 180.05, 179.95)
    recover = MagicMock(side_effect=[SimpleNamespace(confidence=1.0, html=_split_html(n)) for n in (4, 6)])
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    layout = [{"label": label, "bbox": [40, 181, 360, 205]} for label in ("table", "inline_formula", "formula_number")]
    pdf_tables._merge_split_native_tables(blocks, layout, entries, (400, 600), page)
    assert [call.args[1] for call in recover.call_args_list] == [(19.95, 10, 180, 120), (19.95, 10, 180.05, 180)]
    assert all(call.kwargs == {"angle": 0} for call in recover.call_args_list)
    assert blocks == [{"type": BlockType.TABLE, "bbox": [0.1, 0.05, 0.9, 0.9], "content": _split_html(6)}]
    (entry,) = entries
    assert entry["table_block"] is blocks[0]
    assert entry["table_bbox"] == (40, 30, 360, 540)
    assert entry["point_bbox"] == (19.95, 10, 180.05, 180)


@pytest.mark.parametrize(
    "case",
    [
        "caption",
        "block",
        "layout",
        "rotated",
        "unaccepted",
        "misaligned",
        "gap",
        "overlap",
        "reverse",
        "whitespace",
        "hidden",
        "clip",
        "outside",
    ],
)
def test_native_split_rejects_before_recovery(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """阻隔块、非目标表、几何不符或缺少可见证据时连联合恢复也不触发。"""
    blocks, entries, page = _split_entries()
    layout = []
    char = page.geometry.chars[0]
    if case == "caption":
        blocks.insert(1, {"type": BlockType.TABLE_CAPTION, "bbox": [0.1, 0, 0.9, 0.04]})
    elif case == "block":
        blocks.append({"type": BlockType.TEXT, "bbox": [0.2, 0.31, 0.3, 0.34]})
    elif case == "layout":
        layout.append({"label": "vision_footnote", "bbox": [300, 185, 320, 195]})
    elif case == "rotated":
        blocks[1]["angle"] = 90
    elif case == "unaccepted":
        entries.pop()
    elif case in {"misaligned", "gap", "overlap", "reverse"}:
        entries[1]["point_bbox"] = {
            "misaligned": (29, 70, 180, 120),
            "gap": (20, 81, 180, 140),
            "overlap": (20, 53, 180, 120),
            "reverse": (20, 5, 180, 65),
        }[case]
        page.rectangles = (SimpleNamespace(fill_visible=True, bbox=(20, 55, 100, 63)),)
    else:
        char.update(
            {
                "whitespace": {"char": " "},
                "hidden": {"text_render_mode": 3},
                "clip": {"text_render_mode": 7},
                "outside": {"bbox": (10, 62, 15, 68)},
            }[case]
        )
        page.rectangles = [
            SimpleNamespace(fill_visible=fill, bbox=bbox)
            for fill, bbox in [
                (False, (20, 50, 180, 70)),
                (True, (20, 50, 180, 61)),
                (True, (0, 50, 200, 70)),
                (True, (20, 10, 180, 110)),
                (True, (20, 59, 180, 70)),
            ]
        ]
    recover = MagicMock()
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    original = deepcopy((blocks, entries))
    pdf_tables._merge_split_native_tables(blocks, layout, entries, (400, 600), page)
    recover.assert_not_called()
    assert (blocks, entries) == original


@pytest.mark.parametrize(
    "case", ["none", "error", "empty", "invalid", "weak", "fewer", "extra", "columns", "single", "bad_input", "mismatch"]
)
def test_native_split_conserves_structure_or_keeps_both(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """接缝有证据仍需满分、有效多列结构与行数严格守恒，恢复失败不改写任一结果。"""
    blocks, entries, page = _split_entries()
    if case == "bad_input":
        blocks[0]["content"] = "invalid"
    if case == "mismatch":
        blocks[1]["content"] = _split_html(2, 3)
    if case == "single":
        for block in blocks:
            block["content"] = _split_html(2, 1)
    html = {
        "empty": " ",
        "invalid": "invalid",
        "fewer": _split_html(3),
        "extra": _split_html(5),
        "columns": _split_html(4, 3),
        "single": _split_html(4, 1),
    }.get(case, _split_html(4))
    result = SimpleNamespace(confidence=0.999 if case == "weak" else 1.0, html=html)
    recover = MagicMock(return_value=None if case == "none" else result)
    if case == "error":
        recover.side_effect = pdf_tables.PDFTableRecoveryError("failed")
    monkeypatch.setattr(pdf_tables, "recover_table_region", recover)
    original = deepcopy((blocks, entries))
    pdf_tables._merge_split_native_tables(blocks, [], entries, (400, 600), page)
    recover.assert_called_once()
    assert (blocks, entries) == original
