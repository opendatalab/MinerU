"""Advanced 复用 V4 版面时需保留 VLM 已有优势和歧义结构。"""

from __future__ import annotations

from copy import deepcopy
from io import BytesIO
from typing import Any
from unittest.mock import MagicMock

import pytest
from docvortex.document.pdf import PDFDocument
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf import snapshots, window
from mineru.backend.analysis.pdf.constants import VLM_TXT_DET_TYPE
from mineru.backend.analysis.pdf.layout_review import review_advanced_layout
from mineru.backend.analysis.pdf.text.content import _fill_window_block_content_and_lines


def _block(kind: str, bbox: list[float], content: str = "") -> dict[str, Any]:
    """构造与 VLM 及 V4 共用的归一化布局块。"""
    return {"type": kind, "bbox": bbox, "content": content}


def _rows() -> list[dict[str, Any]]:
    """模拟 V4 把一张 VLM 词汇表分成多个正文框。"""
    return [_block("text", [0.1, i / 10, 0.88, (i + 1) / 10]) for i in range(1, 9)]


def _table(row: str = "<td>act</td><td>v. 行动</td>") -> dict[str, Any]:
    """构造规则的文字表格候选。"""
    return _block("table", [0.1, 0.1, 0.9, 0.9], "<table>" + f"<tr>{row}</tr>" * 8 + "</table>")


def test_header_fragments_and_header_image() -> None:
    """章节编号和标题属于同一个 V4 标题，分离的图像页眉不参与合并。"""
    blocks = [
        _block("header", [0.033, 0.06, 0.127, 0.137], "2.3"),
        _block("header", [0.141, 0.074, 0.486, 0.12], "处罚情况分析"),
        _block("header", [0.91, 0, 1, 0.1]),
    ]
    local = [_block("paragraph_title", [0.049, 0.073, 0.487, 0.126])]
    review_advanced_layout(blocks, local)
    assert len(blocks) == 2 and blocks[1]["type"] == "header"
    assert blocks[0]["type"] == "paragraph_title" and blocks[0]["level"] == 2
    assert blocks[0]["content"] == "2.3 处罚情况分析"
    assert blocks[0]["bbox"] == [0.033, 0.06, 0.486, 0.137]


def test_keep_headers_and_vlm_title_when_evidence_is_ambiguous() -> None:
    """不从缺失框补字，不覆盖反向分歧，也不凭小交集或冲突的本地框提升页眉。"""
    box = [0.1, 0.04, 0.5, 0.1]
    header = _block("header", box, "章节")
    title = _block("doc_title", box, "章节")
    for blocks, local in [
        ([title], [header]),
        ([header], [header, title]),
        ([header], [_block("paragraph_title", [0.1, 0.04, 0.2, 0.1])]),
        ([header, _block("text", [0, 0.2, 1, 1], "正文")], [title]),
        ([_block("header", box)], [title]),
    ]:
        original = deepcopy(blocks)
        review_advanced_layout(blocks, local)
        assert blocks == original


@pytest.mark.parametrize("mode", ["txt", "ocr"])
def test_only_advanced_vlm_pages_are_reclassified(mode: str) -> None:
    """仅 Advanced 整页 VLM 路径复核脚注，所有路径都保留原表。"""
    with Image.new("RGB", (100, 100)) as image:
        box = [0.1, 0.91, 0.9, 0.95]
        local = [_rows() + [_block("page_footnote", box)] for _ in range(2)]
        state = window._WindowInputs(
            window=window._ProcessingWindow(0, 1, 0, 1),
            images_list=[],
            window_pages=[],
            images_pil_list=[image, image],
            np_images=[],
            images_layout_res=[[], []],
            vl_style_layout_blocks=local,
            high_vlm_blocks=local,
            accepted_native_tables=[[], []],
            page_text_geometries=None,
            joint_pages=frozenset({1}),
        )
        raw = [[_table(), _block("text", box, "作者单位" if mode == "ocr" else "")] for _ in range(2)]
        for effort in ("high", "xhigh"):
            result = window._prepare_window_result(state, raw, effort=effort, parse_mode=mode)
            expected = "page_footnote" if effort == "xhigh" else "text"
            assert result[0] == [_table(), dict(raw[0][1], type=expected)]
            assert result[1] == raw[1]
        assert raw[0][1]["type"] == "text"


@pytest.mark.parametrize(
    "row",
    [
        "<th>姓名</th><th>地址</th>",
        '<td rowspan="2">合并</td><td>原文</td>',
        '<td colspan="2">列组</td>',
        '<td><img src="a.png"></td><td>插图</td>',
        "<td><a href='url'>链接</a></td>",
        "<td>2026</td><td>13.6%</td>",
        "<td>北京</td><td>0.8%</td>",
        "<td>地区</td><td>产量</td><td>增长率</td>",
        "<td>甲</td>游离文字<td>乙</td>",
    ],
)
def test_preserve_structured_tables(row: str) -> None:
    """有结构含义的表格不因文字框足够多就丢失结构。"""
    blocks = [_table(row)]
    review_advanced_layout(blocks, _rows())
    assert blocks == [_table(row)]


def test_preserve_true_tables_and_sparse_conflicts() -> None:
    """无论 V4 检出表格、稀疏文字还是空白，均保留原表。"""
    for local in [_rows() + [_table()], _rows()[:2], [_block("text", [0.1, 0.1, 0.9, 0.9])], []]:
        blocks = [_table()]
        review_advanced_layout(blocks, local)
        assert blocks == [_table()]


def test_dense_lists_keep_all_tables() -> None:
    """即使 V4 将密集名单识别为多段正文，也保留 VLM 表格及顺序。"""
    local = [_block("paragraph_title", [0, i / 10, 0.1, i / 10 + 0.01]) for i in range(8)]
    local.extend(_block("text", [0, i / 10 + 0.01, 1, i / 10 + 0.09]) for i in range(7))
    content = '<table><tr><td colspan="2">名单</td></tr><tr><td>甲</td><td>A</td></tr></table>'
    tables = [_block("table", [0, i / 10 + 0.01, 1, i / 10 + 0.09], content) for i in range(8)]
    original = deepcopy(tables)
    review_advanced_layout(tables, local)
    assert tables == original


def test_parallel_entries_keep_table_structure() -> None:
    """双栏词条不再按 V4 阅读顺序展开为正文。"""
    boxes = [_block("text", [x, i / 10, x + 0.37, (i + 1) / 10]) for x in (0.1, 0.52) for i in range(1, 9)]
    table = _table("<td>act</td><td>行动</td><td>bomb</td><td>轰炸</td><td></td>")
    table["content"] = table["content"].replace("<td></td>", "<td>炸弹</td>", 1)
    blocks = [deepcopy(table)]
    review_advanced_layout(blocks, boxes)
    assert blocks == [table]


@pytest.mark.parametrize("visible", [True, False])
def test_txt_header_recovery_requires_visible_text_in_each_fragment(visible: bool) -> None:
    """原生文字回填前合并标题，空图形框及不可见文字不能用来补标题。"""
    stream = BytesIO()
    pdf = Canvas(stream, pagesize=(400, 200))
    pdf.setFont("Helvetica", 18)
    pdf.drawString(20, 165, "2.3")
    text = pdf.beginText(65, 165)
    if not visible:
        text.setTextRenderMode(3)
    text.textOut("Analysis")
    pdf.drawText(text)
    pdf.rect(320, 160, 40, 20)
    pdf.save()
    with PDFDocument(stream.getvalue()) as doc, doc.render_page(0, scale=1).pil_image as image:
        pages = [doc[0]]
        local = [[_block("paragraph_title", [0.04, 0.08, 0.37, 0.2]), _block("doc_title", [0.8, 0.1, 0.9, 0.2])]]
        state = window._WindowInputs(
            window._ProcessingWindow(0, 1, 0, 0),
            [{"img_pil": image, "scale": 1.0}],
            pages,
            [image],
            [],
            [[]],
            local,
            local,
            [[]],
            [None],
            page_snapshots=snapshots.create_page_snapshot_cache(pages, enabled=True),
        )
        raw = [
            _block("header", [0.04, 0.08, 0.13, 0.2]),
            _block("header", [0.15, 0.08, 0.37, 0.2]),
            _block("header", [0.8, 0.1, 0.9, 0.2]),
        ]
        try:
            result = window._prepare_window_result(state, [raw], effort="xhigh", parse_mode="txt")[0]
            if not visible:
                assert result == raw
                return
            assert len(result) == 2 and result[1] == raw[2]
            assert result[0]["type"] == "paragraph_title" and result[0]["level"] == 2
            assert result[0]["bbox"] == [0.04, 0.08, 0.37, 0.2]
            assert not result[0].get("content")
            # 固定行检测框，验证合并后的标题能从原生文字层拿到完整文字和行坐标。
            context = MagicMock()
            filled = _fill_window_block_content_and_lines(
                state.images_list,
                pages,
                [result],
                [[]],
                [[{"bbox": [20, 20, 132, 38]}]],
                "txt",
                "xhigh",
                VLM_TXT_DET_TYPE,
                context,
                page_snapshots=state.page_snapshots,
            )[0][0]
            context.ocr_model.ocr.assert_not_called()
            assert filled["content"][0]["content"] == "2.3 Analysis"
            assert filled["lines"][0]["bbox"] == [0.05, 0.1, 0.33, 0.19]
        finally:
            state.close()


def test_footer_note_with_icon_keeps_vlm_geometry_and_original_body_guard() -> None:
    """复放 #5844，独立图标保留，先检查原页是否有正文再改判脚注。"""
    title = [0.1, 0.04, 0.5, 0.1]
    blocks = [
        _block("header", title, "期刊名称"),
        _block("image", [0.075, 0.902, 0.107, 0.922]),
        _block("text", [0.11, 0.904, 0.466, 0.920], "补充材料"),
        _block("text", [0.518, 0.826, 0.936, 0.907], "作者单位"),
        _block("text", [0.520, 0.918, 0.782, 0.931], "共同一作"),
        _block("footer", [0.073, 0.969, 0.321, 0.982], "期刊"),
    ]
    local = [
        _block("doc_title", title),
        _block("page_footnote", [0.076, 0.902, 0.467, 0.921]),
        _block("page_footnote", [0.519, 0.825, 0.938, 0.909]),
        _block("page_footnote", [0.521, 0.918, 0.783, 0.932]),
    ]
    expected = deepcopy(blocks)
    for b in expected[2:5]:
        b["type"] = "page_footnote"
    review_advanced_layout(blocks, local)
    assert blocks == expected


def test_continuous_notes_follow_column_without_changing_reading_order() -> None:
    """1226 左栏只有首段获得直接支持也能向下补齐，短行不收窄栏界，右栏不受影响。"""
    blocks = [
        _block("text", [0.074, 0.516, 0.486, 0.536], "Received"),
        _block("text", [0.074, 0.536, 0.487, 0.609], "单位"),
        _block("text", [0.511, 0.607, 0.926, 0.683], "右栏正文"),
        _block("text", [0.075, 0.609, 0.486, 0.650], "通讯"),
        _block("text", [0.075, 0.650, 0.175, 0.662], "短行"),
        _block("text", [0.075, 0.663, 0.486, 0.691], "声明"),
        _block("text", [0.075, 0.754, 0.486, 0.82], "分隔后的正文"),
    ]
    expected = deepcopy(blocks)
    for i in (1, 3, 4, 5):
        expected[i]["type"] = "page_footnote"
    review_advanced_layout(blocks, [_block("page_footnote", [0.073, 0.533, 0.488, 0.610])])
    assert blocks == expected


@pytest.mark.parametrize("barrier", ["paragraph_title", "table", "image", "footer", "page_number", "footnote"])
def test_existing_note_stops_at_same_column_boundary(barrier: str) -> None:
    """已有脚注可启动补判，但不能越过同栏非正文块。"""
    blocks = [
        _block("page_footnote", [0.1, 0.7, 0.45, 0.73], "已有脚注"),
        _block("text", [0.1, 0.732, 0.45, 0.75], "续行"),
        _block(barrier, [0.1, 0.751, 0.45, 0.76]),
        _block("text", [0.1, 0.761, 0.45, 0.78], "新区域"),
    ]
    review_advanced_layout(blocks, [])
    assert [b["type"] for b in blocks] == ["page_footnote", "page_footnote", barrier, "text"]


@pytest.mark.parametrize("barrier", ["footer", "page_number", "caption", "paragraph_title"])
def test_v4_boundary_stops_continuation_when_vlm_only_sees_text(barrier: str) -> None:
    """VLM 把页脚等区域也标成正文时，不能把明确的 V4 分隔块当作漏检脚注。"""
    box = [0.1, 0.732, 0.45, 0.75]
    blocks = [
        _block("page_footnote", [0.1, 0.7, 0.45, 0.73]),
        _block("text", box),
        _block("text", [0.1, 0.751, 0.45, 0.77]),
    ]
    original = deepcopy(blocks)
    review_advanced_layout(blocks, [_block(barrier, box)])
    assert blocks == original


@pytest.mark.parametrize(("top", "expected"), [(0.499, "text"), (0.5, "page_footnote"), (0.501, "page_footnote")])
def test_page_footnote_start_uses_top_edge(top: float, expected: str) -> None:
    """以 VLM 框顶边为准，跨过中线不能让上半页正文触发补判。"""
    box = [0.1, top, 0.45, 0.55]
    blocks = [_block("text", box), _block("text", [0.1, 0.551, 0.45, 0.57])]
    review_advanced_layout(blocks, [_block("page_footnote", box)])
    assert [b["type"] for b in blocks] == [expected, expected]


def test_ambiguous_footnotes_and_rotated_text_stay_unchanged() -> None:
    """没有直接依据、局部重叠、旋转与跨栏文字保持原判，页脚和图表脚注不作为起点。"""
    box = [0.1, 0.7, 0.45, 0.73]
    local = _block("page_footnote", box)
    for blocks, evidence in [
        ([_block("text", box)], []),
        ([_block("text", box)], [_block("footnote", box)]),
        ([_block("text", box)], [_block("footer", box)]),
        ([_block("text", box)], [_block("page_footnote", [0.1, 0.7, 0.45, 0.86])]),
        ([_block("text", box)], [local, local]),
        ([dict(_block("text", box), angle=90)], [local]),
        ([_block("text", box)], [dict(local, angle=180)]),
        ([local, _block("text", [0.1, 0.73, 0.95, 0.76])], []),
    ]:
        original = deepcopy(blocks)
        review_advanced_layout(blocks, evidence)
        assert blocks == original
