"""Advanced 复用 V4 版面时需保留 VLM 已有优势和歧义结构。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from PIL import Image

from mineru.backend.analysis.pdf import window
from mineru.backend.analysis.pdf.layout_review import review_advanced_layout


def _block(kind: str, bbox: list[float], content: str = "") -> dict[str, Any]:
    """构造与 VLM 及 V4 共用的归一化布局块。"""
    return {"type": kind, "bbox": bbox, "content": content}


def _rows() -> list[dict[str, Any]]:
    """多条独立的本地文字覆盖 VLM 候选，用作词汇表正例。"""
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


def test_only_advanced_ocr_vlm_pages_are_reclassified() -> None:
    """同一窗口的联合矫正页沿用本地版面，Standard 和 TXT 保留原始结果。"""
    with Image.new("RGB", (100, 100)) as image:
        local = [_rows(), _rows()]
        state = window._WindowInputs(
            window=window._ProcessingWindow(0, 1, 0, 1),
            images_list=[],
            window_pages=[],
            images_pil_list=[image, image],
            np_images=[],
            images_layout_res=[[], []],
            vl_style_layout_blocks=local,
            high_vlm_blocks=local,
            accepted_native_tables=[],
            page_text_geometries=None,
            joint_pages=frozenset({1}),
        )
        raw = [[_table()], [_table()]]
        for effort, mode in [("high", "ocr"), ("xhigh", "txt"), ("xhigh", "ocr")]:
            result = window._prepare_window_result(state, raw, effort=effort, parse_mode=mode)
            if (effort, mode) == ("xhigh", "ocr"):
                assert result[0][0]["type"] == "text"
                assert [b["content"] for b in result[0]] == ["act v. 行动"] * 8
                assert [b["bbox"] for b in result[0]] == [b["bbox"] for b in local[0]]
            else:
                assert result[0] == raw[0]
            assert result[1] == raw[1]
        assert raw[0][0]["type"] == "table"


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
    """保护两档一致的表格、嵌套表格、稀疏区及无独立文字支持的区域。"""
    for local in [_rows() + [_table()], _rows()[:2], [_block("text", [0.1, 0.1, 0.9, 0.9])], []]:
        blocks = [_table()]
        review_advanced_layout(blocks, local)
        assert blocks == [_table()]


def test_dense_list_requires_local_text_for_each_candidate() -> None:
    """名单按表保留段落粒度，即使整页密集也不修改缺少文字支持的候选。"""
    local = [_block("paragraph_title", [0, i / 10, 0.1, i / 10 + 0.01]) for i in range(8)]
    local.extend(_block("text", [0, i / 10 + 0.01, 1, i / 10 + 0.09]) for i in range(7))
    content = '<table><tr><td colspan="2">名单</td></tr><tr><td>甲</td><td>A</td></tr></table>'
    tables = [_block("table", [0, i / 10 + 0.01, 1, i / 10 + 0.09], content) for i in range(8)]
    review_advanced_layout(tables, local)
    assert all(t["type"] == "text" and t["content"] == "名单\n甲 A" for t in tables[:-1])
    assert tables[-1]["type"] == "table"


def test_parallel_entries_follow_v4_reading_order() -> None:
    """两栏同行的独立词条按原列分别读出，不能丢失最右侧的补充释义。"""
    boxes = [_block("text", [x, i / 10, x + 0.37, (i + 1) / 10]) for x in (0.1, 0.52) for i in range(1, 9)]
    table = _table("<td>act</td><td>行动</td><td>bomb</td><td>轰炸</td><td></td>")
    table["content"] = table["content"].replace("<td></td>", "<td>炸弹</td>", 1)
    blocks = [table]
    review_advanced_layout(blocks, boxes)
    assert [item["bbox"] for item in blocks] == [b["bbox"] for b in boxes]
    assert [item["content"] for item in blocks] == ["act 行动"] * 8 + ["bomb 轰炸 炸弹"] + ["bomb 轰炸"] * 7
    ambiguous = [table]
    review_advanced_layout(ambiguous, boxes[:-1])
    assert ambiguous == [table]
