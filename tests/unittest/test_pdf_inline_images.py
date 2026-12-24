# Copyright (c) Opendatalab. All rights reserved.
"""段内图片的几何定位、按页编号及分批导出回归。"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from PIL import Image

from mineru.backend.analysis.contracts import InlineImageGroup
from mineru.backend.analysis.pdf.text.inline_images import INLINE_IMAGE_GROUP, record_inline_images
from mineru.backend.analysis.pdf.text.models import _AnalyzeLine, _AnalyzeSpan
from mineru.backend.postprocess.inline_images import attach_inline_images
from mineru.doclib.services.parse_execution_svc import _remap_api_result_pages_to_page_range
from mineru.integrations.docvortex import build_metadata
from mineru.parser.base import ParseResult
from mineru.render import render_html
from mineru.types import BlockType, ContentType, HyperlinkSpan, ImageAnnotationBlock, TextSpan

_LEFT = (0.2, 0.1, 0.3, 0.2)
_RIGHT = (0.5, 0.1, 0.6, 0.2)


def _blocks() -> list[dict[str, Any]]:
    """题干后有两幅独立小图，含空白和全半角标点。"""
    return [
        {"type": "text", "bbox": (0.1, 0.1, 0.9, 0.2), "content": [{"type": "text", "content": "3) 比 多?"}]},
        {"type": "image", "bbox": _LEFT, "image_path": "images/a.jpg", "content": ""},
        {"type": "image", "bbox": _RIGHT, "image_path": "images/b.jpg", "content": ""},
    ]


def _line() -> _AnalyzeLine:
    """按 OCR 原始片段模拟邮票题，坐标使用 PDF 点。"""
    return _AnalyzeLine(
        bbox=(10, 10, 90, 20),
        spans=[
            _AnalyzeSpan(type=ContentType.TEXT, content="3)", bbox=(10, 10, 20, 20)),
            _AnalyzeSpan(type=ContentType.TEXT, content="比", bbox=(30, 10, 50, 20)),
            _AnalyzeSpan(type=ContentType.TEXT, content="多？", bbox=(60, 10, 90, 20)),
        ],
    )


def _collect(blocks: list[dict[str, Any]], lines: list[_AnalyzeLine]) -> InlineImageGroup | None:
    """提取组行时的证据，模拟归一化后从临时块上移除。"""
    with Image.new("RGB", (200, 200)) as image:
        record_inline_images(blocks, {0: lines}, (100, 100), image=image, ocr_context=None)
    return blocks[0].pop(INLINE_IMAGE_GROUP, None)


def _result(indices: list[int], paragraphs: int = 1) -> tuple[ParseResult, dict[tuple[int, int], InlineImageGroup]]:
    """构造已归组的多页文档，局部页序和源页号可以不同。"""
    from mineru.backend.postprocess.document import build_middle_json
    from mineru.types import ModelJson

    pages = []
    groups = {}
    for pos in range(len(indices)):
        blocks = []
        for _ in range(paragraphs):
            group = _blocks()
            evidence = _collect(group, [_line()])
            assert evidence is not None
            groups[pos, len(blocks)] = evidence
            blocks.extend(group)
        pages.append(blocks)
    model = ModelJson(
        pages=pages,
        page_index_map=indices,
        metadata={"file_suffix": "pdf", "producer": {"name": "mineru", "version": "test"}},
        extensions=build_metadata(effort="medium", parse_mode="ocr"),
    )
    return ParseResult(build_middle_json(model)), groups


def test_numbering_restarts_per_source_page_and_survives_reloading() -> None:
    """同一页的第二个段落续号，非连续源页各自重置，默认与分页导出都只跳本页。"""
    result, groups = _result([1, 4], paragraphs=2)
    attach_inline_images(result.middle_json, groups)
    replayed = ParseResult.from_json(result.to_json())
    assert result.to_dict() == replayed.to_dict()
    html = render_html(replayed.middle_json)
    for page in (2, 5):
        for number in range(1, 5):
            target = f"mineru-inline-p{page}-img-{number}"
            for md in (replayed.markdown(), replayed.markdown(add_markers=True)):
                assert md.count(rf"[\[IMG-{number}\]](#{target})") == 1
                assert md.count(f'<a id="{target}"></a>\n[IMG-{number}]') == 1
            assert html.count(f'href="#{target}"') == html.count(f'id="{target}"') == 1
    assert "[IMG-5]" not in html
    for page in replayed.pages:
        first = page.blocks[0]
        assert "".join(t.content for t in first.content if isinstance(t, TextSpan)) == "3) 比 多?"
        for span, image in zip(first.content[1::2], page.blocks[1:3], strict=True):
            assert isinstance(span, HyperlinkSpan)
            caption, body = image.content
            assert caption.type == BlockType.IMAGE_CAPTION and body.type == BlockType.IMAGE_BODY
            assert span.url == f"#{caption.anchor}"
            assert caption.content == span.content
    attach_inline_images(replayed.middle_json, groups)
    assert result.to_dict() == replayed.to_dict()


def test_separate_batches_and_doclib_remap_have_identical_targets() -> None:
    """同一份源文档分批解析、API 局部页号恢复、拼接缓存后均与一起解析一致。"""
    together, groups = _result([1, 2, 8])
    attach_inline_images(together.middle_json, groups)
    a, groups_a = _result([1])
    b, groups_b = _result([0, 1])
    attach_inline_images(a.middle_json, groups_a)
    attach_inline_images(b.middle_json, groups_b)
    _remap_api_result_pages_to_page_range(b, "3,9")
    _remap_api_result_pages_to_page_range(b, "3,9")
    assert a.pages + b.pages == together.pages
    assert "mineru-inline-p1-" not in b.markdown()
    assert "mineru-inline-p2-" not in b.markdown()


@pytest.mark.parametrize("reason", ["caption", "missing", "moved", "text_changed", "existing_link"])
def test_unreliable_association_keeps_whole_group_unchanged(reason: str) -> None:
    """原图注、缺图、图序变动和正文改写均不应留下半组编号或悬空引用。"""
    result, groups = _result([0])
    blocks = result.pages[0].blocks
    if reason == "caption":
        blocks[2].content.append(
            ImageAnnotationBlock(type="image_caption", anchor="original", content=[TextSpan(type="text", content="图 1")])
        )
    elif reason == "missing":
        blocks.pop()
    elif reason == "moved":
        blocks[1].content[0].bbox = (0.1, 0.6, 0.3, 0.8)
        blocks[1].bbox = blocks[1].content[0].bbox
    elif reason == "text_changed":
        blocks[0].content[0].content = "3) 比 少?"
    else:
        blocks[0].content.append(HyperlinkSpan(type="hyperlink", url="#note", content=[TextSpan(type="text", content="链接")]))
    before = deepcopy(result.middle_json)
    attach_inline_images(result.middle_json, groups)
    assert result.middle_json == before


def test_only_unambiguous_horizontal_gaps_are_used() -> None:
    """单图可落在两个词之间，图标、图心跨字、公式、竖排或倒序图片保守跳过。"""
    blocks = _blocks()
    assert _collect(blocks[:2], [_line()]) == InlineImageGroup("3)比多？", (2,), (_LEFT,))
    assert _collect([blocks[0], blocks[2], blocks[1]], [_line()]) is None
    line = _line()
    line.is_vertical = True
    assert _collect(blocks, [line]) is None
    line = _line()
    line.spans[1].type = ContentType.INLINE_EQUATION
    assert _collect(blocks, [line]) is None
    line = _line()
    line.spans[0].bbox = (10, 10, 40, 20)
    assert _collect(blocks, [line]) is None
    blocks[1]["sub_type"] = "seal"
    assert _collect(blocks, [_line()]) is None


@pytest.mark.parametrize("confirmed", [True, False])
def test_masked_positions_need_independent_confirmation(monkeypatch: pytest.MonkeyPatch, confirmed: bool) -> None:
    """复现 0823 整行多识别一个字，只有单独识别也能确认时才校正并挂两张图。"""
    from unittest.mock import Mock

    from mineru.backend.analysis.pdf import ocr

    blocks = _blocks()
    blocks[0]["content"] = ""
    original = _AnalyzeSpan(type=ContentType.TEXT, content="3)图比多?", bbox=(10, 10, 90, 20))
    lines = {0: [_AnalyzeLine(bbox=original.bbox, spans=[original])]}
    # 复核走单块 OCR，返回的坐标仍为整页像素，不能和组行阶段的 PDF 点混用。
    masked = [
        {"bbox": (20, 20, 40, 40), "text": "3)"},
        {"bbox": (60, 20, 100, 40), "text": "比"},
        {"bbox": (120, 20, 180, 40), "text": "多?"},
    ]
    plain = [{"bbox": (20, 20, 180, 40), "text": "3)比多?" if confirmed else original.content}]
    detect = Mock(side_effect=[[masked], [plain]])
    monkeypatch.setattr(ocr, "_ocr_det", detect)
    with Image.new("RGB", (200, 200)) as image:
        record_inline_images(blocks, lines, (100, 100), image=image, ocr_context=Mock())
    assert len(detect.call_args_list[0].args[3][0]) == 2
    assert detect.call_args_list[1].args[3] == [[]]
    if confirmed:
        assert original.content == "3)比多?"
        assert blocks[0][INLINE_IMAGE_GROUP].offsets == (2, 3)
    else:
        assert original.content == "3)图比多?"
        assert INLINE_IMAGE_GROUP not in blocks[0]


def test_page_remap_preserves_user_authored_links() -> None:
    """页面重映射只更新当前页配对的系统编号，不对用户提供的锚点做全文替换。"""
    result, groups = _result([0])
    attach_inline_images(result.middle_json, groups)
    body, left, right = result.pages[0].blocks
    left.content[0].anchor = "chapter-1"
    body.content[1].url = "#chapter-1"
    _remap_api_result_pages_to_page_range(result, "12")
    assert body.content[1].url == "#chapter-1"
    assert left.content[0].anchor == "chapter-1"
    assert body.content[3].url == "#mineru-inline-p12-img-2"
    assert right.content[0].anchor == "mineru-inline-p12-img-2"
