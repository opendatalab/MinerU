"""验证跨版面块检测行去重与 TXT 原生字符回填后的空框处理。"""

from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from mineru.backend.analysis.pdf import ocr
from mineru.backend.analysis.pdf.text import native
from mineru.backend.analysis.pdf.text.models import _AnalyzeSpan
from mineru.types import BlockType, ContentType


@pytest.mark.parametrize("need_rec", [False, True])
def test_ocr_det_deduplicates_page_lines_before_recognition(need_rec: bool) -> None:
    """不同裁片回投至相同行时只识别较大框，另一页同位置的文本独立保留。"""
    context = Mock()
    first = np.float32([[[60, 80], [150, 80], [150, 100], [60, 100]]])
    second = np.float32([[[60, 60], [155, 60], [155, 81], [60, 81]]])
    context.ocr_model.text_detector.batch_predict.return_value = [(box, 0.0) for box in (first, second, first)]
    blocks = [{"type": "text", "bbox": [0, 0, 1, 0.6]}, {"type": "paragraph_title", "bbox": [0, 0.2, 1, 1]}]
    images = [np.zeros((100, 150, 3), dtype=np.uint8) for _ in range(2)]
    pages = ocr._ocr_det(context, images, [blocks, blocks[:1]], [[], []], need_rec, {"text", "paragraph_title"})
    assert [[row["bbox"] for row in page] for page in pages] == [[(10, 30, 105, 51)], [(10, 30, 100, 50)]]
    assert all("_block_index" not in row for page in pages for row in page)
    if need_rec:
        context.ocr_model.ocr.return_value = [[("A", 1), ("B", 1)]]
        ocr._apply_ocr_rec_results(context, pages)
        assert len(context.ocr_model.ocr.call_args.args[0]) == 2


def test_dedup_preserves_same_crop_columns_and_non_chaining_order() -> None:
    """同裁片、窄列、相邻行和仅与被抑制行相交的检测框都保留，等面积优先高框。"""
    page: list[dict[str, Any]] = [
        {"_block_index": 0, "bbox": (0, 0, 100, 20)},
        {"_block_index": 0, "bbox": (1, 0, 100, 20)},
        {"_block_index": 1, "poly": [10, 0, 110, 0, 110, 20, 10, 20]},
        {"_block_index": 2, "bbox": (20, 0, 120, 20)},
        {"_block_index": 3, "bbox": (0, 0, 45, 20)},
        {"_block_index": 4, "bbox": (0, 6, 100, 26)},
        {"_block_index": 5, "bbox": (0, 50, 100, 69)},
        {"_block_index": 6, "bbox": (0, 50, 95, 70)},
        {"_block_index": 7, "bbox": (0, 50, 95, 70)},
    ]
    for i, item in enumerate(page):
        item["index"] = i
    ocr._deduplicate_ocr_lines(page)
    assert [row["index"] for row in page] == [0, 1, 3, 4, 5, 7]
    assert all("_block_index" not in row for row in page)


def test_dedup_preserves_single_rows_inside_multiline_box() -> None:
    """另一裁片的 41 点多行框不能吞掉三个 11 点单行框，裁短的同一行仍应去重。"""
    rows = [(0, y, 40, y + 11) for y in (0, 15, 30)]
    page = [{"_block_index": 0, "bbox": box} for box in rows]
    page.extend([{"_block_index": 1, "bbox": (0, 0, 40, 41)}, {"_block_index": 2, "bbox": (0, 0, 40, 8)}])
    ocr._deduplicate_ocr_lines(page)
    assert [item["bbox"] for item in page] == [*rows, (0, 0, 40, 41)]


@pytest.mark.parametrize("winner", [(10, 12, 90, 32), (10, 12, 110, 32), (10, 17, 98, 32)])
def test_dedup_preserves_row_under_tall_or_short_box(winner: tuple[int, ...]) -> None:
    """跨两行的高框或未覆盖行尾的短框均不能吞掉完整单行。"""
    boxes = [winner, (10, 21, 110, 32)]
    page = [{"_block_index": i, "bbox": box} for i, box in enumerate(boxes)]
    ocr._deduplicate_ocr_lines(page)
    assert [item["bbox"] for item in page] == boxes


@pytest.mark.parametrize("lines", [("Line1", "Line2", "Line3"), ("", "Line2", "")])
def test_txt_multiline_span_keeps_three_single_rows(lines: tuple[str, str, str]) -> None:
    """多行框拿到中行字符后，保留首尾原生文字，缺字的独立单行仍须准备补识别裁图。"""
    page = Mock()
    chars = [
        {"char": c, "bbox": [i * 8, j * 15, i * 8 + 8, j * 15 + 11], "char_idx": j * 5 + i}
        for j, line in enumerate(lines)
        for i, c in enumerate(line)
    ]
    page.get_char_count.return_value = len(chars)
    multiline = _AnalyzeSpan(ContentType.TEXT, (0, 0, 40, 41))
    rows = [_AnalyzeSpan(ContentType.TEXT, (0, y, 40, y + 11)) for y in (0, 15, 30)]
    with Image.new("RGB", (40, 41), "white") as image:
        image.paste("black", (0, 0, 20, 41))
        result = native.txt_spans_extract(
            page,
            [multiline, *rows],
            image,
            1,
            [(0, 0, 40, 41, None, None, None, BlockType.TEXT)],
            [],
            page_chars=chars,
            detect_scripts=False,
        )
    assert result == [multiline, *rows]
    assert (rows[0].content, multiline.content, rows[2].content) == lines
    assert all(row.image is not None for row in rows if not row.content)


@pytest.mark.parametrize("top", [21, 19])
def test_txt_keeps_raster_row_below_native_text(top: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """上行原生字形全部在空框外，即使行高相近也应保留下行位图供补识别。"""
    page = Mock()
    chars = [{"char": c, "bbox": [i * 8, 12, i * 8 + 8, 21], "char_idx": i} for i, c in enumerate("Text")]
    page.get_char_count.return_value = len(chars)
    owner = _AnalyzeSpan(ContentType.TEXT, (0, 12, 40, 32))
    raster = _AnalyzeSpan(ContentType.TEXT, (0, top, 40, 32))
    spans = [owner, raster]
    prepare = Mock(side_effect=lambda pending, kept, *_: kept)
    monkeypatch.setattr(native, "_prepare_post_ocr_spans", prepare)
    result = native.txt_spans_extract(
        page, spans, object(), 1, [(0, 0, 50, 50, None, None, None, BlockType.TEXT)], [], page_chars=chars, detect_scripts=False
    )
    assert owner.content == "Text" and not raster.content
    assert prepare.call_args.args[0] == [raster]
    assert result == spans == [owner, raster]


def test_txt_shadowed_empty_is_removed_before_post_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    """原生文字已归属上框，覆盖七成的空框直接移除，独立的无字框仍交给后置识别。"""
    page = Mock()
    page.get_char_count.return_value = 4
    chars = [{"char": c, "bbox": [i * 8, 0, i * 8 + 8, 10], "char_idx": i} for i, c in enumerate("Text")]
    owner, shadow, empty = [_AnalyzeSpan(ContentType.TEXT, (0, y, 40, y + 10)) for y in (0, 3, 30)]
    spans = [owner, shadow, empty]
    prepare = Mock(side_effect=lambda pending, kept, *_: kept)
    monkeypatch.setattr(native, "_prepare_post_ocr_spans", prepare)
    result = native.txt_spans_extract(
        page, spans, object(), 1, [(0, 0, 50, 50, None, None, None, BlockType.TEXT)], [], page_chars=chars, detect_scripts=False
    )
    assert owner.content == "Text"
    assert prepare.call_args.args[0] == [empty]
    assert result == spans == [owner, empty]


@pytest.mark.parametrize("reason", [native.POST_OCR_REASON_PRIVATE_USE_TEXT, native.POST_OCR_REASON_UNICODE_MAP_ERROR])
def test_shadow_guard_retains_marked_repair(reason: str) -> None:
    """即使空框与已有内容重叠，也不能拦截标记为私用区或映射异常的修复。"""
    meta = {"height": 10, "width": 40}
    owner = _AnalyzeSpan(ContentType.TEXT, (0, 0, 40, 10), metadata={**meta, "chars": []})
    repair = _AnalyzeSpan(ContentType.TEXT, (0, 3, 40, 13), metadata={**meta, "chars": [], native.POST_OCR_REASON_KEY: reason})
    chars = [{"char": c, "bbox": [i * 8, 0, i * 8 + 8, 10], "char_idx": i} for i, c in enumerate("Text")]
    assert native.fill_char_in_spans([owner, repair], chars, 10, detect_scripts=False) == [repair]
    assert owner.content == "Text" and not repair.content
