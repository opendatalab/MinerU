"""验证原生映射错误的窗口传递、逐行 OCR 决策和原文恢复。"""

from contextlib import closing
from importlib import import_module
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from docvortex.document.pdf import Char, PDFDocument, PDFPageSnapshot, PDFPageTextGeometry
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf import snapshots, window
from mineru.backend.analysis.pdf.text import content, native
from mineru.backend.analysis.pdf.text.models import _AnalyzeLine, _AnalyzeSpan
from mineru.types import ContentType


@pytest.mark.parametrize(
    "source",
    ["snapshot", "full_snapshot", "table_geometry", "page_geometry", "external_geometry", "older_snapshot", "older_docvortex"],
)
def test_real_window_only_routes_the_affected_line(source: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """从窗口入口检查同字体族的相邻行、表格缓存复用以及兼容路径的最终输出。"""
    sample = Path(__file__).resolve().parents[3] / "docvortex/demo/pdfs/mixed_elements_pages_07_10.pdf"
    if not sample.is_file():
        pytest.skip("需要相邻的 DocVortex 仓库提供跨项目回归样本")
    payload = sample.read_bytes()
    with PDFDocument(payload) as document:
        page = document[1]
        has_text_errors = hasattr(page.get_text_snapshot(), "unicode_map_error_indices")
        if source == "snapshot" and not has_text_errors:
            pytest.skip("该 DocVortex 版本的文本快照未提供映射错误索引")
        reader = getattr(page, "_get_unicode_map_error_indices", None)
        has_snapshot_errors = hasattr(PDFPageSnapshot, "unicode_map_error_indices")
        routed = source in {"snapshot", "full_snapshot", "table_geometry", "older_snapshot"}
        needs_private_reader = source == "older_snapshot" or (
            source in {"full_snapshot", "table_geometry"} and not has_snapshot_errors
        )
        if source == "page_geometry":
            # 无窗口缓存时按页读取证据，旧版三个来源均缺失时应保留原文。
            routed = has_text_errors or has_snapshot_errors or reader is not None
            needs_private_reader = routed and not (has_text_errors or has_snapshot_errors)
        if reader is None and needs_private_reader:
            pytest.skip("该 DocVortex 版本未提供映射错误证据")
        probe = Mock(wraps=reader) if reader is not None else None
        if probe is not None:
            monkeypatch.setattr(page, "_get_unicode_map_error_indices", None if source == "older_docvortex" else probe)
        if source == "table_geometry":
            monkeypatch.setattr(page, "get_text_snapshot", lambda **_: None)
        monkeypatch.setattr(window, "_get_window_pdf_pages", lambda *_: [page])
        ctx = MagicMock()
        ctx.layout_model.batch_predict.return_value = [[{"label": "table", "bbox": [20, 20, 200, 200]}]]
        ctx.table_orientation_cls_model.batch_predict.return_value = ["0"]
        ctx.ocr_model.ocr.return_value = [[("S ← Ø, C ← Ø", 0.99), ("S = S ∪ StaticSlice(P, n)", 0.98)]]
        state = window._prepare_pdf_window(
            payload,
            document,
            window._ProcessingWindow(0, 1, 1, 1),
            page_count=4,
            effort="high",
            parse_mode="txt",
            hybrid_model=ctx,
        )
        with closing(state):
            cache = state.page_snapshots
            assert cache is not None
            entry = cache[0]
            assert entry is not None
            if source == "table_geometry":
                assert entry.text_owner is None and state.page_text_geometries is not None
                assert entry.table_geometry is state.page_text_geometries[0] and entry.table_geometry is not None
            else:
                assert entry.full_snapshot is not None
            if source in {"older_snapshot", "older_docvortex"}:
                monkeypatch.delattr(type(entry.full_snapshot), "unicode_map_error_indices", raising=False)
            if source in {"full_snapshot", "older_snapshot", "older_docvortex"}:
                entry.text_owner = object()  # 模拟没有错误索引属性的旧版快照。
            elif source == "snapshot":
                assert entry.text_owner is not None
                assert {1412, 1419} <= set(entry.text_owner.unicode_map_error_indices)
            if probe is not None:
                probe.assert_not_called()
            geometries: list[PDFPageTextGeometry | None] | None = (
                [page.get_chars_with_geometry()] if source == "external_geometry" else state.page_text_geometries
            )
            boxes = [(63, 538, 185, 548.8), (63, 549.25, 143, 560.07), (63, 560.52, 200, 571.4), (85, 571.8, 190, 582.6)]
            w, h = page.size
            model = [[{"type": "text", "bbox": [x0 / w, y0 / h, x1 / w, y1 / h]} for x0, y0, x1, y1 in boxes]]
            scale = state.images_list[0]["scale"]
            content._fill_window_block_content_and_lines(
                state.images_list,
                [page],
                model,
                [[]],
                [[{"bbox": [v * scale for v in box], "score": 0.73} for box in boxes]],
                "txt",
                "high",
                set(),
                ctx,
                geometries,
                page_vector_geometries=state.page_vector_geometries,
                page_snapshots=None if source == "page_geometry" else cache,
            )
            assert ["".join(part["content"] for part in block["content"]) for block in model[0]] == [
                "Output: irrelevant code set C",
                "S ← Ø, C ← Ø" if routed else "S ĸ Ø, C ĸ Ø",
                "for each node n in O do",
                "S = S ∪ StaticSlice(P, n)" if routed else "S = S 䴔 StaticSlice(P, n)",
            ]
            if probe is not None:
                assert probe.call_count == int(needs_private_reader)
            assert ctx.ocr_model.ocr.call_count == int(routed)
            if routed:
                assert len(ctx.ocr_model.ocr.call_args.args[0]) == 2
        assert entry.unicode_map_errors is None and entry.text_owner is None and entry.table_geometry is None


def test_standalone_window_only_crops_and_replaces_bad_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """用内存 PDF 注入两个映射错误，验证窗口只裁剪并替换对应行。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(100, 100))
    canvas.drawString(10, 70, "Clean line")
    canvas.drawString(10, 50, "X-X")
    canvas.save()
    boxes = [(8, 18, 65, 33), (8, 38, 36, 53)]
    model: list[list[dict[str, Any]]] = [[{"type": "text", "bbox": [v / 100 for v in box]} for box in boxes]]
    ctx = MagicMock()
    ctx.ocr_model.ocr.return_value = [[("A-B", 0.99)]]
    crop = Mock(wraps=native.get_crop_img)
    monkeypatch.setattr(native, "get_crop_img", crop)
    with PDFDocument(stream.getvalue()) as document, document.render_page(0, scale=1).pil_image as image:
        page = document[0]
        errors = frozenset(c["char_idx"] for c in page.get_chars() if c["char"] == "X")
        if snapshots._supports_visible_only(page.get_chars_with_geometry):
            monkeypatch.setattr(page, "get_text_snapshot", lambda **_: SimpleNamespace(unicode_map_error_indices=errors))
        else:
            monkeypatch.setattr(PDFPageSnapshot, "unicode_map_error_indices", property(lambda _: errors))
        content._fill_window_block_content_and_lines(
            [{"img_pil": image, "scale": 1}],
            [page],
            model,
            [[]],
            [[{"bbox": box, "score": 0.73} for box in boxes]],
            "txt",
            "high",
            set(),
            ctx,
        )
        crop.assert_called_once_with(boxes[1], image, 1.0)
    ctx.ocr_model.ocr.assert_called_once()
    assert len(ctx.ocr_model.ocr.call_args.args[0]) == 1
    assert ["".join(part["content"] for part in block["content"]) for block in model[0]] == ["Clean line", "A-B"]


def test_identical_font_and_text_do_not_share_span_errors() -> None:
    """即使同一字体的两行输出相同字符，也只对含有已确认原始索引的一行回退。"""
    chars = []
    spans = []
    for y in (0, 20):
        box = (0, y, 20, y + 10)
        spans.append(_AnalyzeSpan(ContentType.TEXT, box, metadata={"chars": [], "height": 10, "width": 20}))
        for x, text in enumerate("ĸ7ĸ"):
            chars.append(
                {"char": text, "font": {"name": "TimesNewRoman"}, "char_idx": y + x, "bbox": (5 * x, y, 5 * x + 5, y + 10)}
            )
    pending = native.fill_char_in_spans(spans, chars, 10, detect_scripts=False, unicode_map_errors=frozenset({20, 22}))
    assert pending == [spans[1]]
    assert spans[0].content == spans[1].content == "ĸ7ĸ"


@pytest.mark.parametrize("single_error", [False, True], ids=["empty", "one-error"])
def test_only_zero_errors_use_cached_rust_texts(single_error: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """空证据保留 Rust 整段快路；一个错误复用已缓存的索引并触发局部识别。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(100, 50))
    canvas.drawString(10, 20, "Clean 123")
    canvas.save()
    with PDFDocument(stream.getvalue()) as document:
        page = document[0]
        cache = snapshots.create_page_snapshot_cache([page], enabled=True)
        entry = snapshots.get_page_snapshot_entry(cache, 0, page)
        assert entry is not None
        owner = entry.text_owner
        geometry = entry.get_full_snapshot(page).text_geometry
        expected = frozenset({geometry.chars[0]["char_idx"]}) if single_error else frozenset()
        entry.text_owner = SimpleNamespace(unicode_map_error_indices=tuple(expected))
        probe = Mock(side_effect=AssertionError("快照已有错误索引"))
        monkeypatch.setattr(page, "_get_unicode_map_error_indices", probe, raising=False)
        errors = snapshots.get_page_unicode_map_errors(page, geometry, entry)
        assert errors == expected and snapshots.get_page_unicode_map_errors(page, geometry, entry) is errors
        probe.assert_not_called()
        span = _AnalyzeSpan(ContentType.TEXT, (5, 16, 70, 34), metadata={"height": 18, "width": 65, "chars": []})
        _native = import_module("docvortex._native")
        before = _native.text_snapshot_stats()[2]
        pending = native.fill_char_in_spans(
            [span], geometry.chars, 18, _native_text=owner, detect_scripts=False, unicode_map_errors=errors
        )
        assert pending == ([span] if single_error else [])
        assert span.content == "Clean 123" and _native.text_snapshot_stats()[2] == before + int(not single_error)


@pytest.mark.parametrize(("indices", "expected"), [([10], True), ([11], False), ([13], False), ([], False)])
def test_map_error_uses_assigned_non_whitespace_chars(indices: list[int], expected: bool) -> None:
    """只有命中该段的非空白字形才触发后置识别，单个错误也有效。"""
    chars = [cast(Char, {"char": ch, "char_idx": i + 10}) for i, ch in enumerate("A B")]
    assert native._should_post_ocr_map_errors(chars, frozenset(indices)) is expected


@pytest.mark.parametrize(
    ("recognized", "confidence", "contrast"),
    [
        ("recognized", 0.501, 0.17),
        ("rejected", 0.5, 0.8),
        ("rejected", 0.1, 0.8),
        ("", 1.0, 0.8),
        (" \t", 1.0, 0.8),
        ("unused", 0.99, 0.169),
    ],
)
def test_map_error_post_ocr_preserves_native_backup(
    recognized: str, confidence: float, contrast: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """用错位的原始索引实际分配字符，验证 OCR 成功、空识别、低分和低对比度的文本与分数。"""
    original = "09 ĸØ,  ĸ×"
    chars = [cast(Char, {"char_idx": i * 2, "char": ch, "bbox": (i * 5, 0, i * 5 + 5, 10)}) for i, ch in enumerate(original)]
    box = (0, 0, len(chars) * 5, 10)
    span = _AnalyzeSpan(ContentType.TEXT, box, score=0.73, metadata={"chars": [], "height": 10, "width": box[2]})
    errors = frozenset(c["char_idx"] for c in chars if c["char"] == "ĸ")
    assert native.fill_char_in_spans([span], chars, 10, detect_scripts=False, unicode_map_errors=errors) == [span]
    assert span.metadata[native.POST_OCR_FALLBACK_CONTENT_KEY] == original
    assert span.metadata[native.POST_OCR_REASON_KEY] == native.POST_OCR_REASON_UNICODE_MAP_ERROR
    monkeypatch.setattr(native, "calculate_contrast", lambda *args, **kwargs: contrast)
    with Image.new("RGB", (box[2], box[3])) as image:
        assert native._prepare_post_ocr_spans([span], [span], image, 1.0) == [span]
    ctx = MagicMock()
    ctx.ocr_model.ocr.return_value = [[(recognized, confidence)]]
    content._apply_window_post_ocr(ctx, [{0: [_AnalyzeLine(box, [span])]}])
    expected = (recognized, confidence) if recognized == "recognized" else (original, 0.73)
    assert (span.content, span.score) == expected
    assert span.image is None and span.metadata == {}
    assert ctx.ocr_model.ocr.call_count == int(contrast >= 0.17)


def test_sample_section_reference_routes_only_its_single_error_line() -> None:
    """用样本第一页的相邻行覆盖单个罗马数字映射错误及同栏干净正文。"""
    sample = Path(__file__).resolve().parents[3] / "docvortex/demo/pdfs/mixed_elements_pages_07_10.pdf"
    if not sample.is_file():
        pytest.skip("需要相邻的 DocVortex 仓库提供跨项目回归样本")
    with PDFDocument(sample.read_bytes()) as document:
        page = document[0]
        owner = page.get_text_snapshot()
        if not hasattr(owner, "unicode_map_error_indices"):
            pytest.skip("需要提供映射错误索引的原生文字快照")
        geometry = page.get_chars_with_geometry()
        boxes = [(313, 348, 551, 359), (313, 359.4, 551, 370.3)]
        spans = [_AnalyzeSpan(ContentType.TEXT, box, metadata={"height": 11, "width": 238, "chars": []}) for box in boxes]
        pending = native.fill_char_in_spans(
            spans,
            geometry.chars,
            11,
            detect_scripts=False,
            _native_text=owner,
            unicode_map_errors=frozenset(owner.unicode_map_error_indices),
        )
    assert pending == [spans[0]]
    assert spans[0].content.startswith("In section ċ,")
    assert spans[1].content == "based on program slicing. The framework of the dead code"


@pytest.mark.parametrize(("glyph_angle", "page_rotation"), [(90, 0), (180, 0), (270, 0), (0, 90)])
def test_rotated_pdf_map_error_reaches_ocr_upright(glyph_angle: int, page_rotation: int) -> None:
    """真实 PDF 设置字符或页面方向，仅注入错误索引，逐像素核对 OCR 收到的正向裁图。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(200, 200))
    canvas.setPageRotation(page_rotation)
    canvas.translate(100, 100)
    canvas.rotate(-glyph_angle)
    canvas.drawString(0, 0, "Test Line")
    canvas.save()
    angle = (glyph_angle + page_rotation) % 360
    with PDFDocument(stream.getvalue()) as doc, doc.render_page(0, scale=2).pil_image as image:
        page = doc[0]
        chars = page.get_chars()
        boxes = [char["bbox"].bbox for char in chars if char["char"].strip()]
        box = (
            min(b[0] for b in boxes) - 1,
            min(b[1] for b in boxes) - 1,
            max(b[2] for b in boxes) + 1,
            max(b[3] for b in boxes) + 1,
        )
        span = _AnalyzeSpan(ContentType.TEXT, box, score=0.8)
        # 两个矮横框建立真实的中位行高，让 90/270 度目标走竖排组行分支。
        others = [_AnalyzeSpan(ContentType.TEXT, (2, y, 12, y + 5)) for y in (10, 20)]
        spans = native.txt_spans_extract(
            page,
            [span, *others],
            image,
            2,
            [(*box, None, None, None, "text")],
            [],
            unicode_map_errors=frozenset({chars[0]["char_idx"]}),
        )
        assert span.metadata[native.POST_OCR_FALLBACK_CONTENT_KEY] == "Test Line"
        assert span.metadata[native.POST_OCR_REASON_KEY] == native.POST_OCR_REASON_UNICODE_MAP_ERROR
        assert span.metadata[native.POST_OCR_ANGLE_KEY] == angle
        ctx = MagicMock()
        ctx.ocr_model.ocr.return_value = [[("Test Line", 0.99)]]
        content._apply_window_post_ocr(ctx, [{0: [_AnalyzeLine(box, spans)]}])
        with native.get_crop_img(box, image, 2) as crop:
            expected = np.rot90(np.asarray(crop)[:, :, ::-1], angle // 90)
            np.testing.assert_array_equal(ctx.ocr_model.ocr.call_args.args[0][0], expected)
        assert span.score == 0.99 and native.POST_OCR_ANGLE_KEY not in span.metadata
