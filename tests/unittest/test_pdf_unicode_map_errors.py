"""验证原生映射错误的窗口传递、逐行 OCR 决策和原文恢复。"""

from contextlib import closing
from importlib import import_module
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, Mock

import pytest
from docvortex.document.pdf import Char, PDFDocument, PDFPageTextGeometry
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf import snapshots, window
from mineru.backend.analysis.pdf.text import content, native
from mineru.backend.analysis.pdf.text.models import _AnalyzeLine, _AnalyzeSpan
from mineru.types import ContentType


@pytest.mark.parametrize(
    "source", ["snapshot", "table_geometry", "page_geometry", "external_geometry", "older_snapshot", "older_docvortex"]
)
def test_real_window_only_routes_the_affected_line(source: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """从窗口入口检查同字体族的相邻行、表格缓存复用以及兼容路径的最终输出。"""
    sample = Path(__file__).resolve().parents[3] / "docvortex/demo/pdfs/mixed_elements_pages_07_10.pdf"
    if not sample.is_file():
        pytest.skip("需要相邻的 DocVortex 仓库提供跨项目回归样本")
    payload = sample.read_bytes()
    with PDFDocument(payload) as document:
        page = document[1]
        routed = source in {"snapshot", "table_geometry", "page_geometry", "older_snapshot"}
        reader = getattr(page, "_get_unicode_map_error_indices", None)
        if reader is None and routed:
            pytest.skip("该 DocVortex 版本未提供映射错误证据")
        probe = Mock(wraps=reader)
        monkeypatch.setattr(
            page, "_get_unicode_map_error_indices", None if source == "older_docvortex" else probe, raising=False
        )
        if source == "table_geometry":
            monkeypatch.setattr(page, "get_text_snapshot", lambda: None)
        monkeypatch.setattr(window, "_get_window_pdf_pages", lambda *_: [page])
        ctx = MagicMock()
        ctx.layout_model.batch_predict.return_value = [[{"label": "table", "bbox": [20, 20, 200, 200]}]]
        ctx.table_orientation_cls_model.batch_predict.return_value = ["0"]
        ctx.ocr_model.ocr.return_value = [[("S ← Ø, C ← Ø", 0.99)]]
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
                entry.text_owner = object()  # 模拟没有错误索引属性的旧版快照。
            elif source == "snapshot":
                assert entry.text_owner is not None
                assert {1412, 1419} <= set(entry.text_owner.unicode_map_error_indices)
            probe.assert_not_called()
            geometries: list[PDFPageTextGeometry | None] | None = (
                [page.get_chars_with_geometry()] if source == "external_geometry" else state.page_text_geometries
            )
            boxes = [(63, 538, 185, 548.8), (63, 549.25, 143, 560.07), (63, 560.52, 200, 571.4)]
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
            ]
            assert probe.call_count == int(source in {"table_geometry", "page_geometry", "older_snapshot"})
            assert ctx.ocr_model.ocr.call_count == int(routed)
            if routed:
                assert len(ctx.ocr_model.ocr.call_args.args[0]) == 1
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
        monkeypatch.setattr(
            page,
            "_get_unicode_map_error_indices",
            lambda chars: frozenset(c["char_idx"] for c in chars if c["char"] == "X"),
            raising=False,
        )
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
def test_page_below_threshold_caches_probe_and_uses_rust_texts(single_error: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """零个或一个映射错误均只查询一次，随后正文走真实 Rust 整段回填。"""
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
        assert (
            native.fill_char_in_spans(
                [span], geometry.chars, 18, _native_text=owner, detect_scripts=False, unicode_map_errors=errors
            )
            == []
        )
        assert span.content == "Clean 123" and _native.text_snapshot_stats()[2] == before + 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("x", False),
        ("xAx" + "A" * 37, True),
        ("xAx" + "A" * 38, False),
        ("xx" + "A" * 50, True),
        ("x x" + "A" * 50, False),
    ],
)
def test_map_error_threshold_uses_assigned_non_whitespace_chars(text: str, expected: bool) -> None:
    """匹配单个错误、连续错误以及含空白时的 5% 密度边界。"""
    chars = [cast(Char, {"char": ch, "char_idx": i + 10}) for i, ch in enumerate(text)]
    errors = frozenset(c["char_idx"] for c in chars if c["char"] == "x")
    assert native._should_post_ocr_map_errors(chars, errors, len(text.replace(" ", ""))) is expected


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
    chars = [
        cast(Char, {"char_idx": i * 2, "char": ch, "bbox": (i * 5, 0, i * 5 + 5, 10)}) for i, ch in enumerate(original)
    ]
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
