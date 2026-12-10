# Copyright (c) Opendatalab. All rights reserved.
"""混合 PDF 逐页自动路由（page_auto）与 Flash/Standard 窗口编排单元测试。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from mineru.backend.analysis.pdf.page_routing import (
    PAGE_AUTO_RULE_VERSION,
    PageAutoRuleConfig,
    plan_pdf_page_routing,
)
from mineru.backend.analysis.pdf.window import (
    _consecutive_mode_segments,
    aio_process_pdf_windows,
    process_pdf_windows,
)
from mineru.backend.analyze import _remap_page_parse_modes, _validate_analyze
from mineru.errors import InvalidRequestError
from mineru.integrations.docvortex import MinerUMetadata, build_metadata
from mineru.kit.file_parse.models import ParseOptions, fingerprint
from mineru.parser.mineru_parser import MinerUParser
from mineru.tasks.contracts import TaskFileInput, UploadTaskOptions
from mineru.tasks.errors import ApiServerError
from mineru.tasks.service import resolve_task_tier


@dataclass
class _FakePathInfo:
    bbox: tuple[float, float, float, float]
    fill_visible: bool = True


class _FakePDFDocument:
    """轻量模拟 DocVortex PDFDocument 几何与文本接口。"""

    def __init__(self, pages: list[dict[str, Any]], *, fail_on_page: int | None = None) -> None:
        self._pages = pages
        self._fail_on_page = fail_on_page
        self.path_calls: list[int] = []

    @property
    def page_count(self) -> int:
        return len(self._pages)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._pages[idx]

    def page_size(self, page_idx: int) -> tuple[float, float]:
        if self._fail_on_page == page_idx:
            raise RuntimeError("corrupt page stream")
        return self._pages[page_idx].get("size", (1000.0, 1000.0))

    def get_page_image_bboxes(self, page_idx: int) -> list[tuple[float, float, float, float]]:
        return list(self._pages[page_idx].get("images", []))

    def get_page_chars(self, page_idx: int) -> list[dict[str, Any]]:
        return list(self._pages[page_idx].get("chars", []))

    def get_page_path_infos(self, page_idx: int) -> list[_FakePathInfo]:
        self.path_calls.append(page_idx)
        return list(self._pages[page_idx].get("paths", []))


def _make_chars(
    count: int,
    *,
    bbox: tuple[float, float, float, float] = (100.0, 200.0, 110.0, 210.0),
    render_mode: int | None = 0,
) -> list[dict[str, Any]]:
    result = []
    for i in range(count):
        item: dict[str, Any] = {"char": "财", "bbox": bbox, "char_idx": i}
        if render_mode is not None:
            item["text_render_mode"] = render_mode
        result.append(item)
    return result


class TestPageAutoRouting:
    def test_native_text_and_blank_pages_route_to_txt(self) -> None:
        doc = _FakePDFDocument(
            [
                {"chars": _make_chars(50)},  # normal native page
                {"chars": [], "images": [], "paths": []},  # blank page
            ]
        )
        plan = plan_pdf_page_routing(doc)  # type: ignore[arg-type]
        assert plan.rule_version == PAGE_AUTO_RULE_VERSION
        assert plan.resolved_mode == "txt"
        assert plan.shortcut_applied is False
        assert [(d.page_index, d.parse_mode, d.reason) for d in plan.decisions] == [
            (0, "txt", "native_text"),
            (1, "txt", "native_text"),
        ]
        # Page 0 had >= 20 visible chars, so path_infos was skipped for speed.
        assert doc.path_calls == [1]

    def test_vector_outlined_page_routes_to_ocr(self) -> None:
        paths = [_FakePathInfo((10.0, 10.0, 20.0, 20.0), fill_visible=True) for _ in range(60)]
        doc = _FakePDFDocument(
            [
                {"chars": _make_chars(100)},
                {"chars": [], "images": [], "paths": paths},
            ]
        )
        plan = plan_pdf_page_routing(doc)  # type: ignore[arg-type]
        assert plan.resolved_mode == "mixed"
        assert plan.decisions[0].parse_mode == "txt"
        assert plan.decisions[1].parse_mode == "ocr"
        assert plan.decisions[1].reason == "low_text_with_graphics"

    def test_hidden_ocr_layer_over_scan_routes_to_ocr(self) -> None:
        doc = _FakePDFDocument(
            [
                {"chars": _make_chars(100)},
                {"chars": _make_chars(300, render_mode=3), "images": [(0.0, 0.0, 1000.0, 1000.0)]},
            ]
        )
        plan = plan_pdf_page_routing(doc)  # type: ignore[arg-type]
        assert plan.resolved_mode == "mixed"
        assert plan.decisions[1].parse_mode == "ocr"
        assert plan.decisions[1].reason == "low_text_with_graphics"

    def test_repeated_header_logo_filtered_while_content_image_triggers_ocr(self) -> None:
        # 5 pages all have a 4.75% repeated header logo; page 3 also has a 25% content chart.
        logo = (100.0, 20.0, 575.0, 120.0)  # 475*100 / 1e6 = 4.75%
        chart = (100.0, 300.0, 600.0, 800.0)  # 500*500 / 1e6 = 25%
        pages = [{"chars": _make_chars(100), "images": [logo]} for _ in range(5)]
        pages[3]["images"].append(chart)
        doc = _FakePDFDocument(pages)

        plan = plan_pdf_page_routing(doc)  # type: ignore[arg-type]
        assert plan.resolved_mode == "mixed"
        assert plan.page_modes == ["txt", "txt", "txt", "ocr", "txt"]
        assert plan.decisions[3].reason == "content_image"

    def test_repeated_watermark_with_text_exempted_unless_render_mode_missing_on_large_image(self) -> None:
        wm = (0.0, 0.0, 1000.0, 1000.0)  # 100% area
        # With text_render_mode=0 present, watermark with >=30 visible chars is exempted.
        pages_visible = [
            {"chars": _make_chars(50, bbox=(200.0, 200.0, 210.0, 210.0), render_mode=0), "images": [wm]}
            for _ in range(4)
        ]
        plan_ok = plan_pdf_page_routing(_FakePDFDocument(pages_visible))  # type: ignore[arg-type]
        assert plan_ok.resolved_mode == "txt"

        # Without text_render_mode exposed, >=40% image is NOT exempted (protects hidden OCR scans).
        pages_no_rm = [
            {"chars": _make_chars(50, bbox=(200.0, 200.0, 210.0, 210.0), render_mode=None), "images": [wm]}
            for _ in range(4)
        ]
        plan_safe = plan_pdf_page_routing(_FakePDFDocument(pages_no_rm))  # type: ignore[arg-type]
        assert plan_safe.resolved_mode == "ocr"

    def test_tiny_and_header_footer_small_logos_filtered_even_on_2_page_selection(self) -> None:
        doc = _FakePDFDocument(
            [
                # tiny 0.2% image + top-10% 2% logo -> both filtered
                {"chars": _make_chars(80), "images": [(10.0, 500.0, 50.0, 550.0), (10.0, 10.0, 260.0, 90.0)]},
                {"chars": _make_chars(80), "images": []},
            ]
        )
        plan = plan_pdf_page_routing(doc)  # type: ignore[arg-type]
        assert plan.resolved_mode == "txt"

    def test_doc_ocr_shortcut_at_80_percent(self) -> None:
        scan = (0.0, 0.0, 1000.0, 1000.0)
        pages = [{"chars": [], "images": [scan]} for _ in range(4)] + [{"chars": _make_chars(100), "images": []}]
        plan = plan_pdf_page_routing(_FakePDFDocument(pages), PageAutoRuleConfig())  # type: ignore[arg-type]
        assert plan.resolved_mode == "ocr"
        assert plan.shortcut_applied is True
        assert plan.ocr_pages == 5
        assert plan.txt_pages == 0
        assert plan.decisions[4].parse_mode == "ocr"
        assert plan.decisions[4].reason == "doc_ocr_shortcut"

    def test_page_error_propagates_with_1_based_page_number(self) -> None:
        doc = _FakePDFDocument([{"chars": _make_chars(50)}, {"chars": []}], fail_on_page=1)
        with pytest.raises(RuntimeError, match="page 2"):
            plan_pdf_page_routing(doc)  # type: ignore[arg-type]


class TestMetadataAndValidation:
    def test_metadata_mixed_and_backward_compat(self) -> None:
        plain = build_metadata(effort="flash", parse_mode="txt")
        assert plain == {"mineru": {"tier": "flash", "parse_mode": "txt"}}

        mixed = build_metadata(
            effort="high",
            parse_mode="mixed",
            routing_rule_version=PAGE_AUTO_RULE_VERSION,
            page_parse_modes=[
                {"page_no": 1, "parse_mode": "txt", "reason": "native_text"},
                {"page_no": 2, "parse_mode": "ocr", "reason": "content_image"},
            ],
        )
        validated = MinerUMetadata.model_validate(mixed["mineru"])
        assert validated.tier == "standard"
        assert validated.parse_mode == "mixed"
        assert validated.routing_rule_version == PAGE_AUTO_RULE_VERSION
        assert validated.page_parse_modes is not None
        assert len(validated.page_parse_modes) == 2

    def test_remap_page_parse_modes_for_non_contiguous_page_range(self) -> None:
        records = [
            {"page_no": 1, "parse_mode": "txt", "reason": "native_text"},
            {"page_no": 2, "parse_mode": "ocr", "reason": "content_image"},
        ]
        remapped = _remap_page_parse_modes(records, [2, 9])
        assert remapped is not None
        assert [r["page_no"] for r in remapped] == [3, 10]

    def test_fingerprint_includes_rule_version_for_page_auto(self) -> None:
        fp_auto = fingerprint("a.pdf", 100, "0" * 64, ParseOptions(tier="flash", ocr_mode="auto"))
        fp_page = fingerprint("a.pdf", 100, "0" * 64, ParseOptions(tier="flash", ocr_mode="page_auto"))
        assert fp_auto != fp_page

    def test_task_and_parser_validation_rejects_unsupported_combinations(self) -> None:
        pdf_input = [TaskFileInput(file_name="report.pdf", bytes=100)]
        png_input = [TaskFileInput(file_name="scan.png", bytes=100)]

        assert resolve_task_tier(UploadTaskOptions(tier="flash", ocr_mode="page_auto"), pdf_input, {"flash", "standard"}) == "flash"
        assert resolve_task_tier(UploadTaskOptions(tier="standard", ocr_mode="page_auto"), pdf_input, {"flash", "standard"}) == "standard"

        with pytest.raises(ApiServerError):
            resolve_task_tier(UploadTaskOptions(tier="basic", ocr_mode="page_auto"), pdf_input, {"basic", "standard"})
        with pytest.raises(ApiServerError):
            resolve_task_tier(UploadTaskOptions(tier="advanced", ocr_mode="page_auto"), pdf_input, {"advanced"})
        with pytest.raises(ApiServerError):
            resolve_task_tier(UploadTaskOptions(tier="flash", ocr_mode="page_auto"), png_input, {"flash"})

        with pytest.raises(InvalidRequestError):
            MinerUParser(tier="basic", parse_mode="page_auto")
        with pytest.raises(ValueError, match="PDF"):
            _validate_analyze("flash", "docx", None, "page_auto")
        with pytest.raises(ValueError, match="flash and high"):
            _validate_analyze("medium", "pdf", None, "page_auto")


class TestWindowOrchestration:
    def test_consecutive_mode_segments_respect_window_boundaries(self) -> None:
        modes = ["txt", "txt", "ocr", "ocr", "txt", "txt", "ocr", "txt", "ocr"]
        assert _consecutive_mode_segments(modes, 0, 7, "ocr") == [(2, 3), (6, 6)]
        assert _consecutive_mode_segments(modes, 8, 8, "ocr") == [(8, 8)]

    def test_flash_mixed_window_replaces_only_ocr_segments_and_runs_native_once(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MINERU_PROCESSING_WINDOW_SIZE", "8")
        doc = _FakePDFDocument([{} for _ in range(10)])
        modes = ["txt", "txt", "ocr", "ocr", "txt", "txt", "ocr", "txt", "ocr", "txt"]

        native_calls: list[set[int] | None] = []
        ocr_calls: list[tuple[int, int]] = []

        def fake_flash_txt(document: Any, window_size: int, *, txt_indices: set[int] | None = None):
            native_calls.append(txt_indices)
            return [[{"src": "txt", "p": i}] for i in range(document.page_count)]

        def fake_process_window(file_bytes, document, window, **kwargs):
            assert kwargs["effort"] == "flash"
            assert kwargs["parse_mode"] == "ocr"
            ocr_calls.append((window.start, window.end))
            return [[{"src": "ocr", "p": p}] for p in range(window.start, window.end + 1)]

        with (
            patch("mineru.backend.analysis.pdf.window._run_flash_txt_pages", side_effect=fake_flash_txt),
            patch("mineru.backend.analysis.pdf.window._process_pdf_window", side_effect=fake_process_window),
        ):
            result = process_pdf_windows(
                b"%PDF-fake",
                doc,  # type: ignore[arg-type]
                effort="flash",
                parse_mode="mixed",
                image_analysis=False,
                flash_txt_mode=False,
                hybrid_model=MagicMock(),
                vlm_predictor=None,
                page_modes=modes,
            )

        assert native_calls == [{0, 1, 4, 5, 7, 9}]
        assert ocr_calls == [(2, 3), (6, 6), (8, 8)]
        assert len(result) == 10
        for idx, expected_mode in enumerate(modes):
            assert result[idx] == [{"src": expected_mode, "p": idx}]

    def test_standard_mixed_sync_and_async_share_render_and_preserve_order(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MINERU_PROCESSING_WINDOW_SIZE", "4")
        doc = _FakePDFDocument([{"id": i} for i in range(4)])
        modes = ["txt", "ocr", "txt", "ocr"]

        layout_batch_sizes: list[int] = []
        vlm_calls: list[tuple[int, bool]] = []
        attached_visuals: list[tuple[int, list[Any]]] = []

        fake_hybrid = MagicMock()
        fake_hybrid.device = "cpu"
        fake_hybrid.layout_model.batch_predict.side_effect = lambda imgs, batch_size: (
            layout_batch_sizes.append(len(imgs)) or [[] for _ in imgs]
        )

        class _FakeVlm:
            def batch_extract_with_layout(self, **options):
                vlm_calls.append((len(options["images"]), "not_extract_list" in options))
                return [[{"vlm": "txt" if "not_extract_list" in options else "ocr", "i": i}] for i in range(len(options["images"]))]

            async def aio_batch_extract_with_layout(self, **options):
                return self.batch_extract_with_layout(**options)

        def fake_load_images(pdf_bytes, document, start_page_id, end_page_id, image_type):
            return [{"img_pil": Image.new("RGB", (10, 10)), "page_idx": i} for i in range(start_page_id, end_page_id + 1)]

        def fake_finish(state, window_model_list, *, effort, parse_mode, hybrid_model, attach_visuals=True):
            assert attach_visuals is False
            return [[{"mode": parse_mode, "orig_page": img["page_idx"]}] for img in state.images_list]

        def fake_attach(merged, images_list, *, page_start_index):
            attached_visuals.append((page_start_index, [p[0] for p in merged]))

        with (
            patch("mineru.backend.analysis.pdf.window.load_images_from_pdf_bytes_range", side_effect=fake_load_images),
            patch("mineru.backend.analysis.pdf.window._collect_table_items", return_value=[]),
            patch("mineru.backend.analysis.pdf.window._build_vl_style_layout_blocks", side_effect=lambda l, _: [[] for _ in l]),
            patch("mineru.backend.analysis.pdf.window._prepare_window_result", side_effect=lambda s, r, **kw: r),
            patch("mineru.backend.analysis.pdf.window._finish_pdf_window", side_effect=fake_finish),
            patch("mineru.backend.analysis.pdf.window._attach_visual_block_images", side_effect=fake_attach),
            patch("mineru.backend.analysis.pdf.window.local_model_stage"),
            patch("mineru.backend.analysis.pdf.window.get_document_render_session", return_value=None),
        ):
            sync_res = process_pdf_windows(
                b"%PDF-fake",
                doc,  # type: ignore[arg-type]
                effort="high",
                parse_mode="mixed",
                image_analysis=False,
                flash_txt_mode=False,
                hybrid_model=fake_hybrid,
                vlm_predictor=_FakeVlm(),  # type: ignore[arg-type]
                page_modes=modes,
            )
            async_res = asyncio.run(
                aio_process_pdf_windows(
                    b"%PDF-fake",
                    doc,  # type: ignore[arg-type]
                    effort="high",
                    parse_mode="mixed",
                    image_analysis=False,
                    hybrid_model=fake_hybrid,
                    vlm_predictor=_FakeVlm(),  # type: ignore[arg-type]
                    page_modes=modes,
                )
            )

        expected = [
            [{"mode": "txt", "orig_page": 0}],
            [{"mode": "ocr", "orig_page": 1}],
            [{"mode": "txt", "orig_page": 2}],
            [{"mode": "ocr", "orig_page": 3}],
        ]
        assert sync_res == expected
        assert async_res == expected
        # Each run rendered & ran layout ONCE for all 4 pages, and made exactly 2 VLM calls (txt group + ocr group).
        assert layout_batch_sizes == [4, 4]
        assert vlm_calls == [(2, True), (2, False), (2, True), (2, False)]
        assert attached_visuals == [
            (0, [p[0] for p in expected]),
            (0, [p[0] for p in expected]),
        ]
