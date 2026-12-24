from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from _span_test_utils import inline, inline_text
from docvortex.analyzers.pdf import PDF_NATIVE_SCRIPT_MARKUP_KEY, PDFTextEvidence, apply_text_evidence
from docvortex.document.pdf import PDFPageTextGeometry
from docvortex.schema import Producer
from mineru_vl_utils.structs import ContentBlock as VlmContentBlock
from mineru_vl_utils.structs import ExtractResult
from PIL import Image

from mineru.backend import analyze
from mineru.backend.analysis.pdf import constants, layout, normalization, ocr, pipeline, window
from mineru.backend.analysis.pdf.text import content as text_content
from mineru.backend.analysis.pdf.text.models import _AnalyzeLine, _AnalyzeSpan
from mineru.backend.analysis.pdf.text.native import (
    POST_OCR_FALLBACK_CONTENT_KEY,
    POST_OCR_FALLBACK_SCORE_KEY,
)
from mineru.backend.postprocess import document as postprocess_document
from mineru.integrations.docvortex import build_metadata
from mineru.types import RAW_ALGORITHM, RAW_CAPTION, RAW_FOOTNOTE, BlockType, ContentType, MiddleJson, ModelJson

from mineru.backend.analysis.pdf import ocr as stage_ocr
from mineru.backend.analysis.pdf import tables as stage_tables
from mineru.backend.analysis.pdf.text import content as stage_text_content
from mineru.model.runtime import hybrid as hybrid_runtime


def _build_text_lines(*contents: str) -> list[_AnalyzeLine]:
    """按输入文本构造稳定的多行文本结构，供 block content 拼接测试复用。"""
    return [
        _AnalyzeLine(
            bbox=(0.0, float(line_idx), 100.0, float(line_idx + 1)),
            spans=[
                _AnalyzeSpan(
                    type=ContentType.TEXT,
                    bbox=(0.0, float(line_idx), 100.0, float(line_idx + 1)),
                    content=content,
                )
            ],
        )
        for line_idx, content in enumerate(contents)
    ]


def _build_post_ocr_page_block_lines(
    *page_crop_values: int | tuple[int, ...],
) -> tuple[list[dict[int, list[_AnalyzeLine]]], list[_AnalyzeSpan]]:
    """按页构造携带待 OCR 裁图的 span，便于验证窗口级批处理和回填顺序。"""
    page_block_lines_list: list[dict[int, list[_AnalyzeLine]]] = []
    spans: list[_AnalyzeSpan] = []
    for page_idx, crop_values in enumerate(page_crop_values):
        normalized_crop_values = (crop_values,) if isinstance(crop_values, int) else crop_values
        page_spans: list[_AnalyzeSpan] = []
        for span_idx, crop_value in enumerate(normalized_crop_values):
            bbox = (float(span_idx), float(page_idx), float(span_idx + 1), float(page_idx + 1))
            span = _AnalyzeSpan(
                type=ContentType.TEXT,
                bbox=bbox,
                image=np.full((4, 8, 3), crop_value, dtype=np.uint8),
            )
            spans.append(span)
            page_spans.append(span)
        line_bbox = (0.0, float(page_idx), float(len(page_spans)), float(page_idx + 1))
        page_block_lines_list.append({0: [_AnalyzeLine(bbox=line_bbox, spans=page_spans)]})
    return page_block_lines_list, spans


def test_layout_title_split_assigns_global_title_levels() -> None:
    """验证 PDF 标题拆分后文档标题为一级，段落标题从二级开始。"""
    model_list = [
        [
            {"type": constants._VLM_UNCLASSIFIED_TITLE_TYPE, "bbox": [0.1, 0.1, 0.9, 0.2], "content": "Doc"},
            {"type": constants._VLM_UNCLASSIFIED_TITLE_TYPE, "bbox": [0.1, 0.3, 0.9, 0.4], "content": "Section"},
        ]
    ]
    layout_res = [[{"label": BlockType.DOC_TITLE, "bbox": [0.1, 0.1, 0.9, 0.2]}]]

    normalization._apply_layout_title_split(model_list, layout_res, [(1000, 1000)])

    assert [(block["type"], block["level"]) for block in model_list[0]] == [
        (BlockType.DOC_TITLE, 1),
        (BlockType.PARAGRAPH_TITLE, 2),
    ]


def test_convert_vlm_results_to_model_list_uses_builtin_containers() -> None:
    """验证 VLM 容器子类会转换为原生 list/dict，且不会修改源块。"""
    source_block = VlmContentBlock(
        type=BlockType.TEXT,
        bbox=[0.1, 0.2, 0.8, 0.4],
        angle=0,
        content="原始文本",
        merge_prev=True,
    )
    source_page = ExtractResult([source_block], layout_scored=object())

    model_list = layout._convert_vlm_results_to_model_list([source_page, ExtractResult()])

    assert type(model_list) is list
    assert all(type(page) is list for page in model_list)
    assert type(model_list[0][0]) is dict
    assert model_list[0][0] == {
        "type": BlockType.TEXT,
        "bbox": [0.1, 0.2, 0.8, 0.4],
        "angle": 0,
        "content": "原始文本",
    }
    assert model_list[1] == []
    assert model_list[0] is not source_page
    assert model_list[0][0] is not source_block

    model_list[0][0]["content"] = "转换后文本"
    assert source_block["content"] == "原始文本"


def test_convert_vlm_results_deep_copies_projected_mutable_fields() -> None:
    """验证 VLM 投影后的可变字段不会与上游对象共享引用。"""
    source_cell_merge = [1, 0]
    source_block = {
        "type": BlockType.TABLE,
        "bbox": [0.1, 0.2, 0.8, 0.4],
        "content": "<table></table>",
        "cell_merge": source_cell_merge,
    }

    model_list = layout._convert_vlm_results_to_model_list([[source_block]])
    model_list[0][0]["cell_merge"].append(1)

    assert source_cell_merge == [1, 0]


@pytest.mark.parametrize("auto_mode", [False, True])
@pytest.mark.parametrize(
    ("effort", "parse_mode", "vlm_method_name"),
    [
        ("high", "txt", "batch_extract_with_layout"),
        ("high", "ocr", "batch_extract_with_layout"),
        ("xhigh", "txt", "batch_two_step_extract"),
        ("xhigh", "ocr", "batch_two_step_extract"),
    ],
)
def test_doc_analyze_converts_vlm_results_before_downstream_processing(
    monkeypatch: pytest.MonkeyPatch,
    effort: str,
    parse_mode: str,
    vlm_method_name: str,
    auto_mode: bool,
) -> None:
    """验证 high/xhigh 的 TXT/OCR 路径都只向后续阶段传递原生 list/dict。"""
    source_block = VlmContentBlock(
        type=BlockType.PAGE_NUMBER,
        bbox=[0.45, 0.9, 0.55, 0.95],
        angle=0,
        content="1",
    )
    source_page = ExtractResult([source_block], layout_scored=object())
    fake_document = MagicMock()
    fake_document.page_count = 1
    fake_document.classify.return_value = parse_mode
    fake_document.__getitem__.return_value = MagicMock(size=(612.0, 792.0))

    hybrid_model = MagicMock()
    hybrid_model.device = "cpu"
    hybrid_model.layout_model.batch_predict.return_value = [[]]
    hybrid_singleton = MagicMock()
    hybrid_singleton.get_model.return_value = hybrid_model

    vlm_predictor = MagicMock()
    getattr(vlm_predictor, vlm_method_name).return_value = [source_page]
    page_image = Image.new("RGB", (64, 96), "white")

    def fake_process_text_and_formulas(
        _images_list: object,
        _pdf_pages: object,
        window_model_list: list[list[dict[str, object]]],
        _parse_mode: object,
        _effort: object,
        _hybrid_model: object,
        _images_layout_res: object,
        _page_text_geometries: object,
        *,
        page_vector_geometries: object,
        np_images: object,
        recognized_inline_formulas: object = None,
    ) -> list[list[dict[str, object]]]:
        """原样返回窗口结果，并在后处理入口校验精确容器类型。"""
        assert type(window_model_list) is list
        assert all(type(page) is list for page in window_model_list)
        assert all(type(block) is dict for page in window_model_list for block in page)
        if parse_mode == "txt":
            assert recognized_inline_formulas == [[]]
            assert isinstance(_page_text_geometries, list)
            assert len(_page_text_geometries) == 1
        else:
            assert _page_text_geometries is None
        return window_model_list

    xhigh_normalizer = MagicMock(wraps=layout._normalize_xhigh_vlm_blocks)
    native_table_priority = MagicMock(return_value=MagicMock(total=0))
    monkeypatch.setattr(pipeline, "PDFDocument", MagicMock(return_value=fake_document))
    monkeypatch.setattr(hybrid_runtime, "HybridLocalModelContextSingleton", MagicMock(return_value=hybrid_singleton))
    monkeypatch.setattr(
        pipeline,
        "get_vlm_predictor",
        MagicMock(return_value=(vlm_predictor, "transformers")),
    )
    monkeypatch.setattr(
        window,
        "load_images_from_pdf_bytes_range",
        MagicMock(return_value=[{"img_pil": page_image, "scale": 1.0}]),
    )
    monkeypatch.setattr(window, "_process_text_and_formulas", fake_process_text_and_formulas)
    monkeypatch.setattr(stage_tables, "_apply_native_txt_table_priority", native_table_priority)
    monkeypatch.setattr(window, "_normalize_xhigh_vlm_blocks", xhigh_normalizer)
    monkeypatch.setattr(stage_ocr, "_apply_seal_ocr", MagicMock())
    monkeypatch.setattr(window, "_supplement_missing_image_block_containers", MagicMock())
    monkeypatch.setattr(window, "_attach_visual_block_images", MagicMock())
    expected_middle_json = MiddleJson(
        pages=[],
        is_full_document=True,
        metadata={"file_suffix": "pdf", "producer": Producer(name="mineru", version="test")},
        extensions=build_metadata(
            effort=effort,
            parse_mode=parse_mode,
        ),
    )
    monkeypatch.setattr(postprocess_document, "model_json_to_middle_json", MagicMock(return_value=expected_middle_json))
    monkeypatch.setattr(pipeline, "clean_memory", MagicMock())

    middle_json, model_json = analyze.doc_analyze(
        b"fake-pdf",
        effort=effort,  # type: ignore[arg-type]
        parse_mode="auto" if auto_mode else parse_mode,  # type: ignore[arg-type]
    )

    assert fake_document.classify.call_count == int(auto_mode)
    getattr(vlm_predictor, vlm_method_name).assert_called_once()
    assert isinstance(model_json, ModelJson)
    assert type(model_json.pages) is list
    assert type(model_json.pages[0]) is list
    assert type(model_json.pages[0][0]) is dict
    assert model_json.pages == [[{"type": BlockType.PAGE_NUMBER, "bbox": [0.45, 0.9, 0.55, 0.95], "content": inline("1")}]]
    assert model_json.page_index_map == []
    assert model_json.metadata.file_suffix == "pdf"
    assert (
        model_json.extensions["mineru"]["tier"]
        == {"flash": "flash", "medium": "basic", "high": "standard", "xhigh": "advanced"}[effort]
    )
    assert model_json.extensions["mineru"]["parse_mode"] == parse_mode
    assert isinstance(middle_json, MiddleJson)
    assert middle_json is expected_middle_json
    assert middle_json.pages == []
    assert middle_json.is_full_document is True
    assert (
        middle_json.extensions["mineru"]["tier"]
        == {"flash": "flash", "medium": "basic", "high": "standard", "xhigh": "advanced"}[effort]
    )
    assert middle_json.extensions["mineru"]["parse_mode"] == parse_mode
    assert type(source_page) is ExtractResult
    assert type(source_block) is VlmContentBlock
    assert source_block["angle"] == 0

    if effort == "xhigh":
        xhigh_normalizer.assert_called_once()
        normalized_model_list = xhigh_normalizer.call_args.args[0]
        assert all(type(page) is list for page in normalized_model_list)
        assert all(type(block) is dict for page in normalized_model_list for block in page)
        vlm_predictor.batch_two_step_extract.assert_called_once()
        vlm_predictor.batch_extract_with_layout.assert_not_called()
    else:
        xhigh_normalizer.assert_not_called()
        vlm_predictor.batch_extract_with_layout.assert_called_once()
        vlm_predictor.batch_two_step_extract.assert_not_called()

    if effort == "high" and parse_mode == "txt":
        native_table_priority.assert_called_once()
    else:
        native_table_priority.assert_not_called()


def test_xhigh_vlm_blocks_normalize_visual_annotation_types() -> None:
    """验证 xhigh VLM 的细分视觉标题和脚注会统一成通用类型。"""
    page_blocks = [
        {"type": BlockType.TABLE_CAPTION, "content": "table caption"},
        {"type": BlockType.IMAGE_CAPTION, "content": "image caption"},
        {"type": BlockType.CODE_CAPTION, "content": "code caption"},
        {"type": BlockType.TABLE_FOOTNOTE, "content": "table footnote"},
        {"type": BlockType.IMAGE_FOOTNOTE, "content": "image footnote"},
        {"type": BlockType.TEXT, "content": "text"},
    ]

    layout._normalize_xhigh_vlm_blocks([page_blocks])

    assert [block["type"] for block in page_blocks] == [
        RAW_CAPTION,
        RAW_CAPTION,
        RAW_CAPTION,
        RAW_FOOTNOTE,
        RAW_FOOTNOTE,
        BlockType.TEXT,
    ]
    assert [block["content"] for block in page_blocks] == [
        "table caption",
        "image caption",
        "code caption",
        "table footnote",
        "image footnote",
        "text",
    ]


def test_six_pdf_text_types_keep_normalized_line_metadata() -> None:
    """验证包括 ref_text 在内的六类 PDF 文本块统一保留归一化 lines。"""
    assert constants.LINE_METADATA_BLOCK_TYPES == {
        BlockType.TEXT,
        BlockType.REF_TEXT,
        BlockType.DOC_TITLE,
        BlockType.PARAGRAPH_TITLE,
        RAW_CAPTION,
        RAW_FOOTNOTE,
    }
    text_block = {"type": BlockType.TEXT, "content": "text"}
    ref_text_block = {"type": BlockType.REF_TEXT, "content": "reference"}
    doc_title_block = {"type": BlockType.DOC_TITLE, "content": "doc title"}
    paragraph_title_block = {
        "type": BlockType.PARAGRAPH_TITLE,
        "content": "paragraph title",
    }
    caption_block = {"type": RAW_CAPTION, "content": "caption"}
    footnote_block = {"type": RAW_FOOTNOTE, "content": "footnote"}
    unrelated_block = {
        "type": BlockType.EQUATION,
        "content": "x=1",
        "lines": [{"bbox": [0, 0, 1, 1]}],
    }
    page_blocks = [
        text_block,
        ref_text_block,
        doc_title_block,
        paragraph_title_block,
        caption_block,
        footnote_block,
        unrelated_block,
    ]

    text_content._apply_block_content_and_line_metadata(
        page_blocks,
        {
            0: _build_text_lines("text"),
            1: _build_text_lines("reference"),
            2: _build_text_lines("doc title"),
            3: _build_text_lines("paragraph title"),
            4: _build_text_lines("caption line 1", "caption line 2"),
            5: _build_text_lines("footnote"),
            6: _build_text_lines("x=1"),
        },
        (200.0, 100.0),
    )

    assert text_block["lines"] == [{"bbox": [0.0, 0.0, 0.5, 0.01]}]
    assert ref_text_block["lines"] == [{"bbox": [0.0, 0.0, 0.5, 0.01]}]
    assert doc_title_block["lines"] == [{"bbox": [0.0, 0.0, 0.5, 0.01]}]
    assert paragraph_title_block["lines"] == [{"bbox": [0.0, 0.0, 0.5, 0.01]}]
    assert caption_block["lines"] == [
        {"bbox": [0.0, 0.0, 0.5, 0.01]},
        {"bbox": [0.0, 0.01, 0.5, 0.02]},
    ]
    assert footnote_block["lines"] == [{"bbox": [0.0, 0.0, 0.5, 0.01]}]
    assert "lines" not in unrelated_block


@pytest.mark.parametrize("effort", ["high", "xhigh"])
def test_high_ocr_detects_lines_for_all_six_pdf_text_types(
    effort: str,
) -> None:
    """验证 High/XHigh OCR 对 ref_text 和其余行框文本类型都执行行检测。"""

    ocr_det_type, mfr_enabled = ocr._build_ocr_det_type_and_mfr_enable(
        "ocr",
        effort,
    )

    assert ocr_det_type == constants.LINE_METADATA_BLOCK_TYPES
    assert mfr_enabled is False


def test_all_hybrid_text_routes_collect_ref_text_lines() -> None:
    """验证 Low/Medium 与 High/XHigh 的 TXT/OCR 路由都包含 ref_text。"""
    assert BlockType.REF_TEXT in constants.PIPELINE_DET_TYPE
    assert BlockType.REF_TEXT in constants.VLM_TXT_DET_TYPE
    assert BlockType.REF_TEXT in constants.VLM_OCR_DET_TYPE


def test_window_post_ocr_batches_all_pages_once() -> None:
    """验证窗口内多页待识别 span 合并为一次 OCR-rec，并按原顺序回填。"""
    page_block_lines_list, spans = _build_post_ocr_page_block_lines((11, 12), (21, 22))
    local_model_context = MagicMock()
    local_model_context.ocr_model.ocr.return_value = [
        [("第一页一", 0.91), ("第一页二", 0.82), ("第二页一", 0.73), ("第二页二", 0.64)]
    ]

    text_content._apply_window_post_ocr(local_model_context, page_block_lines_list)

    local_model_context.ocr_model.ocr.assert_called_once()
    call_args = local_model_context.ocr_model.ocr.call_args
    assert [int(crop[0, 0, 0]) for crop in call_args.args[0]] == [11, 12, 21, 22]
    assert call_args.kwargs == {"det": False, "tqdm_enable": True}
    assert [span.content for span in spans] == ["第一页一", "第一页二", "第二页一", "第二页二"]
    assert [span.score for span in spans] == [0.91, 0.82, 0.73, 0.64]
    assert all(span.image is None for span in spans)


def test_window_post_ocr_skips_empty_window() -> None:
    """验证窗口内没有待识别裁图时不会调用 OCR-rec。"""
    local_model_context = MagicMock()

    text_content._apply_window_post_ocr(local_model_context, [{}, {0: []}])

    local_model_context.ocr_model.ocr.assert_not_called()


def test_window_post_ocr_rejects_result_count_mismatch() -> None:
    """验证窗口级 OCR-rec 返回数量异常时继续抛出明确错误。"""
    page_block_lines_list, _ = _build_post_ocr_page_block_lines(11, 22)
    local_model_context = MagicMock()
    local_model_context.ocr_model.ocr.return_value = [[("仅一个结果", 0.9)]]

    with pytest.raises(ValueError, match="ocr_res_list=1, need_ocr_spans=2"):
        text_content._apply_window_post_ocr(local_model_context, page_block_lines_list)


def test_window_post_ocr_keeps_low_confidence_fallback_semantics() -> None:
    """验证低置信结果仍恢复原生文本兜底，无兜底文本的 span 继续置空。"""
    page_block_lines_list, spans = _build_post_ocr_page_block_lines(11, 22)
    spans[0].content = "原生文本"
    spans[0].score = 0.88
    spans[0].metadata[POST_OCR_FALLBACK_CONTENT_KEY] = spans[0].content
    spans[0].metadata[POST_OCR_FALLBACK_SCORE_KEY] = spans[0].score
    local_model_context = MagicMock()
    local_model_context.ocr_model.ocr.return_value = [[("低置信文本", 0.0), ("低置信文本", 0.0)]]

    text_content._apply_window_post_ocr(local_model_context, page_block_lines_list)

    assert spans[0].content == "原生文本"
    assert spans[0].score == 0.88
    assert spans[0].metadata == {}
    assert spans[1].content == ""
    assert spans[1].score == 0.0


def test_fill_window_batches_txt_post_ocr_before_page_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 TXT 窗口先统一 OCR-rec，再按页生成最终 block content。"""
    page_block_lines_list, _ = _build_post_ocr_page_block_lines(11, 22)
    grouped_page_lines = iter(page_block_lines_list)
    monkeypatch.setattr(text_content, "_build_page_text_formula_spans", lambda *_args: [])
    monkeypatch.setattr(
        text_content,
        "prepare_text_evidence",
        lambda *_args, **_kwargs: PDFTextEvidence((100.0, 100.0), PDFPageTextGeometry([], {}, {})),
    )
    monkeypatch.setattr(
        text_content,
        "_fill_native_pdf_text_spans",
        lambda _page, spans, *_args, **_kwargs: spans,
    )
    monkeypatch.setattr(text_content, "_group_page_spans_by_block", lambda *_args: next(grouped_page_lines))
    local_model_context = MagicMock()
    local_model_context.ocr_model.ocr.return_value = [[("窗口第一页", 0.9), ("窗口第二页", 0.8)]]
    model_list = [
        [{"type": BlockType.TEXT, "bbox": [0.0, 0.0, 1.0, 1.0], "content": ""}],
        [{"type": BlockType.TEXT, "bbox": [0.0, 0.0, 1.0, 1.0], "content": ""}],
    ]
    pdf_pages = [MagicMock(size=(100.0, 100.0)), MagicMock(size=(100.0, 100.0))]

    result = text_content._fill_window_block_content_and_lines(
        [{"img_pil": object(), "scale": 1.0}, {"img_pil": object(), "scale": 1.0}],
        pdf_pages,
        model_list,
        [[], []],
        [[], []],
        "txt",
        "medium",
        {BlockType.TEXT},
        local_model_context,
    )

    assert result is model_list
    local_model_context.ocr_model.ocr.assert_called_once()
    assert [inline_text(page[0]["content"]) for page in model_list] == ["窗口第一页", "窗口第二页"]


def test_fill_window_ocr_mode_does_not_run_txt_post_ocr(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 OCR 模式不进入 TXT 的窗口级 post-OCR 分支。"""
    page_block_lines_list, spans = _build_post_ocr_page_block_lines(11)
    spans[0].content = "已有 OCR 文本"
    monkeypatch.setattr(text_content, "_build_page_text_formula_spans", lambda *_args: [])
    monkeypatch.setattr(text_content, "_group_page_spans_by_block", lambda *_args: page_block_lines_list[0])
    local_model_context = MagicMock()
    model_list = [[{"type": BlockType.TEXT, "bbox": [0.0, 0.0, 1.0, 1.0], "content": ""}]]

    text_content._fill_window_block_content_and_lines(
        [{"img_pil": object(), "scale": 1.0}],
        [MagicMock(size=(100.0, 100.0))],
        model_list,
        [[]],
        [[]],
        "ocr",
        "medium",
        {BlockType.TEXT},
        local_model_context,
    )

    local_model_context.ocr_model.ocr.assert_not_called()
    assert inline_text(model_list[0][0]["content"]) == "已有 OCR 文本"


def test_empty_index_content_preserves_grouped_line_breaks() -> None:
    """验证空目录块由组行结果回填时保留每个目录项的物理换行。"""
    block = {
        "type": BlockType.INDEX,
        "bbox": [0.1, 0.2, 0.9, 0.8],
        "angle": 0,
        "content": "",
    }

    text_content._apply_block_content_and_line_metadata(
        [block],
        {0: _build_text_lines("第一行", "第二行")},
        (100.0, 100.0),
    )

    assert block == {
        "type": BlockType.INDEX,
        "bbox": [0.1, 0.2, 0.9, 0.8],
        "angle": 0,
        "content": "第一行\n第二行",
    }


def test_text_content_keeps_natural_paragraph_joining() -> None:
    """验证普通中文正文仍沿用自然段跨行连接规则，不受目录修复影响。"""
    content = text_content._lines_to_block_content(
        _build_text_lines("第一行", "第二行"),
        BlockType.TEXT,
    )

    assert content == "第一行第二行"


def test_text_content_joins_cross_line_url_candidate_without_space() -> None:
    """验证 PDF 内容重建会对正则命中的跨行 URL 候选移除边界空格。"""
    content = text_content._lines_to_block_content(
        _build_text_lines(
            "Available at https://doi.o",
            "rg/10.1016/example for details.",
        ),
        BlockType.TEXT,
    )

    assert content == "Available at https://doi.org/10.1016/example for details."


def test_text_content_joins_three_line_url_with_accumulated_context() -> None:
    """验证 Hybrid TXT 回填可跨三行保留 URL 协议上下文并连续拼接。"""

    content = text_content._lines_to_block_content(
        _build_text_lines(
            "Code at https://github.",
            "com/google-research/tapas/blob/master/",
            "TABLEFORMER.md",
        ),
        BlockType.TEXT,
    )

    assert content == ("Code at https://github.com/google-research/tapas/blob/master/TABLEFORMER.md")


@pytest.mark.parametrize("block_type", [BlockType.CODE, RAW_ALGORITHM])
def test_code_content_keeps_existing_line_breaks(block_type: str) -> None:
    """验证 code/algorithm 原有的逐行拼接语义保持不变。"""
    content = text_content._lines_to_block_content(
        _build_text_lines("line one", "line two"),
        block_type,
    )

    assert content == "line one\nline two"


def test_existing_index_content_is_not_overwritten() -> None:
    """验证 VLM 等上游已经提供的目录 content 不会被 PDF/OCR 组行结果覆盖。"""
    block = {
        "type": BlockType.INDEX,
        "bbox": [0.1, 0.2, 0.9, 0.8],
        "angle": 0,
        "content": "已有目录一\n已有目录二",
    }

    text_content._apply_block_content_and_line_metadata(
        [block],
        {0: _build_text_lines("回填目录一", "回填目录二")},
        (100.0, 100.0),
    )

    assert block["content"] == "已有目录一\n已有目录二"
    assert "lines" not in block


def test_process_flash_ocr_runs_detection_recognition_content_and_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 Flash OCR 依次执行检测、识别、正文回填和表格投影。"""
    events: list[str] = []
    image = Image.new("RGB", (10, 10), "white")
    images_list = [{"img_pil": image, "scale": 1.0}]
    pdf_pages = [MagicMock(size=(10.0, 10.0))]
    model_list = [[{"type": BlockType.TEXT, "bbox": [0.1, 0.1, 0.9, 0.9]}]]
    ocr_res_list = [[{"text": "Flash OCR"}]]
    local_model_context = MagicMock()
    validate_inputs = MagicMock(side_effect=lambda *_args: events.append("validate"))
    ocr_det = MagicMock(side_effect=lambda *_args: events.append("det") or ocr_res_list)
    apply_ocr_rec = MagicMock(side_effect=lambda *_args: events.append("rec"))
    fill_content = MagicMock(side_effect=lambda *_args: events.append("content") or model_list)
    fill_tables = MagicMock(side_effect=lambda *_args: events.append("tables"))
    monkeypatch.setattr(stage_text_content, "_validate_text_formula_window_inputs", validate_inputs)
    monkeypatch.setattr(stage_ocr, "_ocr_det", ocr_det)
    monkeypatch.setattr(stage_ocr, "_apply_ocr_rec_results", apply_ocr_rec)
    monkeypatch.setattr(stage_text_content, "_fill_window_block_content_and_lines", fill_content)
    monkeypatch.setattr(stage_tables, "_fill_flash_ocr_table_contents", fill_tables)

    try:
        result = window._process_flash_ocr(
            images_list,
            pdf_pages,
            model_list,
            local_model_context,
            [[]],
        )
    finally:
        image.close()

    assert result is model_list
    assert events == ["validate", "det", "rec", "content", "tables"]
    assert ocr_det.call_args.args[4] is True
    assert ocr_det.call_args.args[5] == constants.PIPELINE_DET_TYPE
    assert fill_content.call_args.args[5] == "ocr"
    fill_tables.assert_called_once_with(
        images_list,
        model_list,
        local_model_context,
    )


def test_existing_text_content_is_preserved_while_lines_are_refreshed() -> None:
    """验证文本回填只补空正文，已有内容不覆盖但仍写入真实行框。"""

    block = {"type": BlockType.TEXT, "content": "existing content"}

    text_content._apply_block_content_and_line_metadata(
        [block],
        {0: _build_text_lines("native content")},
        (200.0, 100.0),
    )

    assert block["content"] == "existing content"
    assert block["lines"] == [{"bbox": [0.0, 0.0, 0.5, 0.01]}]


def test_native_script_ownership_propagates_only_when_content_is_filled() -> None:
    """验证原生脚本标记只随空 block 回填，并在 MiddleJson 边界前被消费。"""
    owned_line = _AnalyzeLine(
        bbox=(0.0, 0.0, 100.0, 1.0),
        spans=[
            _AnalyzeSpan(
                type=ContentType.TEXT,
                bbox=(0.0, 0.0, 100.0, 1.0),
                content="A<sup>2</sup>",
                metadata={PDF_NATIVE_SCRIPT_MARKUP_KEY: True},
            )
        ],
    )
    filled_block = {"type": BlockType.TEXT, "content": ""}
    existing_block = {"type": BlockType.TEXT, "content": "literal <sup>text</sup>"}

    text_content._apply_block_content_and_line_metadata(
        [filled_block, existing_block],
        {0: [owned_line], 1: [owned_line]},
        (100.0, 100.0),
    )

    assert filled_block[PDF_NATIVE_SCRIPT_MARKUP_KEY] is True
    assert PDF_NATIVE_SCRIPT_MARKUP_KEY not in existing_block

    apply_text_evidence([filled_block, existing_block], PDFTextEvidence((100.0, 100.0)))

    assert inline_text(filled_block["content"]) == "A2"
    assert filled_block["content"][1]["styles"] == ["superscript"]
    assert inline_text(existing_block["content"]) == "literal <sup>text</sup>"
    assert PDF_NATIVE_SCRIPT_MARKUP_KEY not in filled_block


def test_code_projects_indentation_blank_rows_and_inline_equations() -> None:
    """行号按右边界对齐；行内公式不参与估算字宽，空白行由垂直距离决定。"""
    lines = [
        _AnalyzeLine(
            (5, 0, 100, 10),
            [
                _AnalyzeSpan(ContentType.TEXT, (25, 0, 85, 10), "int DeadCode"),
                _AnalyzeSpan(ContentType.TEXT, (5, 0, 10, 10), "1"),
            ],
        ),
        _AnalyzeLine(
            (0, 30, 100, 40),
            [
                _AnalyzeSpan(ContentType.TEXT, (0, 30, 10, 40), "10"),
                _AnalyzeSpan(ContentType.INLINE_EQUATION, (35, 30, 36, 40), "y=y+2"),
            ],
        ),
    ]
    assert text_content._lines_to_block_content(lines, BlockType.CODE) == " 1   int DeadCode\n\n10     \\(y=y+2\\)"
    code = text_content._lines_to_block_content(lines, BlockType.CODE)
    block = {"type": BlockType.CODE, "bbox": [0, 0, 1, 1], "content": "  \n" + code + "  \n "}
    normalization._normalize_pdf_model_list([[block]])
    assert block["type"] == RAW_ALGORITHM
    assert inline_text(block["content"]) == " 1   int DeadCode\n\n10     y=y+2"
    lines[1].spans[1].content_format = "text_with_inline_math"
    assert text_content._lines_to_block_content(lines, BlockType.CODE).endswith("10     y=y+2")


@pytest.mark.parametrize("second_box", [(2, 0, 2, 4), (0, 0, float("nan"), 10)])
def test_code_projection_falls_back_for_invalid_geometry(second_box: tuple[float, ...]) -> None:
    """无效框沿用输入组行，不引入虚假的缩进。"""
    lines = _build_text_lines("first", "second")
    lines[0].spans[0].bbox = (0, 0, 5, 20)
    lines[1].spans[0].bbox = second_box
    assert text_content._lines_to_block_content(lines, BlockType.CODE) == "first\nsecond"


@pytest.mark.parametrize("preserve_vertical", [False, True])
def test_layout_vertical_hint_for_short_ocr_fragments(preserve_vertical: bool) -> None:
    """同一竖列的短框仅在保留版面提示时从上往下组行，提示不进入输出块。"""
    raw = [[{"label": "vertical_text", "bbox": [10, 10, 30, 90]}]]
    with Image.new("RGB", (100, 100)) as image:
        blocks = layout._build_vl_style_layout_blocks(raw, [image], preserve_vertical=preserve_vertical)[0]
    spans = [
        _AnalyzeSpan(ContentType.TEXT, (12, 58, 26, 73), "乙"),
        _AnalyzeSpan(ContentType.TEXT, (13, 19, 27, 34), "甲"),
    ]
    lines = text_content._group_page_spans_by_block(blocks, spans, (100, 100), {BlockType.TEXT})[0]
    assert [line.is_vertical for line in lines] == ([True] if preserve_vertical else [False, False])
    assert [span.content for line in lines for span in line.spans] == ["甲", "乙"]
    assert blocks == [{"type": BlockType.TEXT, "bbox": [0.1, 0.1, 0.3, 0.9], "angle": 0}]


@pytest.mark.parametrize(
    ("bbox", "second", "span_type"),
    [
        ((0, 0, 30, 60), (10, 40, 20, 50), ContentType.TEXT),
        ((0, 0, 30, 90), (0, 40, 25, 50), ContentType.TEXT),
        ((0, 0, 30, 90), (20, 40, 30, 50), ContentType.TEXT),
        ((0, 0, 30, 90), (10, 40, 20, 50), ContentType.INLINE_EQUATION),
    ],
)
def test_vertical_hint_keeps_ambiguous_fragments_separate(
    bbox: tuple[int, ...], second: tuple[int, ...], span_type: str
) -> None:
    """短标题、明确横行、错列或穿插公式时，竖排标签不能强行拼接。"""
    spans = [_AnalyzeSpan(ContentType.TEXT, (10, 10, 20, 20), "上"), _AnalyzeSpan(span_type, second, "下")]
    lines = text_content.group_spans_to_lines(spans, vertical_bbox=bbox)
    assert [line.is_vertical for line in lines] == [False, False]


def test_code_projection_preserves_offset_vertical_columns() -> None:
    """右侧竖列起点明显偏低时，仍沿用列内从上到下的阅读顺序。"""
    spans = [
        _AnalyzeSpan(ContentType.TEXT, (49, 80, 54, 100), "second"),
        _AnalyzeSpan(ContentType.TEXT, (50, 50, 55, 70), "first"),
        _AnalyzeSpan(ContentType.TEXT, (30, 0, 35, 20), "third"),
    ]
    lines = text_content.group_spans_to_lines(spans)
    assert [[span.content for span in line.spans] for line in lines] == [["first", "second"], ["third"]]
    assert text_content._lines_to_block_content(lines, BlockType.CODE) == "first second\nthird"
