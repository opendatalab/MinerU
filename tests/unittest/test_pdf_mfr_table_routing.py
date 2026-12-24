"""验证最终表格版面对 MFR 输入的归属约束。"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from PIL import Image

from mineru.backend.analysis.pdf import window
from mineru.backend.analysis.pdf.formulas import _build_formula_inputs
from mineru.backend.analysis.pdf.inline_recognition import finish_inline_recognition, prepare_inline_recognition
from mineru.backend.analysis.pdf.tables import _build_table_external_mfr_inputs

from mineru.backend.analysis.pdf import ocr as stage_ocr
from mineru.backend.analysis.pdf import formulas as stage_formulas
from mineru.backend.analysis.pdf import tables as stage_tables
from mineru.backend.analysis.pdf.text import content as stage_text_content


def _formula(bbox: list[float], label: str = "inline_formula") -> dict[str, Any]:
    """构造与 MFD 输出一致的测试公式。"""
    return {"label": label, "bbox": bbox, "score": 0.9, "latex": ""}


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_basic_table_small_formula_boundaries(angle: int) -> None:
    """按页短边判断长边上限，保护高分小符号、长公式、行间公式和表外框。"""
    table = {"type": "table", "bbox": [0.1, 0.1, 0.9, 0.9], "angle": angle}
    small = {**_formula([300, 300, 335, 320]), "score": 0.899}
    retained = [
        _formula([300, 300, 323, 328]),
        {**small, "bbox": [300, 300, 336, 320]},
        {**small, "bbox": [300, 300, 320, 336]},
        {**small, "label": "display_formula"},
        {**small, "bbox": [80, 300, 110, 320]},
    ]
    formulas = [small, {**small, "bbox": [300, 300, 320, 335]}, *retained]
    original = deepcopy(formulas)
    assert stage_tables._filter_small_table_formulas(formulas, [table], (1000, 1600)) == retained
    assert stage_tables._filter_small_table_formulas(formulas, [table], (1600, 1000)) == retained
    assert formulas == original


@pytest.mark.parametrize("parse_mode", ["txt", "ocr"])
def test_small_table_formula_goes_to_ocr_without_mask_or_mfr(monkeypatch: pytest.MonkeyPatch, parse_mode: str) -> None:
    """全部被过滤时不加载 MFR，表格 OCR 可读取原图，正文也不再收到遮罩或公式。"""
    from mineru.model.table import selection

    layout = [[{**_formula([40, 40, 47, 45]), "score": 0.8}]]
    blocks = [[{"type": "table", "bbox": [0.1, 0.1, 0.9, 0.9]}]]
    box = [[20, 20], [27, 20], [27, 25], [20, 25]]
    table_ocr = MagicMock(return_value=[[[box, ("P,T", 0.99)]]])
    context = SimpleNamespace(table_ocr_model=SimpleNamespace(ocr=table_ocr))
    recognize = MagicMock(return_value="<table><tr><td>P,T</td></tr></table>")
    det = MagicMock(return_value=[[]])
    fill = MagicMock(return_value=blocks)
    monkeypatch.setattr(selection, "recognize_table", recognize)
    monkeypatch.setattr(stage_ocr, "_ocr_det", det)
    monkeypatch.setattr(stage_ocr, "_apply_ocr_rec_results", MagicMock())
    monkeypatch.setattr(stage_text_content, "_fill_window_block_content_and_lines", fill)
    with Image.new("RGB", (200, 200), "white") as image:
        image.paste("black", (40, 40, 47, 45))
        window._process_text_and_formulas(
            [{"img_pil": image, "scale": 1.0}], [MagicMock()], blocks, parse_mode, "medium", context, layout
        )
    assert not table_ocr.call_args.args[0][20:25, 20:27].any()
    assert [token[1] for token in recognize.call_args.args[2]] == ["P,T"]
    assert not recognize.call_args.args[3]
    assert det.call_args.args[3] == fill.call_args.args[3] == [[]]
    assert layout[0][0]["bbox"] == [40, 40, 47, 45]


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
@pytest.mark.parametrize("table_bbox", [[0.1, 0.2, 0.9, 0.8], [10, 40, 90, 160]])
def test_final_table_geometry_preserves_external_formulas_and_inputs(angle: int, table_bbox: list[float]) -> None:
    """旋转不改变页面坐标；保留正文、表题、表注及中心位于表外的交叠框。"""
    formulas = [
        [
            _formula([30, 60, 40, 80]),
            _formula([30, 20, 40, 30]),
            _formula([30, 170, 40, 180]),
            _formula([1, 60, 5, 80]),
            _formula([5, 60, 12, 80]),
            _formula([30, 20, 40, 30], "display_formula"),
        ],
        [_formula([30, 60, 40, 80])],
    ]
    blocks = [[{"type": "table", "bbox": table_bbox, "angle": angle}], []]
    original = deepcopy((formulas, blocks))
    result = _build_table_external_mfr_inputs(formulas, blocks, [(100, 200), (100, 200)])
    assert result == [formulas[0][1:5], formulas[1]]
    assert (formulas, blocks) == original
    result[0][0]["bbox"][0] = -1
    assert (formulas, blocks) == original


@pytest.mark.parametrize(
    "bbox",
    [
        None,
        1,
        [],
        [0, 0, 1],
        [0, 0, 0, 1],
        [0.8, 0.8, 0.1, 0.1],
        [0, 0, float("inf"), 1],
        [0, 0, float("nan"), 1],
        [0, 0, "bad", 1],
    ],
)
def test_invalid_table_bbox_does_not_remove_formulas(bbox: Any) -> None:
    """无效表格框不能导致合法公式被排除。"""
    formulas = [[_formula([20, 20, 30, 30])]]
    assert _build_table_external_mfr_inputs(formulas, [[{"type": "table", "bbox": bbox}]], [(100, 100)]) == formulas


@pytest.mark.parametrize("effort", ["medium", "high", "xhigh"])
@pytest.mark.parametrize("parse_mode", ["txt", "ocr"])
@pytest.mark.parametrize("content", ["", "<table><tr><td>recognized</td></tr></table>"])
def test_window_mfr_routing_and_original_ocr_masks(
    monkeypatch: pytest.MonkeyPatch,
    effort: str,
    parse_mode: str,
    content: str,
) -> None:
    """仅 Basic 待识别表内的小框退出 MFR 和 OCR 遮罩，其他路径保留原始遮罩。"""
    small = {**_formula([12, 12, 15, 15]), "score": 0.8}
    layout = [[_formula([20, 20, 30, 30]), _formula([1, 1, 5, 5]), _formula([40, 40, 50, 50], "display_formula"), small]]
    blocks = [[{"type": "table", "bbox": [0.1, 0.1, 0.9, 0.9], "content": content}]]
    original = deepcopy(layout)
    mfr = MagicMock(side_effect=lambda inputs, *_args, **_kwargs: deepcopy(inputs))
    enabled = effort == "medium"
    context = SimpleNamespace(mfr_model=SimpleNamespace(batch_predict=mfr)) if enabled else SimpleNamespace()
    det = MagicMock(return_value=[[]])
    fill = MagicMock(return_value=blocks)
    monkeypatch.setattr(stage_ocr, "_ocr_det", det)
    monkeypatch.setattr(stage_text_content, "_fill_window_block_content_and_lines", fill)
    for module, name in (
        (stage_tables, "_apply_medium_table_recognition"),
        (stage_formulas, "_apply_medium_display_formula_results"),
        (stage_formulas, "_apply_medium_formula_number_ocr"),
        (stage_ocr, "_apply_ocr_rec_results"),
    ):
        monkeypatch.setattr(module, name, MagicMock())
    with Image.new("RGB", (100, 100)) as image:
        window._process_text_and_formulas(
            [{"img_pil": image, "scale": 1.0}],
            [MagicMock()],
            blocks,
            parse_mode,
            effort,
            context,
            layout,
            recognized_inline_formulas=[[layout[0][1]]] if effort != "medium" and parse_mode == "txt" else None,
        )
    expected = _build_formula_inputs(layout)
    if enabled and not content:
        expected[0].pop()
    if enabled:
        assert mfr.call_args.args[0] == expected
        assert mfr.call_args.kwargs["interline_enable"] is (effort == "medium")
    else:
        mfr.assert_not_called()
    assert det.call_args.args[3] == expected
    assert layout == original
    expected_inline = [[f for f in expected[0] if f["label"] == "inline_formula"]]
    if not enabled and parse_mode == "txt":
        expected_inline = [[layout[0][1]]]
    assert fill.call_args.args[3] == expected_inline


@pytest.mark.parametrize("effort", ["high", "xhigh"])
@pytest.mark.parametrize("final_table", [True, False])
def test_final_layout_controls_filter_and_empty_results_skip_model_loading(
    monkeypatch: pytest.MonkeyPatch,
    effort: str,
    final_table: bool,
) -> None:
    """最终表格框优先于本地框；全空输入不得加载 MFR 或恢复表内 sidecar。"""
    formula = _formula([20, 20, 30, 30])
    # 本地表格与最终表格刻意不一致，确保只根据最终 model_list 决策。
    local_table_bbox = [70, 70, 90, 90] if final_table else [10, 10, 50, 50]
    layout = [[formula, {"label": "table", "bbox": local_table_bbox}], [_formula([10, 10, 20, 20], "display_formula")]]
    blocks = [[{"type": "table", "bbox": [0.1, 0.1, 0.5, 0.5]}] if final_table else [], []]
    mfr = MagicMock(side_effect=lambda inputs, *_args, **_kwargs: deepcopy(inputs))
    context = SimpleNamespace()
    fill = MagicMock(return_value=blocks)
    det = MagicMock(return_value=[[], []])
    monkeypatch.setattr(stage_ocr, "_ocr_det", det)
    monkeypatch.setattr(stage_text_content, "_fill_window_block_content_and_lines", fill)
    with Image.new("RGB", (100, 100)) as image:
        batch = prepare_inline_recognition(layout, blocks, [image, image])
        recognized = finish_inline_recognition(batch, ["α"] * len(batch.crops), context, [], page_offset=0)
        batch.close()
        window._process_text_and_formulas(
            [{"img_pil": image, "scale": 1.0}] * 2,
            [MagicMock()] * 2,
            blocks,
            "txt",
            effort,
            context,
            layout,
            recognized_inline_formulas=recognized,
        )
    assert fill.call_args.args[3] == recognized
    expected = [[], []] if final_table else [[{**formula, "content": "α", "content_format": "text_with_inline_math"}], []]
    assert recognized == expected
    assert det.call_args.args[3] == _build_formula_inputs(layout)
    mfr.assert_not_called()


def test_demo1_frozen_mfr_inputs_exclude_only_29_table_formulas() -> None:
    """固定真实检测输入，验证第 6/9 页排除 28/1 个且两档剩余 45 个一致。"""
    fixture = json.loads((Path(__file__).parents[1] / "fixtures/demo1_mfr_table_inputs.json").read_text())
    results = {}
    for tier, data in fixture["tiers"].items():
        result = _build_table_external_mfr_inputs(data["formulas"], data["tables"], data["page_sizes"])
        counts = [len(page) for page in result]
        assert counts == [2, 0, 14, 14, 1, 0, 6, 4, 4, 0, 0, 0, 0]
        before = [sum(f["label"] == "inline_formula" for f in page) for page in data["formulas"]]
        expected_removed = [0, 0, 0, 0, 0, 28, 0, 0, 1, 0, 0, 0, 0] if tier == "advanced" else [0] * 13
        assert [a - b for a, b in zip(before, counts, strict=True)] == expected_removed
        results[tier] = result
    assert results["standard"] == results["advanced"]
