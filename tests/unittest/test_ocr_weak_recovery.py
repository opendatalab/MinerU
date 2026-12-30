# Copyright (c) Opendatalab. All rights reserved.
"""用合成版面、真实 V4 顺序解码和可观测的 OCR 批次验证漏框恢复。"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, PropertyMock

import numpy as np
import pytest
from PIL import Image

from mineru.backend.analysis.pdf import block_crops, ocr_recovery as recovery, tables, window
from mineru.backend.analysis.pdf.rectify import project_raw_layout_prediction
from mineru.config import Config
from mineru.model.layout.pp_doclayout_v4_base import (
    DEFAULT_CLASS_THRESHOLDS,
    PP_DOCLAYOUT_V4_LABEL_TO_ID as IDS,
    LayoutPagePrediction,
    PPDocLayoutV4PostProcessor,
)
from mineru.model.layout.reading_order import decode_layout
from mineru.model.ocr.geometry import bbox_to_points

_BOX = (10, 10, 90, 40)
_TABLE = (10, 20, 110, 100)
_IMAGE = np.full((180, 240, 3), (12, 34, 56), dtype=np.uint8)
_Row = tuple[str, float, tuple[int, int, int, int]]


def _raw(*rows: _Row, retain: bool = True, queries: list[int] | None = None) -> dict[str, np.ndarray]:
    """由类别、分数和像素坐标生成真实压缩的候选与顺序矩阵。"""
    ids = np.arange(len(rows)) if queries is None else np.array(queries)
    order = np.zeros((int(ids.max()) + 1,) * 2)
    return decode_layout(
        np.array([IDS[label] for label, _, _ in rows]),
        np.array([score for _, score, _ in rows], dtype=np.float32),
        np.array([bbox_to_points(box) for _, _, box in rows]),
        ids,
        order,
        order,
        DEFAULT_CLASS_THRESHOLDS,
        retain_candidates=retain,
    )


def _item(label: str, bbox: tuple[int, int, int, int]) -> dict[str, Any]:
    """非连续序号用于检查未命中的页面保持原样。"""
    return {"label": label, "cls_id": IDS[label], "score": 0.95, "bbox": list(bbox), "index": 42}


def _bracket(dx: int = 0) -> list[dict[str, Any]]:
    """构造左右列边界不同、图题图注更宽的孤立区间。"""
    return [
        _item("figure_title", (dx, 5, dx + 115, 20)),
        _item("paragraph_title", (dx + 10, 22, dx + 50, 45)),
        _item("text", (dx + 40, 48, dx + 110, 95)),
        _item("vision_footnote", (dx, 100, dx + 115, 110)),
    ]


def _context(*results: tuple[str, float], boxes: list[Any] | None = None) -> SimpleNamespace:
    """检测返回真实四角框格式，识别按行返回指定的文字及置信度。"""
    if boxes is None:
        boxes = [[bbox_to_points((21, 21, 32, 28))]] * len(results)
    detector = Mock(return_value=[(b, 0.0) for b in boxes])
    return SimpleNamespace(
        ocr_model=SimpleNamespace(text_detector=SimpleNamespace(batch_predict=detector), ocr=Mock(return_value=[results]))
    )


@pytest.mark.parametrize("label", ["text", "paragraph_title", "table", "image"])
def test_decode_preserves_compact_candidates_through_projection(label: str) -> None:
    """弱框可独立触发保留，压缩后共用查询；重投影只改变几何。"""
    rows = [(label, 0.20, _BOX), ("chart", 0.32, _BOX), ("header", 0.9, (0, 0, 50, 8)), ("text", 0.19, _BOX)]
    raw = _raw(*rows, queries=[7, 7, 3, 1])
    assert raw["labels"].tolist() == [IDS["header"]]
    assert raw["candidate_queries"].tolist() == [1, 1, 0]
    assert raw["candidate_relative"].shape == raw["candidate_successor"].shape == (2, 2)
    raw["candidate_successor"][0, 1] = 5
    fixed = project_raw_layout_prediction(raw, np.array([[1, 0, 7], [0, 1, 4], [0, 0, 1]]))
    np.testing.assert_array_equal(fixed["candidate_quads"], raw["candidate_quads"] + [7, 4])
    for name in ("labels", "scores", "queries", "relative", "successor"):
        np.testing.assert_array_equal(fixed[f"candidate_{name}"], raw[f"candidate_{name}"])
    assert not any(k.startswith("candidate_") for k in _raw(*rows, retain=False))
    assert "candidate_labels" not in _raw(("chart", 0.95, _BOX), ("text", 0.199, _BOX))


def test_two_orphan_brackets_use_best_table_and_preserve_captions() -> None:
    """多区间倒序替换，半幅表格可佐证，较弱的图像及远处的强图表不阻断恢复。"""
    page = _bracket() + _bracket(120)
    original = page.copy()
    raw = _raw(
        ("table", 0.21, _TABLE),
        ("table", 0.32127, (10, 20, 60, 100)),
        ("image", 0.30, _TABLE),
        ("chart", 0.95, (12, 120, 90, 150)),
        ("table", 0.20, (130, 20, 250, 100)),
    )
    removed = recovery.promote_weak_ocr_table_brackets([page], [raw], [_IMAGE])
    assert [b["label"] for b in page] == ["figure_title", "table", "vision_footnote"] * 2
    assert [b["index"] for b in page] == list(range(1, 7))
    assert page[1] == {"label": "table", "cls_id": IDS["table"], "bbox": list(_TABLE), "score": 0.3213, "index": 2}
    assert page[4]["bbox"] == [130, 20, 230, 100] and page[4]["score"] == 0.2
    assert page[0] is original[0] and page[-1] is original[-1]
    assert {id(b) for b in removed[0]} == {id(original[i]) for i in (1, 2, 5, 6)}


@pytest.mark.parametrize(
    "rows",
    [
        [("table", 0.199, _TABLE)],
        [("text", 0.26, _BOX)],
        [("table", 0.30, (10, 20, 59, 100))],
        [("table", 0.30, (50, 20, 150, 100))],
        [("table", 0.30, _TABLE), ("image", 0.30, (10, 20, 30, 30))],
        [("table", 0.30, _TABLE), ("chart", 0.31, (60, 20, 160, 100))],
    ],
)
def test_rejects_uncorroborated_or_competing_visuals(rows: list[_Row]) -> None:
    """覆盖率和小框重合率须同时达标，任一条件达标的同分或更强视觉候选均阻断。"""
    page = _bracket()
    assert not recovery.promote_weak_ocr_table_brackets([page], [_raw(*rows)], [_IMAGE])
    assert page == _bracket()


@pytest.mark.parametrize(
    "case", ["missing_caption", "missing_source", "single", "interrupted", "intruder", "partial", "inverted"]
)
def test_incomplete_brackets_never_consume_text(case: str) -> None:
    """缺少边界、已有主体、外部侵入或内部越界均不替换原块。"""
    page = _bracket()
    if case == "missing_caption":
        page.pop(0)
    elif case == "missing_source":
        page.pop()
    elif case == "single":
        page.pop(1)
    elif case == "interrupted":
        page.insert(2, _item("table", _TABLE))
    elif case == "intruder":
        page.append(_item("text", (109, 50, 180, 70)))
    elif case == "partial":
        page[1]["bbox"] = [10, 19, 50, 39]
    else:
        page[-1]["bbox"][1] = 10
    before = deepcopy(page)
    recovery.promote_weak_ocr_table_brackets([page], [_raw(("table", 0.3, _TABLE))], [_IMAGE])
    assert page == before


@pytest.mark.parametrize(
    "label",
    [
        "image",
        "chart",
        "table",
        "seal",
        "header_image",
        "footer_image",
        "header",
        "footer",
        "number",
        "display_formula",
        "inline_formula",
        "formula_number",
    ],
)
def test_protected_margins_are_stricter_than_ordinary_overlap(label: str) -> None:
    """视觉与边缘块侵入一成即排除，普通正文采用 15% 的较小框重叠率。"""
    raw = _raw(("text", 0.3, _BOX))
    other = (82, 10, 162, 40)
    assert not recovery._weak_text([_item(label, other)], raw, _IMAGE.shape[:2])
    assert recovery._weak_text([_item("text", other)], raw, _IMAGE.shape[:2])
    assert not recovery._weak_text([_item("text", (15, 12, 30, 20))], raw, _IMAGE.shape[:2])
    assert not recovery._weak_text([_item(label, (48, 0, 52, 180))], raw, _IMAGE.shape[:2])


@pytest.mark.parametrize("label", ["text", "paragraph_title"])
@pytest.mark.parametrize("marginal", ["header", "footer", "header_image", "footer_image", "number", "aside_text"])
def test_stronger_same_pass_marginal_vetoes_half_covered_text_before_ocr(label: str, marginal: str) -> None:
    """同轮页边候选即使未达输出阈值，分数更高且覆盖弱框恰好一半时也不送检。"""
    raw = _raw((label, 0.30, _BOX), (marginal, 0.35, (10, 10, 50, 40)))
    context = _context(("正文", 0.95))
    page = []
    recovery.recover_weak_ocr_text_blocks([page], [raw], [_IMAGE], context)
    context.ocr_model.text_detector.batch_predict.assert_not_called()
    context.ocr_model.ocr.assert_not_called()
    assert page == []


def test_marginal_veto_precedes_deduplication_and_page_limit() -> None:
    """被页眉覆盖的段标题不排挤与其重叠的正文，也不占用每页 12 个名额。"""
    sibling = (50, 10, 130, 40)
    others = [(10, y, 90, y + 8) for y in range(50, 160, 10)]
    raw = _raw(
        ("paragraph_title", 0.39, _BOX),
        ("header", 0.42, (10, 10, 70, 40)),
        ("text", 0.35, sibling),
        *(("text", 0.25, box) for box in others),
    )
    assert [c.bbox for c in recovery._weak_text([], raw, _IMAGE.shape[:2])] == [sibling, *others]


@pytest.mark.parametrize(
    "competitor",
    [
        ("footer", 0.29, _BOX),
        ("header", 0.30, _BOX),
        ("number", 0.42, (10, 10, 20, 20)),
        ("aside_text", 0.42, (10, 10, 49, 40)),
        ("algorithm", 0.42, _BOX),
        ("image", 0.42, _BOX),
    ],
)
def test_weak_text_keeps_candidate_without_stronger_covering_marginal(competitor: _Row) -> None:
    """同分或低分、覆盖不足一半的页边框以及其他类别均不阻止正文恢复。"""
    raw = _raw(("text", 0.30, _BOX), competitor)
    assert [c.bbox for c in recovery._weak_text([], raw, _IMAGE.shape[:2])] == [_BOX]


def test_geometric_filters_and_empty_windows_do_not_touch_ocr() -> None:
    """阈值外、错误类别、重叠、裁后尺寸不足的候选不应访问模型或更改原布局。"""
    raw = _raw(
        ("text", 0.19, _BOX),
        ("text", 0.40, _BOX),
        ("paragraph_title", 0.40, _BOX),
        ("doc_title", 0.23, _BOX),
        ("text", 0.30, (229, 0, 250, 30)),
        ("text", 0.30, (0, 173, 100, 190)),
        ("text", 0.34, (100, 10, 180, 50)),
        ("text", 0.34, (250, 10, 280, 50)),
    )
    pages = [[], [], [_item("text", (105, 10, 170, 45))]]
    before = deepcopy(pages)
    model = Mock()
    type(model).ocr_model = PropertyMock(side_effect=AssertionError("没有候选时不应访问 OCR 模型"))
    recovery.recover_weak_ocr_text_blocks(pages, [None, {}, raw], [_IMAGE] * 3, model)
    assert pages == before
    recovery.recover_weak_ocr_text_blocks([[]], [_raw(("text", 0.3, _BOX))], [_IMAGE], SimpleNamespace(ocr_model=None))


def test_deduplicates_by_score_then_area_and_limits_each_page() -> None:
    """同分优先大框，分数优先于面积，重叠去重之后才计入每页上限。"""
    raw = _raw(
        ("text", 0.39, (1, 0, 30, 10)),
        ("paragraph_title", 0.39, (-5, 0, 60, 10)),
        ("text", 0.32, (0, 12, 60, 22)),
        ("text", 0.35, (0, 12, 30, 22)),
        *(("text", 0.25, (0, y, 30, y + 8)) for y in range(24, 170, 10)),
    )
    selected = recovery._weak_text([], raw, _IMAGE.shape[:2])
    assert len(selected) == 12
    assert selected[0].bbox == (0, 0, 60, 10) and selected[0].label == "paragraph_title"
    assert selected[1].bbox == (0, 12, 30, 22)


def test_window_ocr_batches_padded_bgr_and_recognizes_only_real_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    """跨页共用两次独立模型锁，白边假框不识别，竖行按常规 OCR 路径回正。"""
    events = []

    @contextmanager
    def lock(name: str) -> Iterator[None]:
        """记录锁的出入顺序，识别不在检测锁内。"""
        events.append(name)
        yield
        events.append("/" + name)

    monkeypatch.setattr(recovery, "basic_model_lock", lock)
    outside = bbox_to_points((1, 3, 19, 12))
    horizontal = bbox_to_points((20, 20, 32, 28))
    vertical = bbox_to_points((21, 21, 28, 49))
    context = _context(("中A", 0.85), ("42", 0.93), boxes=[[outside, horizontal], None, [vertical]])
    pages = [[], [], []]
    raw = [
        _raw(("paragraph_title", 0.20, (-4, 0, 12, 8))),
        None,
        _raw(("text", 0.36, _BOX), ("text", 0.28, (90, 60, 120, 110))),
    ]
    recovery.recover_weak_ocr_text_blocks(pages, raw, [_IMAGE] * 3, context)
    assert events == ["det", "/det", "rec", "/rec"]
    detector = context.ocr_model.text_detector.batch_predict
    detector.assert_called_once()
    crops, batch_size = detector.call_args.args
    assert batch_size == 3 and len(crops) == 3 and detector.call_args.kwargs == {"tqdm_enable": False}
    assert crops[0].shape == (48, 52, 3) and (crops[0][:20] == 255).all()
    np.testing.assert_array_equal(crops[0][20:-20, 20:-20], _IMAGE[:8, :12, ::-1])
    rec = context.ocr_model.ocr
    rec.assert_called_once()
    assert rec.call_args.kwargs == {"det": False, "tqdm_enable": False, "split_wide_batches": True}
    assert all(line.shape[1] > line.shape[0] for line in rec.call_args.args[0])
    assert pages[0] == [
        {"label": "paragraph_title", "cls_id": IDS["paragraph_title"], "bbox": [0, 0, 12, 8], "score": 0.2, "index": 1}
    ]
    assert not pages[1] and [b["bbox"] for b in pages[2]] == [[90, 60, 120, 110]]


@pytest.mark.parametrize(
    "results,accepted",
    [
        ([("____...—□", 0.99)], False),
        ([("字!", 0.99)], False),
        ([("专利", 0.8499)], False),
        ([("中", 0.85), ("1", 0.7999)], False),
        ([("中", 0.85), ("1", 0.80)], True),
        ([("A2", 0.85)], True),
    ],
)
def test_recognition_requires_both_confidence_and_meaningful_characters(
    results: list[tuple[str, float]], accepted: bool
) -> None:
    """跨行累计有效字符，但低于 0.8 的识别结果不提供字符证据。"""
    boxes = [bbox_to_points((20, y, 50, y + 9)) for y in (21, 37)][: len(results)]
    context = _context(*results, boxes=[boxes])
    page = [_item("header", (0, 0, 30, 8))]
    before = deepcopy(page)
    recovery.recover_weak_ocr_text_blocks([page], [_raw(("text", 0.25, _BOX))], [_IMAGE], context)
    if accepted:
        assert [b["index"] for b in page] == [1, 2]
    else:
        assert page == before


def test_no_interior_detections_skips_recognition() -> None:
    """空检测、无检测和完全落在右白边的行均不进入识别。"""
    context = _context(boxes=[[], None, [bbox_to_points((100, 21, 117, 30))]])
    pages = [[], [], []]
    recovery.recover_weak_ocr_text_blocks(pages, [_raw(("text", 0.3, _BOX))] * 3, [_IMAGE] * 3, context)
    context.ocr_model.ocr.assert_not_called()
    assert pages == [[], [], []]


@pytest.mark.parametrize("uncovered", [False, True])
def test_weak_text_excludes_existing_percentage_before_detection(uncovered: bool) -> None:
    """已有正文末尾的 25% 不能为弱框提供证据，也不能进入补回的正文框。"""
    page = [_item("text", (20, 42, 390, 90))]
    raw = _raw(("text", 0.32, (335, 42, 860, 90)))
    image = np.full((120, 900, 3), 255, dtype=np.uint8)
    image[50:80, 340:385] = 0
    if uncovered:
        image[42:90, 420:800] = 0
    before = image.copy()
    context = _context(("新增正文", 0.95))

    def detect(crops: list[np.ndarray], batch_size: int, *, tqdm_enable: bool) -> list[Any]:
        """仅从实际送检裁片中的非白像素产生检测框。"""
        (crop,) = crops
        assert np.all(crop[:, 20:75] == 255)
        ys, xs = np.where(crop[:, :, 0] < 255)
        boxes = [bbox_to_points((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))] if xs.size else []
        return [(boxes, 0.0)]

    context.ocr_model.text_detector.batch_predict.side_effect = detect
    recovery.recover_weak_ocr_text_blocks([page], [raw], [image], context)
    context.ocr_model.text_detector.batch_predict.assert_called_once()
    np.testing.assert_array_equal(image, before)
    if uncovered:
        assert [item["bbox"] for item in page] == [[20, 42, 390, 90], [418, 42, 802, 90]]
    else:
        context.ocr_model.ocr.assert_not_called()
        assert page == [_item("text", (20, 42, 390, 90))]


def test_weak_text_keeps_disjoint_line_when_padding_overlaps_corner() -> None:
    """候选与左侧正文重叠，但仅外扩两像素才侵入已保留框时应保留原行。"""
    page = [_item("text", (20, 42, 390, 90))]
    raw = _raw(("text", 0.32, (380, 40, 810, 92)))
    image = np.full((120, 900, 3), 255, dtype=np.uint8)
    context = _context(("新增正文", 0.95), boxes=[[bbox_to_points((31, 22, 442, 70))]])
    recovery.recover_weak_ocr_text_blocks([page], [raw], [image], context)
    assert [item["bbox"] for item in page] == [[20, 42, 390, 90], [391, 42, 802, 90]]


def test_weak_heading_keeps_verified_lines_above_body() -> None:
    """表头和比亚迪两行共同定界，低分行不扩框，检测框和补白均不能侵入下方正文。"""
    page = [_item("text", (118, 691, 1545, 863))]
    raw = _raw(("paragraph_title", 0.32, (118, 632, 596, 697)))
    image = np.zeros((900, 1600, 3), dtype=np.uint8)
    boxes = [bbox_to_points(b) for b in [(25, 24, 310, 44), (30, 54, 494, 82), (20, 45, 35, 52)]]
    context = _context(("股票名称", 0.95), ("误检", 0.79), ("比亚迪", 0.80), boxes=[boxes])
    recovery.recover_weak_ocr_text_blocks([page], [raw], [image], context)
    (crop,) = context.ocr_model.text_detector.batch_predict.call_args.args[0]
    assert np.all(crop[79:85] == 255) and not crop[78, 20].any()
    assert page[0]["bbox"] == [121, 634, 594, 691]


def test_failed_recognition_does_not_partially_insert_candidates() -> None:
    """整窗识别失败时保留原始异常，各页都不应写入未经验证的候选。"""
    context = _context(("正文", 0.95), ("段落", 0.9))
    context.ocr_model.ocr.side_effect = RuntimeError("recognition failed")
    pages = [[], [_item("footer", (0, 120, 220, 150))]]
    before = deepcopy(pages)
    with pytest.raises(RuntimeError, match="recognition failed"):
        recovery.recover_weak_ocr_text_blocks(pages, [_raw(("text", 0.3, _BOX))] * 2, [_IMAGE] * 2, context)
    assert pages == before


def test_relative_logits_override_geometry_without_successor_edges() -> None:
    """没有直接后继时，跨栏候选仍按相对顺序头放在首个更晚的锚点之前。"""
    anchor = (120, 10, 230, 30)
    weak = (10, 140, 100, 165)
    page = [_item("text", anchor)]
    raw = _raw(("text", 0.95, anchor), ("text", 0.25, weak))
    raw["candidate_relative"][1, 0] = 8
    raw["candidate_relative"][0, 1] = -8
    recovery.recover_weak_ocr_text_blocks([page], [raw], [_IMAGE], _context(("正文", 0.92)))
    assert [item["bbox"] for item in page] == [list(weak), list(anchor)]


def test_order_uses_only_matched_and_verified_queries(monkeypatch: pytest.MonkeyPatch) -> None:
    """同类近似框取最早排名，拒绝的候选和异类框不投票，后处理顺序不被重排。"""
    first, last = (10, 110, 110, 130), (120, 10, 220, 30)
    raw = _raw(
        ("text", 0.90, first),
        ("text", 0.91, (10, 110, 105, 130)),
        ("text", 0.29, (10, 60, 90, 80)),
        ("paragraph_title", 0.35, _BOX),
        ("text", 0.9, last),
        ("image", 0.4, last),
        ("text", 0.27, (5, 150, 85, 170)),
        queries=[9, 2, 6, 4, 8, 3, 5],
    )
    # 查询 2 → 6 → 4 → 8 → 9。第一个原块匹配 2 和 9，页面几何顺序与模型相反。
    chain = raw["candidate_queries"][[1, 2, 3, 4, 0]]
    raw["candidate_successor"][chain[:-1], chain[1:]] = 4
    ranks = Mock(wraps=recovery._ranks)
    monkeypatch.setattr(recovery, "_ranks", ranks)
    page = [_item("text", first), _item("seal", (180, 60, 210, 90)), _item("text", last)]
    old = page.copy()
    context = _context(("段落", 0.91), ("正文", 0.95), ("--", 0.95))
    recovery.recover_weak_ocr_text_blocks([page], [raw], [_IMAGE], context)
    ranks.assert_called_once()
    assert ranks.call_args.args[0].shape == (5, 5)
    assert [page[i] for i in (0, 1, 4)] == old
    assert [b["bbox"] for b in page[2:4]] == [[10, 60, 90, 80], list(_BOX)]
    assert [b["index"] for b in page] == [1, 2, 3, 4, 5]


def test_recovered_heading_anchors_merged_table_halves(monkeypatch: pytest.MonkeyPatch) -> None:
    """合表仅由两个保留子表定位，排在段标题前的低分重复框不参与排序。"""
    title, heading = (20, 5, 420, 25), (20, 30, 240, 50)
    upper, orphan, lower = (20, 60, 420, 260), (90, 260, 110, 280), (20, 280, 420, 480)
    raw = _raw(
        ("doc_title", 0.95, title),
        ("table", 0.30, upper),
        ("paragraph_title", 0.32, heading),
        ("table", 0.96, upper),
        ("text", 0.95, orphan),
        ("table", 0.94, lower),
    )
    chain = raw["candidate_queries"]
    raw["candidate_successor"][chain[:-1], chain[1:]] = 5
    page = PPDocLayoutV4PostProcessor._merge_split_table_orphans(
        [_item("doc_title", title), _item("table", upper), _item("text", orphan), _item("table", lower)]
    )
    ranks = Mock(wraps=recovery._ranks)
    monkeypatch.setattr(recovery, "_ranks", ranks)
    image = np.zeros((500, 450, 3), dtype=np.uint8)
    recovery.recover_weak_ocr_text_blocks([page], [raw], [image], _context(("段标题", 0.95)))
    assert [item["label"] for item in page] == ["doc_title", "paragraph_title", "table"]
    assert ranks.call_args.args[0].shape == (4, 4)
    assert page[2]["bbox"] == [20, 60, 420, 480]


def test_promoted_weak_table_anchors_heading_despite_lower_scored_duplicate() -> None:
    """提升后的弱表格按自身分数定位，忽略更早的低分同框查询，跨栏标题按模型顺序插入。"""
    page = _bracket()
    raw = _raw(("table", 0.25, _TABLE), ("paragraph_title", 0.32, (120, 120, 210, 145)), ("table", 0.32127, _TABLE))
    raw["candidate_successor"][0, 1] = raw["candidate_successor"][1, 2] = 5
    recovery.promote_weak_ocr_table_brackets([page], [raw], [_IMAGE])
    assert page[1]["score"] == 0.3213
    recovery.recover_weak_ocr_text_blocks([page], [raw], [_IMAGE], _context(("段标题", 0.95)))
    assert [item["label"] for item in page] == ["figure_title", "paragraph_title", "table", "vision_footnote"]


def test_recovered_heading_stops_before_unanchored_block_in_same_column() -> None:
    """有模型锚点时，跳过异栏合成块，在同栏下方的无锚点块前插入。"""
    title = (10, 0, 230, 10)
    page = [_item("doc_title", title), _item("image", (100, 40, 220, 90)), _item("table", (10, 40, 90, 160))]
    raw = _raw(("doc_title", 0.95, title), ("paragraph_title", 0.32, _BOX))
    raw["candidate_successor"][0, 1] = 5
    recovery.recover_weak_ocr_text_blocks([page], [raw], [_IMAGE], _context(("段标题", 0.95)))
    assert [item["label"] for item in page] == ["doc_title", "image", "paragraph_title", "table"]


def test_order_without_matching_anchors_inserts_by_position() -> None:
    """无同类高重合锚点时按纵横坐标插入，保留原有块之间的次序。"""
    raw = _raw(("text", 0.39, (110, 10, 160, 30)), ("text", 0.25, _BOX), ("text", 0.9, (0, 80, 150, 120)))
    page = [_item("chart", (0, 80, 150, 120)), _item("number", (200, 60, 220, 80))]
    recovery.recover_weak_ocr_text_blocks([page], [raw], [_IMAGE], _context(("右侧", 0.99), ("左侧", 0.99)))
    assert [b["bbox"][0] for b in page] == [10, 110, 0, 200]


class _GeometryModel(PPDocLayoutV4PostProcessor):
    """模拟两种批量入口并记录调用次数，投影仍使用真实后处理。"""

    use_paddlex_filter_boxes = True

    def __init__(self, pages: list[LayoutPagePrediction]) -> None:
        """同时提供常规与几何批量预测。"""
        self.predict = Mock(return_value=pages)
        self.batch_predict = Mock(return_value=[p.boxes for p in pages])

    def batch_predict_with_geometry(self, images: list[Image.Image], batch_size: int) -> list[LayoutPagePrediction]:
        """让窗口通过类方法能力检测。"""
        return self.predict(images, batch_size)


def test_raw_window_aligns_unwarped_and_rotated_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    """无变换参数页和旋转页的候选与最终像素逐页对齐，无需第二次版面推理。"""
    monkeypatch.setattr(window, "get_config", Config)
    raw = _raw(("text", 0.32, _BOX))
    pages = [LayoutPagePrediction([], raw, warp, _IMAGE.shape[:2]) for warp in (None, (0, 1, 0, 0, 0), (90, 1, 0, 0, 0))]
    model = _GeometryModel(pages)
    images = [Image.fromarray(_IMAGE) for _ in pages]
    items = [{"img_pil": im, "scale": 1} for im in images]
    pixels = [_IMAGE.copy() for _ in images]
    predictions = []
    try:
        result = window._predict_window_layout_and_rectify(
            model,
            items,
            images,
            pixels,
            window=window._ProcessingWindow(0, 1, 0, 2),
            parse_mode="ocr",
            raw_predictions=predictions,
        )
        model.predict.assert_called_once()
        model.batch_predict.assert_not_called()
        assert result == [[], [], []] and predictions[0] is predictions[1] is raw
        assert predictions[2] is not raw and pixels[2].shape[:2] == (240, 180)
        recovery.recover_weak_ocr_text_blocks(result, predictions, pixels, _context(*[("AB", 0.9)] * 3))
        assert [page[0]["bbox"] for page in result] == [list(_BOX), list(_BOX), [140, 10, 170, 90]]
    finally:
        window._close_images(items)


@pytest.mark.parametrize(
    "effort,mode,enabled",
    [
        ("medium", "ocr", True),
        ("high", "ocr", True),
        ("flash", "ocr", True),
        ("xhigh", "ocr", True),
        ("high", "txt", True),
        ("medium", "ocr", False),
    ],
)
def test_window_gates_recovery_and_prepares_final_crops(
    monkeypatch: pytest.MonkeyPatch, effort: str, mode: str, enabled: bool
) -> None:
    """验证档位隔离、布局锁释放、表格先行、旧裁片清理及后续遮罩和方向分类的输入。"""
    page = _bracket()
    raw = _raw(("table", 0.28, _TABLE), ("text", 0.35, (15, 65, 39, 90)), ("text", 0.3, (120, 120, 190, 145)))
    model = _GeometryModel([LayoutPagePrediction(page, raw, None, _IMAGE.shape[:2])])
    context = _context(*[("有效", 0.95)] * (2 if effort == "medium" else 1))
    context.layout_model = model
    stale = block_crops._crop_box(page[1], (240, 180), vlm=True)
    keep = block_crops._crop_box(page[0], (240, 180), vlm=True)
    crops = {stale: object(), keep: object()}
    items = [{"img_pil": Image.fromarray(_IMAGE), "scale": 1, "block_crops": crops}]
    monkeypatch.setattr(window, "get_config", lambda: Config(model={"page_rectification": enabled}))
    monkeypatch.setattr(window, "load_images_from_pdf_bytes_range", Mock(return_value=items))
    monkeypatch.setattr(window, "create_page_snapshot_cache", Mock(return_value=None))
    monkeypatch.setattr(tables, "_apply_native_txt_table_priority", Mock(return_value=SimpleNamespace(total=0)))
    oriented = []
    orientation = Mock(side_effect=lambda batch, *args, **kwargs: oriented.extend(item["layout_item"] for item in batch))
    monkeypatch.setattr(tables, "_apply_table_orientations", orientation)
    masks = Mock(side_effect=lambda blocks, *args, **kwargs: seen.append([b["label"] for b in blocks]))
    monkeypatch.setattr(block_crops, "build_overlap_mask_crops", masks)
    seen, active = [], []

    @contextmanager
    def lock(kind: str) -> Iterator[None]:
        """模型推理锁互斥，不能持有布局锁调用检测和识别。"""
        assert not active
        active.append(kind)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(window, "basic_model_lock", lock)
    monkeypatch.setattr(recovery, "basic_model_lock", lock)
    state = window._prepare_pdf_window(
        b"", [None], window._ProcessingWindow(0, 1, 0, 0), page_count=2, effort=effort, parse_mode=mode, hybrid_model=context
    )
    try:
        assert model.predict.call_count == int(enabled and mode == "ocr")
        assert model.predict.call_count + model.batch_predict.call_count == 1
        labels = [b["label"] for b in state.images_layout_res[0]]
        if mode == "ocr" and enabled and effort in {"medium", "high"}:
            assert seen == [labels]
            context.ocr_model.ocr.assert_called_once()
            if effort == "high":
                assert labels == ["figure_title", "table", "vision_footnote", "text"]
                assert stale not in crops and keep in crops
                orientation.assert_called_once()
                assert oriented == [page[1]]
                assert [b["type"] for b in state.high_vlm_blocks[0]].count("table") == 1
            else:
                assert labels.count("text") == 3 and "table" not in labels
                assert stale in crops
                orientation.assert_not_called()
        else:
            assert page == _bracket()
            context.ocr_model.text_detector.batch_predict.assert_not_called()
            orientation.assert_not_called()
    finally:
        state.close()
