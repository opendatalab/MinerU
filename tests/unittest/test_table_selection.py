"""覆盖 Basic 在不同类型表格上的实际调用预算和新版双跑复核。"""

from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from mineru.model import registry
from mineru.model.table import selection
from mineru.model.table.rec.lynxtsr.main import LynxTSR
from mineru.model.table.selection import Evidence, LineMap, choose, first_choice, recognize_table


def test_required_models_only_include_v4_and_current_table_heads() -> None:
    """确保升级后按仓库预下载不会再拉取 V2 和旧分类器或 SLANet。"""
    for repo in (registry.MINERU_4_MODELS_TORCH, registry.MINERU_4_MODELS_ONNX):
        paths = {item.relative_path for item in repo.required_paths()}
        assert {p for p in paths if p.startswith("Table/")} == {
            "Table/unet.onnx",
            "Table/LynxTSR/eyes_splitter.onnx",
            "Table/LynxTSR/head.onnx",
        }
        assert {p.split("/")[1] for p in paths if p.startswith("Layout/")} == {"PP-DocLayoutV4"}
        assert "tiny_det" in repo.paths["ocr_det"]
        assert "small_det" in repo.paths["table_det"]
        assert "small_rec" in repo.paths["ocr_rec"]
        assert "OCR/paddleocr" not in paths


def test_quality_check_rejects_collapse_and_unresolved_lines() -> None:
    """过度合并导致的低切字率和仍然高冲突的线条，均不足以改选 UNet。"""
    assert choose("LynxTSR", Evidence(54, 0.061, 0.11, 16 / 54), Evidence(482, 0.391, 0.322, 190 / 482), 294) == "LynxTSR"
    assert choose("LynxTSR", Evidence(34, 0, 0.023, 8 / 34, 0.399), Evidence(24, 0, 0.009, 5 / 24, 0.833), 161) == "LynxTSR"
    assert choose("UNet", Evidence(5, 1 / 12, 0.147, 0.2), Evidence(18, 0, 0.027, 1 / 3, 0.58), 12) == "LynxTSR"
    # 三个完整格容纳六行文字有明确切字改善，保留原有正例。
    assert choose("LynxTSR", Evidence(3, 0, 0.143, 0, 0.219), Evidence(10, 0.667, 0.268, 0.4, 0.297), 6) == "UNet"
    # 大量空格不是过度合并，使用有首轮内容的格数。
    assert choose("UNet", Evidence(408, 0.07, 0.07, 0.97), Evidence(446, 0.57, 0.37, 0.97), 14) == "UNet"


def test_line_gate_uses_grid_and_rejects_an_empty_background() -> None:
    """真实像素区分完整网格、无框表和退化裁图。"""
    page = np.full((240, 300, 3), 255, np.uint8)
    for img in (page, page[:8]):
        assert first_choice(LineMap.prepare(img, np.empty((0, 4, 2))), 18)[0] == "LynxTSR"
    page[::60] = 0
    page[:, ::60] = 0
    assert first_choice(LineMap.prepare(page, np.empty((0, 4, 2))), 18)[0] == "UNet"
    assert first_choice(LineMap.prepare(page), None, joint=True)[0] == "UNet"


@pytest.mark.parametrize("prepare", [False, True])
@pytest.mark.parametrize(
    "joint,horizontal,vertical,review",
    [(False, 0, 100, True), (True, 29, 100, False), (True, 30, 24, False), (True, 30, 25, True)],
)
def test_joint_lynx_review_requires_both_directions(
    monkeypatch: pytest.MonkeyPatch, prepare: bool, joint: bool, horizontal: int, vertical: int, review: bool
) -> None:
    """即使 LynxTSR 发生穿线，联合矫正页也要有足够的横竖线响应才允许复核。"""
    rgb = np.full((100, 100, 3), 255, np.uint8)
    lines = LineMap.prepare(rgb)
    lines.horizontal[50, :horizontal] = True
    lines.vertical[:vertical, 50] = True
    monkeypatch.setattr(LineMap, "prepare", Mock(return_value=lines))
    box = np.array([[[0, 0], [100, 0], [100, 100], [0, 100]]])
    lynx, wired = Mock(), Mock()
    lynx.detect.return_value = SimpleNamespace(boxes=box)
    lynx.render.return_value = "L"
    wired.detect.return_value = (box, box)
    wired.render.return_value = "U"
    ctx = SimpleNamespace(lynx_table_model=lynx, wired_table_model=wired)
    monkeypatch.setattr(selection, "evidence", Mock(side_effect=[Evidence(1, 0, 0, 0, 0.6), Evidence(1, 0, 0, 0)]))
    prepared = selection.prepare_table_structure(ctx, rgb, joint=joint) if prepare else None
    result = recognize_table(ctx, rgb, [[box[0], "A", 1.0]], frozenset(), prepared=prepared, joint=joint)
    assert wired.detect.call_count == int(review)
    assert result == ("U" if review else "L")


def test_joint_grid_check_respects_ocr_density() -> None:
    """缺少侧边框时先等 OCR 数量，只拦截原本直达 UNet 的不完整网格。"""
    rgb = np.full((120, 180, 3), 255, np.uint8)
    rgb[:, 70] = 0
    rgb[[30, 90]] = 0
    lines = LineMap.prepare(rgb)
    assert first_choice(lines, None, joint=True)[0] is None
    assert first_choice(lines, 2)[0] == "UNet"
    assert first_choice(lines, 2, joint=True) == ("LynxTSR", None)
    assert first_choice(lines, 3, joint=True) == first_choice(lines, 3)


@pytest.mark.parametrize("prepare", [False, True])
@pytest.mark.parametrize(
    "joint,transpose,split,text_rows,expected",
    [
        (True, False, 386, [50, 250], "L"),
        (True, True, 386, [50, 250], "L"),
        (False, False, 386, [50, 250], "U"),  # 未做联合矫正
        (True, False, 320, [50, 250], "U"),  # 文字之外仍有内部长线
        (True, True, 386, [50, 388], "U"),  # 边缘线外还有文字
        (True, False, 386, [50, 90, 250], "U"),  # 原格中有多段文字
        (True, False, 386, [194, 250], "U"),  # 原结构在 200 处切字，UNet 在 210 处分格
    ],
)
def test_joint_lynx_review_checks_border_lines(
    prepare: bool, joint: bool, transpose: bool, split: int, text_rows: list[int], expected: str
) -> None:
    """外框前的零星墨迹会触发穿线复核，只有逐格对应且缺少内部分隔线时才保留原结构。"""
    rgb = np.full((400, 400, 3), 255, np.uint8)
    rgb[200, :140] = rgb[:140, 200] = 0
    rgb[397, 24] = rgb[split] = 0

    def box(top: int, bottom: int, width: int = 400) -> np.ndarray:
        """横向和纵向用例使用相同的格子和文字位置。"""
        points = np.array([[0, top], [width, top], [width, bottom], [0, bottom]])
        return points[:, ::-1] if transpose else points

    if transpose:
        rgb = rgb.transpose(1, 0, 2).copy()
    lynx, wired = Mock(), Mock()
    lynx.detect.return_value = SimpleNamespace(boxes=np.array([box(0, 200), box(200, 400)]))
    wired.detect.return_value = (np.array([box(0, 210), box(210, split), box(split, 400)]), None)
    lynx.render.return_value, wired.render.return_value = "L", "U"
    ctx = SimpleNamespace(lynx_table_model=lynx, wired_table_model=wired)
    tokens = [[box(y, y + 10, 16), "A", 1.0] for y in text_rows]
    prepared = selection.prepare_table_structure(ctx, rgb, joint=joint) if prepare else None
    assert recognize_table(ctx, rgb, tokens, frozenset(), prepared=prepared, joint=joint) == expected
    lynx.detect.assert_called_once()
    wired.detect.assert_called_once()
    assert lynx.render.call_count + wired.render.call_count == 1


def test_padded_frame_does_not_veto_lynx_grid() -> None:
    """复现 demo2 第四页，首行从裁图顶部开始，外框两行像素恰好落在内缩区。"""
    rgb = np.full((247, 608, 3), 255, np.uint8)
    rgb[[8, 9, 34, 35, 39, 40, 243, 244], 7:606] = 0
    rgb[8:245, [7, 111, 517, 605]] = 0
    ocr = np.array([[[17, 6], [99, 6], [99, 33], [17, 33]]])
    rows = [0, 36, 64, 88, 116, 143, 166, 191, 216, 247]
    cols = [0, 111, 517, 608]
    grid = np.array([[[x, y], [r, y], [r, b], [x, b]] for y, b in pairwise(rows) for x, r in pairwise(cols)])
    lines = LineMap.prepare(rgb).with_ocr(ocr)
    assert first_choice(lines, 25)[0] == "UNet"
    assert lines.margin == 8
    through = lines.conflict(grid)
    assert through < 0.15
    assert choose("UNet", Evidence(19, 0.08, 0.118, 2 / 19), Evidence(27, 0, 0.071, 2 / 27, through), 25) == "LynxTSR"


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_conflict_preserves_inner_rule_near_edge(axis: int, reverse: bool) -> None:
    """四边留白后的外框不算穿线，但同一边缘区域内的第二条线及文字后的首条线都要计入。"""
    rgb = np.full((400, 400, 3), 255, np.uint8)
    side = np.swapaxes(rgb, 0, axis)
    if reverse:
        side = side[::-1]
    grid = np.array([[[0, 0], [400, 0], [400, 400], [0, 400]]])
    ocr = np.array([[[40, 40], [80, 40], [80, 60], [40, 60]]])
    side[6:8] = 0
    assert LineMap.prepare(rgb, ocr).conflict(grid) == 0
    side[13] = 0
    assert LineMap.prepare(rgb, ocr).conflict(grid) > 0.9
    side[6:8] = 255
    side[2:9, 40:48] = 0
    assert LineMap.prepare(rgb, ocr).conflict(grid) > 0.9


@pytest.mark.parametrize(("count", "expected"), [(12, "UNet"), (13, "LynxTSR")])
def test_table_without_side_borders_waits_for_token_count(count: int, expected: str) -> None:
    """横竖线清晰但缺少侧边框时不猜测首选模型，保留等于密度阈值的情形。"""
    rgb = np.full((240, 300, 3), 255, np.uint8)
    rgb[60::60] = 0
    rgb[:, 60::60] = 0
    ctx = SimpleNamespace(wired_table_model=Mock(), lynx_table_model=Mock())
    prepared = selection.prepare_table_structure(ctx, rgb)
    assert prepared.first is None
    ctx.wired_table_model.detect.assert_not_called()
    ctx.lynx_table_model.detect_grid.assert_not_called()
    box = np.array([[10, 10], [40, 10], [40, 40], [10, 40]], dtype=float)
    assert prepared.lines.with_ocr(np.array([box])).margin == 9
    ctx.wired_table_model.detect.return_value = None
    ctx.lynx_table_model.detect.return_value = SimpleNamespace(boxes=np.array([box]))
    tokens = [[box, "word", 0.9]] * count
    recognize_table(ctx, rgb, tokens, frozenset(), prepared=prepared)
    assert ctx.wired_table_model.detect.call_count == int(expected == "UNet")
    ctx.lynx_table_model.detect.assert_called_once()


@pytest.mark.parametrize("prepare", [False, True])
@pytest.mark.parametrize(
    "first,review,valid,counts",
    [
        ("UNet", False, True, (1, 0, 1, 0)),
        ("UNet", True, True, (1, 1, 1, 0)),
        ("UNet", False, False, (1, 1, 0, 1)),
        ("LynxTSR", False, True, (0, 1, 0, 1)),
        ("LynxTSR", True, True, (1, 1, 0, 1)),
        ("LynxTSR", True, False, (1, 1, 0, 1)),
    ],
)
def test_structure_and_recovery_called_once(
    monkeypatch: pytest.MonkeyPatch, first: str, review: bool, valid: bool, counts: tuple[int, ...], prepare: bool
) -> None:
    """记录首选和备选实际调用次数，未选中的模型不得补读且两侧共享输入。"""
    rgb = np.full((80, 100, 3), 255, np.uint8)
    quad = np.array([[[0.0, 0], [100.0, 0], [100.0, 80], [0.0, 80]]])
    tokens = [[quad[0], "value", 0.9]]
    u = Mock()
    u.detect.return_value = (quad, quad) if valid else None
    u.render.return_value = "<table>U</table>"
    lmodel = Mock()
    lmodel.detect.return_value = SimpleNamespace(boxes=quad)
    lmodel.render.return_value = "<table>L</table>"
    ctx = SimpleNamespace(wired_table_model=u, lynx_table_model=lmodel)
    monkeypatch.setattr(selection, "first_choice", Mock(return_value=(first, 0.88)))
    monkeypatch.setattr(selection, "should_compare", Mock(return_value=review))
    prepared = selection.prepare_table_structure(ctx, rgb) if prepare else None
    result = recognize_table(ctx, rgb, tokens, frozenset(), prepared=prepared)
    assert lmodel.detect_grid.call_count == int(prepare and first == "LynxTSR")
    if prepare and first == "LynxTSR":
        assert lmodel.detect.call_args.kwargs["prepared_grid"] is lmodel.detect_grid.return_value
    assert (u.detect.call_count, lmodel.detect.call_count, u.render.call_count, lmodel.render.call_count) == counts
    assert result == ("<table>U</table>" if counts[2] else "<table>L</table>")
    if counts[2]:
        assert u.render.call_args.args[1] is u.detect.return_value
        assert u.render.call_args.args[2] is tokens
    if counts[3]:
        assert lmodel.render.call_args.args[1] is lmodel.detect.return_value
        assert lmodel.detect.call_args.args[1] is tokens


def test_grid_guided_split_and_reread(monkeypatch: pytest.MonkeyPatch) -> None:
    """跨格框拆分后重识别，第三格的墨迹触发补读，补读文本仍按普通文字转义。"""
    rgb = np.full((48, 180, 3), 255, np.uint8)
    for left in (10, 70, 130):
        rgb[14:34, left : left + 30] = 0
    tokens = [[[[4, 10], [116, 10], [116, 38], [4, 38]], "firstsecond", 0.98]]
    model = object.__new__(LynxTSR)
    model.ocr_engine = Mock()
    model.ocr_engine.ocr.side_effect = [[[("A&B", 0.99), ("<eq>", 0.95)]], [[("C", 0.98)]]]
    monkeypatch.setattr(model, "detect_grid", Mock(return_value=(np.zeros((1, 3), np.int64), [0, 48], [0, 60, 120, 180])))
    structure = model.detect(rgb, tokens, frozenset())
    model.ocr_engine.ocr.assert_not_called()
    html = model.render(rgb, structure)
    assert html == "<table><tr><td>A&amp;B</td><td>&lt;eq&gt;</td><td>C</td></tr></table>"
    assert [len(x.args[0]) for x in model.ocr_engine.ocr.call_args_list] == [2, 1]


@pytest.mark.parametrize("failure", [False, True])
def test_rejected_split_keeps_original_once(monkeypatch: pytest.MonkeyPatch, failure: bool) -> None:
    """跨格拆分低分或失败时保留原串，空格补读不能重复写入其中一段。"""
    rgb = np.full((48, 120, 3), 255, np.uint8)
    rgb[14:34, 12:37] = 0
    rgb[14:34, 74:103] = 0
    model = object.__new__(LynxTSR)
    model.ocr_engine = Mock()
    model.ocr_engine.ocr.side_effect = [
        RuntimeError("recognition failed") if failure else [[("12", 0.96), ("34", 0.1)]],
        [[("12", 0.99)]],
    ]
    monkeypatch.setattr(model, "detect_grid", Mock(return_value=(np.zeros((1, 2), np.int64), [0, 48], [0, 60, 120])))
    tokens = [[[[4, 10], [116, 10], [116, 38], [4, 38]], "12 34", 0.97]]
    result = model.render(rgb, model.detect(rgb, tokens, frozenset()))
    assert result == "<table><tr><td></td><td>12 34</td></tr></table>"
    model.ocr_engine.ocr.assert_called_once()


@pytest.mark.parametrize(
    "unet, lynx, conflict, expected, dual",
    [
        # 1270：列组被压成大格。仅看切字率不足以触发复核。
        (Evidence(39, 0.038, 0.147, 0), Evidence(80, 0, 0.078, 1 / 80), 0, "L", True),
        # 0823：面积损失下降，但没有找回更多有字的格子。
        (Evidence(12, 0, 0.138, 5 / 12), Evidence(12, 0, 0.030, 5 / 12), 0, "U", True),
        # 0762：移动裁框后 Lynx 过切，应保住原来的三个单元格。
        (Evidence(3, 0, 0.108, 0), Evidence(10, 0.222, 0.085, 0.2), 0, "U", True),
        # 0506：两种结构都已得到，不能仅因长框越界而放弃更准确的账簿格线。
        (Evidence(408, 0.167, 0.151, 0.978), Evidence(446, 0.583, 0.414, 0.975), 0.167, "U", True),
        (Evidence(408, 0.167, 0.151, 0.978), Evidence(446, 0.583, 0.130, 0.975), 0.167, "L", True),
        (Evidence(408, 0.167, 0.151, 0.978), Evidence(446, 0.160, 0.414, 0.975), 0.167, "L", True),
        (Evidence(39, 0, 0.09, 0), Evidence(80, 0, 0.01, 0), 0, "U", False),
        (Evidence(150, 0, 0.15, 0), Evidence(80, 0, 0.01, 0), 0, "U", False),
    ],
)
def test_small_det_unet_review(
    monkeypatch: pytest.MonkeyPatch, unet: Evidence, lynx: Evidence, conflict: float, expected: str, dual: bool
) -> None:
    """用真实触发流程验证先判定复核预算，再比较有字格数和两路框损失。"""
    rgb = np.full((80, 100, 3), 255, np.uint8)
    quad = np.array([[[0.0, 0.0], [100.0, 0.0], [100.0, 80.0], [0.0, 80.0]]])
    tokens = [[quad[0], "word", 0.98]] * 130
    wired, other = Mock(), Mock()
    wired.detect.return_value = (quad, quad)
    other.detect.return_value = SimpleNamespace(boxes=quad)
    wired.render.return_value = "U"
    other.render.return_value = "L"
    ctx = SimpleNamespace(wired_table_model=wired, lynx_table_model=other)
    monkeypatch.setattr(selection, "first_choice", Mock(return_value=("UNet", 0.9)))
    monkeypatch.setattr(selection, "unet_quality", Mock(return_value=(0.8, conflict)))
    monkeypatch.setattr(selection, "evidence", Mock(side_effect=[unet, lynx]))
    assert recognize_table(ctx, rgb, tokens, frozenset()) == expected
    assert wired.detect.call_count == 1 and other.detect.call_count == int(dual)
    assert wired.render.call_count + other.render.call_count == 1
