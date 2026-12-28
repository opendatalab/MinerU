"""用错列、跨行串字和横向漏配的最小样例验证表格渲染。"""

from unittest.mock import Mock

import numpy as np
import pytest
from docvortex.image import minimum_rectangle

from mineru.model.table.rec.lynxtsr.grid import build_cells
from mineru.model.table.rec.lynxtsr.main import LynxStructure, LynxTSR
from mineru.model.table.rec.unet_table.main import WiredTableRecognition
from mineru.model.table.rec.unet_table.utils import LoadImage
from mineru.model.table.rec.unet_table.utils_table_line_rec import (
    _iter_connected_component_coords,
    min_area_rect_box,
    min_area_rect_box_from_components,
)


def test_unet_cell_rectangles_match_full_pixel_geometry() -> None:
    """斜边、孔洞、窄条和孤立点均须保持原有外接框、角度及过滤结果。"""
    mask = np.zeros((80, 120), dtype=np.uint8)
    for row in range(10, 50):
        mask[row, row : row + 36] = 1
    mask[24:32, 36:48] = 0
    mask[10:50, 96] = 1
    mask[62, 115] = 1
    components = list(_iter_connected_component_coords(mask))
    assert len(components) == 3
    for component in components:
        points = component.rectangle_points()
        assert minimum_rectangle(points) == minimum_rectangle(component.coords[:, ::-1])
    expected = min_area_rect_box(components, W=120, H=80, filtersmall=True)
    assert len(expected) == 1
    assert min_area_rect_box_from_components(components, W=120, H=80, filtersmall=True) == expected


def _word(x: int, y: int, r: int, b: int, text: str, *, atomic: bool = False) -> dict:
    """构造带真实四点框的 OCR 文字或原子对象。"""
    return {"bbox": [x, y, r, b], "quad": np.array([[x, y], [r, y], [r, b], [x, b]]), "text": text, "atomic": atomic}


def _lynx(grid: np.ndarray, columns: list[float], words: list[dict]) -> tuple[LynxTSR, LynxStructure]:
    """固定合并头输出，仅替代补读模型。"""
    model = object.__new__(LynxTSR)
    model.ocr_engine = Mock()
    rows = [40.0 * i for i in range(len(grid) + 1)]
    return model, LynxStructure(rows, columns, build_cells(grid, rows, columns, words))


@pytest.mark.parametrize("inside", [True, False])
def test_lynx_reread_respects_image_bounds(monkeypatch: pytest.MonkeyPatch, inside: bool) -> None:
    """跨列图片按中心归格，邻格只补读图片实际范围之外的墨迹。"""
    rgb = np.full((80, 200, 3), 255, np.uint8)
    rgb[20:42, 25:45] = 0
    model = object.__new__(LynxTSR)
    model.ocr_engine = Mock()
    model.ocr_engine.ocr.return_value = [[("12345", 0.99)]]
    monkeypatch.setattr(model, "detect_grid", Mock(return_value=(np.zeros((1, 2), np.int64), [0, 80], [0, 100, 200])))
    left = 10 if inside else 70
    cx = (left + 190) // 2
    token = [_word(cx - 5, 35, cx + 5, 45, "")["quad"], "<img/>", 1.0]
    structure = model.detect(rgb, [token], frozenset({0}), image_boxes={0: (left, 8, 190, 72)})
    html = model.render(rgb, structure)
    assert html == f"<table><tr><td>{'' if inside else '12345'}</td><td><img/></td></tr></table>"
    assert model.ocr_engine.ocr.call_count == (0 if inside else 1)


@pytest.mark.parametrize("guard", ["none", "line", "atomic", "minority", "ambiguous", "merge"])
def test_lynx_empty_column_requires_consistent_support(guard: str) -> None:
    """真实竖线、嵌入对象、少数行、多个可选间隙和合并表头均不能支撑迁列。"""
    rgb = np.full((160, 200, 3), 255, np.uint8)
    grid = np.zeros((4, 2), np.int64)
    if guard == "line":
        rgb[:, 145] = 0
    if guard == "merge":
        grid[1:, 1] = 1
    words = []
    for i in range(4):
        y = 40 * i + 10
        words.append(_word(10, y, 30, y + 16, "A", atomic=i == 0 and guard == "atomic"))
        if guard != "minority" or i < 2:
            words.append(_word(90, y, 120, y + 16, "B"))
        if guard == "ambiguous":
            words.append(_word(55, y, 70, y + 16, "C"))
    model, structure = _lynx(grid, [0, 145, 200], words)
    before = structure.boxes
    html = model.render(rgb, structure)
    assert html.count("<td>B</td>") == (4 if guard == "none" else 0)
    assert html.count("B") == (2 if guard == "minority" else 4)
    assert model.render(rgb, structure) == html
    np.testing.assert_array_equal(structure.boxes, before)
    assert structure.cols == [0, 145, 200]
    model.ocr_engine.ocr.assert_not_called()


@pytest.mark.parametrize("collision", [True, False])
def test_lynx_cut_correction_never_combines_occupied_cells(collision: bool) -> None:
    """两行持续穿字时可移动列界，但不能让旧列中本来分属两格的文字挤在一起。"""
    rgb = np.full((120, 200, 3), 255, np.uint8)
    words = [_word(10, y, 30, y + 16, "A") for y in (10, 50, 90)]
    words.extend(_word(80, y, 130, y + 16, "B") for y in (10, 50))
    words.append(_word(110, 90, 140, 106, "C"))
    if collision:
        words.append(_word(80, 90, 102, 106, "D"))
    model, structure = _lynx(np.zeros((3, 2)), [0, 108, 200], words)
    html = model.render(rgb, structure)
    assert html.count("<td>B</td>") == (0 if collision else 2)
    assert html.count("<td>C</td>") == 1


@pytest.mark.parametrize("mode", ["ok", "empty", "failure", "weak", "atomic", "multiline"])
def test_reread_center_only_after_neighbor_recovers(mode: str) -> None:
    """只在邻格补出字后重读中心格，低分、无响应、复杂内容都保留原串。"""
    rgb = np.full((80, 60, 3), 255, np.uint8)
    rgb[10:25, 26:34] = rgb[50:65, 26:34] = 0
    if mode == "multiline":
        rgb[70:75, 26:34] = 0
    word = _word(15, 8, 45, 74, "12", atomic=mode == "atomic")
    model, structure = _lynx(np.zeros((2, 1)), [0, 60], [word])
    model.ocr_engine.ocr.side_effect = [
        [[("1", 0.1 if mode == "empty" else 0.95)]],
        RuntimeError("recognition failed") if mode == "failure" else [[("2&", 0.3 if mode == "weak" else 0.95)]],
    ]
    html = model.render(rgb, structure)
    if mode == "ok":
        assert html == "<table><tr><td>1</td></tr><tr><td>2&amp;</td></tr></table>"
        assert model.ocr_engine.ocr.call_args.args[0][0].shape[1] == 30
    else:
        assert "<td>12</td>" in html
    assert model.ocr_engine.ocr.call_count == {"atomic": 0, "empty": 1, "multiline": 1}.get(mode, 2)


@pytest.mark.parametrize("mode", ["ok", "mismatch", "weak", "failure", "atomic"])
def test_unet_requires_complete_reconstruction(mode: str) -> None:
    """四个题号共用一框时保留第一次补出的九，余下三格要能一起还原原文。"""
    rgb = np.full((40, 160, 3), 255, np.uint8)
    for i in range(4):
        rgb[10:30, 40 * i + 10 : 40 * i + 30] = (200, 0, 0)
    model = object.__new__(WiredTableRecognition)
    model.load_img = LoadImage()
    model.ocr_engine = Mock()
    model.table_recover = Mock(return_value=(None, np.array([[0, 0, i, i] for i in range(4)])))
    model.ocr_engine.ocr.side_effect = [
        [[("", 0.1), ("九", 0.95), ("一", 0.99), ("", 0.1)]],
        RuntimeError("recognition failed")
        if mode == "failure"
        else [[("八", 0.4 if mode == "weak" else 0.99), ("十", 0.99), ("十二" if mode == "mismatch" else "十一", 0.98)]],
    ]
    boxes = np.asarray([[[x, 0], [x, 40], [x + 40, 40], [x + 40, 0]] for x in range(0, 160, 40)])
    tokens = [[_word(4, 8, 155, 31, "")["quad"], "八九十十一", 0.97]]
    if mode == "atomic":
        tokens.append([_word(45, 10, 65, 25, "")["quad"], "<eq>x</eq>", 1.0])
        model.ocr_engine.ocr.side_effect = [[[("", 0.1)] * 3]]
    actual = model(
        rgb, tokens, structure=(boxes, boxes.copy()), atomic_token_indices=frozenset({1}) if mode == "atomic" else frozenset()
    )
    assert actual.pred_html
    if mode == "ok":
        assert "<td>八</td><td>九</td><td>十</td><td>十一</td>" in actual.pred_html
        assert [len(call.args[0]) for call in model.ocr_engine.ocr.call_args_list] == [4, 3]
        assert model.ocr_engine.ocr.call_args.args[0][0][10, 10].tolist() == [0, 0, 200]
    elif mode == "atomic":
        assert actual.pred_html.count("<eq>x</eq>") == 1
        assert model.ocr_engine.ocr.call_count == 1
    else:
        assert "<td></td><td>九</td><td></td><td></td>" in actual.pred_html


@pytest.mark.parametrize("minority_position", ["before", "after"])
def test_lynx_minority_empty_column_does_not_abort_other_column_alignment(minority_position: str) -> None:
    """单条空列界因少数行支持被跳过时，不应放弃同表其余穿字列界的校正。"""
    rgb = np.full((160, 400, 3), 255, np.uint8)
    grid = np.zeros((4, 4), np.int64)
    words = []
    if minority_position == "before":
        columns = [0.0, 55.0, 200.0, 305.0, 400.0]
        for i in range(4):
            y = 40 * i + 10
            words.append(_word(70, y, 90, y + 16, "A"))
            if i < 2:
                words.append(_word(140, y, 170, y + 16, "C"))
            words.append(_word(210, y, 230, y + 16, "D"))
            if i < 3:
                words.append(_word(270, y, 320, y + 16, "E"))
            else:
                words.append(_word(315, y, 350, y + 16, "F"))
    else:
        columns = [0.0, 105.0, 200.0, 345.0, 400.0]
        for i in range(4):
            y = 40 * i + 10
            words.append(_word(10, y, 30, y + 16, "D"))
            if i < 3:
                words.append(_word(70, y, 120, y + 16, "E"))
            else:
                words.append(_word(115, y, 150, y + 16, "F"))
            words.append(_word(210, y, 230, y + 16, "A"))
            if i < 2:
                words.append(_word(280, y, 310, y + 16, "C"))

    model, structure = _lynx(grid, columns, words)
    html = model.render(rgb, structure)
    assert html.count("<td>E</td>") == 3
    assert html.count("<td>F</td>") == 1
    assert html.count("<td>C</td>") == 0
    model.ocr_engine.ocr.assert_not_called()


def test_unet_fill_blank_rec_preserves_bgr_color_order_and_contrast() -> None:
    """空格补读应复用已转 BGR 的图像，不重复翻转通道导致蓝字被对比度门槛误丢。"""
    rgb = np.full((40, 80, 3), 255, np.uint8)
    rgb[10:30, 10:30] = (200, 0, 0)
    rgb[10:30, 50:70] = (0, 160, 255)
    model = object.__new__(WiredTableRecognition)
    model.load_img = LoadImage()
    model.ocr_engine = Mock()
    model.table_recover = Mock(return_value=(None, np.array([[0, 0, 0, 0], [0, 0, 1, 1]])))
    model.ocr_engine.ocr.side_effect = lambda crops, **_kwargs: [[(f"CELL{i}", 0.99) for i in range(len(crops))]]
    boxes = np.asarray(
        [
            [[0, 0], [0, 40], [40, 40], [40, 0]],
            [[40, 0], [40, 40], [80, 40], [80, 0]],
        ]
    )

    actual = model(rgb, [], structure=(boxes, boxes.copy()))

    assert actual.pred_html is not None
    assert "<td>CELL0</td><td>CELL1</td>" in actual.pred_html
    crops = model.ocr_engine.ocr.call_args_list[0].args[0]
    assert len(crops) == 2
    assert crops[0][15, 15].tolist() == [0, 0, 200]
    assert crops[1][15, 15].tolist() == [255, 160, 0]
