"""表格短横与勾叉修复的正例、歧义反例和两路渲染入口。"""

from unittest.mock import Mock

import numpy as np
import pytest

from mineru.model.table.rec.cell_symbols import SymbolCell, recover_cell_symbols
from mineru.model.table.rec.lynxtsr.grid import build_cells
from mineru.model.table.rec.lynxtsr.main import LynxStructure, LynxTSR
from mineru.model.table.rec.unet_table.main import WiredTableRecognition
from mineru.model.table.rec.unet_table.utils import LoadImage


def _cells(rows: list[list[str]]) -> dict[int, SymbolCell]:
    """按固定格宽和格高建立可画入墨迹的测试表。"""
    return {
        i * len(row) + j: SymbolCell(i, j, value, (60 * j, 40 * i, 60 * (j + 1), 40 * (i + 1)))
        for i, row in enumerate(rows)
        for j, value in enumerate(row)
    }


@pytest.mark.parametrize("pattern", ["blank", "border", "ellipsis", "equals", "dot", "single", "label"])
def test_ambiguous_strokes_are_left_alone(pattern: str) -> None:
    """不补空白、表线、点线、等号、孤立横线或仅有标题支持的列。"""
    grey = np.full((120, 180), 255, np.uint8)
    cells = _cells([["10", "项目1" if pattern == "label" else "20", "30"], ["11", "", "31"], ["12", "一", "32"]])
    for y in (60, 100):
        if pattern == "border":
            grey[y, 60:120] = 0
        elif pattern == "ellipsis":
            grey[y : y + 3, 84:96] = np.tile([0, 0, 0, 255], 3)
        elif pattern == "equals":
            grey[[y - 2, y + 2], 83:97] = 0
        elif pattern == "dot":
            grey[y : y + 2, 89:91] = 0
        elif pattern == "label" or (pattern == "single" and y == 60):
            grey[y, 84:96] = 0
    assert recover_cell_symbols(grey, cells, 20) == {}


@pytest.mark.parametrize("text", ["", "一", "–", "—"])
def test_ascii_dash_confirms_another_placeholder(text: str) -> None:
    """已有短横只参与复核，不回写；缺少第二处真实墨迹时保留原文。"""
    cells = _cells([["10", "20", "30"], ["11", "-", "31"], ["12", text, "32"]])
    grey = np.full((120, 180), 255, np.uint8)
    grey[100, 84:96] = 0
    assert recover_cell_symbols(grey, cells, 20) == {}
    grey[60, 84:96] = 0
    assert recover_cell_symbols(grey, cells, 20) == {7: "-"}


def test_dash_normalization_requires_numeric_context_and_visible_stroke() -> None:
    """同表已有两处占位横线时，仍保留非数值行列、区间和无墨迹格。"""
    cells = _cells([["项目", "10", "20", "30"], ["一", "–", "—", "31"], ["二", "11", "—", "1–3"], ["备注", "—", "", ""]])
    grey = np.full((160, 240), 255, np.uint8)
    grey[60, 24:36] = grey[60, 84:96] = grey[60, 144:156] = 0
    grey[100, 204:216] = grey[140, 84:96] = 0
    assert recover_cell_symbols(grey, cells, 20) == {5: "-", 6: "-"}


def test_check_matrix_preserves_titles_and_literal_letters() -> None:
    """只修复已存在两类符号且有同行同列证据的矩阵内部。"""
    cells = _cells([["", "V", "X", "レ"], ["X", "√", "×", "V"], ["V", "×", "X", "√"], ["", "レ", "√", "×"]])
    grey = np.full((160, 240), 255, np.uint8)
    assert recover_cell_symbols(grey, cells, None) == {7: "√", 10: "×", 13: "√"}
    assert recover_cell_symbols(grey, _cells([["√", "V"], ["X", "×"]]), None) == {}


@pytest.mark.parametrize("backend", ["lynx", "unet"])
@pytest.mark.parametrize("atomic", [False, True])
def test_render_short_dashes_after_ocr(backend: str, atomic: bool) -> None:
    """真实渲染同时恢复漏检与误读，保留序号和负数；有原子对象时保持原样。"""
    rgb = np.full((160, 180, 3), 255, np.uint8)
    cells = _cells([["项目", "2024", "2025"], ["一", "", "15 kg"], ["二", "(20)", "一"], ["三", "-10", "31"]])
    rgb[60, 24:36] = rgb[60, 84:96] = rgb[100:102, 144:156] = 0
    ocr = Mock()
    ocr.ocr.return_value = [[("", 0.0)]]
    boxes, logic, tokens, words = [], [], [], []
    for i, cell in cells.items():
        x, y, r, b = cell.bounds
        boxes.append([[x, y], [x, b], [r, b], [r, y]])
        logic.append([cell.row, cell.row, cell.col, cell.col])
        if not cell.text:
            continue
        quad = np.array([[x + 10, y + 10], [r - 10, y + 10], [r - 10, b - 10], [x + 10, b - 10]])
        text = "<eq>x</eq>" if atomic and i == 0 else cell.text
        tokens.append([quad, text, 0.99])
        words.append({"quad": quad, "text": text, "bbox": [*quad[0], *quad[2]], "atomic": atomic and i == 0})
    if backend == "lynx":
        model = object.__new__(LynxTSR)
        model.ocr_engine = ocr
        rows, cols = [0, 40, 80, 120, 160], [0, 60, 120, 180]
        grid = build_cells(np.zeros((4, 3), np.int64), rows, cols, words)
        output = model.render(rgb, LynxStructure(rows, cols, grid))
    else:
        wired = object.__new__(WiredTableRecognition)
        wired.load_img = LoadImage()
        wired.table_recover = Mock(return_value=(None, np.array(logic)))
        wired.ocr_engine = ocr
        structure = (np.array(boxes), np.array(boxes))
        indices = frozenset({0}) if atomic else frozenset()
        output = wired(rgb, tokens, structure=structure, atomic_token_indices=indices).pred_html
    assert output and output.count("<td>") == len(cells)
    assert "<td>-10</td>" in output
    assert output.count("<td>一</td>") == (2 if atomic else 1)
    assert output.count("<td>-</td>") == (0 if atomic else 2)
    assert output.count("<eq>x</eq>") == int(atomic)
    assert all(call.kwargs["det"] is False for call in ocr.ocr.call_args_list)
