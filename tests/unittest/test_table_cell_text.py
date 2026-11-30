"""验证 Basic 有线与无线表格的单元格 OCR 行边界。"""

from unittest.mock import Mock

import numpy as np
import pytest
from bs4 import BeautifulSoup

from mineru.model.table.rec.slanet_plus import main as slanet
from mineru.model.table.rec.unet_table import main as unet


def _box(x: int, y: int) -> list[list[int]]:
    """为宽 20、高 10 的 OCR 片段生成顺时针四点框。"""
    return [[x, y], [x + 20, y], [x + 20, y + 10], [x, y + 10]]


@pytest.mark.parametrize("backend", ["unet", "slanet", "slanet_batch"])
@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (["1582", "1582N"], "1582 1582N"),
        (["A1", "2B", "3"], "A1 2B3"),
        (["2", "N1"], "2N1"),
        (["编号", "甲"], "编号甲"),
        (["12.", "34"], "12.34"),
        (["１", "2"], "１2"),
        (["⁴", "2"], "⁴2"),
        (["12 ", "34"], "12 34"),
        (["12", " 34"], "12 34"),
        (["12", "", "34"], "12 34"),
        (["12", "<eq>3</eq>"], "12<eq>3</eq>"),
        (["<b>12</b>", "34"], "<b>12</b> 34"),
        (["12", "<b>34</b>"], "12 <b>34</b>"),
        (["<b>12", "34</b>"], "<b>12 34</b>"),
        (["&lt;b&gt;", "34"], "&lt;b&gt;34"),
        (["<b>", "12", "34"], "<b>12 34</b>"),
        ([], ""),
    ],
)
def test_table_cell_ocr_line_boundaries(backend: str, rows: list[str], expected: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """只替换结构模型，通过真实匹配、归行和 HTML 渲染检查同格和相邻格文本。"""
    image = np.full((100, 200, 3), 255, dtype=np.uint8)
    # 第二格的同行框与第一格的各行都故意打乱，两个后端各自保留原有同行间距。
    ocr = [[_box(125, 5), "82", 0.9]]
    ocr.extend([_box(5, 5 + index * 25), row, 0.9] for index, row in reversed(list(enumerate(rows))))
    ocr.append([_box(105, 5), "15", 0.9])
    if backend == "unet":
        polygons = np.asarray([[[0, 0], [0, 100], [100, 100], [100, 0]], [[100, 0], [100, 100], [200, 100], [200, 0]]])
        structure = Mock(return_value=(polygons.copy(), polygons.copy()))
        monkeypatch.setattr(unet, "TSRUnet", Mock(return_value=structure))
        recognizer = unet.WiredTableRecognition(unet.WiredTableInput(model_path="unused"))
        result = recognizer(image, ocr)
    else:
        tags = ["<table>", "<tr>", "<td></td>", "<td></td>", "</tr>", "</table>"]
        boxes = np.array([[0.0, 0.0, 100.0, 50.0], [100.0, 0.0, 200.0, 50.0]])
        structure = Mock()
        structure.process.return_value = (tags, boxes, None)
        structure.batch_process.return_value = [(tags, boxes, None)]
        monkeypatch.setattr(slanet, "TableStructurer", Mock(return_value=structure))
        recognizer = slanet.PaddleTable(slanet.PaddleTableInput(model_path="unused"))
        result = recognizer.predict(image, ocr) if backend == "slanet" else recognizer.batch_predict([image], [ocr])[0]

    cells = BeautifulSoup(result.pred_html, "html.parser").find_all("td")
    assert len(cells) == 2
    assert cells[0].decode_contents() == expected
    assert cells[1].get_text() == ("1582" if backend == "unet" else "15 82")
