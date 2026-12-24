"""旋转表题和表注的原生空格、OCR 方向及页面坐标回归。"""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from _span_test_utils import inline_text
from docvortex.document.pdf import PDFDocument

from mineru.backend.analysis.pdf.constants import PIPELINE_DET_TYPE
from mineru.backend.analysis.pdf.ocr import _clockwise_table_annotation, _ocr_det
from mineru.backend.analysis.pdf.text.content import _fill_window_block_content_and_lines
from mineru.model.ocr.image import get_rotate_crop_image, get_rotate_crop_image_for_text_rec


def test_demo1_rotated_annotation_word_boundaries() -> None:
    """回放第 5 页实际检测框，标题和表注均从 PDF 原生字符恢复，保持表号检测范围。"""
    blocks = [
        {"type": "caption", "bbox": [0.088, 0.724, 0.111, 0.893]},
        {"type": "table", "bbox": [0.111, 0.122, 0.434, 0.892], "angle": 270},
        {"type": "footnote", "bbox": [0.434, 0.432, 0.455, 0.893]},
    ]
    # 右栏水平文本行参与页面行高中位数计算，与真实竖长框判定一致。
    boxes = [(156, 1641, 181, 2016), (724, 979, 749, 2017)]
    boxes.extend((850, y, 1500, y + 30) for y in (278, 315, 352))
    context = Mock()
    path = Path(__file__).parents[2] / "demo/pdfs/demo1.pdf"
    scale = 3.039603758169934
    with PDFDocument(str(path)) as document, document.render_page(4, scale=scale).pil_image as image:
        _fill_window_block_content_and_lines(
            [{"img_pil": image, "scale": scale}],
            [document[4]],
            [blocks],
            [[]],
            [[{"bbox": box} for box in boxes]],
            "txt",
            "medium",
            PIPELINE_DET_TYPE,
            context,
        )
    context.ocr_model.ocr.assert_not_called()
    assert inline_text(blocks[0]["content"]) == "Site characteristics for all catchments"
    assert inline_text(blocks[2]["content"]) == (
        "For *rainfall distribution, U, uniform; W, winter dominated; S, summer dominated. BFI, baseflow index."
    )


@pytest.mark.parametrize(
    ("kind", "angle", "left", "turns"),
    [
        ("caption", 270, True, -1),
        ("footnote", 270, False, -1),
        ("caption", 90, False, 1),
        ("footnote", 90, True, 1),
        ("caption", 0, True, 1),
        ("caption", 270, False, 1),
        ("text", 270, True, 1),
        ("page_footnote", 270, False, 1),
    ],
)
def test_annotation_rec_crop_direction_and_coordinates(kind: str, angle: int, left: bool, turns: int) -> None:
    """仅匹配旋转表的竖长行采用表体方向，普通竖排、横行和页面坐标均保持原样。"""
    image = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3)
    x = 10 if left else 80
    block = {"type": kind, "bbox": [x / 100, 0.2, (x + 10) / 100, 0.8]}
    table = {"type": "table", "angle": angle, "bbox": [0.2, 0.1, 0.8, 0.9]}
    blocks = [block, table] if kind == "caption" else [table, block]
    context = Mock()
    boxes = np.array([[[50, 50], [60, 50], [60, 90], [50, 90]], [[50, 95], [60, 95], [60, 99], [50, 99]]])
    context.ocr_model.text_detector.batch_predict.return_value = [(boxes, 0.0)]
    vertical, horizontal = _ocr_det(context, [image], [blocks], [[]], True, PIPELINE_DET_TYPE)[0]
    assert vertical["bbox"] == (x, 20, x + 10, 60)
    assert horizontal["bbox"] == (x, 65, x + 10, 69)
    np.testing.assert_array_equal(vertical["np_img"], np.rot90(image[20:60, x : x + 10, ::-1], turns))
    np.testing.assert_array_equal(horizontal["np_img"], image[65:69, x : x + 10, ::-1])


def test_annotation_requires_unique_nearby_table() -> None:
    """跨栏、纵向错位和同时贴近两个主体的标注均不能借用表格角度。"""
    caption = {"type": "caption", "bbox": [0.4, 0.3, 0.44, 0.8]}
    table = {"type": "table", "angle": 270, "bbox": [0.45, 0.2, 0.8, 0.9]}
    assert _clockwise_table_annotation(caption, [caption, table])
    for other in ("table", "image"):
        neighbor = {"type": other, "bbox": [0.1, 0.2, 0.4, 0.9]}
        assert not _clockwise_table_annotation(caption, [neighbor, caption, table])
    for box in ([0.7, 0.2, 0.9, 0.9], [0.45, 0.1, 0.8, 0.25]):
        assert not _clockwise_table_annotation(caption, [caption, {**table, "bbox": box}])


def test_perspective_text_crop_rotates_only_once() -> None:
    """透视裁图与轴对齐裁图使用同一旋转方向，同时保持基础裁图入口的默认行为。"""
    image = np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
    quad = np.array([[3, 3], [10, 4], [12, 26], [5, 25]], dtype=np.float32)
    raw = get_rotate_crop_image(image, quad, rotate_perspective=False)
    assert raw is not None and raw.shape[:2] == (22, 7)
    np.testing.assert_array_equal(get_rotate_crop_image(image, quad), np.rot90(raw))
    np.testing.assert_array_equal(get_rotate_crop_image_for_text_rec(image, quad), np.rot90(raw))
    np.testing.assert_array_equal(get_rotate_crop_image_for_text_rec(image, quad, vertical_clockwise=True), np.rot90(raw, -1))
