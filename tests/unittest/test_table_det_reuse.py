"""验证转正检测框只能用于同页、同裁图、同角度且未遮罩的表格。"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from mineru.backend.analysis.pdf import layout, tables
from mineru.model.ocr.pp_ocr_v6_onnx import PPOCRv6ONNX
from mineru.model.table.cls.mineru_table_ori_cls import MineruTableOrientationClsModel


def _boxes(count: int, width: int, height: int) -> np.ndarray:
    """生成可区分横竖方向、能走真实裁剪的文字框。"""
    return np.array([[[x, 1], [x + width, 1], [x + width, height], [x, height]] for x in range(count)], dtype=np.float32)


@pytest.mark.parametrize("backend", ["onnx", pytest.param("torch", marks=pytest.mark.torch)])
@pytest.mark.parametrize("angle", [0, 90, 270])
def test_orientation_reuses_all_boxes_of_winning_angle(backend: str, angle: int) -> None:
    """方向识别只抽样 18 框，表内识别仍取胜出方向的全部框，并保留原有置信度过滤。"""
    if backend == "torch":
        pytest.importorskip("torch")
        from mineru.model.ocr.pytorch_paddle import PytorchPaddleOCR

        engine = object.__new__(PytorchPaddleOCR)
    else:
        engine = object.__new__(PPOCRv6ONNX)
    engine.is_seal = engine.enable_merge_det_boxes = False
    engine.drop_score = 0.5
    boxes = {0: _boxes(20, 5, 20), 90: _boxes(21, 20, 5), 270: _boxes(22, 30, 5)}
    engine.text_detector = Mock(side_effect=AssertionError("选定角度后不应再检测"))
    engine.text_detector.batch_predict.side_effect = [[(boxes[0], 0)], [(boxes[90], 0), (boxes[270], 0)]]
    scores = [("x", 0.99 if a == angle else 0.1) for a in boxes for _ in range(18)]
    recognized = [("x", 0.9)] * (len(boxes[angle]) - 1) + [("low", 0.1)]
    engine.text_recognizer = Mock(side_effect=[(scores, 0), (recognized, 0)])
    ctx = SimpleNamespace(table_ocr_model=engine, table_orientation_cls_model=MineruTableOrientationClsModel(engine))
    # 真实样本 1270 的版面框在三位小数归一化后，上边缘从 120 变为 119。
    page = np.zeros((1904, 1304, 3), dtype=np.uint8)
    raw = [[{"label": "table", "bbox": [371, 120, 951, 1651]}]]
    items = layout._collect_table_items(raw, [page], use_ocr_crop=True)
    assert items[0]["table_bbox"] == (371, 119, 951, 1651)
    detections = tables._apply_table_orientations(items, "ocr", [], [], ctx)
    assert raw[0][0]["angle"] == angle
    with Image.fromarray(page) as image:
        blocks = layout._build_vl_style_layout_blocks(raw, [image])
    tasks = tables._collect_medium_table_tasks(blocks, [[]], [page], detections)
    assert tasks[0]["det_boxes"] is boxes[angle]
    tables._prepare_medium_table_ocr_results(ctx.table_ocr_model, tasks)
    assert len(tasks[0]["ocr_result"]) == len(boxes[angle]) - 1
    assert [len(c.args[0]) for c in engine.text_detector.batch_predict.call_args_list] == [1, 2]
    # 初筛没有发现任何文字时，合法的空框集合也能避免重复推理。
    assert engine.ocr(page[:50, :50], det_boxes=np.empty((0, 4, 2), dtype=np.float32)) == [None]
    engine.text_detector.assert_not_called()


def test_upright_detection_reuse_and_fallback() -> None:
    """竖长表初筛框可直接复用，遇到遮罩、裁图偏移、角度或页号变化则重新检测。"""
    page = np.zeros((200, 200, 3), dtype=np.uint8)
    raw = [[{"label": "table", "bbox": [0, 0, 180, 20]}, {"label": "table", "bbox": [0, 30, 80, 190]}]]
    items = layout._collect_table_items(raw, [page], use_ocr_crop=True)
    boxes = _boxes(5, 20, 5)
    engine = Mock()
    engine.text_detector.batch_predict.return_value = [(boxes, 0)]
    engine.ocr.return_value = [[[boxes[0], ("cell", 0.9)]]]
    ctx = SimpleNamespace(table_ocr_model=engine, table_orientation_cls_model=MineruTableOrientationClsModel(engine))
    detections = tables._apply_table_orientations(items, "ocr", [], [], ctx)
    assert len(engine.text_detector.batch_predict.call_args.args[0]) == 1
    assert len(detections) == 1
    with Image.fromarray(page) as image:
        blocks = layout._build_vl_style_layout_blocks(raw, [image])
        tables._fill_flash_ocr_table_contents([{"img_pil": image}], blocks, ctx, detections)
    assert engine.ocr.call_args_list[0].kwargs == {}
    assert engine.ocr.call_args_list[1].kwargs["det_boxes"] is boxes
    table = {"type": "table", "bbox": [0, 30, 80, 190]}
    changed = [{**table, "bbox": [1, 30, 81, 190]}, {**table, "angle": 90}]
    tasks = tables._collect_medium_table_tasks([[table, *changed], [table]], [[], []], [page, page], detections)
    assert tasks[0]["det_boxes"] is boxes
    assert all(task["det_boxes"] is None for task in tasks[1:])
    formula = {"bbox": [10, 40, 30, 60], "latex": "x"}
    tasks = tables._collect_medium_table_tasks([[table]], [[formula]], [page], detections)
    assert tasks[0]["det_boxes"] is None
    tables._prepare_medium_table_ocr_results(ctx.table_ocr_model, tasks)
    assert engine.ocr.call_args.kwargs == {}
    assert np.all(engine.ocr.call_args.args[0][10:30, 10:30] == 255)
