"""正文零检出时的轮廓复核、跨后端索引和独立识别回归。"""

from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from mineru.backend.analysis.pdf.ocr import _apply_ocr_rec_results, _ocr_det
from mineru.model.ocr.db_postprocess import DBPostProcess
from mineru.model.ocr.pp_ocr_v6_onnx import TextDetectorONNX


def _line_map(score: float = 0.9) -> np.ndarray:
    """模拟折页左侧竖排数字接横排长句，外接框包含大面积背景。"""
    pred = np.zeros((96, 224), dtype=np.float32)
    pred[44:52, 40:184] = score
    pred[33:63, 40:52] = score
    return pred


def test_contour_rescore_preserves_threshold_and_detector_settings() -> None:
    """仅外接框失分的候选能恢复，空白和低分轮廓不能通过，印章不参与。"""
    pred = _line_map()
    post = DBPostProcess(box_thresh=0.5, unclip_ratio=1.5)
    assert not len(post.boxes_from_bitmap(pred, pred > post.thresh, 224, 96)[0])
    boxes = post.rescore_empty(pred, pred.shape)
    assert boxes is not None and boxes.shape == (1, 4, 2)
    assert post.score_mode == "fast" and post.box_thresh == 0.5
    assert post.rescore_empty(_line_map(0.4), pred.shape) is None
    assert post.rescore_empty(np.zeros_like(pred), pred.shape) is None
    assert DBPostProcess(box_type="poly").rescore_empty(pred, pred.shape) is None


@pytest.mark.parametrize("backend", ["onnx", pytest.param("torch", marks=pytest.mark.torch)])
def test_rescore_uses_original_crop_index_and_no_extra_inference(backend: str) -> None:
    """分桶后同尺寸裁图不相邻，只有指定且零检出的那一张单独返回补框。"""
    pred = _line_map()
    normal = pred.copy()
    normal[8:16, 60:150] = 0.9
    images = [normal, pred[:, :192], pred, pred]
    inference = Mock()
    if backend == "onnx":
        det = TextDetectorONNX.__new__(TextDetectorONNX)
        det.input_name = "x"
        det.box_type = "quad"
        det._preprocess = lambda x: (x[None, None], np.array([[*x.shape, 1, 1]]))
        inference.side_effect = lambda names, feed: [feed["x"]]
        det.session = Mock(run=inference)
    else:
        torch = pytest.importorskip("torch")
        from mineru.model._internal.pytorchocr.infer.predict_det import TextDetector

        det = TextDetector.__new__(TextDetector)
        det.device, det.det_algorithm, det.ocr_inference_dtype = "cpu", "DB", torch.float32
        det._preprocess_det_image = lambda x: (x[None], np.array([*x.shape, 1, 1]), (*x.shape, 3))
        inference.side_effect = lambda x: {"maps": x}
        det.net = inference
    from mineru.model._internal.pytorchocr.data.imaug.operators import DetResizeForTest

    det.resize_op = DetResizeForTest(limit_side_len=960, limit_type="max")
    det.postprocess_op = DBPostProcess(box_thresh=0.5, unclip_ratio=1.5)
    recovered = {0: None, 2: None, 3: None}
    results = det.batch_predict(images, max_batch_size=2, recovered_boxes=recovered)
    assert inference.call_count == 3
    assert [len(boxes) for boxes, _ in results] == [1, 0, 0, 0]
    assert recovered.keys() == {0, 2, 3} and recovered[0] is None
    assert recovered[2] is not None and len(recovered[2]) == 1
    np.testing.assert_array_equal(recovered[2], recovered[3])


@pytest.mark.parametrize("need_rec", [True, False])
def test_only_unmasked_text_is_recovered_and_recognized_separately(need_rec: bool) -> None:
    """正文补框按页回投，Basic 额外组批并沿用低分过滤，Standard 只拿行框。"""
    box = np.float32([[[55, 55], [115, 55], [115, 75], [55, 75]]])
    empty = np.empty((0, 4, 2), dtype=np.float32)

    def detect(*args: Any, recovered_boxes: dict[int, np.ndarray | None], **kwargs: Any) -> list[tuple[np.ndarray, float]]:
        """模拟不同页面的两个正常行和两个补检行，标题和公式遮罩框不能参与补检。"""
        assert set(recovered_boxes) == {0, 1, 4, 5}
        recovered_boxes[1] = recovered_boxes[4] = box
        return [(b, 0.0) for b in (box, empty, empty, empty, empty, box)]

    context = Mock()
    context.ocr_model.text_detector.batch_predict.side_effect = detect
    context.ocr_model.ocr.side_effect = [[[("甲", 0.9), ("乙", 0.8)]], [[("补", 0.9), ("噪", 0.2)]]]
    blocks = [
        {"type": "text", "bbox": [0, 0, 0.5, 0.5]},
        {"type": "text", "bbox": [0.5, 0, 1, 0.5]},
        {"type": "paragraph_title", "bbox": [0, 0.5, 0.5, 1]},
        {"type": "text", "bbox": [0.5, 0.5, 1, 1]},
    ]
    images = [np.full((240, 320, 3), value, dtype=np.uint8) for value in (10, 20)]
    images[0][:, 160:] = 30
    images[1][:, :160] = 40
    pages = _ocr_det(
        context,
        images,
        [blocks, blocks[:2]],
        [[{"bbox": [240, 180, 270, 210]}], []],
        need_rec,
        {"text", "paragraph_title"},
        rescore_empty=True,
    )
    assert pages[0][1]["bbox"] == (165, 5, 225, 25)
    assert pages[1][0]["bbox"] == (5, 5, 65, 25)
    if need_rec:
        _apply_ocr_rec_results(context, pages)
        assert [[row["text"] for row in page] for page in pages] == [["甲", "补"], ["乙"]]
        batches = context.ocr_model.ocr.call_args_list
        assert [[img[0, 0, 0] for img in call.args[0]] for call in batches] == [[10, 20], [30, 40]]
    else:
        context.ocr_model.ocr.assert_not_called()
    assert all("np_img" not in item and "_recovered" not in item for page in pages for item in page)
