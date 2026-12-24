"""覆盖行内公式顶缘残笔、合法上标及 VLM 局部回退。"""

from types import SimpleNamespace
from unittest.mock import Mock

import threading
import numpy as np
import pytest
from PIL import Image

from mineru.backend.analysis.pdf.inline_recognition import finish_inline_recognition, prepare_inline_recognition
from mineru.model.mfr.pp_formulanet.processors import crop_formula_image
from mineru.model.mfr.pp_formulanet_plus_m_onnx import PPFormulaNetPlusMONNX


def _page_with_overhang(depth: int = 2) -> np.ndarray:
    """模拟上一行两段笔画伸入行内框，框内主体与残笔之间有两行空白。"""
    page = np.full((24, 36, 3), 255, dtype=np.uint8)
    page[2 : 6 + depth, 4:7] = 0
    page[2 : 6 + depth, 21:25] = 0
    page[8 + depth : 20, 8:29] = 0
    return page


@pytest.mark.parametrize("depth", [1, 2])
def test_trim_only_inline_top_edge(depth: int) -> None:
    """只改变送入 MFR 的行内切片，页图和行间公式保持原样。"""
    page = _page_with_overhang(depth)
    original = page.copy()
    bbox = (4, 6, 32, 22)
    np.testing.assert_array_equal(crop_formula_image(page, bbox, "inline_formula"), original[6 + depth : 22, 4:32])
    np.testing.assert_array_equal(crop_formula_image(page, bbox, "display_formula"), original[6:22, 4:32])
    np.testing.assert_array_equal(page, original)


@pytest.mark.parametrize("case", ["page_top", "overline", "superscript", "no_gap", "no_body", "thick"])
def test_preserve_uncertain_inline_edges(case: str) -> None:
    """顶缘证据不足、带独立上标或与主体相接时都保留完整切图。"""
    page = _page_with_overhang()
    top = 6
    if case == "page_top":
        page = page[6:]
        top = 0
    elif case == "overline":
        page[:6] = 255
        page[6:8, 4:30] = 0
    elif case == "superscript":
        page[7, 13:15] = 0
    elif case == "no_gap":
        page[9, 6:10] = 0
    elif case == "no_body":
        page[10:] = 255
    elif case == "thick":
        page[8, 4:7] = 0
    bbox = (4, top, 32, top + 16)
    np.testing.assert_array_equal(crop_formula_image(page, bbox, "inline_formula"), page[top : top + 16, 4:32])


def test_only_mfr_fallback_trims_vlm_crop(monkeypatch: pytest.MonkeyPatch) -> None:
    """VLM 使用原切片，仅失败项经过真实 MFR 裁图入口，回填仍使用原坐标。"""
    page = _page_with_overhang()
    bbox = [4, 6, 32, 22]
    layout = [[{"label": "inline_formula", "bbox": bbox, "score": 0.95}]]
    model = object.__new__(PPFormulaNetPlusMONNX)
    model._draft_lock = threading.Lock()
    infer = Mock(return_value=["r^2"])
    monkeypatch.setattr(model, "_infer_batch", infer)
    with Image.fromarray(page) as image:
        batch = prepare_inline_recognition(layout, [[]], [image])
        try:
            result = finish_inline_recognition(batch, [None], SimpleNamespace(mfr_model=model), [page], page_offset=0)
            np.testing.assert_array_equal(batch.images[0], page[6:22, 4:32])
        finally:
            batch.close()
    np.testing.assert_array_equal(infer.call_args.args[0][0], page[8:22, 4:32])
    assert result[0][0]["bbox"] == [4, 6, 32, 22]
    assert result[0][0]["latex"] == "r^2"
