"""检查行间公式灰点提亮和原图保留条件。"""

import numpy as np
import pytest
from PIL import Image

from mineru.model.mfr.pp_formulanet.processors import UniMERNetImgDecode, crop_formula_image


def _speckled_page() -> np.ndarray:
    """在 80 × 40 的白底框内放置深色横线和刚好占 0.25% 的八个灰点。"""
    page = np.full((48, 96, 3), 255, dtype=np.uint8)
    page[12, 16:48:4] = 180
    page[24:26, 24:64] = 30
    return page


def test_brighten_display_formula_before_margin_crop() -> None:
    """提亮后灰点不再撑大边界，行内公式、原页和检测框范围不受影响。"""
    page = _speckled_page()
    original = page.copy()
    page.flags.writeable = False
    bbox = (8, 4, 88, 44)
    crop = crop_formula_image(page, bbox, "display_formula")
    assert crop.shape == (40, 80, 3)
    assert np.all(crop[8, 8:40:4] == 255)
    assert np.all(crop[20:22, 16:56] == 42)
    decoder = UniMERNetImgDecode((384, 384))
    assert decoder.crop_margin(Image.fromarray(crop)).size == (40, 2)
    np.testing.assert_array_equal(crop_formula_image(page, bbox, "inline_formula"), original[4:44, 8:88])
    np.testing.assert_array_equal(page, original)


@pytest.mark.parametrize("case", ["clean", "sparse", "connected", "faint", "shaded", "punctuation"])
def test_preserve_uncertain_display_formula(case: str) -> None:
    """干净、稀疏、连笔、浅字、底色偏暗或含深色标点时保留原切片。"""
    page = _speckled_page()
    right = 88
    if case == "clean":
        page[12] = 255
    elif case == "sparse":
        right += 1
    elif case == "connected":
        page[13, 17] = 180
    elif case == "faint":
        page[24:26, 24:64] = 96
    elif case == "shaded":
        page[page == 255] = 240
    elif case == "punctuation":
        page[12, 16] = 0

    crop = crop_formula_image(page, (8, 4, right, 44), "display_formula")
    assert np.shares_memory(crop, page)
    np.testing.assert_array_equal(crop, page[4:44, 8:right])
