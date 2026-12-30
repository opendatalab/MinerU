# Copyright (c) Opendatalab. All rights reserved.
"""验证 OCR 相邻块遮罩只影响识别副本中的二维交集。"""

from __future__ import annotations

from copy import deepcopy
from io import BytesIO
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from docvortex.document import image_pagination
from docvortex.document.pdf import PDFDocument
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf import layout, ocr, window
from mineru.backend.analysis.pdf.block_crops import BlockCrop, RecognitionPage, build_overlap_mask_crops


def _tail(upper: str = "text", lower: str = "paragraph_title") -> list[dict[str, Any]]:
    """构造下块只覆盖上块左下角的跨类型末行。"""
    return [{"label": upper, "bbox": [20, 20, 180, 120]}, {"label": lower, "bbox": [30, 100, 80, 130]}]


def _columns() -> list[dict[str, Any]]:
    """宽框比左栏略偏左、偏上，交集外的上下左右像素应完整保留。"""
    return [{"label": "paragraph_title", "bbox": [20, 40, 70, 100]}, {"label": "text", "bbox": [15, 36, 185, 66]}]


def _tail_pixels(height: int = 200, width: int = 200, color: tuple[int, int, int] = (0, 0, 0)) -> np.ndarray:
    """在上下行、左右栏之间留白，裁片内外均有可辨认的笔画。"""
    pixels = np.full((height, width, 3), 255, dtype=np.uint8)
    pixels[80:100, 30:140] = color
    pixels[105:115, 35:75] = color
    pixels[105:115, 90:145] = color
    return pixels


@pytest.mark.parametrize("digit_gap", [False, True])
def test_cross_column_mask_rejects_cut_through_identifier(digit_gap: bool) -> None:
    """发票编号的横笔或相邻数字间的窄缝跨越左栏右沿时，不能只留下后半串数字。"""
    blocks = [{"label": "paragraph_title", "bbox": [20, 30, 127, 155]}, {"label": "text", "bbox": [20, 30, 490, 76]}]
    pixels = np.full((350, 600, 3), 255, dtype=np.uint8)
    pixels[46:51, 35:260] = 0
    if digit_gap:
        pixels[46:51, 124:127] = 255
    before = pixels.copy()
    assert not build_overlap_mask_crops(blocks, pixels, vlm=False)
    np.testing.assert_array_equal(pixels, before)


@pytest.mark.parametrize("vlm", [False, True])
@pytest.mark.parametrize("cut", [244, 371])
def test_pdf_identifier_digit_gaps_are_not_gutters(vlm: bool, cut: int) -> None:
    """200 DPI 下编号中较宽的数字间隙和末尾 78 前的空隙均不能当作栏间距。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(360, 108))
    canvas.setFont("Helvetica", 16)
    canvas.drawString(18, 72, "INV202512345678")
    canvas.save()
    blocks = [{"label": "paragraph_title", "bbox": [20, 50, cut, 200]}, {"label": "text", "bbox": [20, 50, 900, 115]}]
    with PDFDocument(stream.getvalue()) as doc, doc.render_page(0, scale=200 / 72).pil_image as image:
        assert not build_overlap_mask_crops(blocks, np.asarray(image), vlm=vlm)


def test_pdf_tail_mask_preserves_light_gray_amount() -> None:
    """黑色标题与浅灰金额同框时，切边不能擦掉美元符号和逗号的下伸笔画。"""
    stream = BytesIO()
    canvas = Canvas(stream, pagesize=(360, 108))
    canvas.setFont("Helvetica", 16)
    canvas.setFillColorRGB(0.8, 0.8, 0.8)
    canvas.drawString(18, 72, "$12,345.67")
    canvas.setFillGray(0)
    canvas.drawString(18, 53, "Heading")
    canvas.save()
    blocks = [{"label": "text", "bbox": [20, 20, 320, 138]}, {"label": "paragraph_title", "bbox": [30, 99, 235, 174]}]
    with PDFDocument(stream.getvalue()) as doc, doc.render_page(0, scale=200 / 72).pil_image as image:
        pixels = np.asarray(image)
        assert pixels[100:106, 50:75].min() == pixels[100:106, 125:136].min() == 204
        assert not build_overlap_mask_crops(blocks, pixels, vlm=True)


def test_mask_rejects_dark_background() -> None:
    """深底反白文字不能被打上白色遮罩。"""
    assert not build_overlap_mask_crops(_tail(), 255 - _tail_pixels(), vlm=True)


@pytest.mark.parametrize("end", [102, 105])
def test_tail_mask_protects_comma_at_cut(end: int) -> None:
    """金额中的逗号碰到切边时向下收缩，连续两像素内无空隙则放弃遮罩。"""
    pixels = _tail_pixels()
    pixels[99:end, 43:46] = 160
    crops = build_overlap_mask_crops(_tail(), pixels, vlm=True)
    if end == 105:
        assert not crops
    else:
        expected = pixels[20:120, 20:180].copy()
        expected[83:, 10:60] = 255
        np.testing.assert_array_equal(crops[(20, 20, 180, 120)].source, expected)


def test_mask_rejects_low_contrast_crop() -> None:
    """低对比度下即使几何关系满足也不遮罩。"""
    assert not build_overlap_mask_crops(_tail(), _tail_pixels(color=(225, 225, 225)), vlm=True)


@pytest.mark.parametrize("vlm", [False, True])
@pytest.mark.parametrize(
    "upper,lower",
    [
        ("text", "paragraph_title"),
        ("abstract", "text"),
        ("footnote", "figure_title"),
        ("text", "vision_footnote"),
        ("abstract", "footnote"),
    ],
)
def test_tail_masks_only_intersection_and_keeps_descenders(upper: str, lower: str, vlm: bool) -> None:
    """逐像素检查上一行下伸部、右侧正文和行内公式，确保框与页图原样保留。"""
    blocks = _tail(upper, lower) + [{"label": "inline_formula", "bbox": [80, 101, 110, 119]}]
    before = deepcopy(blocks)
    pixels = _tail_pixels()
    original = pixels.copy()
    crops = build_overlap_mask_crops(blocks, pixels, vlm=vlm)
    assert list(crops) == [(20, 20, 180, 120)]
    plan = crops[(20, 20, 180, 120)]
    assert plan.size == (160, 100) and plan.matrix.dtype == np.float64
    np.testing.assert_array_equal(plan.matrix, np.eye(3))
    expected = original[20:120, 20:180].copy()
    expected[81:, 10:60] = 255
    np.testing.assert_array_equal(plan.source, expected)
    assert not np.shares_memory(plan.source, pixels)
    np.testing.assert_array_equal(pixels, original)
    assert blocks == before


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("label", ["text", "paragraph_title"])
@pytest.mark.parametrize("vlm", [False, True])
def test_cross_column_mask_keeps_uncovered_edges(reverse: bool, label: str, vlm: bool) -> None:
    """正逆阅读顺序和同类标题均只遮宽行中的左栏部分。"""
    blocks = _columns()
    blocks[1]["label"] = label
    if reverse:
        blocks.reverse()
    pixels = np.full((200, 200, 3), 255, dtype=np.uint8)
    pixels[43:60, 28:66] = 0
    pixels[43:60, 76:175] = 0
    pixels[36:38, 20:70] = 0
    pixels[43:60, 15:18] = 0
    crops = build_overlap_mask_crops(blocks, pixels, vlm=vlm)
    assert list(crops) == [(15, 36, 185, 66)]
    expected = pixels[36:66, 15:185].copy()
    expected[4:, 5:55] = 255
    np.testing.assert_array_equal(crops[(15, 36, 185, 66)].source, expected)


@pytest.mark.parametrize("formula", ["inline_formula", "display_formula", "formula_number"])
def test_formula_veto_is_local_to_each_mask(formula: str) -> None:
    """同一块可同时遮左右相邻块的交集，公式触及任一遮罩时仅否决该处。"""
    blocks = [
        {"label": "text", "bbox": [20, 20, 80, 100]},
        {"label": "text", "bbox": [20, 25, 180, 75]},
        {"label": "paragraph_title", "bbox": [100, 65, 140, 80]},
    ]
    pixels = np.full((200, 200, 3), 255, dtype=np.uint8)
    pixels[30:70, 25:75] = 0
    pixels[68:75, 105:135] = 0
    expected = pixels[25:75, 20:180].copy()
    expected[:, :60] = 255
    expected[41:, 80:120] = 255
    box = (20, 25, 180, 75)
    np.testing.assert_array_equal(build_overlap_mask_crops(blocks, pixels, vlm=True)[box].source, expected)
    blocks.append({"label": formula, "bbox": [139, 74, 155, 85]})
    expected[41:, 80:120] = pixels[66:75, 100:140]
    np.testing.assert_array_equal(build_overlap_mask_crops(blocks, pixels, vlm=True)[box].source, expected)
    blocks.append({"label": formula, "bbox": [25, 35, 35, 45]})
    assert not build_overlap_mask_crops(blocks, pixels, vlm=True)


def test_mask_preserves_existing_plans_and_rejects_non_unique_or_rotated_blocks() -> None:
    """既有拉平、混排方向、重复裁框及不相邻的块均不能被遮罩替代。"""
    pixels = _tail_pixels()
    a, b = _tail()
    existing = {tuple(a["bbox"]): BlockCrop(np.diag([1.1, 1, 1]), (176, 100))}
    assert not build_overlap_mask_crops([a, b], pixels, vlm=True, existing=existing)
    assert existing[tuple(a["bbox"])].size == (176, 100)
    for blocks in (
        [dict(a, angle=90), b],
        [a, dict(b, angle=270)],
        [a, b, dict(a, label="image")],
        [a, b, dict(b)],
        [a, {"label": "header", "bbox": [0, 0, 20, 10]}, b],
        [b, a],
        _tail("text", "text"),
        _tail("doc_title"),
        _tail("text", "header"),
    ):
        assert not build_overlap_mask_crops(blocks, pixels, vlm=False)


def test_mask_rejects_weak_overlap_and_unrelated_columns() -> None:
    """重叠比例临界、上块被过深侵入、下块越栏或左栏形状不符时保留识别原图。"""
    pixels = _tail_pixels()
    pixels[45:60, 25:60] = 0
    a, b = _tail()
    for bbox in ([30, 105, 80, 135], [30, 80, 80, 130], [15, 100, 80, 130], [16, 100, 30, 130], [30, 100, 80, 119]):
        assert not build_overlap_mask_crops([a, dict(b, bbox=bbox)], pixels, vlm=True)
    left, wide = _columns()
    for bbox in (
        [15, 36, 110, 66],
        [15, 36, 185, 86],
        [11, 36, 185, 66],
        [15, 33, 185, 66],
        [35, 40, 185, 70],
        [15, 40, 115, 70],
        [70, 40, 185, 70],
    ):
        assert not build_overlap_mask_crops([left, dict(wide, bbox=bbox)], pixels, vlm=True)
    assert not build_overlap_mask_crops([dict(left, label="figure_title"), wide], pixels, vlm=True)


def test_basic_ocr_mask_preserves_padding_formula_and_projected_coordinates() -> None:
    """真实 Basic 检测裁片保留补白、BGR 顺序与独立公式遮罩，行框回投仍使用页面坐标。"""
    pixels = _tail_pixels(color=(7, 43, 91))
    blocks = _tail()
    crops = build_overlap_mask_crops(blocks, pixels, vlm=False)
    with Image.fromarray(pixels) as page:
        model = layout._build_vl_style_layout_blocks([blocks], [page])
    before = deepcopy(model)
    results, (crop,) = ocr._collect_ocr_det_crops(
        [pixels], model, [[{"bbox": [120, 100, 140, 110]}]], {"text"}, need_rec_img=True, block_crops=[crops]
    )
    assert crop.bgr_image.shape == (200, 260, 3)
    assert np.all(crop.bgr_image[:50] == 255) and np.all(crop.bgr_image[:, -50:] == 255)
    assert np.all(crop.bgr_image[131:150, 60:110] == 255)
    assert np.all(crop.bgr_image[130:140, 150:170] == 255)
    assert crop.adjusted_mfdetrec_res == [{"bbox": [150, 130, 170, 140]}]
    assert tuple(crop.bgr_image[129, 60]) == (91, 43, 7)
    np.testing.assert_array_equal(crop.inverse, np.eye(3))
    ocr._append_ocr_det_result(crop, [[[60, 60], [120, 60], [120, 80], [60, 80]]], True)
    assert tuple(results[0][0]["bbox"]) == (30, 30, 90, 50)
    assert model == before


@pytest.mark.parametrize("vlm", [False, True])
def test_mask_key_matches_actual_rounding_on_odd_page(vlm: bool) -> None:
    """在三位小数产生亚像素偏差时，由实际消费者验证 Basic 截断和 VLM 取整。"""
    pixels = _tail_pixels(1301, 1503)
    blocks = _tail()
    crops = build_overlap_mask_crops(blocks, pixels, vlm=vlm)
    with Image.fromarray(pixels) as page:
        model = layout._build_vl_style_layout_blocks([blocks], [page])
        if vlm:
            view = RecognitionPage(page, crops)
            a, b = [tuple(v * n for v, n in zip(block["bbox"], page.size * 2, strict=True)) for block in model[0]]
            with view.crop(a) as masked, view.crop(b) as original:
                assert masked.getpixel((20, 90)) == (255, 255, 255)
                assert masked.getpixel((100, 90)) == original.getpixel((10, 10)) == (0, 0, 0)
        else:
            _, (crop,) = ocr._collect_ocr_det_crops([pixels], model, [[]], {"text"}, need_rec_img=True, block_crops=[crops])
            assert crop.inverse is not None and np.all(crop.bgr_image[140, 70] == 255)


@pytest.mark.parametrize(
    "effort,mode,expected",
    [
        ("medium", "ocr", [0, 1]),
        ("high", "ocr", [0, 1]),
        ("xhigh", "ocr", [1]),
        ("flash", "ocr", []),
        ("medium", "txt", []),
        ("high", "txt", []),
    ],
)
def test_window_routes_masks_only_to_local_ocr(
    monkeypatch: pytest.MonkeyPatch, effort: str, mode: str, expected: list[int]
) -> None:
    """非零窗口起点下仅 Advanced 联合矫正页使用本地遮罩，TXT 和 Flash 保持原路径。"""
    items = [{"img_pil": Image.fromarray(_tail_pixels()), "scale": 1} for _ in range(2)]
    monkeypatch.setattr(window, "load_images_from_pdf_bytes_range", Mock(return_value=items))
    monkeypatch.setattr(window, "_predict_window_layout_and_rectify", Mock(return_value=[_tail(), _tail()]))
    state = window._prepare_pdf_window(
        b"",
        [None] * 4,
        window._ProcessingWindow(1, 2, 2, 3),
        page_count=4,
        effort=effort,
        parse_mode=mode,
        hybrid_model=SimpleNamespace(layout_model=None),
        rectified_pages={3: SimpleNamespace(joint=True)},
    )
    try:
        assert [i for i, item in enumerate(items) if "block_crops" in item] == expected
        if effort == "medium":
            assert bool(window._ocr_crop_options(items)) == bool(expected)
        if effort in {"high", "xhigh"}:
            for indices, local, options in window._inference_batches(state, effort, mode, False):
                for i, page in zip(indices, options["images"], strict=True):
                    assert isinstance(page, RecognitionPage) == (i in expected)
                    if i in expected:
                        assert local
                        with page.crop((20, 20, 180, 120)) as crop:
                            assert crop.getpixel((20, 90)) == (255, 255, 255)
    finally:
        state.close()


@pytest.mark.parametrize("another_text", [True, False])
def test_standard_wide_page_uses_masked_text_and_upgrades_other_crops(
    monkeypatch: pytest.MonkeyPatch, another_text: bool
) -> None:
    """宽幅图批次只给未遮罩正文升级分辨率，全部命中时正常回退到带遮罩的页面识别。"""
    items = [{"img_pil": Image.fromarray(_tail_pixels(250, 600, (0, 0, 128))), "scale": 1}]
    blocks = _tail()
    if another_text:
        blocks.append({"label": "text", "bbox": [300, 50, 480, 90]})
    monkeypatch.setattr(image_pagination, "read_single_image_rgb", Mock(return_value=Image.new("RGB", (1200, 500), "red")))
    monkeypatch.setattr(window, "load_images_from_pdf_bytes_range", Mock(return_value=items))
    monkeypatch.setattr(window, "_predict_window_layout_and_rectify", Mock(return_value=[blocks]))
    state = window._prepare_pdf_window(
        b"",
        [None],
        window._ProcessingWindow(0, 1, 0, 0),
        page_count=1,
        effort="high",
        parse_mode="ocr",
        hybrid_model=SimpleNamespace(layout_model=None),
    )
    try:
        if another_text:
            assert state.wide_text is not None
            masked, upgraded = state.wide_text.images
            assert masked.size == (160, 100) and masked.getpixel((20, 90)) == (255, 255, 255)
            assert masked.getpixel((100, 90)) == (0, 0, 128)
            assert upgraded.size == (360, 80) and upgraded.getpixel((1, 1)) == (255, 0, 0)
        else:
            assert state.wide_text is None
        for _, _, options in window._inference_batches(state, "high", "ocr", False):
            with options["images"][0].crop((20, 20, 180, 120)) as crop:
                assert crop.getpixel((20, 90)) == (255, 255, 255)
    finally:
        state.close()


def test_two_column_masks_count_shared_pixels_once() -> None:
    """宽框夹在两个左栏块之间时，重复遮挡的左半区不能被误算为整行。"""
    blocks = [
        {"label": "paragraph_title", "bbox": [20, 36, 100, 96]},
        {"label": "text", "bbox": [20, 40, 180, 80]},
        {"label": "text", "bbox": [20, 35, 95, 100]},
    ]
    pixels = np.full((200, 200, 3), 255, dtype=np.uint8)
    pixels[45:75, 30:90] = 0
    pixels[45:75, 105:175] = 0
    pixels[55:65] = 255  # 两行之间留白，保持白底占多数且笔画总高度不变。
    crops = build_overlap_mask_crops(blocks, pixels, vlm=True)
    patch = crops[(20, 40, 180, 80)].source
    assert np.all(patch[:, :80] == 255)
    np.testing.assert_array_equal(patch[:, 80:], pixels[40:80, 100:180])


def test_wide_text_budget_uses_rectified_size(monkeypatch: pytest.MonkeyPatch) -> None:
    """混用矫正裁片和高分辨率原图时，资源预算按实际识别尺寸计算。"""
    from mineru.backend.analysis.pdf import wide_text

    blocks = [{"type": "text", "bbox": [0.1, 0.1, 0.3, 0.3]}, {"type": "text", "bbox": [0.5, 0.1, 0.7, 0.3]}]
    crops = {(60, 25, 180, 75): BlockCrop(np.diag([2.0, 2.0, 1.0]), (240, 100))}
    monkeypatch.setattr(image_pagination, "read_single_image_rgb", Mock(return_value=Image.new("RGB", (1200, 500))))
    monkeypatch.setattr(wide_text, "_MAX_BATCH_PIXELS", 40_000)
    with Image.new("RGB", (600, 250)) as page:
        assert wide_text.prepare_wide_text(b"", page, blocks, crops=crops) is None
