"""整页与块使用不同方向时的裁图、可信度保护和输出坐标。"""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from docvortex.geometry import normalize_to_int_bbox
from docvortex.image import perspective_matrix
from PIL import Image, ImageDraw

from mineru.backend.analysis.pdf import block_crops, ocr, rectify, window
from mineru.model.layout.pp_doclayout_v4_base import PP_DOCLAYOUT_V4_LABEL_TO_ID as IDS
from mineru.model.layout.pp_doclayout_v4_base import PPDocLayoutV4PostProcessor

__all__: list[str] = []


def _prediction(label: str, quads: np.ndarray) -> dict[str, np.ndarray]:
    """只构造 V4 输出，不预设选择器的决定。"""
    return {
        "labels": np.full(len(quads), IDS[label]),
        "boxes": np.column_stack((quads.min(axis=1), quads.max(axis=1))),
        "quads": quads,
        "scores": np.full(len(quads), 0.95),
        "order_seq": np.arange(len(quads)),
    }


@pytest.mark.parametrize(
    "roll,slope,count,expected,allowed",
    [
        (1.0, -1.0, 2, 1.0, True),
        (1.8, -0.9, 2, 0.9, True),
        (1.0, 1.0, 2, 0, True),
        (0.7, -0.7, 2, 0, True),
        (1.0, -1.0, 1, 0, True),
        (1.0, 0, 2, 0, False),
        (3.0, 0, 2, 0, False),
    ],
)
def test_page_evidence(roll: float, slope: float, count: int, expected: float, allowed: bool) -> None:
    """验证长边收益、弱半矫正、单块不代表整页和既有端正保护。"""
    dy = math.tan(math.radians(slope)) * 320
    quads = np.array([[[40, y], [360, y + dy], [360, y + dy + 10], [40, y + 10]] for y in (60, 300)])[:count]
    pixels = np.full((400, 400, 3), 255, np.uint8)
    with Image.fromarray(pixels) as im:
        page, local = rectify.rectify_layout_page(im, pixels, 1, (roll, 1, 0, 0, 0), quads, np.full(count, IDS["text"]))
        assert local is allowed
        if not expected:
            assert page is None
        else:
            assert page is not None
            assert math.degrees(math.atan2(page.matrix[1, 0], page.matrix[0, 0])) == pytest.approx(expected)
            page.image_pil.close()
        assert rectify.rectify_layout_page(im, pixels, 1, (roll, 0.85, 0, 0, 0), quads, np.zeros(count)) == (None, False)


@pytest.mark.parametrize("label", ["number", "header", "text", "paragraph_title"])
@pytest.mark.parametrize("quarter", [0, 1])
def test_opposite_ink_preserves_original_crop(label: str, quarter: int) -> None:
    """小块四角与墨迹方向相反，回取原图时仍保留页面可信的直角旋转。"""
    upright = np.full((400, 400, 3), 255, np.uint8)
    for x in range(90, 170):
        if (x - 90) % 30 < 20:
            y = 153 + round((x - 90) * 0.1)
            upright[y : y + 24, x] = (15, 18, 26)
    q = np.array([[[80, 140], [180, 136], [180, 196], [80, 200]]], dtype=float)
    pixels = np.rot90(upright, quarter).copy()
    q, _ = rectify.transform_points_projective(q, rectify.quarter_turn_matrix(upright.shape, quarter))
    raw = _prediction(label, q)
    with Image.fromarray(pixels) as im:
        page, ok = rectify.rectify_layout_page(im, pixels, 1, (90 * quarter + 5, 1, 0, 0, 0), q, raw["labels"])
        assert page is not None and ok
        projected = rectify.project_raw_layout_prediction(raw, page.matrix)
        box = normalize_to_int_bbox(projected["boxes"][0])
        blocks = [{"label": label, "bbox": box}]
        crops = block_crops.build_block_crops(blocks, projected, pixels, page, vlm=True)
        assert len(crops) == 1
        ((key, plan),) = crops.items()
        assert plan.source is not None and not np.shares_memory(plan.source, pixels)
        np.testing.assert_array_equal(plan.source, upright[136:200, 80:180])
        # 从实际输入的局部原点回到最终页，再从页面逆映射回正向原图。
        corners = np.array([[0, 0], list(plan.size)])
        local, valid = rectify.transform_points_projective(corners, np.linalg.inv(plan.matrix))
        assert valid.all()
        restored, _ = rectify.transform_points_projective(
            local + key[:2], rectify.quarter_turn_matrix(pixels.shape, -quarter) @ np.linalg.inv(page.matrix)
        )
        np.testing.assert_allclose(restored, corners + [80, 136], atol=1e-6)
        view = block_crops.RecognitionPage(page.image_pil, crops)
        with view.crop(key) as cut:
            np.testing.assert_array_equal(cut, plan.source)
        with view.crop((10, 12, 40, 70)) as other:
            np.testing.assert_array_equal(other, page.np_image[12:70, 10:40])
        page.image_pil.close()


def _sloped_crop(label: str) -> tuple[np.ndarray, dict, list[dict]]:
    """在非方形画布上生成两行向右下偏斜的短笔画。"""
    pixels = np.full((200, 500, 3), 255, np.uint8)
    for x in range(40, 430):
        if x % 12 < 6:
            y = 30 + round((x - 24) * 20 / 432)
            pixels[y : y + 10, x] = pixels[y + 20 : y + 30, x] = 0
    quads = np.array([[[24, 20], [456, 40], [456, 92], [24, 72]]], dtype=float)
    return pixels, _prediction(label, quads), [{"label": label, "bbox": [24, 20, 456, 92]}]


@pytest.mark.parametrize("quarter", [0, 1])
@pytest.mark.parametrize("level", [False, True])
def test_choose_between_original_and_single_warp(quarter: int, level: bool) -> None:
    """在相同四角下，原字行水平时回取，否则应能从原图一次采样并保留最终页逆映射。"""
    upright, raw, _ = _sloped_crop("text")
    if level:
        upright[:] = 255
        for x in range(40, 430):
            if x % 12 < 6:
                upright[44:54, x] = upright[60:70, x] = 0
    pixels = np.rot90(upright, quarter).copy()
    shear = np.array([[1.0, 0, 0], [0.08, 1.0, 0], [0, 0, 1.0]])
    matrix = shear @ rectify.quarter_turn_matrix(pixels.shape, -quarter)
    correction = rectify.PageCorrection(matrix, (-quarter) % 4)
    with Image.fromarray(pixels) as im:
        page = rectify._render_page(im, pixels, 1, correction, (matrix, (500, 240), 1.0))
    assert page is not None
    with page.image_pil:
        projected = rectify.project_raw_layout_prediction(raw, shear)
        box = normalize_to_int_bbox(projected["boxes"][0])
        plans = block_crops.build_block_crops([{"label": "text", "bbox": box}], projected, pixels, page, vlm=True)
        ((key, plan),) = plans.items()
        original = upright[20:92, 24:456]
        assert plan.source is not None and not np.shares_memory(plan.source, pixels)
        if level:
            np.testing.assert_array_equal(plan.source, original)
            return

        # 独立计算原图到识别图的单次采样。若先从矫正页再采样，笔画边缘会出现二次插值。
        w, h = plan.size
        target = np.array([[6, 6], [w - 6, 6], [w - 6, h - 6], [6, h - 6]], dtype=np.float32)
        local = raw["quads"][0] - [24, 20]
        direct = block_crops.BlockCrop(perspective_matrix(local.astype(np.float32), target), plan.size)
        actual = block_crops.RecognitionPage(page.image_pil, plans)
        with actual.crop(key) as image:
            np.testing.assert_allclose(np.asarray(image), direct.render(original), atol=1)
        restored, valid = rectify.transform_points_projective(target, np.linalg.inv(plan.matrix))
        assert valid.all()
        np.testing.assert_allclose(restored + key[:2], projected["quads"][0], atol=1e-4)


def test_uncertain_flattening_preserves_proven_original(monkeypatch: pytest.MonkeyPatch) -> None:
    """已可靠回取时，切口触及笔画或墨迹测角失败都不应把原图替换掉。"""
    pixels, raw, _ = _sloped_crop("text")
    original = pixels[20:92, 24:456].copy()
    current = block_crops.BlockCrop(np.eye(3), (432, 72), original)
    q = raw["quads"][0] - [24, 20]
    assert block_crops._choose_crop(original, q, False, current) is not current
    with monkeypatch.context() as guard:
        guard.setattr(block_crops, "_clean_edges", lambda *args: False)
        assert block_crops._choose_crop(original, q, False, current) is current
    monkeypatch.setattr(block_crops, "_ink_profile", lambda *args: None)
    assert block_crops._choose_crop(original, q, False, current) is current


def test_conflicting_quad_does_not_tilt_level_text() -> None:
    """布局四角倾斜但真实字行已水平时，墨迹方向和集中度均退步就保留矩形。"""
    pixels, raw, blocks = _sloped_crop("text")
    pixels[:] = 255
    pixels[45:51, 50:420] = pixels[61:67, 50:420] = 0
    assert not block_crops.build_block_crops(blocks, raw, pixels, None, vlm=True)


@pytest.mark.parametrize("drop,expect", [(11.99, False), (12.0, True)])
def test_local_drop_only_gates_flattening(drop: float, expect: bool) -> None:
    """只在落差达到 12 像素时尝试拉平，邻行贴边导致测角不可用时仍检查拉平后的切口。"""
    pixels = np.full((200, 500, 3), 255, np.uint8)
    for x in range(40, 430):
        y = 40 + round((x - 24) * drop / 432)
        pixels[y : y + 10, x] = 0
    pixels[20, 400:415] = 0
    quad = np.array([[[24, 20], [456, 20 + drop], [456, 72 + drop], [24, 72]]])
    raw = _prediction("text", quad)
    blocks = [{"label": "text", "bbox": normalize_to_int_bbox(raw["boxes"][0])}]
    assert block_crops._ink_profile(pixels[20:84, 24:456]) is None
    assert bool(block_crops.build_block_crops(blocks, raw, pixels, None, vlm=True)) is expect


@pytest.mark.parametrize("label", ["text", "display_formula", "table", "image", "vertical_text", "inline_formula"])
def test_flatten_compatible_blocks(label: str) -> None:
    """只有适合独立识别的元素可拉平；后处理改变边界、重复、空白一律保持原样。"""
    pixels, raw, blocks = _sloped_crop(label)
    plans = block_crops.build_block_crops(blocks, raw, pixels, None, vlm=True)
    if label not in ("text", "display_formula"):
        assert not plans
        return
    plan = plans[(24, 20, 456, 92)]
    assert plan.source is None and plan.size == (444, 64)
    assert not block_crops.build_block_crops(blocks * 2, raw, pixels, None, vlm=True)
    twice = _prediction(label, np.repeat(raw["quads"], 2, axis=0))
    assert not block_crops.build_block_crops(blocks, twice, pixels, None, vlm=True)
    assert not block_crops.build_block_crops(blocks, raw, np.full_like(pixels, 255), None, vlm=True)
    blocks[0]["bbox"][0] += 2
    assert not block_crops.build_block_crops(blocks, raw, pixels, None, vlm=True)


def test_edge_and_ink_guard() -> None:
    """左右切到整列文字时触发四边保护，空白、贴边和低对比度不能提供方向证据。"""
    gray = np.full((80, 160), 255, np.uint8)
    gray[20:40, 20:80] = 0
    assert block_crops._clean_edges(gray, True)
    gray[10:70, :3] = 0
    assert not block_crops._clean_edges(gray, True)
    assert block_crops._ink_profile(gray) is None
    assert block_crops._ink_profile(gray // 8 + 200) is None


def test_baseline_wins_over_asymmetric_ink() -> None:
    """上下标使外包络偏斜时，不把已经水平的主行折回原图。"""
    level = np.full((100, 200), 255, np.uint8)
    level[57:62, 30:185] = level[31:36, 150:181] = level[69:73, 30:50] = 0
    tilted = np.empty_like(level)
    for x in range(200):
        tilted[:, x] = np.roll(level[:, x], round((x - 100) * math.tan(math.radians(5))))
    before, after = block_crops._ink_profile(tilted), block_crops._ink_profile(level)
    assert before and after and abs(before[0][0]) + 2 < abs(after[0][0])
    assert not block_crops._prefer_source(tilted, level, -5)


@pytest.mark.parametrize("effort,expected", [("medium", True), ("high", True), ("xhigh", False)])
def test_local_without_page_transform(monkeypatch: pytest.MonkeyPatch, effort: str, expected: bool) -> None:
    """整页保持原图时只给本地版面启用局部裁片，且不写入页级映射。"""
    pixels, raw, blocks = _sloped_crop("text")
    prediction = SimpleNamespace(boxes=blocks, raw_prediction=raw, warp_params=(0, 1, 0, 0, 0))
    model = type("Layout", (), {"batch_predict_with_geometry": Mock(return_value=[prediction])})()
    monkeypatch.setattr(window, "get_config", lambda: SimpleNamespace(model=SimpleNamespace(page_rectification=True)))
    with Image.fromarray(pixels) as image:
        items = [{"img_pil": image, "scale": 1.0}]
        mapping = {}
        result = window._predict_window_layout_and_rectify(
            model,
            items,
            [image],
            [pixels],
            window=window._ProcessingWindow(1, 1, 0, 1),
            parse_mode="ocr",
            rectified_pages=mapping,
            effort=effort,
        )
        assert result == [blocks] and not mapping
        assert ("block_crops" in items[0]) is expected
        if effort == "high":
            state = SimpleNamespace(
                images_list=items, images_pil_list=[image], high_vlm_blocks=result, retained_local_blocks=[[]]
            )
            batches = window._inference_batches(state, effort, "ocr", False)
            _, _, options = next(batches)
            with options["images"][0].crop((24, 20, 456, 92)) as patch:
                assert patch.size == (444, 64)
            batches.close()
            np.testing.assert_array_equal(image, pixels)
        window._close_images(items)
        assert "block_crops" not in items[0]


def test_ocr_boxes_mask_and_rec_crop() -> None:
    """公式遮罩同步前移，识别仍用拉平图，最终行框只做一次逆映射。"""
    pixels = np.zeros((100, 200, 3), np.uint8)
    matrix = np.array([[1.0, 0.0, 6.0], [0.0, 1.0, 6.0], [0.0, 0.0, 1.0]])
    plan = block_crops.BlockCrop(matrix, (112, 72))
    result, crops = ocr._collect_ocr_det_crops(
        [pixels],
        [[{"type": "text", "bbox": [0.25, 0.2, 0.75, 0.8]}]],
        [[{"bbox": [60, 30, 80, 45]}]],
        {"text"},
        need_rec_img=True,
        block_crops=[{(50, 20, 150, 80): plan}],
    )
    (crop,) = crops
    assert crop.bgr_image.shape == (172, 212, 3)
    assert crop.adjusted_mfdetrec_res == [{"bbox": [66, 66, 86, 81]}]
    assert np.all(crop.bgr_image[67:80, 67:85] == 255)
    ocr._append_ocr_det_result(crop, [[[96, 66], [136, 66], [136, 86], [96, 86]]], True)
    (row,) = result[0]
    assert list(row["bbox"]) == [90, 30, 130, 50]
    assert row["np_img"].max() == 0


def test_original_rgb_crop_with_ocr_mask() -> None:
    """回取不同分辨率的原图时，先换成 BGR，再在原裁片内遮罩并回写行框。"""
    original = np.full((120, 200, 3), (24, 42, 63), np.uint8)
    plan = block_crops.BlockCrop(np.diag([2.0, 2.0, 1.0]), (200, 120), original)
    results, crops = ocr._collect_ocr_det_crops(
        [np.zeros((100, 200, 3), np.uint8)],
        [[{"type": "text", "bbox": [0.25, 0.2, 0.75, 0.8]}]],
        [[{"bbox": [60, 30, 80, 45]}]],
        {"text"},
        need_rec_img=True,
        block_crops=[{(50, 20, 150, 80): plan}],
    )
    (crop,) = crops
    assert crop.adjusted_mfdetrec_res == [{"bbox": [70, 70, 110, 100]}]
    assert crop.bgr_image[75, 75].tolist() == [255, 255, 255]
    assert original[25, 25].tolist() == [24, 42, 63]
    ocr._append_ocr_det_result(crop, [[[130, 70], [210, 70], [210, 110], [130, 110]]], True)
    (row,) = results[0]
    assert list(row["bbox"]) == [90, 30, 130, 50]
    assert row["np_img"][0, 0].tolist() == [63, 42, 24]


def test_formula_pixels_not_in_result() -> None:
    """独立公式替换图不写回结果，行内公式仍走本来的识别路径。"""
    from mineru.model.mfr.pp_formulanet_plus_m_onnx import PPFormulaNetPlusMONNX

    pixels, raw, blocks = _sloped_crop("display_formula")
    plans = block_crops.build_block_crops(blocks, raw, pixels, None, vlm=False)
    items = [dict(blocks[0]), {"label": "inline_formula", "bbox": [0, 0, 25, 20]}]
    inputs = block_crops.prepare_formula_crops(items, pixels, plans)
    assert all("_recognition_crop" not in item for item in items)
    assert inputs[1] is items[1]
    model = object.__new__(PPFormulaNetPlusMONNX)
    model._infer_batch = Mock(return_value=["x=2", "y"])
    (result,) = model._predict_images([inputs], [pixels], 2, True)
    assert model._infer_batch.call_args.args[0][0].shape == (64, 444, 3)
    assert result == [dict(blocks[0], latex="x=2"), dict(items[1], latex="y")]


def _number_page(skew: int = 0) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """在非方形原页上放置横向页码，轻微倾斜的四角仍与正框共用外接矩形。"""
    pixels = np.full((200, 400, 3), 255, np.uint8)
    for x in (48, 68, 88):
        pixels[56:74, x : x + 10] = (x, 21, 37)
    quad = np.array([[[40, 50 + skew], [120, 50], [120, 80 - skew], [40, 80]]], dtype=float)
    return pixels, _prediction("number", quad)


@pytest.mark.parametrize("roll,k,skew", [(-90, 1, 0), (90, 3, 0), (93, 3, 4)])
def test_mixed_number_raw_projection(roll: int, k: int, skew: int) -> None:
    """直角和联合矫正均直接回取未插值原图，局部映射与整页投影互逆。"""
    pixels, raw = _number_page(skew)
    with Image.fromarray(pixels) as image:
        page, _ = rectify.rectify_layout_page(image, pixels, 1, (roll, 1, 0, 0, 0), raw["quads"], raw["labels"])
    assert page is not None
    with page.image_pil:
        assert page.correction.rot90_k == k
        assert (page.correction.homography is not None) == bool(skew)
        projected = rectify.project_raw_layout_prediction(raw, page.matrix)
        blocks = [{"label": "number", "bbox": normalize_to_int_bbox(projected["boxes"][0])}]
        (candidate,) = block_crops.collect_mixed_orientation_candidates(blocks, projected, pixels, page, vlm=True)
        x, y, r, d = candidate.box
        plan = candidate.plan
        assert plan.size == (80, 30) and plan.source is not None
        np.testing.assert_array_equal(plan.source, pixels[50:80, 40:120])
        np.testing.assert_array_equal(candidate.current, page.np_image[y:d, x:r])
        assert not np.shares_memory(plan.source, pixels) and not np.shares_memory(candidate.current, page.np_image)
        local = projected["quads"][0] - (x, y)
        source, valid = rectify.transform_points_projective(local, plan.matrix)
        assert valid.all()
        np.testing.assert_allclose(source, raw["quads"][0] - (40, 50), atol=1e-6)
        restored, valid = rectify.transform_points_projective(source, np.linalg.inv(plan.matrix))
        assert valid.all()
        np.testing.assert_allclose(restored, local, atol=1e-6)


def test_mixed_number_requires_unique_unclaimed_portrait() -> None:
    """已有裁片、方向标注、重复匹配、其他标签和随正文回正的横排页码均不参与。"""
    pixels, raw = _number_page()
    with Image.fromarray(pixels) as image:
        page = rectify.rectify_page_image(image, pixels, 1, rectify.PageCorrection(rot90_k=3))
    assert page is not None
    with page.image_pil:
        collect = block_crops.collect_mixed_orientation_candidates
        projected = rectify.project_raw_layout_prediction(raw, page.matrix)
        box = (120, 40, 150, 120)
        blocks = [{"label": "number", "bbox": box}]
        (candidate,) = collect(blocks, projected, pixels, page, vlm=False)
        assert not collect(blocks, projected, pixels, page, vlm=False, existing={box: candidate.plan})
        assert not collect(blocks * 2, projected, pixels, page, vlm=False)
        assert not collect([dict(blocks[0], angle=90)], projected, pixels, page, vlm=False)
        twice = _prediction("number", np.repeat(projected["quads"], 2, axis=0))
        assert not collect(blocks, twice, pixels, page, vlm=False)
        other = _prediction("text", projected["quads"])
        assert not collect([dict(blocks[0], label="text")], other, pixels, page, vlm=False)
        horizontal = [{"label": "number", "bbox": (40, 50, 120, 80)}]
        assert not collect(horizontal, raw, pixels, page, vlm=False)
        assert not collect(horizontal, raw, pixels, None, vlm=False)


@pytest.mark.parametrize(
    "current,original,accepted",
    [
        (("8", 0.55), ("089", 1.0), True),
        (("8", 0.90), ("089", 1.0), False),
        (("8", 0.83), ("089", 0.94), False),
        (("8", 0.55), ("  ", 1.0), False),
        (("8", 0.55), ("089", 0.89), False),
        (("8", 0.75), ("089", 0.90), True),
        (("", 1.0), ("089", 0.90), True),
        (("8", float("nan")), ("089", 0.90), True),
        (("8", 0.55), ("089", float("inf")), False),
    ],
)
def test_mixed_orientation_scores(current: tuple[str, float], original: tuple[str, float], accepted: bool) -> None:
    """原图应同时满足可信度和优势阈值，空文本与非有限分数清零。"""
    pixels = np.zeros((8, 16, 3), np.uint8)
    plan = block_crops.BlockCrop(np.eye(3), (16, 8), pixels)
    candidate = block_crops.MixedOrientationCandidate(2, (1, 2, 9, 18), np.rot90(pixels), plan)
    selected = block_crops.select_mixed_orientation_crops([candidate], [current, original])
    assert selected == ({2: {candidate.box: plan}} if accepted else {})


def test_mixed_orientation_missing_results_clear_candidates() -> None:
    """识别结果数量不符时拒绝错位回填并释放候选。"""
    pixels = np.zeros((8, 16, 3), np.uint8)
    plan = block_crops.BlockCrop(np.eye(3), (16, 8), pixels)
    candidates = [block_crops.MixedOrientationCandidate(0, (1, 2, 9, 18), np.rot90(pixels), plan)]
    items = [{}]
    context = SimpleNamespace(ocr_model=SimpleNamespace(ocr=Mock(return_value=[])))
    with pytest.raises(ValueError, match="two OCR recognition results"):
        window._apply_mixed_orientation_block_crops(candidates, items, context)
    assert not candidates and items == [{}]


def test_sideways_glyph_veto() -> None:
    """只拒绝整组横卧的数字，正向页码、两侧短横线和粘连成单块的数字均保留。"""
    for text in ("0\n8\n9", "089", "- 5 -"):
        with Image.new("RGB", (110, 160), "white") as image:
            ImageDraw.Draw(image).text((5, 0), text, fill="black", font_size=44)
            pixels = np.asarray(image)
        if "\n" in text:
            sideways = np.rot90(pixels).copy()
            sideways[1:3, 1:3] = 0
            assert block_crops._has_only_sideways_glyphs(sideways)
        else:
            assert not block_crops._has_only_sideways_glyphs(pixels)
    fused, _ = _number_page()
    fused[62:66, 48:98] = 0
    assert not block_crops._has_only_sideways_glyphs(fused[50:80, 40:120].copy())


@pytest.mark.parametrize("k,expected", [(1, [54, 300, 74, 350]), (3, [126, 50, 146, 100])])
def test_mixed_number_ocr_back_projection(k: int, expected: list[int]) -> None:
    """Basic 在原裁片中检测，顺逆时针回投后均保留准确的竖长页码框。"""
    pixels, raw = _number_page()
    with Image.fromarray(pixels) as image:
        page = rectify.rectify_page_image(image, pixels, 1, rectify.PageCorrection(rot90_k=k))
    assert page is not None
    with page.image_pil:
        projected = rectify.project_raw_layout_prediction(raw, page.matrix)
        blocks = [{"label": "number", "bbox": normalize_to_int_bbox(projected["boxes"][0])}]
        (candidate,) = block_crops.collect_mixed_orientation_candidates(blocks, projected, pixels, page, vlm=False)
        results, crops = ocr._collect_ocr_det_crops(
            [page.np_image],
            window._build_vl_style_layout_blocks([blocks], [page.image_pil]),
            [[]],
            {"page_number"},
            need_rec_img=True,
            block_crops=[{candidate.box: candidate.plan}],
        )
        (crop,) = crops
        np.testing.assert_array_equal(crop.bgr_image[50:-50, 50:-50], pixels[50:80, 40:120, ::-1])
        ocr._append_ocr_det_result(crop, [[[60, 54], [110, 54], [110, 74], [60, 74]]], True)
        (row,) = results[0]
        assert list(row["bbox"]) == expected
        assert row["np_img"].shape[:2] == (20, 50)


def _number_layout(rolls: list[int]) -> PPDocLayoutV4PostProcessor:
    """模拟逐页几何预测，投影后仍走真实的 V4 版面后处理。"""
    pages = []
    for roll in rolls:
        _, raw = _number_page(skew=4 if roll == 93 else 0)
        pages.append(SimpleNamespace(boxes=[], raw_prediction=raw, warp_params=(roll, 1, 0, 0, 0)))
    return type(
        "NumberLayout",
        (PPDocLayoutV4PostProcessor,),
        {"use_paddlex_filter_boxes": True, "batch_predict_with_geometry": Mock(return_value=pages)},
    )()


def test_rejected_homography_still_collects_number(monkeypatch: pytest.MonkeyPatch) -> None:
    """端正版面拒绝联合变换后仍收集直角页码，不重新启用小角度拉平。"""
    pixels, _ = _number_page()
    image = Image.fromarray(pixels)
    items = [{"img_pil": image, "scale": 1.0}]
    monkeypatch.setattr(window, "get_config", lambda: SimpleNamespace(model=SimpleNamespace(page_rectification=True)))
    build = Mock(wraps=block_crops.build_block_crops)
    monkeypatch.setattr(block_crops, "build_block_crops", build)
    candidates = []
    mapping = {}
    try:
        window._predict_window_layout_and_rectify(
            _number_layout([95]),
            items,
            [image],
            [pixels],
            window=window._ProcessingWindow(1, 2, 4, 4),
            parse_mode="ocr",
            rectified_pages=mapping,
            mixed_candidates=candidates,
        )
        build.assert_not_called()
        assert not mapping[4].joint and "block_crops" not in items[0]
        (candidate,) = candidates
        assert candidate.page_offset == 0
        np.testing.assert_array_equal(candidate.plan.source, pixels[50:80, 40:120])
        np.testing.assert_array_equal(candidate.current, np.rot90(candidate.plan.source, 3))
    finally:
        window._close_images(items)


@pytest.mark.parametrize(
    "effort,rolls,offsets",
    [
        ("flash", [-90, 90], [0, 1]),
        ("medium", [-90, 90], [0, 1]),
        ("high", [-90, 90], [0, 1]),
        ("xhigh", [-90, 93], [1]),
        ("xhigh", [-90, 90], []),
    ],
)
def test_window_batches_mixed_numbers(
    monkeypatch: pytest.MonkeyPatch, effort: str, rolls: list[int], offsets: list[int]
) -> None:
    """跨页交替送入 BGR 裁片，Advanced 仅在联合矫正页使用本地框，无候选时跳过识别。"""
    originals = [_number_page()[0] for _ in rolls]
    originals[1][56:74, 48:58] = (7, 29, 82)
    items = [{"img_pil": Image.fromarray(pixels), "scale": 1.0} for pixels in originals]
    monkeypatch.setattr(window, "get_config", lambda: SimpleNamespace(model=SimpleNamespace(page_rectification=True)))
    monkeypatch.setattr(window, "load_images_from_pdf_bytes_range", Mock(return_value=items))
    rec = Mock(return_value=[[("8", 0.55), ("089", 1.0)] * len(offsets)])
    context = SimpleNamespace(layout_model=_number_layout(rolls), ocr_model=SimpleNamespace(ocr=rec))
    state = window._prepare_pdf_window(
        b"",
        [None] * 4,
        window._ProcessingWindow(1, 2, 2, 3),
        page_count=4,
        effort=effort,
        parse_mode="ocr",
        hybrid_model=context,
    )
    try:
        assert [i for i, item in enumerate(items) if "block_crops" in item] == offsets
        if not offsets:
            rec.assert_not_called()
            return
        rec.assert_called_once()
        assert rec.call_args.kwargs == {"det": False, "rec": True, "tqdm_enable": False}
        (batch,) = rec.call_args.args
        assert len(batch) == 2 * len(offsets)
        for i, offset in enumerate(offsets):
            ((box, plan),) = items[offset]["block_crops"].items()
            x, y, r, d = box
            np.testing.assert_array_equal(batch[2 * i], state.np_images[offset][y:d, x:r, ::-1])
            np.testing.assert_array_equal(batch[2 * i + 1], originals[offset][50:80, 40:120, ::-1])
            np.testing.assert_array_equal(plan.source, originals[offset][50:80, 40:120])
    finally:
        state.close()
