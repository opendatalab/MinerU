"""覆盖 V4 几何解码、整页矫正、四档 OCR 窗口和导出尺寸。"""

from __future__ import annotations

import asyncio
import math
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock

import numpy as np
import pytest
from docvortex.document.pdf import PDFDocument
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from mineru.backend.analysis.pdf import pipeline, rectify, window
from mineru.backend.analysis.pdf.text.content import _fill_window_block_content_and_lines
from mineru.config import Config, load_config
from mineru.model.layout.pp_doclayout_v4_base import (
    PP_DOCLAYOUT_V4_LABEL_TO_ID,
    LayoutPagePrediction,
    PPDocLayoutV4PostProcessor,
)
from mineru.model.layout.pp_doclayout_v4_onnx import PPDocLayoutV4LayoutModelONNX

__all__: list[str] = []


def test_config_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """默认开启，支持构造参数、文件及环境变量逐级覆盖。"""
    path = tmp_path / "config.yaml"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("MINERU_CONFIG", str(path))
    key = "MINERU_MODEL_PAGE_RECTIFICATION"
    monkeypatch.delenv(key, raising=False)
    assert load_config().config.model.page_rectification is True
    assert Config(model={"page_rectification": False}).model.page_rectification is False
    path.write_text("model:\n  page_rectification: false\n", encoding="utf-8")
    assert load_config().config.model.page_rectification is False
    for value, expected in [("true", True), ("1", True), ("false", False), ("0", False)]:
        monkeypatch.setenv(key, value)
        loaded = load_config()
        assert loaded.config.model.page_rectification is expected
        assert loaded.sources["model", "page_rectification"] == "env"


@pytest.mark.parametrize("params", [None, (), (90,), (90, 0.899), (90, np.nan), (90, 1, 0, 0, np.inf), (1.99, 1, 1.99)])
def test_no_correction(params: tuple[float, ...] | None) -> None:
    """不可信、残缺或低于阈值的预测不能改变页图。"""
    assert rectify.plan_page_correction((60, 120), params) is None


def test_plan_joint_geometry_and_thresholds() -> None:
    """任一形变到达阈值即保留联合估计中的其他微小分量。"""
    shape = (60, 120)
    assert rectify.split_roll(-91.5) == (3, -1.5)
    assert rectify.keystone_deg(shape, 0, -0.1) == pytest.approx(math.degrees(math.atan(0.1)))
    assert rectify.keystone_deg((0, 10), 1, 1) == 0
    assert rectify.build_page_homography(shape, (0.2, 1, 0.2, 0.004, 0)) is None
    assert rectify.build_page_homography(shape, (0, 1, 0, 1.51, 0)) is None
    assert rectify.plan_page_correction(shape, (91, 0.9)) == rectify.PageCorrection(rot90_k=3)
    assert rectify.plan_page_correction(shape, (-90, 1)) == rectify.PageCorrection(rot90_k=1)
    for params in [(92, 0.9, 0.1, 0, 0.001), (0.1, 1, 2, 0.001, 0), (0.1, 1, 0.1, 0, 0.04)]:
        correction = rectify.plan_page_correction(shape, params)
        assert correction is not None and correction.homography is not None
        np.testing.assert_allclose(correction.homography, rectify.build_page_homography(shape, params, 0, 0, 0))


@pytest.mark.parametrize("roll,k", [(0, 0), (90, 3), (-90, 1), (180, 2)])
def test_aligned_layout_keeps_only_quarter_turn(roll: int, k: int) -> None:
    """剪切会把端正的版面拉歪时，原样保留或仅执行可信的无损直角旋转。"""
    pixels = np.arange(60 * 100 * 3, dtype=np.uint8).reshape(60, 100, 3)
    quads = np.array([[[10, 10], [90, 10], [90, 50], [10, 50]]])
    plan = rectify.plan_page_correction(pixels.shape, (roll, 1, 4))
    assert plan is not None and plan.homography is not None
    result = rectify.rectify_page_image(Image.fromarray(pixels), pixels, 1, plan, quads)
    if not k:
        assert result is None
    else:
        assert result is not None and not result.geometry((100, 60)).joint
        np.testing.assert_array_equal(result.np_image, np.rot90(pixels, k))


def test_real_shear_retains_joint_correction() -> None:
    """整页平均偏角虽小，但联合变换能拉直倾斜的竖边，仍按原模型执行。"""
    image = Image.new("RGB", (100, 100))
    quads = np.array([[[10, 10], [90, 10], [89.3, 20], [9.3, 20]]])
    plan = rectify.plan_page_correction((100, 100), (0, 1, 4))
    assert plan is not None
    result = rectify.rectify_page_image(image, np.asarray(image), 1, plan, quads)
    assert result is not None and result.geometry(image.size).joint
    warped, _ = rectify.transform_points_projective(quads, result.matrix)
    assert abs(warped[0, 0, 0] - warped[0, 3, 0]) < 0.1


@pytest.mark.parametrize("quarter", [0, 1, 2, 3])
def test_long_vertical_edges_confirm_shear_after_rotation(quarter: int) -> None:
    """长横边会放大轻微偏转的影响，仍应允许单独达标的剪切拉直回正后的长竖边。"""
    pixels = np.zeros((100, 160, 3), dtype=np.uint8)
    quad = np.array([[[10, 10], [150, 10], [148.88, 20], [8.88, 20]]])
    for _ in range(quarter):
        quad = np.stack((quad[..., 1], pixels.shape[1] - quad[..., 0]), axis=-1)
        pixels = np.rot90(pixels)
    plan = rectify.plan_page_correction(pixels.shape, (90 * quarter + 1.2, 1, 4))
    assert plan is not None
    image = Image.fromarray(pixels)
    result = rectify.rectify_page_image(image, pixels, 1, plan, quad)
    assert result is not None and result.geometry(image.size).joint
    warped, _ = rectify.transform_points_projective(quad, result.matrix)
    assert abs(warped[0, 0, 0] - warped[0, 3, 0]) < 0.4


@pytest.mark.parametrize("height,roll,kx", [(6, 1.2, 0), (10, 2, 0), (10, 1.2, 0.12)])
def test_long_vertical_exception_is_limited_to_dominant_shear(height: int, roll: float, kx: float) -> None:
    """短竖边或同时达标的偏转、透视不能绕过端正版面保护。"""
    image = Image.new("RGB", (160, 100))
    offset = height * 0.112
    quad = np.array([[[10, 10], [150, 10], [150 - offset, 10 + height], [10 - offset, 10 + height]]])
    plan = rectify.plan_page_correction((100, 160), (roll, 1, 4, kx, 0))
    assert plan is not None and plan.homography is not None
    assert rectify.rectify_page_image(image, np.asarray(image), 1, plan, quad) is None


def test_uncertain_layout_keeps_model_prediction() -> None:
    """明显倾斜的版面即使边框角度有冲突，也不据此推翻模型的联合预测。"""
    image = Image.new("RGB", (100, 100))
    quads = np.array([[[10, 10], [90, 13], [90, 53], [10, 50]]])
    plan = rectify.plan_page_correction((100, 100), (3, 1))
    assert plan is not None
    result = rectify.rectify_page_image(image, np.asarray(image), 1, plan, quads)
    assert result is not None and result.geometry(image.size).joint


def _sloping_lines(top: int, bottom: int) -> np.ndarray:
    """构造相距半页的两行正文，分别指定左右端点的高度差。"""
    return np.array(
        [[[15, y], [145, y + dy], [145, y + dy + 6], [15, y + 6]] for y, dy in ((24, top), (80, bottom))], dtype=float
    )


@pytest.mark.parametrize("quarter", [0, 1, 2, 3])
@pytest.mark.parametrize("affine", [False, True])
def test_moderate_perspective_preserves_quarter_turn(quarter: int, affine: bool) -> None:
    """平行行减弱透视，倾斜程度不同的两行退到仿射，均保留非方页的直角回正和页中心。"""
    quads = _sloping_lines(-3, -6) if affine else _sloping_lines(-4, -4)
    pixels = np.zeros((100, 160, 3), dtype=np.uint8)
    kx, ky = 0.1, 0.0
    for _ in range(quarter):
        quads = np.stack((quads[..., 1], pixels.shape[1] - quads[..., 0]), axis=-1)
        pixels = np.rot90(pixels)
        kx, ky = ky, -kx
    plan = rectify.plan_page_correction(pixels.shape, (90 * quarter + 7, 1, 0, kx, ky))
    assert plan is not None and plan.homography is not None
    labels = np.full(2, PP_DOCLAYOUT_V4_LABEL_TO_ID["text"])
    result = rectify.rectify_page_image(Image.fromarray(pixels), pixels, 1, plan, quads, labels=labels)
    assert result is not None and result.correction.homography is not None
    # 去掉透视后，中心处的局部线性变换应等于原偏转和直角回正的中点。
    base = rectify.build_page_homography(pixels.shape, (90 * quarter, 1))
    full = rectify.build_page_homography(pixels.shape, (90 * quarter + 7, 1)) if affine else plan.homography
    expected = ((np.eye(3) if base is None else base) + full) / 2
    np.testing.assert_allclose(result.correction.homography, expected, atol=1e-12)
    projected, valid = rectify.transform_points_projective(quads, result.matrix)
    assert valid.all()
    assert np.all(projected[:, 1, 0] > projected[:, 0, 0])
    assert projected[0, 0, 1] < projected[1, 0, 1]


@pytest.mark.parametrize(
    "roll,kx,second_label",
    [
        (4, 0.06, "text"),  # 完整投影后仅剩约 0.89°，即使减半还能改善，也不再干预。
        (7, 0.01, "text"),  # 透视分量很小，不调整偏转。
        (7, 0.10, "image"),  # 只有一处有效正文，图片不能充当第二处证据。
    ],
)
def test_keep_full_projection(roll: int, kx: float, second_label: str) -> None:
    """端正、弱透视或结构证据不足时保留已通过检查的整页预测。"""
    image = Image.new("RGB", (160, 100))
    plan = rectify.plan_page_correction((100, 160), (roll, 1, 0, kx, 0))
    assert plan is not None and plan.homography is not None
    labels = np.array([PP_DOCLAYOUT_V4_LABEL_TO_ID[name] for name in ("text", second_label)])
    result = rectify.rectify_page_image(image, np.asarray(image), 1, plan, _sloping_lines(-4, -3), labels=labels)
    assert result is not None and result.correction is plan


def test_homography_order_and_denominator() -> None:
    """用非方页上单点的手算结果核对透视、直角、剪切顺序和象限换边。"""
    matrix = rectify.build_page_homography((100, 200), (90, 1, 45, 0.4, 0.2))
    # (150, 50) 居中后为 (50, 0)，透视分母 1.1，旋转再剪切得到 (50, 50) / 1.1。
    xy, valid = rectify.transform_points_projective(np.array([[150, 50]]), matrix)
    assert valid.all()
    np.testing.assert_allclose(xy, [[50 + 25 / 1.1, 100 + 50 / 1.1]])
    clamped = rectify.build_page_homography((100, 200), (0, 1, 0, 1.5, 1.5))
    np.testing.assert_allclose(clamped[2], [0.85 / 200, 0.85 / 100, 0.15])


@pytest.mark.parametrize("k", [1, 2, 3])
def test_quarter_turn_pixel_centers(k: int) -> None:
    """逐个像素验证连续坐标矩阵、无损旋转和逻辑宽高完全一致。"""
    pixels = np.arange(7 * 5 * 3, dtype=np.uint8).reshape(5, 7, 3)
    result = rectify.rectify_page_image(Image.fromarray(pixels), pixels, 2, rectify.PageCorrection(rot90_k=k))
    assert result.matrix.dtype == np.float64 and result.np_image.flags.c_contiguous
    np.testing.assert_array_equal(result.np_image, np.rot90(pixels, k))
    np.testing.assert_array_equal(result.image_pil, result.np_image)
    assert result.scale == 2 and result.logical_page_size == ((2.5, 3.5) if k % 2 else (3.5, 2.5))
    y, x = np.indices(pixels.shape[:2])
    centers, valid = rectify.transform_points_projective(np.stack((x, y), axis=-1) + 0.5, result.matrix)
    assert valid.all()
    np.testing.assert_array_equal(centers % 1, 0.5)
    np.testing.assert_array_equal(result.np_image[centers[..., 1].astype(int), centers[..., 0].astype(int)], pixels)


def test_warp_pixels_frame_and_scale() -> None:
    """真实调用 DocVortex 透视采样，检查白边、颜色、内容缩小时的补偿和画布上限。"""
    image = Image.new("RGB", (100, 60), (11, 55, 99))
    pixels = np.asarray(image)
    shear = rectify.PageCorrection(np.array([[1, -0.5, 0], [0, 1, 0], [0, 0, 1]]))
    result = rectify.rectify_page_image(image, pixels, 2, shear)
    assert result.image_pil.size == (130, 60) and result.logical_page_size == (65, 30)
    assert result.image_pil.getpixel((0, 0)) == (255, 255, 255)
    assert result.image_pil.getpixel((50, 30)) == (11, 55, 99)
    assert result.matrix[0, 2] == 30
    quad = np.array([[[20, 10], [40, 10], [40, 30], [20, 30]]])
    smaller = rectify.rectify_page_image(image, pixels, 2, rectify.PageCorrection(np.diag([0.5, 0.5, 1])), quad)
    assert smaller.scale == 3 and smaller.logical_page_size == (25, 15)
    stretched = rectify.PageCorrection(np.diag([50.0, 1, 1]))
    assert rectify.rectify_page_image(image, pixels, 2, stretched) is None
    assert rectify.rectify_page_image(image, pixels, 2, stretched, quad) is None
    large = Image.new("RGB", (2000, 1000))
    capped = rectify.rectify_page_image(large, np.asarray(large), 2, rectify.PageCorrection(np.diag([2.2, 1, 1])))
    assert capped.image_pil.size == (3000, 682) and capped.scale == pytest.approx(2 * 3000 / 4400)


def test_warp_preserves_top_row() -> None:
    """带剪切的半周旋转应将首行像素完整映射到末行。"""
    pixels = np.full((100, 100, 3), 255, dtype=np.uint8)
    pixels[0, :] = 0
    correction = rectify.plan_page_correction(pixels.shape, (-180, 1, 3, 0, 0))
    assert correction is not None and correction.homography is not None
    result = rectify.rectify_page_image(Image.fromarray(pixels), pixels, 1, correction)
    assert (result.np_image[-1, :, 0] < 200).sum() >= 100


def test_warp_pixel_bounds_match_projected_quad() -> None:
    """旋转与剪切联合矫正后，色块像素外沿应与连续坐标投影一致。"""
    pixels = np.full((100, 100, 3), 255, dtype=np.uint8)
    pixels[20:60, 15:75] = (255, 0, 0)
    quad = np.array([[15, 20], [75, 20], [75, 60], [15, 60]])
    correction = rectify.plan_page_correction(pixels.shape, (157, 1, 8, 0, 0))
    assert correction is not None and correction.homography is not None
    result = rectify.rectify_page_image(Image.fromarray(pixels), pixels, 1, correction)
    points, valid = rectify.transform_points_projective(quad, result.matrix)
    assert valid.all()
    y, x = np.nonzero(result.np_image[:, :, 1] < 128)
    bounds = [[x.min(), y.min()], [x.max() + 1, y.max() + 1]]
    np.testing.assert_allclose(bounds, [points.min(axis=0), points.max(axis=0)], atol=1, rtol=0)


def test_invalid_page_and_projection() -> None:
    """跨过投影奇点的页保留原图，单框任一角无效则只过滤该框，保持阅读序号。"""
    image = Image.new("RGB", (100, 60))
    matrix = np.eye(3)
    matrix[2, 0] = -0.02
    for invalid in [matrix, np.diag([0.01, 1, 1])]:
        assert rectify.rectify_page_image(image, np.asarray(image), 1, rectify.PageCorrection(invalid)) is None
    quad = np.array([[0, 5], [5, 0], [10, 5], [5, 10]], dtype=float)
    raw = {
        "quads": np.stack([quad, quad + [40, 0], quad + [20, 0]]),
        "labels": np.array([22, 6, 21]),
        "scores": np.array([0.7, 0.8, 0.9]),
        "order_seq": np.array([1, 3, 8]),
    }
    result = rectify.project_raw_layout_prediction(raw, matrix)
    for key in ("labels", "scores", "order_seq"):
        np.testing.assert_array_equal(result[key], raw[key][[0, 2]])
    np.testing.assert_allclose(result["boxes"][0], [0, 0, 12.5, 10 / 0.9])
    assert raw["quads"].shape == (3, 4, 2)
    empty = rectify.project_raw_layout_prediction({key: value[:0] for key, value in raw.items()}, matrix)
    assert empty["boxes"].shape == (0, 4) and empty["quads"].shape == (0, 4, 2)


def test_onnx_geometry_batch() -> None:
    """验证空页不串页、无效参数被忽略、错误的批维度被拒绝。"""
    model = object.__new__(PPDocLayoutV4LayoutModelONNX)
    model.imgsz = (16, 16)
    model.rescale_factor = 1 / 255
    model.use_paddlex_filter_boxes = True
    order = np.zeros((2, 1, 1))
    warp = np.array([[0, np.nan, 0, 0, 0], [90, 1, 0, 0, 0]])
    rows = np.array([[22, 0.95, 10, 5, 30, 6, 29, 19, 9, 20]])
    outputs = [rows, np.array([0, 1]), np.zeros((2, 1), dtype=int), order, order, warp]
    model.session = Mock()
    model.session.run.return_value = outputs
    images = [Image.new("RGB", (50, 40)), Image.new("RGB", (60, 30))]
    first, second = model.batch_predict_with_geometry(images, batch_size=2)
    assert first.warp_params is None and first.raw_prediction["quads"].shape == (0, 4, 2)
    assert second.warp_params == (90, 1, 0, 0, 0) and second.image_size == (30, 60)
    np.testing.assert_array_equal(second.raw_prediction["quads"].reshape(-1), rows[0, 2:])
    assert model.batch_predict(images, 2) == [[], second.boxes]
    outputs[-1] = warp.T
    with pytest.raises(ValueError, match="Invalid PP-DocLayoutV4 warp_params"):
        model.batch_predict_with_geometry(images, batch_size=2)


@pytest.mark.torch
def test_torch_geometry_batch() -> None:
    """验证 Torch 几何头可缺省，并检查每页参数和原像素坐标。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers", minversion="5.25.1")
    from mineru.model.layout.pp_doclayout_v4 import PPDocLayoutV4LayoutModel

    outputs = SimpleNamespace(
        logits=torch.ones((2, 1, 25)),
        pred_boxes=torch.full((2, 1, 10), 0.5),
        relative_order_logits=torch.zeros((2, 1, 1)),
        successor_order_logits=torch.zeros((2, 1, 1)),
    )
    decode = PPDocLayoutV4LayoutModel._post_process_object_detection
    sizes = [(20, 30), (30, 40)]
    assert "warp_params" not in decode(outputs, sizes)[0]
    outputs.warp_params = torch.arange(10).reshape(2, 5)
    first, second = decode(outputs, sizes)
    np.testing.assert_array_equal(first["warp_params"], np.arange(5))
    np.testing.assert_array_equal(second["warp_params"], np.arange(5, 10))
    np.testing.assert_array_equal(second["quads"], [[[20, 15]] * 4])
    outputs.warp_params = torch.zeros((2, 4))
    with pytest.raises(ValueError, match="Invalid PP-DocLayoutV4 warp_params"):
        decode(outputs, sizes)


class _Layout(PPDocLayoutV4PostProcessor):
    """用页图颜色指定旋转角，保留真实的原图和投影版面后处理。"""

    use_paddlex_filter_boxes = True

    def __init__(self, label: int = 22) -> None:
        """记录每页原始结果和常规批量入口的调用。"""
        self.label = label
        self.pages: list[LayoutPagePrediction] = []
        self.batch_predict = Mock(return_value=[[]])

    def batch_predict_with_geometry(self, images: list[Image.Image], batch_size: int) -> list[LayoutPagePrediction]:
        """生成有轻微倾斜的正文框，并按页提供不同旋转角。"""
        pages = []
        for image in images:
            raw = {
                "quads": np.array([[[20, 10], [60, 12], [58, 30], [20, 28]]], dtype=float),
                "boxes": np.array([[20, 10, 60, 30]]),
                "labels": np.array([self.label]),
                "scores": np.array([0.95]),
                "order_seq": np.array([0]),
                "warp_params": np.array([image.getpixel((0, 0))[0], 1, 0, 0, 0]),
            }
            pages.append(self._build_page_prediction(raw, (image.height, image.width), use_paddlex_filter_boxes=True))
        self.pages.extend(pages)
        return pages


@pytest.mark.parametrize("mode,enabled,legacy", [("txt", True, False), ("ocr", False, False), ("ocr", True, True)])
def test_window_bypasses_geometry(monkeypatch: pytest.MonkeyPatch, mode: str, enabled: bool, legacy: bool) -> None:
    """TXT、显式关闭和仅实例动态提供方法的模型都走原批量入口。"""
    monkeypatch.setattr(window, "get_config", lambda: Config(model={"page_rectification": enabled}))
    model = MagicMock() if legacy else _Layout()
    images = [Image.new("RGB", (120, 80), (90, 0, 0))]
    item = {"img_pil": images[0], "scale": 2}
    result = window._predict_window_layout_and_rectify(
        model, [item], images, [np.asarray(images[0])], window=window._ProcessingWindow(0, 1, 0, 0), parse_mode=mode
    )
    assert result is model.batch_predict.return_value
    assert "logical_page_size" not in item
    model.batch_predict.assert_called_once()
    if legacy:
        model.batch_predict_with_geometry.assert_not_called()
    else:
        assert not model.pages


def test_mixed_window_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """混合窗口只替换可矫正页，并直接投影首次推理的版面框。"""
    monkeypatch.setattr(window, "get_config", Config)
    model = _Layout()
    images = [Image.new("RGB", (120, 80), (angle, 0, 0)) for angle in (0, 90, 10)]
    original = images.copy()
    pixels = [np.asarray(image).copy() for image in images]
    before = pixels.copy()
    items = [{"img_pil": image, "scale": scale} for image, scale in zip(images, (2, 2, 0), strict=True)]
    sizes = {}
    results = window._predict_window_layout_and_rectify(
        model,
        items,
        images,
        pixels,
        window=window._ProcessingWindow(1, 2, 3, 5),
        parse_mode="ocr",
        rectified_pages=sizes,
    )
    for i in (0, 2):
        assert results[i] is model.pages[i].boxes
        assert images[i] is original[i] and pixels[i] is before[i]
        assert items[i]["img_pil"] is original[i] and "logical_page_size" not in items[i]
    with pytest.raises(ValueError, match="closed image"):
        original[1].getpixel((0, 0))
    assert list(sizes) == [4] and sizes[4].logical_page_size == (40, 60)
    assert not sizes[4].joint
    assert items[1] == {"img_pil": images[1], "scale": 2, "logical_page_size": sizes[4].logical_page_size}
    np.testing.assert_array_equal(pixels[1], np.rot90(before[1], 3))
    np.testing.assert_array_equal(pixels[1], images[1])
    model.batch_predict.assert_not_called()
    assert list(results[1][0]["bbox"]) == [50, 20, 70, 60]
    window._close_images(items)


def test_window_uses_selected_projection_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """窗口只进行一次推理和采样，减半后的图像、版面和逆映射共用同一矩阵。"""
    monkeypatch.setattr(window, "get_config", Config)
    model = _Layout()
    quads = _sloping_lines(-4, -4)
    raw = {
        "quads": quads,
        "boxes": np.concatenate([quads.min(axis=1), quads.max(axis=1)], axis=1),
        "labels": np.full(2, PP_DOCLAYOUT_V4_LABEL_TO_ID["text"]),
        "scores": np.full(2, 0.95),
        "order_seq": np.arange(2),
        "warp_params": np.array([7, 1, 0, 0.1, 0]),
    }
    prediction = model._build_page_prediction(raw, (100, 160), use_paddlex_filter_boxes=True)
    predict = Mock(return_value=[prediction])
    monkeypatch.setattr(model, "batch_predict_with_geometry", predict)
    warp = Mock(wraps=rectify.warp_image)
    monkeypatch.setattr(rectify, "warp_image", warp)
    images = [Image.new("RGB", (160, 100))]
    items = [{"img_pil": images[0], "scale": 1}]
    sizes = {}
    results = window._predict_window_layout_and_rectify(
        model,
        items,
        images,
        [np.asarray(images[0])],
        window=window._ProcessingWindow(0, 1, 0, 0),
        parse_mode="ocr",
        rectified_pages=sizes,
    )
    predict.assert_called_once()
    warp.assert_called_once()
    full = rectify.build_page_homography((100, 160), prediction.warp_params)
    matrix, size, _ = rectify._frame_homography((100, 160), (np.eye(3) + full) / 2, quads)
    assert images[0].size == size
    expected = rectify.project_raw_layout_prediction(raw, matrix)
    assert results[0] == model.postprocess_prediction(expected, size[::-1])
    restored, valid = rectify.transform_points_projective(expected["quads"] / size, sizes[0].to_source)
    assert valid.all()
    np.testing.assert_allclose(restored, quads / (160, 100))
    window._close_images(items)


def test_rectified_ocr_line_coordinates() -> None:
    """矫正后的长边超出原页时，行框仍应落在新页面的正确位置。"""
    result = _fill_window_block_content_and_lines(
        [{"img_pil": Image.new("RGB", (80, 120)), "scale": 2, "logical_page_size": (40, 60)}],
        [SimpleNamespace(size=(60, 40))],
        [[{"type": "text", "bbox": [0, 0, 1, 1]}]],
        [[]],
        [[{"bbox": [8, 90, 72, 108], "text": "upright", "score": 1.0}]],
        "ocr",
        "flash",
        {"text"},
        MagicMock(),
    )
    assert result[0][0]["content"] == [{"type": "text", "content": "upright"}]
    assert result[0][0]["lines"] == [{"bbox": [0.1, 0.75, 0.9, 0.9]}]


@pytest.mark.parametrize(
    "effort,asynchronous",
    [("flash", False), ("medium", False), ("high", False), ("xhigh", False), ("high", True), ("xhigh", True)],
)
def test_window_to_pdf_geometry(monkeypatch: pytest.MonkeyPatch, effort: str, asynchronous: bool) -> None:
    """逐窗处理真实两页文档，核对四档下游输入、资源释放和文档几何。"""
    source = BytesIO()
    canvas = Canvas(source, pagesize=(60, 40))
    canvas.showPage()
    canvas.showPage()
    canvas.save()
    model = _Layout()
    originals = [Image.new("RGB", (120, 80), (angle, 0, 0)) for angle in (0, 90)]
    delivered = []
    predictor = SimpleNamespace(
        batch_extract_with_layout=Mock(return_value=[[]]),
        batch_two_step_extract=Mock(return_value=[[]]),
        aio_batch_extract_with_layout=AsyncMock(return_value=[[]]),
        aio_batch_two_step_extract=AsyncMock(return_value=[[]]),
    )

    def prepare(state: pipeline._PDFAnalysis, data: bytes, *_args: Any) -> None:
        """打开真实 PDF 并隔离模型初始化，保留窗口和文档结果构造。"""
        state.document = PDFDocument(data)
        state.hybrid_model = SimpleNamespace(layout_model=model, device="cpu")
        state.predictor = predictor
        state.parse_mode = "ocr"

    def render(*, start_page_id: int, **_options: Any) -> list[dict[str, Any]]:
        """用固定比例页图分别触发原样保留和旋转。"""
        return [{"img_pil": originals[start_page_id], "scale": 2}]

    def finish(state: window._WindowInputs, *_args: Any, **_kwargs: Any) -> list[list[dict]]:
        """检查下游实际拿到的图像和框，再返回空页以隔离 OCR 模型。"""
        image = state.images_pil_list[0]
        delivered.append(image)
        assert image is state.images_list[0]["img_pil"]
        assert image.size == ((120, 80) if state.window.start == 0 else (80, 120))
        if state.window.start == 1:
            assert list(state.images_layout_res[0][0]["bbox"]) == [50, 20, 70, 60]
        return [[]]

    monkeypatch.setenv("MINERU_PROCESSING_WINDOW_SIZE", "1")
    monkeypatch.setattr(pipeline, "_prepare_analysis", prepare)
    monkeypatch.setattr(pipeline, "release_document", Mock())
    monkeypatch.setattr(window, "get_config", Config)
    monkeypatch.setattr(window, "get_document_render_session", lambda _document: None)
    monkeypatch.setattr(window, "load_images_from_pdf_bytes_range", render)
    monkeypatch.setattr(window, "_finish_pdf_window", finish)
    if asynchronous:
        result = asyncio.run(pipeline.aio_analyze_pdf(source.getvalue(), effort, "ocr"))
    else:
        result = pipeline.analyze_pdf(source.getvalue(), effort, "ocr")
    assert result.layout_geometry["pages"] == [
        {"page_idx": 0, "width_pt": 60, "height_pt": 40},
        {"page_idx": 1, "width_pt": 40, "height_pt": 60},
    ]
    assert len(delivered) == 2
    for image in originals + delivered:
        with pytest.raises(ValueError, match="closed image"):
            image.getpixel((0, 0))


def test_small_invalid_and_grayscale_inputs() -> None:
    """保护空尺寸和零旋转，灰度图只在矫正时转换为连续 RGB 数组。"""
    assert rectify.build_page_homography((20, 0), (10, 1)) is None
    image = Image.new("L", (10, 5), 42)
    assert rectify.rectify_page_image(image, np.asarray(image), 1, rectify.PageCorrection()) is None
    result = rectify.rectify_page_image(image, np.asarray(image), 1, rectify.PageCorrection(rot90_k=1))
    assert result.np_image.shape == (10, 5, 3)
    assert result.image_pil.getpixel((0, 0)) == (42, 42, 42)


def test_rectified_page_sizes_follow_layout_normalization() -> None:
    """半点向上取整，不足半点的页省略，非有限或负值不覆盖原页尺寸。"""
    document = SimpleNamespace(page_count=4, page_size=lambda _index: (300, 500))
    result = pipeline._build_pdf_analysis_result(
        pipeline._PDFAnalysis(document=document, parse_mode="ocr"),
        [[], [], [], []],
        "flash",
        0,
        {
            i: rectify.RectifiedGeometry(size, np.eye(3).tolist(), False)
            for i, size in enumerate([(342.5, 60.5), (0.2, 60.7), (np.nan, 1), (1, -5)])
        },
    )
    assert result.layout_geometry["pages"] == [
        {"page_idx": 0, "width_pt": 343, "height_pt": 61},
        {"page_idx": 2, "width_pt": 300, "height_pt": 500},
        {"page_idx": 3, "width_pt": 300, "height_pt": 500},
    ]


def test_basic_table_selection_follows_applied_window_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    """非首窗按相对页号传递实际联合矫正结果，原图、纯直角和未采纳的小角度不收紧选型。"""
    from mineru.backend.analysis.pdf import ocr
    from mineru.backend.analysis.pdf.text import content
    from mineru.model.table import selection

    images = [{"img_pil": Image.new("RGB", (120, 80), (angle, 0, 0)), "scale": 2} for angle in (0, 10, 90, 1)]
    model = SimpleNamespace(
        device="cpu",
        layout_model=_Layout(label=21),
        table_orientation_cls_model=Mock(batch_predict=Mock(return_value=["0"] * 4)),
        table_ocr_model=Mock(ocr=Mock(return_value=[None])),
    )
    recognize = Mock(return_value="<table></table>")
    monkeypatch.setattr(window, "get_config", Config)
    monkeypatch.setattr(window, "_get_window_pdf_pages", lambda *_: [object()] * 4)
    monkeypatch.setattr(window, "load_images_from_pdf_bytes_range", Mock(return_value=images))
    monkeypatch.setattr(ocr, "_ocr_det", Mock(return_value=[[] for _ in images]))
    monkeypatch.setattr(content, "_fill_window_block_content_and_lines", lambda *args, **kwargs: args[2])
    monkeypatch.setattr(selection, "recognize_table", recognize)
    window._process_pdf_window(
        b"",
        MagicMock(),
        window._ProcessingWindow(1, 2, 4, 7),
        page_count=8,
        effort="medium",
        parse_mode="ocr",
        image_analysis=False,
        hybrid_model=model,
        vlm_predictor=None,
    )
    assert [call.kwargs["joint"] for call in recognize.call_args_list] == [False, True, False, False]


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("effort,enabled", [("high", True), ("xhigh", False), ("xhigh", True)])
@pytest.mark.parametrize("window_size", [2, 8])
def test_mixed_page_routes(
    monkeypatch: pytest.MonkeyPatch, asynchronous: bool, effort: str, enabled: bool, window_size: int
) -> None:
    """同窗和跨窗覆盖原图、直角、联合及定框失败，核对 VLM 输入、后处理和页序。"""
    from mineru.backend.analysis.pdf import ocr

    angles = (0, 10, 90, 180, 12, 15)
    model = _Layout(label=21)
    oriented = []

    def orientation(items: list[dict[str, Any]], **_kwargs: Any) -> list[str]:
        """记录方向模型实际收到的页号，窗口结束时表格切片列表会被清空。"""
        oriented.extend(item["page_idx"] for item in items)
        return ["90"] * len(items)

    calls, seals, supplements = [], [], []
    transforms = {}
    build_blocks = window._build_vl_style_layout_blocks

    def with_seals(*args: Any, **kwargs: Any) -> list[list[dict]]:
        """每页都提供本地章，只允许使用本地版面的页面回插。"""
        pages = build_blocks(*args, **kwargs)
        for page in pages:
            page.append({"type": "image", "sub_type": "seal", "bbox": [0.2, 0.2, 0.4, 0.4]})
        return pages

    def render(*, start_page_id: int, end_page_id: int, **_kwargs: Any) -> list[dict[str, Any]]:
        """在绿色通道记录页序，最后一页用非法缩放模拟矫正未应用。"""
        return [
            {"img_pil": Image.new("RGB", (120, 80), (angles[i], i, 0)), "scale": 0 if i == 5 else 2}
            for i in range(start_page_id, end_page_id + 1)
        ]

    def extract(*, images: list[Image.Image], image_analysis: bool, blocks_list: list | None = None) -> list[list[dict]]:
        """从真实旋转后的页图中心读取页序，并记录两种版面分支收到的开关。"""
        ids = [image.getpixel((image.width // 2, image.height // 2))[1] for image in images]
        assert ids and image_analysis == (enabled and effort == "xhigh")
        if blocks_list is not None:
            assert len(blocks_list) == len(ids) and all(len(page) == 1 for page in blocks_list)
            assert all(page[0]["type"] == "table" and page[0]["angle"] == 90 for page in blocks_list)
        calls.append((blocks_list is not None, ids))
        return [[{"type": "text", "bbox": [0, 0, 1, 1], "content": str(i)}] for i in ids]

    def record_seals(_model: Any, pages: list, pixels: list) -> None:
        """确认印章 OCR 对应的页图没有错位。"""
        for page, image in zip(pages, pixels, strict=True):
            i = int(page[0]["content"])
            assert page[1]["sub_type"] == "seal"
            assert image[image.shape[0] // 2, image.shape[1] // 2, 1] == i
            seals.append(i)

    def record_containers(pages: list, layouts: list) -> None:
        """只有走整页 VLM 的页面需要补图像容器。"""
        assert len(pages) == len(layouts)
        supplements.extend(int(page[0]["content"]) for page in pages)

    predictor = SimpleNamespace(
        batch_extract_with_layout=extract,
        batch_two_step_extract=extract,
        aio_batch_extract_with_layout=AsyncMock(side_effect=extract),
        aio_batch_two_step_extract=AsyncMock(side_effect=extract),
    )
    monkeypatch.setenv("MINERU_PROCESSING_WINDOW_SIZE", str(window_size))
    monkeypatch.setattr(window, "_build_vl_style_layout_blocks", with_seals)
    monkeypatch.setattr(window, "get_config", Config)
    monkeypatch.setattr(window, "get_document_render_session", lambda _document: None)
    monkeypatch.setattr(window, "_get_window_pdf_pages", lambda _, w: [object()] * (w.end - w.start + 1))
    monkeypatch.setattr(window, "load_images_from_pdf_bytes_range", render)
    monkeypatch.setattr(window, "_process_text_and_formulas", lambda *args, **kwargs: args[2])
    monkeypatch.setattr(window, "_supplement_missing_image_block_containers", record_containers)
    monkeypatch.setattr(ocr, "_apply_seal_ocr", record_seals)
    document = SimpleNamespace(page_count=len(angles))
    kwargs = {
        "effort": effort,
        "parse_mode": "ocr",
        "image_analysis": enabled,
        "hybrid_model": SimpleNamespace(
            device="cpu", layout_model=model, table_orientation_cls_model=SimpleNamespace(batch_predict=orientation)
        ),
        "vlm_predictor": predictor,
        "rectified_pages": transforms,
    }
    if asynchronous:
        result = asyncio.run(window.aio_process_pdf_windows(b"", document, **kwargs))
    else:
        result = window.process_pdf_windows(b"", document, flash_txt_mode=False, **kwargs)
    assert len(model.pages) == len(angles)
    assert [i for i, item in transforms.items() if item.joint] == [1, 4]
    assert [int(page[0]["content"]) for page in result] == list(range(len(angles)))
    assert [i for i, page in enumerate(result) if len(page) == 2] == seals
    assert seals == (list(range(len(angles))) if effort == "high" else [1, 4])
    assert supplements == ([] if effort == "high" else [0, 2, 3, 5])
    assert oriented == [index % window_size for index in seals]
    assert [i for local, ids in calls if local for i in ids] == seals
    assert [i for local, ids in calls if not local for i in ids] == supplements
    expected_calls = (3, 5) if window_size == 2 else (1, 2)
    assert len(calls) == expected_calls[0 if effort == "high" else 1]


@pytest.mark.parametrize("roll", [90, 180, 270])
def test_source_mapping_rotations(roll: int) -> None:
    """归一化逆矩阵使用两侧实际页宽高，90、180 和 270 度都应精确往返。"""
    from mineru.integrations.source_geometry import _source_bbox

    image = Image.new("RGB", (180, 120))
    correction = rectify.plan_page_correction((120, 180), (roll, 1))
    fixed = rectify.rectify_page_image(image, np.asarray(image), 2, correction)
    points, _ = rectify.transform_points_projective(np.array([[18, 48], [90, 84]]), fixed.matrix)
    points /= fixed.image_pil.size
    box = (*points.min(0), *points.max(0))
    assert _source_bbox(box, fixed.geometry(image.size).to_source) == pytest.approx((0.1, 0.4, 0.5, 0.7))


def test_source_mapping_four_corners() -> None:
    """联合变换后取四角投影的外接框，含斜切、透视、平移和页边裁切。"""
    from mineru.integrations.source_geometry import _source_bbox

    matrix = [[1, -0.5, 0.1], [0.3, 1, -0.2], [0.1, 0, 1]]
    assert _source_bbox((0.2, 0.1, 0.7, 0.6), matrix) == pytest.approx((0, 0, 0.75 / 1.07, 0.61 / 1.07))
