from __future__ import annotations

import asyncio
import base64
import inspect
import json
import threading
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import get_args, get_type_hints
from unittest.mock import MagicMock

import numpy as np
import pytest
from _span_test_utils import inline, inline_text
from docvortex.codecs.json import load_middle, load_model
from docvortex.document.pdf import visuals
from PIL import Image, ImageDraw

from mineru.backend import analyze
from mineru.backend.analysis import office
from mineru.backend.analysis.pdf import constants, formulas, normalization, ocr, pipeline, tables, visual_containers, window
from mineru.types import (
    FILE_SUFFIXES,
    RAW_ALGORITHM,
    RAW_CAPTION,
    RAW_FOOTNOTE,
    RAW_FORMULA_NUMBER,
    RAW_PHONETIC,
    BlockType,
    FileSuffix,
    MiddleJson,
    ModelJson,
)
from mineru.version import __version__ as mineru_version

from mineru.backend.analysis.pdf import formulas as stage_formulas
from mineru.model.runtime import hybrid as hybrid_runtime

WEBP_DATA_URI_PREFIX = "data:image/webp;base64,"
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _build_quadrant_image(width: int = 80, height: int = 40) -> Image.Image:
    """构造四角颜色不同的非对称测试图，便于验证视觉块回正方向。"""
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    middle_x = width // 2
    middle_y = height // 2
    draw.rectangle((0, 0, middle_x - 1, middle_y - 1), fill=RED)
    draw.rectangle((middle_x, 0, width - 1, middle_y - 1), fill=GREEN)
    draw.rectangle((0, middle_y, middle_x - 1, height - 1), fill=BLUE)
    draw.rectangle((middle_x, middle_y, width - 1, height - 1), fill=YELLOW)
    return image


def _decode_webp_data_uri(data_uri: str) -> Image.Image:
    """解码 WebP data URI 并返回独立的 RGB 图片对象。"""
    assert data_uri.startswith(WEBP_DATA_URI_PREFIX)
    image_bytes = base64.b64decode(data_uri[len(WEBP_DATA_URI_PREFIX) :])
    assert image_bytes[8:16] == b"WEBPVP8 "
    with Image.open(BytesIO(image_bytes)) as image:
        assert image.format == "WEBP"
        return image.convert("RGB")


def _assert_webp_crop(data_uri: str, expected: np.ndarray) -> None:
    """独立编码预期裁片，精确核对取图区域和方向，避免把有损解码值直接与原像素比较。"""
    with Image.fromarray(expected) as image, BytesIO() as buffer:
        image.save(buffer, format="WEBP", lossless=False, quality=90, method=0)
        assert data_uri == WEBP_DATA_URI_PREFIX + base64.b64encode(buffer.getvalue()).decode("ascii")


def _sample_quadrant_colors(image: Image.Image) -> tuple[tuple[int, int, int], ...]:
    """读取图片四个象限中心的颜色，核对回正后的空间顺序。"""
    width, height = image.size
    sample_points = (
        (width // 4, height // 4),
        (3 * width // 4, height // 4),
        (width // 4, 3 * height // 4),
        (3 * width // 4, 3 * height // 4),
    )
    return tuple(image.getpixel(point) for point in sample_points)


@pytest.mark.parametrize(
    ("angle", "expected_size", "expected_colors"),
    [
        (0, (80, 40), (RED, GREEN, BLUE, YELLOW)),
        (90, (40, 80), (GREEN, YELLOW, RED, BLUE)),
        (180, (80, 40), (YELLOW, BLUE, GREEN, RED)),
        (270, (40, 80), (BLUE, RED, YELLOW, GREEN)),
    ],
)
def test_visual_block_crop_rotates_to_upright(
    angle: int,
    expected_size: tuple[int, int],
    expected_colors: tuple[tuple[int, int, int], ...],
) -> None:
    """验证四种合法 angle 会按现有表格语义把视觉块裁图旋转回正。"""
    page_image = _build_quadrant_image()
    block = {
        "type": BlockType.IMAGE,
        "bbox": [0.0, 0.0, 1.0, 1.0],
        "angle": angle,
        "content": "keep-content",
    }

    visuals._attach_visual_block_images([[block]], [{"img_pil": page_image}])

    crop_image = _decode_webp_data_uri(block["image_base64"])
    try:
        assert crop_image.size == expected_size
        np.testing.assert_allclose(_sample_quadrant_colors(crop_image), expected_colors, atol=3)
    finally:
        crop_image.close()
        page_image.close()
    assert block["angle"] == angle
    assert block["content"] == "keep-content"


def test_medium_table_task_reuses_visual_block_upright_rotation() -> None:
    """验证 Medium 表格任务继续复用视觉块的 270 度回正语义。"""
    page_image = _build_quadrant_image()
    np_image = np.asarray(page_image).copy()
    table_block = {
        "type": BlockType.TABLE,
        "bbox": [0.0, 0.0, 1.0, 1.0],
        "angle": 270,
    }

    table_tasks = tables._collect_medium_table_tasks(
        [[table_block]],
        [[]],
        [np_image],
    )

    rotated_image = Image.fromarray(table_tasks[0]["table_img"])
    try:
        assert rotated_image.size == (40, 80)
        assert _sample_quadrant_colors(rotated_image) == (BLUE, RED, YELLOW, GREEN)
    finally:
        rotated_image.close()
        page_image.close()


def test_medium_table_inline_image_uses_q90_webp() -> None:
    """表内图沿用表格的回正角度，并以与普通裁图一致的参数编码。"""
    page = np.arange(80 * 100 * 3, dtype=np.uint8).reshape(80, 100, 3)
    table = {"type": BlockType.TABLE, "bbox": [0, 0, 1, 1], "angle": 90}
    image = {"type": BlockType.IMAGE, "bbox": [0.25, 0.25, 0.5, 0.5]}
    task = tables._collect_medium_table_tasks([[table, image]], [[]], [page])[0]
    tag = task["inline_objects"][0]["content"]
    _assert_webp_crop(tag.removeprefix('<img src="').removesuffix('"/>'), np.rot90(page[20:40, 25:50]))


def test_basic_table_keeps_seal_pixels_and_ordinary_image_token() -> None:
    """真正的插图继续入表，印章和章下格线原样进入表格 OCR。"""
    page = np.full((100, 200, 3), 255, np.uint8)
    page[45:48] = 0
    page[20:80, 45:49] = RED
    page[20:80, 120:180] = BLUE
    table = {"type": "table", "bbox": [0, 0, 1, 1]}
    seal = {"type": "image", "sub_type": "seal", "bbox": [0.1, 0.2, 0.4, 0.8]}
    blocks = [table, seal, {"type": "image", "bbox": [0.6, 0.2, 0.9, 0.8]}]
    tasks = tables._collect_medium_table_tasks([blocks], [[]], [page])
    assert blocks == [table, seal]
    assert len(tasks[0]["inline_objects"]) == 1
    model = MagicMock()
    model.ocr.return_value = [[]]
    tables._prepare_medium_table_ocr_results(model, tasks)
    actual = model.ocr.call_args.args[0]
    np.testing.assert_array_equal(actual[:, :100], page[:, :100, ::-1])
    assert np.all(actual[30:70, 130:170] == 255)
    assert tasks[0]["ocr_result"][0][1].startswith("<img ")


@pytest.mark.parametrize("guard", ["none", "red_text", "illustration", "touch", "gray", "faint"])
def test_table_seal_cleanup_is_limited_to_recognition_copies(guard: str) -> None:
    """两档只在章与表相交处淡化印色，遇到同色正文或插图时保留输入和原检测结果。"""
    page = np.full((100, 160, 3), 255, dtype=np.uint8)
    ink = {"gray": (110, 110, 110), "faint": (240, 220, 220)}.get(guard, (231, 123, 129))
    page[35:65, 85:126] = ink
    page[50:52] = 0
    page[40:42, 88:96] = (126, 18, 23)
    page[44:46, 88:96] = RED
    if guard == "red_text":
        page[35:44, 28:56] = (243, 128, 135)
    original = page.copy()
    left = 100 if guard == "touch" else 80
    table = {"type": "table", "bbox": [10, 10, 100, 90], "angle": 90}
    seal = {"type": "image", "sub_type": "seal", "bbox": [left, 25, 140, 75]}
    blocks = [table, seal]
    if guard == "illustration":
        blocks.append({"type": "image", "bbox": [105, 30, 130, 65]})
    expected = page.copy()
    if guard == "none":
        overlap = expected[35:65, 85:100]
        overlap[np.all(overlap == ink, axis=2)] = 255
    boxes = np.ones((1, 4, 2), dtype=np.float32)
    tasks = tables._collect_medium_table_tasks([[*blocks]], [[]], [page], {(0, (10, 10, 100, 90), 90): boxes})
    np.testing.assert_array_equal(tasks[0]["table_img"], np.rot90(expected[10:90, 10:100]))
    assert tasks[0]["det_boxes"] is (None if guard == "none" else boxes)

    vlm, held = tables._split_vlm_input_blocks([blocks])
    with Image.fromarray(page) as image:
        state = SimpleNamespace(
            images_list=[{"img_pil": image}],
            images_pil_list=[image],
            np_images=[page],
            vl_style_layout_blocks=[blocks],
            high_vlm_blocks=vlm,
            retained_local_blocks=held,
        )
        batches = window._inference_batches(state, "high", "ocr", False)
        _, _, options = next(batches)
        submitted = options["images"][0]
        assert (submitted is image) == (guard != "none")
        np.testing.assert_array_equal(np.asarray(submitted), expected)
        assert seal not in options["blocks_list"][0]
        batches.close()
        if guard == "none":
            with pytest.raises(ValueError, match="closed image"):
                submitted.getpixel((0, 0))
        np.testing.assert_array_equal(np.asarray(image), original)
    np.testing.assert_array_equal(page, original)


@pytest.mark.parametrize(
    "right,ink,background,cleaned",
    [
        (1.0, RED, "text", True),
        (0.4, RED, "text", True),
        (0.211, RED, "text", False),
        (0.2, RED, "text", False),
        (1.0, RED, "blank", False),
        (1.0, RED, "line", False),
        (1.0, (96, 96, 96), "text", False),
        (1.0, (246, 225, 227), "text", False),
    ],
)
def test_seal_ocr_only_cleans_overlapping_red_stamp_copy(
    right: float, ink: tuple[int, int, int], background: str, cleaned: bool
) -> None:
    """精确贴边时不能因取整触发去灰，压边时仍识别整章，导出像素始终取自原图。"""
    page = np.full((100, 100, 3), 255, np.uint8)
    page[12:23, 24:84] = ink
    if background == "text":
        page[34:70:4, 25:85:3] = 35
    elif background == "line":
        page[44:47, :] = 0
    original = page.copy()
    seal = {"type": "image", "sub_type": "seal", "bbox": [0.211, 0.1, 0.9, 0.9]}
    blocks = [[{"type": "table", "bbox": [0, 0, right, 1]}, seal]]
    model = MagicMock()
    model.seal_model.ocr.return_value = [[[None, ("合同专用章", 1.0)]]]
    ocr._apply_seal_ocr(model, blocks, [page])
    model.seal_model.ocr.assert_called_once()
    crop = original[10:90, 21:90]
    expected = crop.copy()
    if cleaned:
        expected[24:60:4, 4:64:3] = 255
    np.testing.assert_array_equal(model.seal_model.ocr.call_args.args[0], expected[:, :, ::-1])
    np.testing.assert_array_equal(page, original)
    assert seal["content"] == "合同专用章"
    with Image.fromarray(page) as image:
        visuals._attach_visual_block_images(blocks, [{"img_pil": image}])
    _assert_webp_crop(seal["image_base64"], crop)


def test_visual_block_types_receive_webp_data_uri_only() -> None:
    """验证 model.json 的四类视觉块写入裁图，非视觉块及其字段保持不变。"""
    page_image = Image.new("RGB", (100, 60), "white")
    visual_blocks = [
        {
            "type": block_type,
            "bbox": [0.1, 0.2, 0.6, 0.7],
            "angle": 0,
            "content": f"content-{block_type}",
            "image_base64": "stale",
        }
        for block_type in (
            BlockType.IMAGE,
            BlockType.CHART,
            BlockType.TABLE,
            BlockType.EQUATION,
        )
    ]
    text_block = {
        "type": BlockType.TEXT,
        "bbox": [0.0, 0.0, 1.0, 1.0],
        "content": "text",
        "image_base64": "keep-text-field",
    }

    visuals._attach_visual_block_images(
        [[*visual_blocks, text_block]],
        [{"img_pil": page_image}],
        page_start_index=7,
    )

    try:
        for block in visual_blocks:
            assert block["image_base64"] != "stale"
            crop_image = _decode_webp_data_uri(block["image_base64"])
            try:
                assert crop_image.size == (50, 30)
            finally:
                crop_image.close()
            assert block["content"] == f"content-{block['type']}"
            assert block["bbox"] == [0.1, 0.2, 0.6, 0.7]
        assert text_block["image_base64"] == "keep-text-field"
    finally:
        page_image.close()


def test_visual_block_crop_clips_page_boundary_and_reports_invalid_bbox() -> None:
    """有效任务正常裁图，已选素材的无效框必须在生产边界报告。"""
    page_image = Image.new("L", (100, 80), 128)
    clipped_block = {
        "type": BlockType.CHART,
        "bbox": [-10, -5, 30, 20],
        "angle": 0,
    }
    invalid_block = {
        "type": BlockType.TABLE,
        "bbox": [0.5, 0.5, 0.5, 0.8],
        "angle": 0,
    }

    with pytest.raises(ValueError, match="PDF visual asset generation failed"):
        visuals._attach_visual_block_images([[clipped_block, invalid_block]], [{"img_pil": page_image}])

    crop_image = _decode_webp_data_uri(clipped_block["image_base64"])
    try:
        assert crop_image.size == (30, 20)
    finally:
        crop_image.close()
        page_image.close()
    assert "image_base64" not in invalid_block


def test_image_block_collapses_contained_blocks_before_visual_crop() -> None:
    """验证 image_block 截图前吸收内部小块，并按子块面积应用 0.8 包含阈值。"""
    page_image = Image.new("RGB", (100, 60), "white")
    leading_text = {
        "type": BlockType.TEXT,
        "bbox": [0.0, 0.0, 1.0, 1.0],
        "content": "keep-leading-text",
    }
    image_block = {
        "type": "image_block",
        "bbox": [0.0, 0.0, 0.8, 0.8],
        "angle": 0,
        "content": None,
    }
    threshold_image = {
        "type": BlockType.IMAGE,
        "bbox": [0.0, 0.0, 1.0, 0.8],
        "angle": 0,
    }
    contained_caption = {
        "type": BlockType.IMAGE_CAPTION,
        "bbox": [0.1, 0.1, 0.3, 0.2],
        "content": "remove-contained-caption",
    }
    contained_text = {
        "type": BlockType.TEXT,
        "bbox": [0.3, 0.3, 0.4, 0.4],
        "content": "remove-contained-text",
    }
    contained_table = {
        "type": BlockType.TABLE,
        "bbox": [0.4, 0.4, 0.5, 0.5],
    }
    contained_equation = {
        "type": BlockType.EQUATION,
        "bbox": [0.5, 0.5, 0.6, 0.6],
    }
    below_threshold_caption = {
        "type": BlockType.IMAGE_CAPTION,
        "bbox": [0.0, 0.0, 1.0, 0.81],
        "content": "keep-below-threshold-caption",
    }
    invalid_caption = {
        "type": BlockType.IMAGE_CAPTION,
        "bbox": [0.2, 0.2, 0.2, 0.3],
        "content": "keep-invalid-caption",
    }
    external_caption = {
        "type": BlockType.IMAGE_CAPTION,
        "bbox": [0.0, 0.82, 0.8, 0.9],
        "content": "keep-external-caption",
    }
    page_model_list = [
        leading_text,
        image_block,
        threshold_image,
        contained_caption,
        contained_text,
        contained_table,
        contained_equation,
        below_threshold_caption,
        invalid_caption,
        external_caption,
    ]

    visuals._attach_visual_block_images(
        [page_model_list],
        [{"img_pil": page_image}],
    )

    try:
        assert page_model_list == [
            leading_text,
            image_block,
            below_threshold_caption,
            invalid_caption,
            external_caption,
        ]
        assert image_block["type"] == BlockType.IMAGE
        assert all(block.get("type") != "image_block" for block in page_model_list)
        crop_image = _decode_webp_data_uri(image_block["image_base64"])
        try:
            assert crop_image.size == (80, 48)
        finally:
            crop_image.close()
    finally:
        page_image.close()


def test_image_block_collapse_keeps_invalid_bbox_blocks() -> None:
    """验证无效容器或子块不会参与面积吸收，但容器类型仍会规范为 image。"""
    invalid_image_block = {
        "type": "image_block",
        "bbox": None,
        "content": None,
    }
    valid_child = {
        "type": BlockType.IMAGE,
        "bbox": [0.1, 0.1, 0.2, 0.2],
    }
    invalid_child = {
        "type": BlockType.IMAGE_CAPTION,
        "bbox": [0.2, 0.2, 0.2, 0.3],
    }
    page_model_list = [invalid_image_block, valid_child, invalid_child]

    visuals._collapse_image_blocks(page_model_list)

    assert page_model_list == [invalid_image_block, valid_child, invalid_child]
    assert invalid_image_block["type"] == BlockType.IMAGE


def test_xhigh_layout_image_supplements_missing_container_before_crop() -> None:
    """验证 xhigh 可用高覆盖率 layout 整图框补容器并复用现有截图折叠流程。"""
    page_image = Image.new("RGB", (1700, 2200), "white")
    page_model_list = [
        {"type": BlockType.IMAGE, "bbox": [0.083, 0.127, 0.278, 0.243]},
        {"type": BlockType.IMAGE, "bbox": [0.281, 0.127, 0.477, 0.243]},
        {"type": BlockType.IMAGE, "bbox": [0.084, 0.246, 0.278, 0.361]},
        {"type": BlockType.IMAGE, "bbox": [0.281, 0.246, 0.477, 0.361]},
        {"type": BlockType.IMAGE, "bbox": [0.084, 0.364, 0.278, 0.48]},
        {"type": BlockType.IMAGE, "bbox": [0.281, 0.364, 0.477, 0.48]},
        {"type": BlockType.IMAGE, "bbox": [0.083, 0.483, 0.279, 0.598]},
        {"type": BlockType.IMAGE, "bbox": [0.281, 0.483, 0.477, 0.598]},
        {
            "type": BlockType.IMAGE_CAPTION,
            "bbox": [0.154, 0.6, 0.214, 0.611],
            "content": "Frame 30",
        },
        {
            "type": BlockType.IMAGE_CAPTION,
            "bbox": [0.35, 0.6, 0.41, 0.611],
            "content": "Frame 90",
        },
        {
            "type": BlockType.IMAGE_CAPTION,
            "bbox": [0.074, 0.616, 0.493, 0.678],
            "content": "Figure 2: keep external caption",
        },
    ]
    layout_blocks_list = [
        [
            {
                "type": BlockType.IMAGE,
                "bbox": [0.082352941, 0.127272727, 0.477647059, 0.611818182],
                "angle": 0,
            }
        ]
    ]

    visual_containers.supplement_missing_image_block_containers(
        [page_model_list],
        layout_blocks_list,
    )
    assert sum(block.get("type") == "image_block" for block in page_model_list) == 1

    visuals._attach_visual_block_images(
        [page_model_list],
        [{"img_pil": page_image}],
    )

    try:
        assert len(page_model_list) == 2
        image_block, external_caption = page_model_list
        assert image_block["type"] == BlockType.IMAGE
        assert image_block["bbox"] == layout_blocks_list[0][0]["bbox"]
        assert external_caption["content"] == "Figure 2: keep external caption"
        crop_image = _decode_webp_data_uri(image_block["image_base64"])
        try:
            assert crop_image.size == (674, 1068)
        finally:
            crop_image.close()
    finally:
        page_image.close()


@pytest.mark.parametrize(
    ("block_types", "block_bboxes", "layout_type", "expected_container_count"),
    [
        (
            (BlockType.IMAGE, BlockType.IMAGE),
            ([0.0, 0.0, 0.46, 1.0], [0.54, 0.0, 1.0, 1.0]),
            BlockType.IMAGE,
            1,
        ),
        (
            (BlockType.IMAGE, BlockType.IMAGE),
            ([0.0, 0.0, 0.45, 1.0], [0.55, 0.0, 1.0, 1.0]),
            BlockType.IMAGE,
            1,
        ),
        (
            (BlockType.CHART, BlockType.CHART),
            ([0.0, 0.0, 0.46, 1.0], [0.54, 0.0, 1.0, 1.0]),
            BlockType.IMAGE,
            1,
        ),
        (
            (BlockType.IMAGE, BlockType.CHART),
            ([0.0, 0.0, 0.46, 1.0], [0.54, 0.0, 1.0, 1.0]),
            BlockType.IMAGE,
            1,
        ),
        (
            (BlockType.IMAGE,),
            ([0.0, 0.0, 0.95, 1.0],),
            BlockType.IMAGE,
            0,
        ),
        (
            (BlockType.IMAGE, BlockType.CHART),
            ([0.0, 0.0, 0.46, 1.0], [0.54, 0.0, 1.0, 1.0]),
            BlockType.CHART,
            0,
        ),
    ],
)
def test_xhigh_layout_image_fallback_requires_visual_count_and_coverage(
    block_types: tuple[str, ...],
    block_bboxes: tuple[list[float], ...],
    layout_type: str,
    expected_container_count: int,
) -> None:
    """验证回退要求至少两个 image/chart，且白名单面积占比大于等于 0.9。"""
    page_model_list = [{"type": block_type, "bbox": bbox} for block_type, bbox in zip(block_types, block_bboxes)]
    layout_blocks_list = [[{"type": layout_type, "bbox": [0.0, 0.0, 1.0, 1.0], "angle": 0}]]

    visual_containers.supplement_missing_image_block_containers(
        [page_model_list],
        layout_blocks_list,
    )

    assert sum(block.get("type") == "image_block" for block in page_model_list) == expected_container_count


def test_xhigh_layout_image_fallback_uses_whitelist_for_area_but_absorbs_all_types() -> None:
    """验证白名单只负责面积判定，回退成功后仍吸收框内所有类型。"""
    assert constants.LOCAL_LAYOUT_IMAGE_BLOCK_AREA_TYPES == {
        BlockType.IMAGE,
        BlockType.CHART,
        BlockType.IMAGE_CAPTION,
        RAW_CAPTION,
        BlockType.IMAGE_FOOTNOTE,
        RAW_FOOTNOTE,
    }
    layout_blocks_list = [[{"type": BlockType.IMAGE, "bbox": [0.0, 0.0, 1.0, 1.0], "angle": 0}]]
    insufficient_page = [
        {"type": BlockType.IMAGE, "bbox": [0.0, 0.0, 0.4, 1.0]},
        {"type": BlockType.CHART, "bbox": [0.4, 0.0, 0.8, 1.0]},
        {"type": BlockType.TEXT, "bbox": [0.8, 0.0, 0.9, 1.0]},
        {"type": BlockType.CHART_CAPTION, "bbox": [0.9, 0.0, 1.0, 1.0]},
    ]

    visual_containers.supplement_missing_image_block_containers(
        [insufficient_page],
        layout_blocks_list,
    )

    assert all(block.get("type") != "image_block" for block in insufficient_page)

    external_text = {"type": BlockType.TEXT, "bbox": [1.1, 0.0, 1.2, 0.1], "content": "keep-external"}
    qualifying_page = [
        {"type": BlockType.IMAGE, "bbox": [0.0, 0.0, 0.4, 1.0]},
        {"type": BlockType.CHART, "bbox": [0.4, 0.0, 0.8, 1.0]},
        {"type": RAW_CAPTION, "bbox": [0.8, 0.0, 0.9, 1.0]},
        {"type": BlockType.TEXT, "bbox": [0.1, 0.1, 0.2, 0.2]},
        {"type": BlockType.TABLE, "bbox": [0.2, 0.2, 0.3, 0.3]},
        {"type": BlockType.EQUATION, "bbox": [0.3, 0.3, 0.4, 0.4]},
        external_text,
    ]

    visual_containers.supplement_missing_image_block_containers(
        [qualifying_page],
        layout_blocks_list,
    )
    visuals._collapse_image_blocks(qualifying_page)

    assert len(qualifying_page) == 2
    assert qualifying_page[0]["type"] == BlockType.IMAGE
    assert qualifying_page[1] is external_text


def test_xhigh_layout_image_fallback_does_not_duplicate_existing_or_overlapping_containers() -> None:
    """验证已有 VLM 容器和竞争 layout 框不会重复认领相同 image。"""
    existing_image_block = {
        "type": "image_block",
        "bbox": [0.0, 0.0, 0.48, 1.0],
        "angle": 0,
    }
    page_model_list = [
        existing_image_block,
        {"type": BlockType.IMAGE, "bbox": [0.0, 0.0, 0.24, 1.0]},
        {"type": BlockType.IMAGE, "bbox": [0.24, 0.0, 0.48, 1.0]},
        {"type": BlockType.IMAGE, "bbox": [0.52, 0.0, 0.76, 1.0]},
        {"type": BlockType.IMAGE, "bbox": [0.76, 0.0, 1.0, 1.0]},
    ]
    layout_blocks_list = [
        [
            {"type": BlockType.IMAGE, "bbox": [0.0, 0.0, 0.48, 1.0], "angle": 0},
            {"type": BlockType.IMAGE, "bbox": [0.5, 0.0, 1.0, 1.0], "angle": 0},
            {"type": BlockType.IMAGE, "bbox": [0.51, 0.0, 1.0, 1.0], "angle": 0},
        ]
    ]

    visual_containers.supplement_missing_image_block_containers(
        [page_model_list],
        layout_blocks_list,
    )

    image_blocks = [block for block in page_model_list if block.get("type") == "image_block"]
    assert len(image_blocks) == 2
    assert existing_image_block in image_blocks
    assert sum(block.get("bbox") in ([0.5, 0.0, 1.0, 1.0], [0.51, 0.0, 1.0, 1.0]) for block in image_blocks) == 1


def test_visual_block_crop_rejects_page_count_mismatch() -> None:
    """验证 model_list 与渲染页数量不一致时抛出明确异常，避免静默漏页。"""
    with pytest.raises(ValueError, match="Hybrid visual crop page count mismatch"):
        visuals._attach_visual_block_images([[]], [])


def test_normalize_pdf_model_list_updates_in_place() -> None:
    """验证元数据、公式和无效 PDF 文本块过滤会原地更新 model JSON。"""
    model_list = [
        [
            {
                "type": BlockType.TEXT,
                "content": "前 \\(a+b\\) 中 \\(c_d\\) 后",
                "angle": 0,
                "score": 0.98,
                "lines": [{"bbox": [0.1, 0.1, 0.9, 0.2]}],
            },
            {
                "type": BlockType.TEXT,
                "content": "已有 <eq>x</eq> 保持不变",
                "angle": 90,
                "lines": [{"bbox": [0.1, 0.2, 0.9, 0.3]}],
            },
            {
                "type": BlockType.TEXT,
                "content": "未闭合 \\(formula",
                "score": 0.75,
                "lines": [{"bbox": [0.1, 0.3, 0.9, 0.4]}],
            },
        ],
        [
            {
                "type": BlockType.TEXT,
                "content": "",
                "lines": [{"bbox": [0.1, 0.1, 0.9, 0.2]}],
            },
            {
                "type": BlockType.TEXT,
                "content": None,
                "angle": 180,
                "score": 0.5,
                "lines": [{"bbox": [0.1, 0.2, 0.9, 0.3]}],
            },
            {
                "type": BlockType.TEXT,
                "content": ["非字符串"],
                "score": 0.25,
                "lines": [{"bbox": [0.1, 0.3, 0.9, 0.4]}],
            },
            {
                "type": BlockType.TEXT,
                "content": "跨行 \\(a\nb\\)",
                "angle": 270,
                "lines": [{"bbox": [0.1, 0.4, 0.9, 0.5]}],
            },
        ],
    ]

    result = normalization._normalize_pdf_model_list(model_list)

    assert result is None
    assert inline_text(model_list[0][0]["content"]) == "前 a+b 中 c_d 后"
    assert [span["content"] for span in model_list[0][0]["content"] if span.get("type") == "equation_inline"] == ["a+b", "c_d"]
    assert inline_text(model_list[0][1]["content"]) == "已有 <eq>x</eq> 保持不变"
    assert all(span.get("type") == "text" for span in model_list[0][1]["content"])
    assert inline_text(model_list[0][2]["content"]) == "未闭合 \\(formula"
    assert [inline_text(block["content"]) for block in model_list[1]] == ["跨行 a\nb"]
    assert all("angle" not in block and "score" not in block for page_model_list in model_list for block in page_model_list)


def test_normalize_pdf_model_list_converts_phonetic_and_cleans_equation() -> None:
    """验证 phonetic 转公开类型，同时 equation 保持类型并清理展示分隔符。"""
    model_list = [
        [
            {
                "type": RAW_PHONETIC,
                "bbox": [0.1, 0.1, 0.9, 0.2],
                "content": "phonetic",
                "lines": [{"bbox": [0.1, 0.1, 0.9, 0.2]}],
            },
            {
                "type": BlockType.EQUATION,
                "bbox": [0.1, 0.3, 0.9, 0.4],
                "content": r"\[x+1\]",
            },
        ]
    ]

    normalization._normalize_pdf_model_list(model_list)

    assert model_list[0][0]["type"] == BlockType.TEXT
    assert model_list[0][1] == {
        "type": BlockType.EQUATION,
        "bbox": [0.1, 0.3, 0.9, 0.4],
        "content": "x+1",
    }


@pytest.mark.parametrize("equation_type", [BlockType.EQUATION, "display_formula"])
def test_formula_number_optimizer_recognizes_canonical_and_upstream_equation_types(
    equation_type: str,
) -> None:
    """验证公式编号只需兼容 canonical equation 与上游 display_formula 标签。"""
    optimized = formulas.optimize_hybrid_formula_number_blocks(
        [
            {
                "type": equation_type,
                "bbox": [0.1, 0.3, 0.7, 0.4],
                "content": r"\[x+1\]",
            },
            {
                "type": RAW_FORMULA_NUMBER,
                "bbox": [0.75, 0.32, 0.85, 0.38],
                "content": "(2)",
            },
        ]
    )

    assert optimized == [
        {
            "type": equation_type,
            "bbox": [0.1, 0.3, 0.85, 0.4],
            "content": r"x+1\tag{2}",
        }
    ]


@pytest.mark.parametrize("tag_content", ["(4)", "（4）", "﹙4﹚", "(4）"])
def test_formula_tag_builder_normalizes_supported_parentheses(tag_content: str) -> None:
    """验证共享 tag 构造器兼容 Flash 已识别的多种圆括号编号。"""

    assert formulas.build_tagged_formula_content("x=4", tag_content) == r"x=4\tag{4}"


def test_formula_number_optimizer_merges_leading_number_bbox() -> None:
    """验证前置公式编号按既有相邻规则合并，并扩展后续公式 bbox。"""
    optimized = formulas.optimize_hybrid_formula_number_blocks(
        [
            {
                "type": RAW_FORMULA_NUMBER,
                "bbox": [0.1, 0.32, 0.2, 0.38],
                "content": "(3)",
            },
            {
                "type": BlockType.EQUATION,
                "bbox": [0.25, 0.3, 0.9, 0.4],
                "content": "x=3",
            },
        ]
    )

    assert optimized == [
        {
            "type": BlockType.EQUATION,
            "bbox": [0.1, 0.3, 0.9, 0.4],
            "content": r"x=3\tag{3}",
        }
    ]


def test_formula_number_optimizer_merges_empty_content_by_geometry() -> None:
    """验证 low 的空内容公式仍合并 bbox，并移除相邻公式编号块。"""
    optimized = formulas.optimize_hybrid_formula_number_blocks(
        [
            {
                "type": BlockType.EQUATION,
                "bbox": [0.1, 0.3, 0.7, 0.4],
                "content": "",
            },
            {
                "type": RAW_FORMULA_NUMBER,
                "bbox": [0.75, 0.32, 0.85, 0.38],
                "content": "",
            },
        ]
    )

    assert optimized == [
        {
            "type": BlockType.EQUATION,
            "bbox": [0.1, 0.3, 0.85, 0.4],
            "content": "",
        }
    ]


@pytest.mark.parametrize(
    ("equation_bbox", "number_bbox", "expected_bbox"),
    [
        (None, [0.75, 0.32, 0.85, 0.38], None),
        ([0.1, 0.3, 0.7, 0.4], None, [0.1, 0.3, 0.7, 0.4]),
        ([0.1, 0.3, 0.7, 0.4], ["bad", 0.32, 0.85, 0.38], [0.1, 0.3, 0.7, 0.4]),
        ([0.1, 0.3, 0.7, 0.4], [0.85, 0.32, 0.75, 0.38], [0.1, 0.3, 0.7, 0.4]),
    ],
)
def test_formula_number_optimizer_preserves_equation_bbox_when_union_is_invalid(
    equation_bbox: list[float] | None,
    number_bbox: list[float | str] | None,
    expected_bbox: list[float] | None,
) -> None:
    """验证任一 bbox 缺失、非法或退化时不阻断内容合并且保留公式原框。"""
    equation = {
        "type": BlockType.EQUATION,
        "content": "x=4",
    }
    if equation_bbox is not None:
        equation["bbox"] = equation_bbox
    number = {
        "type": RAW_FORMULA_NUMBER,
        "content": "(4)",
    }
    if number_bbox is not None:
        number["bbox"] = number_bbox

    optimized = formulas.optimize_hybrid_formula_number_blocks([equation, number])

    assert len(optimized) == 1
    assert optimized[0]["content"] == r"x=4\tag{4}"
    assert optimized[0].get("bbox") == expected_bbox


def test_formula_number_optimizer_prefers_trailing_number() -> None:
    """验证前后编号夹住公式时仅合并后置编号，前置编号继续降级为文本。"""
    optimized = formulas.optimize_hybrid_formula_number_blocks(
        [
            {
                "type": RAW_FORMULA_NUMBER,
                "bbox": [0.1, 0.32, 0.2, 0.38],
                "content": "(1)",
            },
            {
                "type": BlockType.EQUATION,
                "bbox": [0.25, 0.3, 0.7, 0.4],
                "content": "x=2",
            },
            {
                "type": RAW_FORMULA_NUMBER,
                "bbox": [0.75, 0.32, 0.85, 0.38],
                "content": "(2)",
            },
        ]
    )

    assert optimized == [
        {
            "type": BlockType.TEXT,
            "bbox": [0.1, 0.32, 0.2, 0.38],
            "content": "(1)",
        },
        {
            "type": BlockType.EQUATION,
            "bbox": [0.25, 0.3, 0.85, 0.4],
            "content": r"x=2\tag{2}",
        },
    ]


def test_formula_number_optimizer_downgrades_unmatched_number() -> None:
    """验证没有相邻公式时继续把编号块降级为普通文本。"""
    optimized = formulas.optimize_hybrid_formula_number_blocks(
        [
            {
                "type": RAW_FORMULA_NUMBER,
                "bbox": [0.75, 0.32, 0.85, 0.38],
                "content": "(5)",
            }
        ]
    )

    assert optimized == [
        {
            "type": BlockType.TEXT,
            "bbox": [0.75, 0.32, 0.85, 0.38],
            "content": "(5)",
        }
    ]


def test_formula_number_optimizer_does_not_accept_legacy_interline_equation() -> None:
    """验证旧 interline_equation 不再被公式编号合并逻辑视为合法公式块。"""
    optimized = formulas.optimize_hybrid_formula_number_blocks(
        [
            {"type": "interline_equation", "content": "x+1"},
            {"type": RAW_FORMULA_NUMBER, "content": "(2)"},
        ]
    )

    assert optimized == [
        {"type": "interline_equation", "content": "x+1"},
        {"type": BlockType.TEXT, "content": "(2)"},
    ]


def test_flash_ocr_formula_number_merge_runs_before_visual_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 Flash OCR 在正文和表格处理后合并公式编号，并把扩框结果交给视觉裁图。"""
    fake_document = MagicMock()
    fake_document.page_count = 1
    fake_document.__getitem__.return_value = MagicMock(size=(100.0, 100.0))
    page_image = Image.new("RGB", (100, 100), "white")
    layout_results = [
        [
            {
                "label": "display_formula",
                "bbox": [10, 30, 70, 40],
                "score": 0.9,
            },
            {
                "label": "formula_number",
                "bbox": [75, 32, 85, 38],
                "score": 0.9,
            },
        ]
    ]
    hybrid_model = MagicMock()
    hybrid_model.layout_model.batch_predict.return_value = layout_results
    events: list[str] = []
    optimize_call_count = 0
    original_optimizer = formulas.optimize_hybrid_formula_number_blocks

    def fake_process_flash_ocr(
        _images_list: object,
        _pdf_pages: object,
        model_list: list[list[dict[str, object]]],
        _hybrid_model: object,
        _images_layout_res: object,
        *,
        np_images: object,
    ) -> list[list[dict[str, object]]]:
        """记录 Flash OCR 正文与表格处理完成，并原样返回 layout block。"""
        events.append("process_flash_ocr")
        return model_list

    def tracked_optimizer(page_model_list: list[dict[str, object]]) -> list[dict[str, object]]:
        """记录 Flash OCR 公式编号合并次数，并调用真实合并实现。"""
        nonlocal optimize_call_count
        optimize_call_count += 1
        events.append("optimize_formula_number")
        return original_optimizer(page_model_list)  # type: ignore[arg-type, return-value]

    def fake_attach_visual_blocks(
        model_list: list[list[dict[str, object]]],
        _images_list: object,
        *,
        page_start_index: int,
    ) -> None:
        """校验视觉裁图入口接收到已经完成编号合并和 bbox 扩展的公式块。"""
        events.append("attach_visual")
        assert page_start_index == 0
        assert model_list == [
            [
                {
                    "type": BlockType.EQUATION,
                    "bbox": [0.1, 0.3, 0.85, 0.4],
                    "angle": 0,
                }
            ]
        ]

    monkeypatch.setattr(window, "_configured_window_size", lambda default: 1)
    monkeypatch.setattr(
        window,
        "load_images_from_pdf_bytes_range",
        MagicMock(return_value=[{"img_pil": page_image}]),
    )
    monkeypatch.setattr(window, "_process_flash_ocr", fake_process_flash_ocr)
    monkeypatch.setattr(stage_formulas, "optimize_hybrid_formula_number_blocks", tracked_optimizer)
    monkeypatch.setattr(window, "_attach_visual_block_images", fake_attach_visual_blocks)

    model_list = window.process_pdf_windows(
        b"fake-pdf",
        fake_document,
        effort="flash",
        parse_mode="ocr",
        image_analysis=True,
        flash_txt_mode=False,
        hybrid_model=hybrid_model,
        vlm_predictor=None,
    )

    assert model_list == [
        [
            {
                "type": BlockType.EQUATION,
                "bbox": [0.1, 0.3, 0.85, 0.4],
                "angle": 0,
            }
        ]
    ]
    assert optimize_call_count == 1
    assert events == ["process_flash_ocr", "optimize_formula_number", "attach_visual"]
    with pytest.raises(ValueError, match="closed image"):
        page_image.getpixel((0, 0))


def test_normalize_pdf_model_list_rejects_unclassified_vlm_title() -> None:
    """验证未被 layout 结果分类的 VLM title 以页块位置明确报错。"""
    with pytest.raises(ValueError, match="page_idx=0, block_idx=0"):
        normalization._normalize_pdf_model_list(
            [[{"type": constants._VLM_UNCLASSIFIED_TITLE_TYPE, "bbox": [0.1, 0.1, 0.9, 0.2], "content": "title"}]]
        )


@pytest.mark.parametrize(
    "block_type",
    [
        BlockType.TEXT,
        BlockType.REF_TEXT,
        BlockType.DOC_TITLE,
        BlockType.PARAGRAPH_TITLE,
        RAW_CAPTION,
        RAW_FOOTNOTE,
    ],
)
@pytest.mark.parametrize(
    "invalid_lines",
    [
        None,
        [],
        [{}],
        [{"bbox": [0.1, 0.2, 0.3]}],
        [{"bbox": [0.1, 0.2, float("nan"), 0.4]}],
        [{"bbox": [-0.1, 0.2, 0.3, 0.4]}],
        [{"bbox": [0.1, 0.2, 1.1, 0.4]}],
        [{"bbox": [0.3, 0.2, 0.3, 0.4]}],
        [{"bbox": [0.1, 0.4, 0.3, 0.4]}],
        [
            {"bbox": [0.1, 0.2, 0.3, 0.4]},
            {"bbox": [0.4, 0.5, 0.4, 0.6]},
        ],
    ],
)
def test_normalize_pdf_model_list_removes_six_text_types_without_usable_geometry(
    block_type: str,
    invalid_lines: object,
) -> None:
    """验证包括 ref_text 在内的六类文本块既无合法行框、也无块框时仍然删除。"""

    model_list = [[{"type": block_type, "content": "valid", "lines": invalid_lines}]]

    normalization._normalize_pdf_model_list(model_list)

    assert model_list == [[]]


@pytest.mark.parametrize(
    "block_type",
    [
        BlockType.TEXT,
        BlockType.REF_TEXT,
        BlockType.DOC_TITLE,
        BlockType.PARAGRAPH_TITLE,
        RAW_CAPTION,
        RAW_FOOTNOTE,
    ],
)
@pytest.mark.parametrize("invalid_content", [None, "", "   ", ["not a string"]])
def test_normalize_pdf_model_list_removes_six_text_types_with_empty_content(
    block_type: str,
    invalid_content: object,
) -> None:
    """验证包括 ref_text 在内的六类文本块即使行框有效，正文无效时仍会删除。"""

    model_list = [
        [
            {
                "type": block_type,
                "content": invalid_content,
                "lines": [{"bbox": [0.1, 0.2, 0.3, 0.4]}],
            }
        ]
    ]

    normalization._normalize_pdf_model_list(model_list)

    assert model_list == [[]]


def test_normalize_pdf_model_list_keeps_other_types_and_valid_text_order() -> None:
    """验证过滤不影响其他类型，并保持合法文本块的相对顺序。"""

    equation = {"type": BlockType.EQUATION, "content": "", "lines": []}
    header = {"type": BlockType.HEADER, "content": "", "lines": []}
    first_text = {
        "type": BlockType.TEXT,
        "content": "first",
        "lines": [{"bbox": [0.1, 0.1, 0.9, 0.2]}],
    }
    invalid_text = {
        "type": RAW_CAPTION,
        "content": "caption",
        "lines": [],
    }
    second_text = {
        "type": RAW_FOOTNOTE,
        "content": "second",
        "lines": [{"bbox": [0.1, 0.8, 0.9, 0.9]}],
    }
    model_list = [[equation, first_text, invalid_text, header, second_text]]

    normalization._normalize_pdf_model_list(model_list)

    assert model_list == [[equation, first_text, header, second_text]]


@pytest.mark.parametrize(
    ("page_count", "elapsed", "expected_cost", "expected_speed"),
    [
        (3, 0.004, "cost=0.004000s", "speed=750.000 page/s"),
        (3, 0.0, "cost=0.000000s", "speed=0.000 page/s"),
    ],
)
def test_log_infer_performance_uses_unrounded_elapsed(
    monkeypatch: pytest.MonkeyPatch,
    page_count: int,
    elapsed: float,
    expected_cost: str,
    expected_speed: str,
) -> None:
    """验证性能日志使用原始耗时计算吞吐，并安全处理零耗时。"""
    info_log = MagicMock()
    monkeypatch.setattr(analyze.logger, "info", info_log)

    analyze._log_infer_performance("docx", page_count, elapsed)

    message = info_log.call_args.args[0]
    assert "file_suffix=docx" in message
    assert f"pages={page_count}" in message
    assert expected_cost in message
    assert expected_speed in message


def test_aio_doc_analyze_matches_sync_signature() -> None:
    """验证异步门面的参数、默认值和返回标注与同步入口保持一致。"""
    sync_signature = inspect.signature(analyze.doc_analyze)
    async_signature = inspect.signature(analyze.aio_doc_analyze)

    assert async_signature.parameters == sync_signature.parameters
    assert async_signature.return_annotation == sync_signature.return_annotation


def test_doc_analyze_effort_annotation_exposes_only_supported_values() -> None:
    """验证同步和异步 Analyze 门面复用统一的 effort 与文件后缀类型。"""
    expected_efforts = ("flash", "medium", "high", "xhigh")
    expected_suffixes = (
        "pdf",
        "doc",
        "docx",
        "ppt",
        "pptx",
        "xls",
        "xlsx",
        "rtf",
        "csv",
        "tsv",
        "epub",
        "html",
        "mhtml",
        "ofd",
        "odt",
        "ods",
        "odp",
        "tex",
        "pages",
        "numbers",
        "key",
    )
    assert get_args(get_type_hints(analyze.doc_analyze)["effort"]) == expected_efforts
    assert get_args(get_type_hints(analyze.aio_doc_analyze)["effort"]) == expected_efforts
    assert get_args(FileSuffix) == expected_suffixes
    assert get_args(get_type_hints(analyze.doc_analyze)["file_suffix"]) == expected_suffixes
    assert get_args(get_type_hints(analyze.aio_doc_analyze)["file_suffix"]) == expected_suffixes
    assert FILE_SUFFIXES == frozenset(expected_suffixes)


def test_aio_doc_analyze_runs_sync_entrypoint_in_thread_and_forwards_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证异步门面在线程中执行同步入口，并完整转发非默认参数和返回值。"""
    caller_thread_id = threading.get_ident()
    observed: dict[str, object] = {}
    expected_result = (MagicMock(spec=MiddleJson), MagicMock(spec=ModelJson))

    def fake_doc_analyze(**kwargs: object) -> tuple[MiddleJson, ModelJson]:
        """记录工作线程及异步门面传入的全部关键字参数。"""
        observed["thread_id"] = threading.get_ident()
        observed["kwargs"] = kwargs
        return expected_result

    monkeypatch.setattr(analyze, "doc_analyze", fake_doc_analyze)

    actual_result = asyncio.run(
        analyze.aio_doc_analyze(
            b"async-document",
            effort="xhigh",
            parse_mode="ocr",
            image_analysis=False,
            page_index_map=None,
            file_suffix="pptx",
        )
    )

    assert actual_result is expected_result
    assert observed["kwargs"] == {
        "file_bytes": b"async-document",
        "effort": "xhigh",
        "parse_mode": "ocr",
        "image_analysis": False,
        "page_index_map": None,
        "file_suffix": "pptx",
        "source_context": None,
        "vlm_config": None,
        "source_properties": None,
        "source_file_suffix": None,
    }
    assert observed["thread_id"] != caller_thread_id


def test_aio_doc_analyze_propagates_sync_entrypoint_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证同步入口异常会穿过工作线程并由异步调用方原样收到。"""

    def fake_doc_analyze(**_kwargs: object) -> tuple[MiddleJson, ModelJson]:
        """模拟同步文档分析阶段抛出参数异常。"""
        raise ValueError("async analyze failed")

    monkeypatch.setattr(analyze, "doc_analyze", fake_doc_analyze)

    with pytest.raises(ValueError, match="async analyze failed"):
        asyncio.run(analyze.aio_doc_analyze(b"invalid-document"))


@pytest.mark.parametrize("file_suffix", ["doc", "docx", "ppt", "pptx", "xls", "xlsx", "rtf", "odt", "ods", "odp"])
def test_doc_analyze_office_returns_model_json_without_pdf_processing(
    monkeypatch: pytest.MonkeyPatch,
    file_suffix: str,
) -> None:
    """验证五类 Office 文件返回严格 ModelJson，且不进入任何 PDF 处理阶段。"""
    source_model_list = [[{"type": BlockType.TEXT, "content": inline("原始 \\(office\\) 内容")}]]
    events: list[str] = []
    model_factories: dict[str, MagicMock] = {}
    selected_model = MagicMock()

    def fake_office_predict(_file_stream: BytesIO) -> list[list[dict[str, object]]]:
        """记录 Office predict 所处的计时区间并返回固定模型结果。"""
        events.append("office_predict")
        return source_model_list

    selected_model.predict.side_effect = fake_office_predict
    for suffix in ("doc", "docx", "ppt", "pptx", "xls", "xlsx", "rtf", "odt", "ods", "odp"):
        model = selected_model if suffix == file_suffix else MagicMock()
        model_factories[suffix] = MagicMock(return_value=model)

    perf_counter_values = iter([10.0, 12.5])

    def fake_perf_counter() -> float:
        """返回稳定计时值并记录计时调用顺序。"""
        value = next(perf_counter_values)
        events.append(f"timer_{value}")
        return value

    pdf_document = MagicMock()
    hybrid_model_factory = MagicMock()
    window_size_reader = MagicMock()
    window_builder = MagicMock()
    image_loader = MagicMock()
    visual_image_attacher = MagicMock()
    model_list_normalizer = MagicMock()
    monkeypatch.setattr(office, "_OFFICE_MODEL_MAP", model_factories)
    monkeypatch.setattr(pipeline, "PDFDocument", pdf_document)
    monkeypatch.setattr(hybrid_runtime, "HybridLocalModelContextSingleton", hybrid_model_factory)
    monkeypatch.setattr(window, "_configured_window_size", window_size_reader)
    monkeypatch.setattr(window, "_build_processing_windows", window_builder)
    monkeypatch.setattr(window, "load_images_from_pdf_bytes_range", image_loader)
    monkeypatch.setattr(window, "_attach_visual_block_images", visual_image_attacher)
    monkeypatch.setattr(pipeline, "_normalize_pdf_model_list", model_list_normalizer)
    monkeypatch.setattr(office, "time", SimpleNamespace(perf_counter=fake_perf_counter))

    middle_json, model_json = analyze.doc_analyze(
        b"office-bytes",
        effort="xhigh",
        parse_mode="ocr",
        file_suffix=file_suffix,  # type: ignore[arg-type]
    )

    assert isinstance(middle_json, MiddleJson)
    assert len(middle_json.pages) == 1
    assert middle_json.metadata.file_suffix == file_suffix
    assert middle_json.extensions["mineru"]["tier"] == "flash"
    assert middle_json.extensions["mineru"]["parse_mode"] == "txt"
    assert middle_json.is_full_document is True
    assert isinstance(model_json, ModelJson)
    assert model_json.pages == source_model_list
    assert model_json.page_index_map == []
    assert model_json.is_full_document is True
    assert model_json.metadata.file_suffix == file_suffix
    assert model_json.extensions["mineru"]["tier"] == "flash"
    assert model_json.extensions["mineru"]["parse_mode"] == "txt"
    assert model_json.metadata.producer.version == mineru_version
    assert inline_text(model_json.pages[0][0]["content"]) == "原始 \\(office\\) 内容"
    for suffix, model_factory in model_factories.items():
        assert model_factory.call_count == (1 if suffix == file_suffix else 0)
    file_stream = selected_model.predict.call_args.args[0]
    assert isinstance(file_stream, BytesIO)
    assert file_stream.getvalue() == b"office-bytes"
    assert not file_stream.closed
    assert events == ["timer_10.0", "office_predict", "timer_12.5"]
    pdf_document.assert_not_called()
    hybrid_model_factory.assert_not_called()
    window_size_reader.assert_not_called()
    window_builder.assert_not_called()
    image_loader.assert_not_called()
    visual_image_attacher.assert_not_called()
    model_list_normalizer.assert_not_called()


def test_doc_analyze_rejects_unsupported_suffix_before_resource_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证非法后缀会在创建 PDF 文档或 Office 模型前直接报错。"""
    pdf_document = MagicMock()
    model_factories = {
        suffix: MagicMock() for suffix in ("doc", "docx", "ppt", "pptx", "xls", "xlsx", "rtf", "odt", "ods", "odp")
    }
    monkeypatch.setattr(pipeline, "PDFDocument", pdf_document)
    monkeypatch.setattr(office, "_OFFICE_MODEL_MAP", model_factories)

    with pytest.raises(ValueError, match="Unsupported file suffix: 'PDF'"):
        analyze.doc_analyze(b"unknown", file_suffix="PDF")  # type: ignore[arg-type]

    pdf_document.assert_not_called()
    for model_factory in model_factories.values():
        model_factory.assert_not_called()


def test_doc_analyze_rejects_low_before_office_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证已移除的 Low effort 在创建 Office 模型前直接报错。"""
    model_factories = {
        suffix: MagicMock() for suffix in ("doc", "docx", "ppt", "pptx", "xls", "xlsx", "rtf", "odt", "ods", "odp")
    }
    monkeypatch.setattr(office, "_OFFICE_MODEL_MAP", model_factories)

    with pytest.raises(ValueError, match="Unsupported analyze effort: low"):
        analyze.doc_analyze(
            b"office-bytes",
            effort="low",  # type: ignore[arg-type]
            file_suffix="docx",
        )

    for model_factory in model_factories.values():
        model_factory.assert_not_called()


def test_analyze_pdf_rejects_low_before_document_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 PDF 内部入口也会在创建文档前拒绝已移除的 Low effort。"""
    pdf_document = MagicMock()
    monkeypatch.setattr(pipeline, "PDFDocument", pdf_document)

    with pytest.raises(ValueError, match="Unsupported analyze effort: low"):
        pipeline.analyze_pdf(
            b"pdf-bytes",
            effort="low",  # type: ignore[arg-type]
            parse_mode="ocr",
        )

    pdf_document.assert_not_called()


@pytest.mark.parametrize(
    ("effort", "parse_mode", "expected_message", "document_created"),
    [
        ("turbo", "txt", "Unsupported analyze effort: turbo", False),
        ("low", "txt", "Unsupported analyze effort: low", False),
        ("flash", "invalid", "parse_mode invalid is not supported", True),
    ],
)
def test_doc_analyze_rejects_invalid_pdf_modes_before_model_initialization(
    monkeypatch: pytest.MonkeyPatch,
    effort: str,
    parse_mode: str,
    expected_message: str,
    document_created: bool,
) -> None:
    """验证非法 PDF effort/parse_mode 统一报 ValueError，且不初始化模型。"""
    fake_document = MagicMock()
    pdf_document = MagicMock(return_value=fake_document)
    hybrid_model_factory = MagicMock()
    monkeypatch.setattr(pipeline, "PDFDocument", pdf_document)
    monkeypatch.setattr(hybrid_runtime, "HybridLocalModelContextSingleton", hybrid_model_factory)

    with pytest.raises(ValueError, match=expected_message):
        analyze.doc_analyze(
            b"invalid-mode-pdf",
            effort=effort,  # type: ignore[arg-type]
            parse_mode=parse_mode,  # type: ignore[arg-type]
        )

    if document_created:
        pdf_document.assert_called_once_with(b"invalid-mode-pdf")
        fake_document.close.assert_called_once_with()
    else:
        pdf_document.assert_not_called()
        fake_document.close.assert_not_called()
    hybrid_model_factory.assert_not_called()


@pytest.mark.parametrize("parse_mode", ["ocr", "auto"])
def test_pdf_flash_ocr_uses_local_ocr_without_vlm(
    monkeypatch: pytest.MonkeyPatch,
    parse_mode: str,
) -> None:
    """验证 Flash OCR 保持 Flash 元数据，复用本地 OCR 且不加载 VLM。"""
    fake_document = MagicMock()
    fake_document.classify.return_value = "ocr"
    hybrid_model = MagicMock()
    hybrid_model.device = "cpu"
    hybrid_singleton = MagicMock()
    hybrid_singleton.get_model.return_value = hybrid_model
    process_pdf_windows = MagicMock(return_value=[])
    get_vlm_predictor = MagicMock()

    monkeypatch.setattr(pipeline, "PDFDocument", MagicMock(return_value=fake_document))
    monkeypatch.setattr(
        hybrid_runtime,
        "HybridLocalModelContextSingleton",
        MagicMock(return_value=hybrid_singleton),
    )
    monkeypatch.setattr(pipeline, "process_pdf_windows", process_pdf_windows)
    monkeypatch.setattr(pipeline, "clean_memory", MagicMock())
    monkeypatch.setattr(pipeline, "get_vlm_predictor", get_vlm_predictor)

    result = pipeline.analyze_pdf(
        b"ocr-pdf",
        effort="flash",
        parse_mode=parse_mode,  # type: ignore[arg-type]
    )

    assert result.effort == "flash"
    assert result.parse_mode == "ocr"
    assert process_pdf_windows.call_args.kwargs["effort"] == "flash"
    assert process_pdf_windows.call_args.kwargs["parse_mode"] == "ocr"
    assert process_pdf_windows.call_args.kwargs["flash_txt_mode"] is False
    if parse_mode == "auto":
        fake_document.classify.assert_called_once_with()
    else:
        fake_document.classify.assert_not_called()
    get_vlm_predictor.assert_not_called()


@pytest.mark.parametrize("parse_mode", ["txt", "auto"])
def test_pdf_flash_txt_skips_all_neural_model_loading(
    monkeypatch: pytest.MonkeyPatch,
    parse_mode: str,
) -> None:
    """验证显式或自动 TXT 的 Flash 全流程均不初始化 Hybrid、OCR、layout 或 VLM 模型。"""
    fake_document = MagicMock()
    fake_document.classify.return_value = "txt"
    hybrid_model_factory = MagicMock()
    get_vlm_predictor = MagicMock()
    clean_memory = MagicMock()
    process_pdf_windows = MagicMock(return_value=[])
    monkeypatch.setattr(pipeline, "PDFDocument", MagicMock(return_value=fake_document))
    monkeypatch.setattr(hybrid_runtime, "HybridLocalModelContextSingleton", hybrid_model_factory)
    monkeypatch.setattr(pipeline, "get_vlm_predictor", get_vlm_predictor)
    monkeypatch.setattr(pipeline, "clean_memory", clean_memory)
    monkeypatch.setattr(pipeline, "process_pdf_windows", process_pdf_windows)

    result = pipeline.analyze_pdf(
        b"txt-pdf",
        effort="flash",
        parse_mode=parse_mode,  # type: ignore[arg-type]
    )

    assert result.effort == "flash"
    assert result.parse_mode == "txt"
    assert process_pdf_windows.call_args.kwargs["effort"] == "flash"
    assert process_pdf_windows.call_args.kwargs["parse_mode"] == "txt"
    assert process_pdf_windows.call_args.kwargs["flash_txt_mode"] is True
    if parse_mode == "auto":
        fake_document.classify.assert_called_once_with()
    else:
        fake_document.classify.assert_not_called()
    hybrid_model_factory.assert_not_called()
    get_vlm_predictor.assert_not_called()
    clean_memory.assert_not_called()


def test_pdf_infer_timer_excludes_hybrid_vlm_initialization_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 High PDF 的基础/VLM 初始化和资源清理位于 model_list 计时区间之外。"""
    events: list[str] = []
    fake_document = MagicMock()
    fake_document.page_count = 0

    def fake_document_close() -> None:
        """记录 PDFDocument 关闭顺序。"""
        events.append("document_close")

    fake_document.close.side_effect = fake_document_close
    hybrid_model = MagicMock()
    hybrid_model.device = "cpu"
    hybrid_singleton = MagicMock()

    def fake_hybrid_get_model() -> MagicMock:
        """记录 Hybrid 基础模型初始化顺序。"""
        events.append("hybrid_init")
        return hybrid_model

    hybrid_singleton.get_model.side_effect = fake_hybrid_get_model
    vlm_predictor = MagicMock()

    def fake_vlm_get_model(_config: object) -> tuple[MagicMock, str]:
        """记录 VLM predictor 初始化顺序。"""
        events.append("vlm_init")
        return vlm_predictor, "transformers"

    perf_counter_values = iter([20.0, 22.0])

    def fake_perf_counter() -> float:
        """返回稳定计时值并记录计时调用顺序。"""
        value = next(perf_counter_values)
        events.append(f"timer_{value}")
        return value

    def fake_normalize_model_list(_model_list: list[list[dict[str, object]]]) -> None:
        """记录 PDF model_list 规范化顺序。"""
        events.append("normalize_model_list")

    def fake_clean_memory(_device: str) -> None:
        """记录设备缓存清理顺序。"""
        events.append("clean_memory")

    monkeypatch.setattr(pipeline, "PDFDocument", MagicMock(return_value=fake_document))
    monkeypatch.setattr(hybrid_runtime, "HybridLocalModelContextSingleton", MagicMock(return_value=hybrid_singleton))
    monkeypatch.setattr(pipeline, "get_vlm_predictor", fake_vlm_get_model)
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(perf_counter=fake_perf_counter))
    monkeypatch.setattr(pipeline, "_normalize_pdf_model_list", fake_normalize_model_list)
    monkeypatch.setattr(pipeline, "clean_memory", fake_clean_memory)

    middle_json, model_json = analyze.doc_analyze(
        b"empty-pdf",
        effort="high",
        parse_mode="txt",
    )

    assert isinstance(middle_json, MiddleJson)
    assert middle_json.pages == []
    assert middle_json.is_full_document is True
    assert isinstance(model_json, ModelJson)
    assert model_json.pages == []
    assert model_json.page_index_map == []
    assert model_json.is_full_document is True
    assert events == [
        "hybrid_init",
        "vlm_init",
        "timer_20.0",
        "normalize_model_list",
        "timer_22.0",
        "document_close",
        "clean_memory",
    ]


def test_pdf_analyze_releases_document_and_model_when_window_processing_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证窗口处理异常时仍关闭 PDF 文档并释放已初始化的 Hybrid 模型。"""
    fake_document = MagicMock()
    hybrid_model = MagicMock()
    hybrid_model.device = "cpu"
    hybrid_singleton = MagicMock()
    hybrid_singleton.get_model.return_value = hybrid_model
    clean_memory = MagicMock()

    monkeypatch.setattr(pipeline, "PDFDocument", MagicMock(return_value=fake_document))
    monkeypatch.setattr(
        hybrid_runtime,
        "HybridLocalModelContextSingleton",
        MagicMock(return_value=hybrid_singleton),
    )
    monkeypatch.setattr(
        pipeline,
        "process_pdf_windows",
        MagicMock(side_effect=RuntimeError("window failed")),
    )
    monkeypatch.setattr(pipeline, "clean_memory", clean_memory)

    with pytest.raises(RuntimeError, match="window failed"):
        pipeline.analyze_pdf(b"broken-pdf", effort="flash", parse_mode="ocr")

    fake_document.close.assert_called_once_with()
    clean_memory.assert_called_once_with("cpu")


def test_pdf_window_releases_rendered_images_when_layout_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证窗口内布局阶段异常时仍释放该窗口已经渲染的页图。"""
    page_image = Image.new("RGB", (20, 20), "white")
    fake_document = MagicMock()
    fake_document.page_count = 1
    fake_document.__getitem__.return_value = MagicMock()
    hybrid_model = MagicMock()
    hybrid_model.layout_model.batch_predict.side_effect = RuntimeError("layout failed")

    monkeypatch.setattr(window, "_configured_window_size", lambda default: 1)
    monkeypatch.setattr(
        window,
        "load_images_from_pdf_bytes_range",
        lambda **_kwargs: [{"img_pil": page_image}],
    )

    with pytest.raises(RuntimeError, match="layout failed"):
        window.process_pdf_windows(
            b"broken-pdf",
            fake_document,
            effort="flash",
            parse_mode="ocr",
            image_analysis=True,
            flash_txt_mode=False,
            hybrid_model=hybrid_model,
            vlm_predictor=None,
        )

    with pytest.raises(ValueError, match="closed image"):
        page_image.getpixel((0, 0))


def _minimal_office_bytes(file_suffix: str) -> bytes:
    """生成只包含一页正文的 Office 输入，独立验证宿主路由。"""
    output = BytesIO()
    if file_suffix == "docx":
        from docx import Document

        document = Document()
        document.add_paragraph("Office routing sample")
        document.save(output)
    elif file_suffix == "pptx":
        from pptx import Presentation

        document = Presentation()
        slide = document.slides.add_slide(document.slide_layouts[1])
        slide.shapes.title.text = "Office routing sample"
        document.save(output)
    else:
        from openpyxl import Workbook

        document = Workbook()
        document.active["A1"] = "Office routing sample"
        document.save(output)
        document.close()
    return output.getvalue()


@pytest.mark.parametrize("file_suffix", ["docx", "pptx", "xlsx"])
def test_doc_analyze_office_normalizes_product_route(file_suffix: FileSuffix) -> None:
    """验证非 PDF 原生文档仍将推理档位和 OCR 选项归一为 Flash/txt。"""
    middle, model = analyze.doc_analyze(
        _minimal_office_bytes(file_suffix), effort="high", parse_mode="ocr", file_suffix=file_suffix
    )
    assert isinstance(middle, MiddleJson) and isinstance(model, ModelJson)
    assert len(model.pages) == len(middle.pages) == 1
    assert model.is_full_document and middle.is_full_document
    assert model.extensions["mineru"]["tier"] == "flash"
    assert model.extensions["mineru"]["parse_mode"] == "txt"
    assert model.metadata.file_suffix == middle.metadata.file_suffix == file_suffix
    assert middle.pages[0].page_idx == 0
    assert "Office routing sample" in middle.to_json()


def test_doc_analyze_flash_real_pdf_returns_typed_middle_json() -> None:
    """验证一页真实 PDF 经 Flash Analyze 后返回严格对象且 raw 结果无废弃字段。"""
    from pypdf import PdfReader, PdfWriter

    source = PdfReader(_PROJECT_ROOT / "demo/pdfs/demo1.pdf")
    writer = PdfWriter()
    writer.add_page(source.pages[0])
    selected = BytesIO()
    writer.write(selected)
    writer.close()
    source.close()
    middle_json, model_json = analyze.doc_analyze(
        selected.getvalue(),
        effort="flash",
        parse_mode="txt",
        file_suffix="pdf",
    )

    assert isinstance(middle_json, MiddleJson)
    assert isinstance(model_json, ModelJson)
    assert middle_json.is_full_document is True
    assert len(middle_json.pages) == len(model_json.pages) == 1
    assert all(block.bbox is not None for block in middle_json.pages[0].blocks)
    assert all("merge_prev" not in block for page in model_json.pages for block in page)
    assert model_json.page_index_map == []
    assert model_json.metadata.file_suffix == "pdf"
    assert model_json.extensions["mineru"]["tier"] == "flash"
    assert model_json.extensions["mineru"]["parse_mode"] == "txt"
    assert model_json.metadata.producer.version == mineru_version
    assert load_middle(json.loads(middle_json.to_json())) == middle_json
    assert load_model(json.loads(model_json.to_json())) == model_json


def test_doc_analyze_flash_demo1_uses_canonical_equation_type() -> None:
    """验证真实 demo1.pdf 的两层 Flash 输出保留公式块和图片，但不伪造 LaTeX。"""
    sample_path = _PROJECT_ROOT / "demo" / "pdfs" / "demo1.pdf"

    middle_json, model_json = analyze.doc_analyze(
        sample_path.read_bytes(),
        effort="flash",
        parse_mode="txt",
        file_suffix="pdf",
    )

    model_equations = [
        block for page_model_list in model_json.pages for block in page_model_list if block.get("type") == BlockType.EQUATION
    ]
    middle_equations = [block for page in middle_json.pages for block in page.blocks if block.type == BlockType.EQUATION]

    assert middle_json.is_full_document is True
    assert model_equations
    assert len(middle_equations) == len(model_equations)
    assert [block.content for block in middle_equations] == [block["content"] for block in model_equations]
    assert all(block["content"] == "" and block.get("image_base64") for block in model_equations)
    assert "interline_equation" not in middle_json.to_json()


def test_doc_analyze_flash_returns_complete_model_json_and_typed_middle_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 Flash 按需窗口补充完整 raw pages，并返回严格 ModelJson 与 MiddleJson。"""
    from docvortex.analyzers import native as flash_model

    events: list[str] = []
    source_model_list = [
        [
            {
                "type": BlockType.TEXT,
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "content": "第一页 \\(x+y\\)",
                "lines": [{"bbox": [0.0, 0.0, 1.0, 1.0]}],
            }
        ],
        [
            {
                "type": BlockType.IMAGE,
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "angle": 0,
            }
        ],
        [
            {
                "type": BlockType.EQUATION,
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "angle": 90,
                "content": "z",
            }
        ],
    ]
    fake_pdf_doc = MagicMock()
    fake_pdf_doc.page_count = len(source_model_list)
    fake_pdf_doc.bytes = b"fake-pdf"
    fake_pdf_doc.page_size.return_value = (40, 20)
    fake_pdf_doc.__getitem__.side_effect = lambda page_idx: MagicMock(page_idx=page_idx)

    def fake_document_close() -> None:
        """记录 Flash PDF 文档关闭顺序。"""
        events.append("document_close")

    fake_pdf_doc.close.side_effect = fake_document_close
    fake_pdf_model = MagicMock(spec=["predict"])

    def fake_pdf_predict(_document: MagicMock) -> list[list[dict[str, object]]]:
        """记录 PdfModel 推理顺序并返回完整模型结果。"""
        events.append("pdf_predict")
        return source_model_list

    fake_pdf_model.predict.side_effect = fake_pdf_predict
    rendered_images: list[Image.Image] = []
    requested_ranges: list[tuple[int, int]] = []

    def fake_load_images_for_window(
        pdf_bytes: bytes,
        *,
        start_page_id: int,
        end_page_id: int,
        image_type: str,
        timeout: int | None = None,
        threads: int | None = None,
    ) -> list[dict[str, Image.Image]]:
        """按请求范围生成测试页图，并记录窗口以验证分段与释放行为。"""
        assert pdf_bytes == b"fake-pdf"
        assert image_type == "pil_img"
        events.append("render_window")
        requested_ranges.append((start_page_id, end_page_id))
        window_images = [
            Image.new("RGB", (40, 20), (page_idx * 40, 100, 160)) for page_idx in range(start_page_id, end_page_id + 1)
        ]
        rendered_images.extend(window_images)
        return [{"img_pil": image} for image in window_images]

    original_attach_visual_block_images = visuals._attach_prepared_visual_block_images

    def tracked_attach_visual_block_images(*args: object, **kwargs: object) -> None:
        """记录视觉块补图顺序并调用真实实现。"""
        events.append("attach_visual")
        original_attach_visual_block_images(*args, **kwargs)  # type: ignore[arg-type]

    def fake_render_crops(
        pdf_bytes: bytes,
        prepared_pages: list[list[tuple[int, dict[str, object]]]],
        start_page_id: int,
        end_page_id: int,
        timeout: float | None = None,
        threads: int | None = None,
        *,
        session: object | None = None,
        dpi: int,
        auto_upscale: bool,
        max_upscale_dpi: int,
    ) -> list[list[tuple[int, object]]]:
        """在当前裁图进程边界提供固定页图，保留真实编码、窗口顺序与释放断言。"""
        page_images = fake_load_images_for_window(
            pdf_bytes,
            start_page_id=start_page_id,
            end_page_id=end_page_id,
            image_type="pil_img",
            timeout=timeout,
            threads=threads,
        )
        try:
            tracked_attach_visual_block_images(prepared_pages, page_images, start_page_id)
            return [[(index, block.get("image_base64")) for index, block in page] for page in prepared_pages]
        finally:
            for item in page_images:
                item["img_pil"].close()

    original_normalize_model_list = normalization._normalize_pdf_model_list

    def tracked_normalize_model_list(model_list: list[list[dict[str, object]]]) -> None:
        """记录 PDF model_list 规范化顺序并调用真实实现。"""
        events.append("normalize_model_list")
        original_normalize_model_list(model_list)  # type: ignore[arg-type]

    perf_counter_values = iter([30.0, 33.0])

    def fake_perf_counter() -> float:
        """返回稳定计时值并记录计时调用顺序。"""
        value = next(perf_counter_values)
        events.append(f"timer_{value}")
        return value

    monkeypatch.setattr(pipeline, "PDFDocument", lambda _: fake_pdf_doc)
    monkeypatch.setattr(window, "_configured_window_size", lambda default: 2)
    monkeypatch.setattr("docvortex.document.pdf.images.load_images_from_pdf_bytes_range", fake_load_images_for_window)
    monkeypatch.setattr("docvortex.document.pdf.images._load_visual_crops_from_pdf_bytes_range", fake_render_crops)
    monkeypatch.setattr(visuals, "_attach_prepared_visual_block_images", tracked_attach_visual_block_images)
    monkeypatch.setattr(pipeline, "_normalize_pdf_model_list", tracked_normalize_model_list)
    monkeypatch.setattr(pipeline, "time", SimpleNamespace(perf_counter=fake_perf_counter))
    monkeypatch.setattr(flash_model, "PdfModel", MagicMock(return_value=fake_pdf_model))

    middle_json, model_json = analyze.doc_analyze(
        b"fake-pdf",
        effort="flash",
        parse_mode="txt",
        page_index_map=[7, 8, 9],
    )

    assert isinstance(middle_json, MiddleJson)
    assert isinstance(model_json, ModelJson)
    assert middle_json.is_full_document is False
    assert [page.page_idx for page in middle_json.pages] == [7, 8, 9]
    assert model_json.pages == source_model_list
    assert model_json.page_index_map == [7, 8, 9]
    assert model_json.is_full_document is False
    assert requested_ranges == [(1, 1), (2, 2)]
    assert inline_text(model_json.pages[0][0]["content"]) == "第一页 x+y"
    assert [span["content"] for span in model_json.pages[0][0]["content"] if span.get("type") == "equation_inline"] == ["x+y"]
    # 模拟上游返回非空公式，验证 MinerU 不按 Flash 档位重复清空模型内容。
    assert model_json.pages[2][0]["content"] == "z"
    assert middle_json.pages[2].blocks[0].content == "z"
    assert model_json.pages[2][0]["type"] == BlockType.EQUATION
    assert middle_json.pages[2].blocks[0].type == BlockType.EQUATION
    assert "interline_equation" not in middle_json.to_json()
    assert "image_base64" not in model_json.pages[0][0]
    for block in (model_json.pages[1][0], model_json.pages[2][0]):
        crop_image = _decode_webp_data_uri(block["image_base64"])
        crop_image.close()
    for image in rendered_images:
        with pytest.raises(ValueError, match="closed image"):
            image.getpixel((0, 0))

    fake_pdf_model.predict.assert_called_once_with(fake_pdf_doc)
    fake_pdf_doc.close.assert_called_once_with()
    assert events == [
        "timer_30.0",
        "pdf_predict",
        "render_window",
        "attach_visual",
        "render_window",
        "attach_visual",
        "normalize_model_list",
        "timer_33.0",
        "document_close",
    ]
    assert not hasattr(analyze, "append_pages")


def test_pdf_output_delegates_text_cleanup_after_span_and_metadata_processing(monkeypatch: pytest.MonkeyPatch) -> None:
    """宿主只负责协议清理和 Span 构造，可见英数统一交给 DocVortex。"""
    original = normalization.normalize_pdf_model_text
    calls = []

    def normalize(pages: list[list[dict[str, object]]]) -> None:
        """在实际委托边界核对原始全角文字尚在、元数据已清理且公式已成为 Span。"""
        calls.append(pages)
        assert pages[0][0]["type"] == BlockType.TEXT
        assert "angle" not in pages[0][0]
        assert [span["type"] for span in pages[0][0]["content"]] == ["text", "equation_inline"]
        assert pages[0][0]["content"][0]["content"] == "Ａ１ "
        original(pages)

    monkeypatch.setattr(normalization, "normalize_pdf_model_text", normalize)
    pages = [
        [
            {"type": RAW_PHONETIC, "content": r"Ａ１ \(Ｂ２\)", "angle": 90, "lines": [{"bbox": [0.1, 0.1, 0.9, 0.2]}]},
            {"type": BlockType.TABLE, "content": "<table><tr><td>Ｃ３<eq>Ｄ４</eq></td></tr></table>"},
            {"type": RAW_ALGORITHM, "content": [{"type": "text", "content": "Ｅ５"}]},
        ]
    ]
    normalization._normalize_pdf_model_list(pages)
    assert len(calls) == 1 and calls[0] is pages
    assert inline_text(pages[0][0]["content"]) == "A1 Ｂ２"
    assert pages[0][1]["content"] == "<table><tr><td>C3<eq>Ｄ４</eq></td></tr></table>"
    assert pages[0][2]["content"] == [{"type": "text", "content": "Ｅ５"}]
