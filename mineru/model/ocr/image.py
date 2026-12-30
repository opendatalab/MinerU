# Copyright (c) Opendatalab. All rights reserved.
"""OCR 输入图像解码、遮罩与旋转裁剪。"""

from __future__ import annotations
from docvortex.image import decode_image, perspective_matrix, resize_image, warp_image


from typing import Any

import numpy as np
from docvortex.geometry import normalize_to_int_bbox

from .geometry import is_bbox_aligned_rect

TEXT_REC_ROTATE_RATIO = 1.5


def rgb_to_bgr(img: np.ndarray) -> np.ndarray:
    """为模型输入交换 RGB/BGR 通道，忽略 alpha 并返回独立连续数组。"""
    if img.dtype not in (np.uint8, np.uint16, np.float32) or img.size == 0:
        raise ValueError("Model input expects a non-empty uint8, uint16 or float32 image")
    if img.ndim == 2:
        return np.repeat(img[:, :, None], 3, axis=2)
    if img.ndim == 3 and img.shape[2] == 1:
        return np.repeat(img, 3, axis=2)
    if img.ndim == 3 and img.shape[2] in (3, 4):
        return img[:, :, 2::-1].copy(order="C")
    raise ValueError(f"Unsupported model input image shape: {img.shape}")


def img_decode(content: bytes) -> Any:
    """通过共享图像接口解码字节，保留 BGR、alpha 和原始位深。"""

    return decode_image(content)


def check_img(img: bytes | np.ndarray) -> Any:
    """统一字节与灰度图输入为 OCR 可处理的图像数组。"""
    if isinstance(img, bytes):
        img = img_decode(img)
    if isinstance(img, np.ndarray) and len(img.shape) == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    return img


def alpha_to_color(img: np.ndarray, alpha_color: tuple[int, int, int] = (255, 255, 255)) -> np.ndarray:
    """把带透明通道的图像合成到指定纯色背景。"""
    if len(img.shape) == 3 and img.shape[2] == 4:
        blue, green, red, alpha_channel = (img[:, :, index] for index in range(4))
        alpha = alpha_channel / 255
        red = (alpha_color[0] * (1 - alpha) + red * alpha).astype(np.uint8)
        green = (alpha_color[1] * (1 - alpha) + green * alpha).astype(np.uint8)
        blue = (alpha_color[2] * (1 - alpha) + blue * alpha).astype(np.uint8)
        img = np.stack((blue, green, red), axis=2)
    return img


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """将 OCR 输入图像统一合成到白色背景。"""
    return alpha_to_color(image, (255, 255, 255))


def mask_formula_regions_for_ocr_det(
    bgr_image: np.ndarray,
    mask_boxes: list[dict[str, Any]] | None,
    *,
    in_place: bool = False,
) -> np.ndarray:
    """将公式区域涂白后再做 OCR 检测，避免公式框干扰文本检测。"""
    if not mask_boxes:
        return bgr_image

    masked_image = bgr_image if in_place else bgr_image.copy()
    image_h, image_w = masked_image.shape[:2]
    for mask_box in mask_boxes:
        bbox = mask_box.get("bbox")
        if bbox is None:
            continue
        int_bbox = normalize_to_int_bbox(bbox, image_size=(image_h, image_w))
        if int_bbox is None:
            continue
        x0, y0, x1, y1 = int_bbox
        masked_image[y0:y1, x0:x1] = 255
    return masked_image


def get_rotate_crop_image(img: np.ndarray, points: np.ndarray, *, rotate_perspective: bool = True) -> np.ndarray | None:
    """裁剪四边形，退化框返回 None，透视裁图保留既有的高纵横比转正规则。"""
    assert len(points) == 4, "shape of points must be 4*2"
    img_crop_width = int(max(np.linalg.norm(points[0] - points[1]), np.linalg.norm(points[2] - points[3])))
    img_crop_height = int(max(np.linalg.norm(points[0] - points[3]), np.linalg.norm(points[1] - points[2])))
    # 在轴对齐快捷路径之前过滤，避免跨整数边界的亚像素框被切成一列或一行像素。
    if img_crop_width < 1 or img_crop_height < 1:
        return None
    if is_bbox_aligned_rect(points):
        xmin = int(np.min(points[:, 0]))
        xmax = int(np.max(points[:, 0]))
        ymin = int(np.min(points[:, 1]))
        ymax = int(np.max(points[:, 1]))
        new_img = img[ymin:ymax, xmin:xmax].copy()
        if new_img.shape[0] > 0 and new_img.shape[1] > 0:
            return new_img

    pts_std = np.float32([[0, 0], [img_crop_width, 0], [img_crop_width, img_crop_height], [0, img_crop_height]])
    # 四边形裁图调用共享数值内核，轴对齐区域继续直接复制。

    matrix = perspective_matrix(points, pts_std)
    dst_img = warp_image(img, matrix, (img_crop_width, img_crop_height), border="replicate", interpolation="cubic")
    return rotate_vertical_crop_if_needed(dst_img) if rotate_perspective else dst_img


def rotate_vertical_crop_if_needed(
    crop_img: np.ndarray | None,
    rotate_ratio: float = TEXT_REC_ROTATE_RATIO,
    *,
    clockwise: bool = False,
) -> np.ndarray | None:
    """在裁图明显竖长时旋转九十度供文字识别。"""
    if crop_img is None or crop_img.size == 0:
        return crop_img
    crop_height, crop_width = crop_img.shape[:2]
    if crop_width == 0:
        return crop_img
    if crop_height / crop_width >= rotate_ratio:
        return np.rot90(crop_img, -1 if clockwise else 1)
    return crop_img


def _recognition_width(max_wh_ratio: float, image_shape: tuple[int, int, int], min_width: int, max_width: int) -> int:
    """按批内最大宽高比计算目标宽度，保留最小画布和超长行上限。"""
    _, height, width = image_shape
    ratio = max(max_wh_ratio, width / height)
    return max(min(int(height * ratio), max_width), min_width)


def recognition_batches(
    ratios: list[float],
    batch_size: int,
    *,
    split_wide_batches: bool,
    image_shape: tuple[int, int, int],
    min_width: int = 16,
    max_width: int = 2560,
) -> list[np.ndarray]:
    """按宽高比分批。正文短行补零过多会改变识别结果，只拆原批次中过短的前缀。"""
    order = np.argsort(np.asarray(ratios))
    batches = []
    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]
        if split_wide_batches and len(rows) > 1:
            width = _recognition_width(ratios[rows[-1]], image_shape, min_width, max_width)
            # 仅当与长行混批会额外补零超过画布的 2/3 时拆分，保留其余行的批宽及后续批次边界。
            cut = 0
            while 3 * _recognition_width(ratios[rows[cut]], image_shape, min_width, max_width) < width:
                cut += 1
            if cut:
                batches.append(rows[:cut])
                rows = rows[cut:]
        batches.append(rows)
    return batches


def _resize_recognition_strip(img: np.ndarray, channels: int, height: int, width: int, min_width: int) -> np.ndarray:
    """按单行宽高比缩放有效像素，批内剩余宽度由调用方补零。"""
    if img.ndim != 3 or img.shape[2] != channels or min(img.shape[:2]) <= 0:
        raise ValueError("OCR recognition expects a non-empty HWC image")
    resized_width = min(width, max(int(np.ceil(height * img.shape[1] / img.shape[0])), min_width))
    return resize_image(img, (resized_width, height))


def resize_text_recognition_image(
    img: np.ndarray,
    max_wh_ratio: float,
    image_shape: tuple[int, int, int],
    min_width: int = 16,
    max_width: int = 2560,
) -> np.ndarray:
    """共用 OCR 识别缩放、宽度边界和归一化，保持现有 Torch 浮点计算顺序。"""
    channels, height, _ = image_shape
    width = _recognition_width(max_wh_ratio, image_shape, min_width, max_width)
    resized = _resize_recognition_strip(img, channels, height, width, min_width) / 127.5 - 1
    padded = np.zeros((channels, height, width), dtype=np.float32)
    padded[:, :, : resized.shape[1]] = resized.transpose(2, 0, 1)
    return padded


def resize_text_recognition_batch(
    images: list[np.ndarray],
    max_wh_ratio: float,
    image_shape: tuple[int, int, int],
    min_width: int = 16,
    max_width: int = 2560,
) -> np.ndarray:
    """一次分配连续的 NCHW 批输入，直接写入有效像素和右侧零填充。"""
    channels, height, _ = image_shape
    width = _recognition_width(max_wh_ratio, image_shape, min_width, max_width)
    batch = np.empty((len(images), channels, height, width), dtype=np.float32)
    for row, img in zip(batch, images, strict=True):
        resized = _resize_recognition_strip(img, channels, height, width, min_width)
        end = resized.shape[1]
        pixels = row[:, :, :end]
        if resized.dtype == np.uint8:
            # uint8 的 256 个取值均与原公式转 FP32 后逐位相同，其他类型保留原运算顺序。
            pixels[:] = resized.transpose(2, 0, 1)
            pixels -= np.float32(127.5)
            pixels /= np.float32(127.5)
        else:
            pixels[:] = (resized / 127.5 - 1).transpose(2, 0, 1)
        row[:, :, end:] = 0
    return batch


def get_rotate_crop_image_for_text_rec(
    img: np.ndarray, points: np.ndarray, *, vertical_clockwise: bool = False
) -> np.ndarray | None:
    """轴对齐框和透视框均先保留原方向，再按识别方向统一回正一次。"""
    crop = get_rotate_crop_image(img, points, rotate_perspective=False)
    return rotate_vertical_crop_if_needed(crop, clockwise=vertical_clockwise)


__all__ = [
    "TEXT_REC_ROTATE_RATIO",
    "alpha_to_color",
    "check_img",
    "get_rotate_crop_image",
    "get_rotate_crop_image_for_text_rec",
    "img_decode",
    "mask_formula_regions_for_ocr_det",
    "preprocess_image",
    "recognition_batches",
    "resize_text_recognition_batch",
    "resize_text_recognition_image",
    "rgb_to_bgr",
    "rotate_vertical_crop_if_needed",
]
