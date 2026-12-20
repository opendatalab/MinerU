# Copyright (c) Opendatalab. All rights reserved.
"""按 PP-DocLayoutV4 页级几何同步矫正 OCR 页图和版面四角点。"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from docvortex.image import warp_image
from PIL import Image

__all__ = [
    "DEFAULT_CONF_THRESH",
    "DEFAULT_MIN_KEYSTONE",
    "DEFAULT_MIN_ROLL",
    "DEFAULT_MIN_SHEAR",
    "PageCorrection",
    "RectifiedGeometry",
    "RectifiedPage",
    "build_page_homography",
    "keystone_deg",
    "plan_page_correction",
    "project_raw_layout_prediction",
    "rectify_page_image",
    "split_roll",
    "transform_points_projective",
]

DEFAULT_CONF_THRESH = 0.9
DEFAULT_MIN_ROLL = 2.0
DEFAULT_MIN_SHEAR = 2.0
DEFAULT_MIN_KEYSTONE = 2.0
_MIN_DENOM = 0.15
_MAX_TILT = 1.5
_MAX_RECTIFIED_SIDE = 4096
_ALIGNED_LAYOUT_DEG = 0.5  # 百像素内偏移不足一像素，才认为版面已端正。


class PageCorrection(NamedTuple):
    """整页联合变换，以及无法应用联合变换时仍可执行的无损直角旋转。"""

    homography: np.ndarray | None = None
    rot90_k: int = 0


class RectifiedGeometry(NamedTuple):
    """只保留逻辑页尺寸和归一化逆变换，窗口关闭后无需持有像素。"""

    logical_page_size: tuple[float, float]
    to_source: list[list[float]]
    joint: bool


class RectifiedPage(NamedTuple):
    """矫正页图、逻辑宽高及原始像素坐标到新画布的映射。"""

    image_pil: Image.Image
    np_image: np.ndarray
    scale: float
    logical_page_size: tuple[float, float]
    matrix: np.ndarray
    correction: PageCorrection

    def geometry(self, original_size: tuple[int, int]) -> RectifiedGeometry:
        """将原图与新画布的实际宽高折入逆矩阵，保留定框平移和补偿缩放。"""
        width, height = original_size
        inverse = np.diag([1 / width, 1 / height, 1]) @ np.linalg.inv(self.matrix) @ np.diag([*self.image_pil.size, 1])
        return RectifiedGeometry(self.logical_page_size, inverse.tolist(), self.correction.homography is not None)


def split_roll(roll: float) -> tuple[int, float]:
    """将旋转角拆成最近的直角象限和剩余偏转角。"""
    n = int(round(float(roll) / 90.0))
    return n % 4, float(roll) - 90.0 * n


def keystone_deg(shape: Sequence[int], kx: float, ky: float) -> float:
    """按原图宽高比估计透视变换引起的最大页边倾角。"""
    h, w = shape[:2]
    if w <= 0 or h <= 0:
        return 0.0
    return math.degrees(max(math.atan(abs(kx) * h / (2.0 * w)), math.atan(abs(ky) * w / (2.0 * h))))


def _unpack(warp_params: Sequence[float]) -> tuple[float, float, float, float, float]:
    """仅提供旋转和置信度时，缺失的剪切与透视参数按零处理。"""
    roll, conf, shear, kx, ky = ([float(v) for v in warp_params] + [0.0] * 3)[:5]
    return roll, conf, shear, kx, ky


def build_page_homography(
    shape: Sequence[int],
    warp_params: Sequence[float],
    min_roll: float = 0.3,
    min_shear: float = 0.3,
    min_tilt: float = 0.005,
    max_tilt: float = _MAX_TILT,
) -> np.ndarray | None:
    """在居中的正方形画布上依次应用透视、旋转和剪切，再恢复目标宽高比。"""
    h, w = shape[:2]
    if w <= 0 or h <= 0 or len(warp_params) < 2:
        return None
    roll, _, shear, kx, ky = _unpack(warp_params)
    side = float(max(w, h))
    m = np.eye(3)
    if min_tilt <= max(abs(kx), abs(ky)) <= max_tilt:
        half = 0.5 * (abs(kx) + abs(ky))
        if 1.0 - half < _MIN_DENOM:
            factor = (1.0 - _MIN_DENOM) / half
            kx, ky = kx * factor, ky * factor
        m[2, :2] = (kx / side, ky / side)
    if abs(roll) >= min_roll:
        angle = math.radians(roll)
        c, s = math.cos(angle), math.sin(angle)
        m = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ m
    if abs(shear) >= min_shear:
        m = np.array([[1, math.tan(math.radians(shear)), 0], [0, 1, 0], [0, 0, 1]]) @ m
    if np.allclose(m, np.eye(3)):
        return None

    out_w, out_h = (h, w) if split_roll(roll)[0] % 2 else (w, h)
    sq_in = np.diag([side / w, side / h, 1.0])
    sq_out = np.diag([side / out_w, side / out_h, 1.0])
    ctr = np.array([[1.0, 0.0, -side / 2], [0.0, 1.0, -side / 2], [0.0, 0.0, 1.0]])
    return np.linalg.inv(sq_out) @ np.linalg.inv(ctr) @ m @ ctr @ sq_in


def plan_page_correction(
    shape: Sequence[int],
    warp_params: Sequence[float] | None,
    *,
    conf_thresh: float = DEFAULT_CONF_THRESH,
    min_roll: float = DEFAULT_MIN_ROLL,
    min_shear: float = DEFAULT_MIN_SHEAR,
    min_keystone: float = DEFAULT_MIN_KEYSTONE,
) -> PageCorrection | None:
    """显著形变使用整组联合预测，否则只执行可信的直角旋转。"""
    if warp_params is None or len(warp_params) < 2 or not all(map(math.isfinite, warp_params)):
        return None
    roll, conf, shear, kx, ky = _unpack(warp_params)
    if conf < conf_thresh:
        return None
    q, residual = split_roll(roll)
    if abs(residual) >= min_roll or abs(shear) >= min_shear or keystone_deg(shape, kx, ky) >= min_keystone:
        matrix = build_page_homography(shape, warp_params, min_roll=0.0, min_shear=0.0, min_tilt=0.0)
        if matrix is not None:
            return PageCorrection(homography=matrix, rot90_k=(-q) % 4)
    return PageCorrection(rot90_k=(-q) % 4) if q else None


def transform_points_projective(points: np.ndarray, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """批量投影末维为 xy 的点，标出分母为正且结果有限的坐标。"""
    matrix = np.asarray(matrix, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        homogeneous = np.asarray(points, dtype=np.float64) @ matrix[:, :2].T + matrix[:, 2]
        denom = homogeneous[..., 2]
        projected = homogeneous[..., :2] / denom[..., None]
    valid = (denom > 1e-6) & np.isfinite(denom) & np.isfinite(projected).all(axis=-1)
    return projected, valid


def _quad_areas(quads: np.ndarray) -> np.ndarray:
    """用鞋带公式批量计算有序四角点包围的面积。"""
    x, y = np.asarray(quads, dtype=np.float64).transpose(2, 0, 1)
    return 0.5 * np.abs((x * np.roll(y, -1, axis=1) - y * np.roll(x, -1, axis=1)).sum(axis=1))


def _would_skew_aligned_layout(quads: np.ndarray, warped: np.ndarray) -> bool:
    """只拦截把原本端正的版面拉歪的投影。按原边长加权，直角旋转不影响偏角。"""
    edges = np.abs(np.roll(quads, -1, axis=1) - quads)
    weights = np.linalg.norm(edges, axis=-1)

    def mean_angle(sides: np.ndarray) -> float:
        """计算各边与最近的水平轴或垂直轴的平均夹角。"""
        angles = np.arctan2(sides.min(axis=-1), sides.max(axis=-1))
        return math.degrees(float(np.average(angles, weights=weights)))

    before = mean_angle(edges)
    if before > _ALIGNED_LAYOUT_DEG:
        return False
    projected = np.abs(np.roll(warped, -1, axis=1) - warped)
    return mean_angle(projected) > before


def _frame_homography(
    shape: Sequence[int], matrix: np.ndarray, quads: np.ndarray | None
) -> tuple[np.ndarray, tuple[int, int], float] | None:
    """按整页投影定框，复用投影后的版面框检查倾斜并补偿文字缩小。"""
    h, w = shape[:2]
    side = max(w, h)
    corners, valid = transform_points_projective(np.array([[0, 0], [w, 0], [w, h], [0, h]]), matrix)
    if not valid.all():
        return None
    lower, upper = corners.min(axis=0), corners.max(axis=0)
    raw_w, raw_h = upper - lower
    if not np.isfinite([raw_w, raw_h]).all() or min(raw_w, raw_h) < 2 or max(raw_w, raw_h) > 2.5 * side:
        return None
    scale = 1.0
    if quads is not None and len(quads):
        warped, valid = transform_points_projective(quads, matrix)
        keep = valid.all(axis=1)
        quads, warped = quads[keep], warped[keep]
        src_area, dst_area = _quad_areas(quads), _quad_areas(warped)
        nonempty = (src_area > 0) & (dst_area > 0)
        if nonempty.any():
            if _would_skew_aligned_layout(quads[nonempty], warped[nonempty]):
                return None
            ratio = float(np.median(np.sqrt(src_area[nonempty] / dst_area[nonempty])))
            if ratio > 1.05:
                scale = min(ratio, 1.5)

    max_side = min(_MAX_RECTIFIED_SIDE, max(2400, round(side * 1.5)))
    scale = min(scale, float(max_side / max(raw_w, raw_h)))
    size = (max(2, round(raw_w * scale)), max(2, round(raw_h * scale)))
    frame = np.array([[scale, 0, -lower[0] * scale], [0, scale, -lower[1] * scale], [0, 0, 1]])
    return frame @ matrix, size, scale


def rectify_page_image(
    pil_image: Image.Image,
    np_image: np.ndarray,
    scale: float,
    correction: PageCorrection,
    quads: np.ndarray | None = None,
) -> RectifiedPage | None:
    """同步更新整页 RGB 像素、几何映射和渲染比例，联合变换被否决时保留可信的直角旋转。"""
    h, w = np_image.shape[:2]
    if pil_image.size != (w, h) or not math.isfinite(scale) or scale <= 0:
        return None
    if np_image.ndim != 3 or np_image.shape[2] != 3 or np_image.dtype != np.uint8:
        np_image = np.asarray(pil_image.convert("RGB"))
    new_scale = float(scale)
    frame = None
    if correction.homography is not None:
        frame = _frame_homography(np_image.shape, correction.homography, quads)
    if frame is None:
        k = correction.rot90_k % 4
        if not k:
            return None
        correction = PageCorrection(rot90_k=k)
        # 连续坐标使用整页宽高平移，使像素中心与 np.rot90 严格对应。
        rotations = {
            1: [[0, 1, 0], [-1, 0, w], [0, 0, 1]],
            2: [[-1, 0, w], [0, -1, h], [0, 0, 1]],
            3: [[0, -1, h], [1, 0, 0], [0, 0, 1]],
        }
        matrix = np.array(rotations[k], dtype=np.float64)
        pixels = np.ascontiguousarray(np.rot90(np_image, k))
    else:
        matrix, size, page_scale = frame
        # 版面矩阵映射连续边界，仅在采样时将整数像素索引与像素中心互转。
        shift_up = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
        shift_down = np.array([[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]])
        sample_matrix = shift_down @ matrix @ shift_up
        pixels = warp_image(
            np.ascontiguousarray(np_image),
            sample_matrix,
            size,
            interpolation="linear",
            border="constant",
            value=255,
        )
        new_scale *= page_scale

    image = Image.fromarray(pixels)
    logical_size = (image.width / new_scale, image.height / new_scale)
    return RectifiedPage(image, pixels, new_scale, logical_size, matrix, correction)


def project_raw_layout_prediction(raw_prediction: dict[str, np.ndarray], matrix: np.ndarray) -> dict[str, np.ndarray]:
    """按原阅读顺序保留四角均有效的候选，用投影后的四角重建外接框。"""
    if "candidate_quads" in raw_prediction:
        from ....model.layout.pp_doclayout_v4_base import DEFAULT_CLASS_THRESHOLDS
        from ....model.layout.reading_order import decode_layout

        # 图片恢复和公式竞争都依赖形状。在新画布上复用首次推理的分数与阅读顺序头。
        warped, valid = transform_points_projective(raw_prediction["candidate_quads"], matrix)
        keep = valid.all(axis=1)
        return decode_layout(
            raw_prediction["candidate_labels"][keep],
            raw_prediction["candidate_scores"][keep],
            warped[keep],
            raw_prediction["candidate_queries"][keep],
            raw_prediction["candidate_relative"],
            raw_prediction["candidate_successor"],
            DEFAULT_CLASS_THRESHOLDS,
        )
    original = raw_prediction["quads"]
    if not len(original):
        return {**raw_prediction, "boxes": np.empty((0, 4)), "quads": np.empty((0, 4, 2))}
    warped, valid = transform_points_projective(original, matrix)
    keep = valid.all(axis=1)
    quads = warped[keep]
    return {
        **raw_prediction,
        "quads": quads,
        "boxes": np.concatenate([quads.min(axis=1), quads.max(axis=1)], axis=1),
        **{key: raw_prediction[key][keep] for key in ("scores", "labels", "order_seq")},
    }
