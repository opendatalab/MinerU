# Copyright (c) Opendatalab. All rights reserved.
"""为 OCR 识别选择块图。矩阵只在窗口内使用，版面与公开坐标保留在最终页面。"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from itertools import pairwise
from typing import Any, NamedTuple

import numpy as np
from docvortex.geometry import calculate_overlap_area_2_minbox_area_ratio as _overlap_ratio
from docvortex.geometry import normalize_to_int_bbox
from docvortex.image import gray_image, label_components, minimum_rectangle, perspective_matrix, warp_image
from PIL import Image

from ....model.layout.pp_doclayout_v4_base import PP_DOCLAYOUT_V4_LABELS
from .constants import PIPELINE_DET_TYPE, VLM_LAYOUT_LABEL_MAP
from .model_inputs import _normalize_layout_bbox_to_unit
from .rectify import RectifiedPage, quarter_turn_matrix, transform_points_projective

__all__ = [
    "BlockCrop",
    "BlockCrops",
    "MixedOrientationCandidate",
    "RecognitionPage",
    "build_block_crops",
    "build_overlap_mask_crops",
    "collect_mixed_orientation_candidates",
    "prepare_formula_crops",
    "select_mixed_orientation_crops",
]

_Box = tuple[int, int, int, int]
_Ink = list[tuple[float, float]]
_MIN_FLAT_DROP = 12.0  # 当前页横边平均落差，只限制拉平，不限制短块回取。
_MIN_TILT_DAMAGE = 2.0  # 整页或局部变换使字行倾斜加重至少两度才触发保护。
_MIN_FLAT_GAIN = 0.5  # 拉平相对已验证的原图还需改善至少半度，避免无收益插值。
_MIXED_ORIENTATION_LABELS = frozenset({"number"})
_MIXED_ORI_MIN_SCORE = 0.90
_MIXED_ORI_ZERO_PRIORITY = 0.90
_MIXED_ORI_MIN_MARGIN = 0.15
_CENTER = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
_CORNER = np.array([[1.0, 0.0, -0.5], [0.0, 1.0, -0.5], [0.0, 0.0, 1.0]])


class BlockCrop(NamedTuple):
    """矩阵始终从最终页矩形映射到识别图。source 可保存原图回取或一次采样得到的 RGB 裁片。"""

    matrix: np.ndarray
    size: tuple[int, int]
    source: np.ndarray | None = None

    def render(self, pixels: np.ndarray) -> np.ndarray:
        """已有识别图直接返回，否则对输入裁片采样并保留其通道顺序。"""
        if self.source is not None:
            return self.source
        return warp_image(
            pixels, _CORNER @ self.matrix @ _CENTER, self.size, interpolation="linear", border="constant", value=255
        )


BlockCrops = dict[_Box, BlockCrop]


class MixedOrientationCandidate(NamedTuple):
    """按窗口页号保存待比较的矫正页裁片和未旋转的原图方案。"""

    page_offset: int
    box: _Box
    current: np.ndarray
    plan: BlockCrop


class RecognitionPage:
    """仅供外部版面抽取使用的 RGB 页视图，保持原尺寸，按实际裁剪范围取识别图。"""

    def __init__(self, page: Image.Image, crops: BlockCrops) -> None:
        """借用窗口页图，不接管原图生命周期。"""
        self.page = page
        self.size = page.size
        self.mode = page.mode
        self.crops = crops

    def crop(self, box: tuple[float, float, float, float]) -> Image.Image:
        """与 PIL 采用一致的像素取整。未命中时原样交给页图裁剪。"""
        plan = self.crops.get(tuple(map(round, box)))
        if plan is None:
            return self.page.crop(box)
        if plan.source is not None:
            return Image.fromarray(plan.source)
        with self.page.crop(box) as patch:
            return Image.fromarray(plan.render(np.asarray(patch)))


def _angle(quad: np.ndarray) -> float:
    """在同一边序下计算两条横边合向量的偏转角，顺时针为正。"""
    dx, dy = quad[1] - quad[0] + quad[2] - quad[3]
    return math.degrees(math.atan2(dy, dx))


def _ink_profile(patch: np.ndarray) -> _Ink | None:
    """分别在两个灰度阈值下测量墨迹外包络方向和水平投影集中度。"""
    gray = gray_image(patch) if patch.ndim == 3 else patch
    low, high = int(gray.min()), int(gray.max())
    if high - low < 64:
        return None
    profile = []
    for fraction in (0.5, 0.7):
        mask = gray < low + (high - low) * fraction
        if mask[[0, -1]].any() or mask[:, [0, -1]].any():
            return None
        # 只保留每列最高和最低的点，不改变最小外接矩形。
        x = np.flatnonzero(mask.any(axis=0))
        if len(x) < 8 or x[-1] - x[0] < gray.shape[1] / 2:
            return None
        y = np.concatenate((mask.argmax(axis=0)[x], len(mask) - 1 - mask[::-1].argmax(axis=0)[x]))
        rect = minimum_rectangle(np.column_stack((np.tile(x, 2), y)))
        tilt = (rect[2] + 45) % 90 - 45
        if abs(tilt) > 30 or min(rect[1]) < 4:
            return None
        # 上下标或不同长度的多行文本会干扰外包络。用各行墨迹量独立复核，
        # 平方和随等比缩放呈三次方变化，除以墨迹面积的 3/2 次方消除尺度影响。
        rows = mask.sum(axis=1)
        concentration = float(rows @ rows) / float(rows.sum()) ** 1.5
        profile.append((tilt, concentration))
    return profile


def _improves_ink(candidate: _Ink, baseline: _Ink, min_gain: float) -> bool:
    """两次二值化均支持字行更集中，且最不利的角度估计也有足够收益。"""
    return min(abs(a) for a, _ in baseline) >= max(abs(a) for a, _ in candidate) + min_gain and all(
        new > old for (_, new), (_, old) in zip(candidate, baseline, strict=True)
    )


def _prefer_source(original: np.ndarray, current: np.ndarray, delta: float) -> bool:
    """整页投影确实加重偏斜且前后实测变化与矩阵相符，才回用正向原图。"""
    before = _ink_profile(original)
    if before is None or any(abs(a + delta) < abs(a) + _MIN_TILT_DAMAGE for a, _ in before):
        return False
    after = _ink_profile(current)
    if after is None or not _improves_ink(before, after, _MIN_TILT_DAMAGE):
        return False
    return all(abs(b - a - delta) <= 2 for (a, _), (b, _) in zip(before, after, strict=True))


def _clean_edges(gray: np.ndarray, four: bool) -> bool:
    """在 31×31 邻域均值下测首末两行的墨迹，短行和独立公式同时检查左右。"""
    # 分离求和，复制边缘像素。使用整数阈值以复现均值取整后灰度差至少 26。
    side = 31
    area = side * side
    sums = gray
    for axis in (1, 0):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (side // 2 + 1, side // 2)
        acc = np.pad(sums, pad, mode="edge").cumsum(axis=axis, dtype=np.uint32)
        sums = acc[:, side:] - acc[:, :-side] if axis else acc[side:] - acc[:-side]
        del acc
    cutoff = gray.astype(np.uint32)
    cutoff *= area
    cutoff += 26 * area - area // 2
    ink = sums >= cutoff
    edge = max(ink[:2].mean(), ink[-2:].mean())
    if four:
        edge = max(edge, ink[:, :2].mean(), ink[:, -2:].mean())
    return edge < 0.25 * ink.mean()


def _flat_geometry(q: np.ndarray, shape: tuple[int, ...]) -> BlockCrop | None:
    """从最终页矩形的局部四角计算识别图尺寸和映射，每边保留 6 px 实边。"""
    sides = np.roll(q, -1, axis=0) - q
    lengths = np.linalg.norm(sides, axis=1)
    if min(lengths) < 5:
        return None
    w, h = np.rint((lengths[:2] + lengths[2:]) / 2).astype(int)
    if w > 2 * shape[1] or h > 2 * shape[0]:
        return None
    size = int(w) + 12, int(h) + 12
    target = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    try:
        m = perspective_matrix(q.astype(np.float32), target)
    except (ValueError, np.linalg.LinAlgError):
        return None
    m[:2] += 6 * m[2]
    return BlockCrop(m, size)


def _choose_crop(patch: np.ndarray, q: np.ndarray, four: bool, original: BlockCrop | None) -> BlockCrop | None:
    """在已验证的原图或当前矩形上比较拉平收益，未通过切边保护时保留已有选择。"""
    plan = _flat_geometry(q, patch.shape)
    if plan is None:
        return original
    if original is not None and original.source is not None:
        # 只在两种候选竞争时组合映射。识别像素从原图采样一次，回写坐标仍用最终页矩阵。
        sampling = BlockCrop(plan.matrix @ np.linalg.inv(original.matrix), plan.size)
        pixels = sampling.render(original.source)
        plan = plan._replace(source=pixels)
        baseline = original.source
        target = gray_image(pixels)
    else:
        baseline = gray_image(patch)
        target = plan.render(baseline)
    if not _clean_edges(target, four):
        return original
    before = _ink_profile(baseline)
    after = _ink_profile(target) if before else None
    if original is not None:
        # 原图已证实优于整页结果，只有拉平进一步改善时才替换。
        return plan if before and after and _improves_ink(after, before, _MIN_FLAT_GAIN) else original
    # 当前矩形可能混入邻行。无法测角时沿用四角和切边证据，仅在实测明确变差时否决。
    if before and after and _improves_ink(before, after, _MIN_TILT_DAMAGE):
        return None
    return plan


def _crop_box(block: dict[str, Any], size: tuple[int, int], vlm: bool) -> _Box | None:
    """VLM 按 PIL 四舍五入，Basic 检测取整，MFR 直接使用像素框。"""
    if not vlm and block["label"] == "display_formula":
        return tuple(block["bbox"])
    unit = _normalize_layout_bbox_to_unit(block["bbox"], size)
    if unit is None:
        return None
    quantize = round if vlm else int
    return tuple(quantize(x * side) for x, side in zip(unit, size * 2, strict=True))


def _unique_block_lookup(blocks: list[dict[str, Any]], size: tuple[int, int], vlm: bool) -> dict[tuple[str, _Box], _Box]:
    """只索引裁图时像素框唯一且尚未指定旋转角的版面块。"""
    boxes = [_crop_box(b, size, vlm) for b in blocks]
    counts = Counter(boxes)
    return {
        (b["label"], tuple(b["bbox"])): box
        for b, box in zip(blocks, boxes, strict=True)
        if box and counts[box] == 1 and not b.get("angle")
    }


def _overlaps_text_tail(first: dict[str, Any], second: dict[str, Any]) -> bool:
    """只处理下方异类短块大半落入上方正文末尾的情形。"""
    if (
        first["label"] not in {"text", "abstract", "footnote"}
        or second["label"] not in {"text", "paragraph_title", "footnote", "figure_title", "vision_footnote"}
        or first["label"] == second["label"]
    ):
        return False
    a, b = first["bbox"], second["bbox"]
    x_tol = max(4.0, 0.02 * (a[2] - a[0]))
    height = a[3] - a[1]
    return (
        a[1] < b[1] < a[3] < b[3]
        and a[0] - x_tol <= b[0] < b[2] <= a[2] + x_tol
        and min(a[2], b[2]) - max(a[0], b[0]) >= 0.85 * (b[2] - b[0])
        and a[3] - b[1] <= 0.35 * height
        and b[1] - a[1] >= max(6.0, 0.5 * height)
        and _overlap_ratio(a, b) > 0.5
    )


def _overlaps_left_column(left: _Box, wide: _Box) -> bool:
    """宽行须横跨左栏窄高块并在右侧保留至少一半宽度。"""
    lw, lh = left[2] - left[0], left[3] - left[1]
    ww, wh = wide[2] - wide[0], wide[3] - wide[1]
    return (
        min(lw, lh, ww, wh) > 0
        and ww >= 2 * lw
        and lh >= 1.3 * wh
        and left[0] - 8 <= wide[0] < left[2] < wide[2]
        and wide[2] - left[2] >= 0.5 * ww
        and left[1] - 6 <= wide[1] < wide[3] <= left[3] + 6
        and _overlap_ratio(left, wide) > 0.35
    )


def _ink_free_mask(ink: np.ndarray, x: int, y: int, r: int, d: int) -> _Box | None:
    """只向遮罩内收缩至多两像素，所有内部切边两侧都须留白。"""

    def seam(rows: np.ndarray, edge: int, limit: int, step: int) -> int:
        """沿行查找最近的双行空带，找不到时让遮罩退化为空。"""
        if edge == 0 or edge == len(rows):
            return edge
        for cut in range(edge, limit, step)[:3]:
            if not rows[cut - 1 : cut + 1].any():
                return cut
        return limit

    y = seam(ink[:, x:r], y, d, 1)
    d = seam(ink[:, x:r], d, y, -1)
    if y >= d:
        return None
    r = seam(ink[y:d].T, r, x, -1)
    x = seam(ink[y:d].T, x, r, 1)
    if x >= r:
        return None
    # 按笔画高度检查两条内切边所在的完整空带，避免把高分辨率下的数字间隙当作分栏。
    band = ink[y:d]
    cols = band.any(axis=0)
    ink_rows = np.flatnonzero(band.any(axis=1))
    min_gutter = max(8, math.ceil(0.5 * int(ink_rows[-1] - ink_rows[0] + 1))) if len(ink_rows) else 8
    for cut in (x, r):
        if not 0 < cut < ink.shape[1]:
            continue
        left_ink = np.flatnonzero(cols[:cut])
        right_ink = np.flatnonzero(cols[cut:])
        if len(left_ink) and len(right_ink) and int(cut + right_ink[0] - left_ink[-1] - 1) < min_gutter:
            return None
    return x, y, r, d


def build_overlap_mask_crops(
    blocks: list[dict[str, Any]], pixels: np.ndarray, *, vlm: bool, existing: BlockCrops | None = None
) -> BlockCrops:
    """只在识别副本中遮白相邻块的重复区域，保留页图、版面框、公式和既有矫正方案。"""
    lookup = _unique_block_lookup(blocks, pixels.shape[1::-1], vlm)
    formulas = [b["bbox"] for b in blocks if b["label"] in {"inline_formula", "display_formula", "formula_number"}]
    masks: dict[_Box, list[_Box]] = {}

    def add_mask(target: _Box, other: _Box, inset: int = 0) -> None:
        """按实际裁片取交集，竖向末行额外留出一像素保护上一行的下伸笔画。"""
        if existing and target in existing:
            return
        x, y = max(target[0], other[0]), max(target[1], other[1] + inset)
        r, d = min(target[2], other[2]), min(target[3], other[3])
        if x >= r or y >= d or any(x < fx1 and r > fx0 and y < fy1 and d > fy0 for fx0, fy0, fx1, fy1 in formulas):
            return
        masks.setdefault(target, []).append((x, y, r, d))

    for first, second in pairwise(blocks):
        a, b = first["bbox"], second["bbox"]
        box_a = lookup.get((first["label"], tuple(a)))
        box_b = lookup.get((second["label"], tuple(b)))
        if box_a is None or box_b is None:
            continue
        if _overlaps_text_tail(first, second):
            add_mask(box_a, box_b, inset=1)
        if {first["label"], second["label"]} <= {"paragraph_title", "text"}:
            if _overlaps_left_column(a, b):
                add_mask(box_b, box_a)
            elif _overlaps_left_column(b, a):
                add_mask(box_a, box_b)

    crops = {}
    for box, regions in masks.items():
        x, y, r, d = box
        patch = pixels[y:d, x:r]
        gray = gray_image(patch)
        low, high = int(gray.min()), int(gray.max())
        if high - low < 32:
            continue
        bg = int(np.median(gray))
        if bg < 200:
            continue
        ink = np.abs(gray.astype(np.int16) - bg) > 16
        regions = [
            mask for x0, y0, x1, y1 in regions if (mask := _ink_free_mask(ink, x0 - x, y0 - y, x1 - x, y1 - y)) is not None
        ]
        if not regions:
            continue
        # 每块至多与前后两块相交，重复区域只扣一次，至少保留 15% 的裁片。
        covered = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in regions)
        if len(regions) == 2:
            a, b = regions
            covered -= max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        if covered > 0.85 * (r - x) * (d - y):
            continue
        patch = patch.copy()
        for x0, y0, x1, y1 in regions:
            patch[y0:y1, x0:x1] = 255
        crops[box] = BlockCrop(np.eye(3, dtype=np.float64), (r - x, d - y), patch)
    return crops


def _project_source_crop(
    source: np.ndarray, quad: np.ndarray, box: _Box, to_source: np.ndarray
) -> tuple[np.ndarray, BlockCrop] | None:
    """将四角投回指定源图，保留原像素和从最终页局部矩形到源裁片的映射。"""
    original, valid = transform_points_projective(quad, to_source)
    if not valid.all():
        return None
    # 消除单应矩阵往返产生的浮点尾差，避免整数边界向外多取一行或一列。
    bounds = normalize_to_int_bbox(original.round(8), image_size=source.shape[:2])
    if bounds is None:
        return None
    unit = _normalize_layout_bbox_to_unit(bounds, source.shape[1::-1])
    if unit is None:
        return None
    x, y, r, d = (round(v * side) for v, side in zip(unit, source.shape[1::-1] * 2, strict=True))
    before = source[y:d, x:r]
    if not before.size:
        return None
    # 局部矩形原点 -> 最终页 -> 源图 -> 源裁片原点。
    matrix = to_source.copy()
    matrix[:, 2] += matrix[:, :2] @ box[:2]
    matrix[:2] -= np.outer((x, y), matrix[2])
    return original, BlockCrop(matrix, (r - x, d - y), before.copy())


def _source_crop(source: np.ndarray, patch: np.ndarray, quad: np.ndarray, box: _Box, to_source: np.ndarray) -> BlockCrop | None:
    """先用同一块前后四角的方向差消除框本身的偏差，再用两个裁片的墨迹验证。"""
    projected = _project_source_crop(source, quad, box, to_source)
    if projected is None:
        return None
    original, plan = projected
    delta = _angle(quad) - _angle(original)
    if not _MIN_TILT_DAMAGE <= abs(delta) <= 30:
        return None
    return plan if plan.source is not None and _prefer_source(plan.source, patch, delta) else None


def _has_only_sideways_glyphs(patch: np.ndarray) -> bool:
    """仅当多个有效墨迹全都横卧时，保护矫正页上逐字竖排的页码。"""
    gray = gray_image(patch)
    low, high = int(gray.min()), int(gray.max())
    if high - low < 48:
        return False
    _, _, stats = label_components((gray < low + (high - low) * 0.5).astype(np.uint8))
    w, h, area = stats[1:, 2:5].T
    keep = (area >= max(8, 0.005 * gray.size)) & (w >= 3) & (h >= 3)
    return np.count_nonzero(keep) >= 2 and bool(np.all(h[keep] < 0.85 * w[keep]))


def collect_mixed_orientation_candidates(
    blocks: list[dict[str, Any]],
    prediction: dict[str, np.ndarray],
    original: np.ndarray,
    page: RectifiedPage | None,
    *,
    vlm: bool,
    existing: BlockCrops | None = None,
    page_offset: int = 0,
) -> list[MixedOrientationCandidate]:
    """页图转过直角后，只为唯一匹配的竖长页码回取未旋转、未重采样的横向原图。"""
    if page is None or page.correction.rot90_k % 4 not in {1, 3}:
        return []
    pixels = page.np_image
    lookup = _unique_block_lookup(blocks, pixels.shape[1::-1], vlm)
    matches: dict[_Box, np.ndarray | None] = {}
    for label_id, bbox, points in zip(prediction["labels"], prediction["boxes"], prediction["quads"], strict=True):
        label = PP_DOCLAYOUT_V4_LABELS[int(label_id)]
        if label not in _MIXED_ORIENTATION_LABELS:
            continue
        box = lookup.get((label, normalize_to_int_bbox(bbox, image_size=pixels.shape[:2])))
        if box is None or (existing and box in existing):
            continue
        # 同一像素框命中多条预测时不猜测四角归属。
        matches[box] = None if box in matches else points

    candidates = []
    to_raw_source = None
    for box, points in matches.items():
        x, y, r, d = box
        if points is None or not 5 <= r - x < d - y or not np.isfinite(points).all():
            continue
        if to_raw_source is None:
            to_raw_source = np.linalg.inv(page.matrix)
        projected = _project_source_crop(original, np.asarray(points, dtype=np.float64), box, to_raw_source)
        if projected is None:
            continue
        _, plan = projected
        if plan.source is None or not 5 <= plan.size[1] < plan.size[0] or _has_only_sideways_glyphs(plan.source):
            continue
        candidates.append(MixedOrientationCandidate(page_offset, box, pixels[y:d, x:r].copy(), plan))
    return candidates


def _readable_score(result: tuple[Any, Any]) -> float:
    """空文本和无效置信度均不提供方向证据。"""
    text, score = result
    if not str(text or "").strip():
        return 0.0
    try:
        score = float(score)
    except (TypeError, ValueError):
        return 0.0
    return score if math.isfinite(score) else 0.0


def select_mixed_orientation_crops(
    candidates: Sequence[MixedOrientationCandidate], rec_results: Sequence[tuple[Any, Any]]
) -> dict[int, BlockCrops]:
    """按矫正页、原图交替读取识别结果，只在原图明确胜出时替换裁片。"""
    if len(rec_results) != 2 * len(candidates):
        raise ValueError("Expected two OCR recognition results per mixed-orientation candidate")
    selected: dict[int, BlockCrops] = {}
    for i, candidate in enumerate(candidates):
        current = _readable_score(rec_results[2 * i])
        original = _readable_score(rec_results[2 * i + 1])
        if (
            original >= _MIXED_ORI_MIN_SCORE
            and current < _MIXED_ORI_ZERO_PRIORITY
            and original - current >= _MIXED_ORI_MIN_MARGIN
        ):
            selected.setdefault(candidate.page_offset, {})[candidate.box] = candidate.plan
    return selected


def build_block_crops(
    blocks: list[dict[str, Any]],
    prediction: dict[str, np.ndarray],
    original: np.ndarray,
    page: RectifiedPage | None,
    *,
    vlm: bool,
) -> BlockCrops:
    """只处理唯一匹配的横排识别块。合并框、旋转表格、行内对象等沿用既有裁图。"""
    pixels = page.np_image if page is not None else original
    joint = page is not None and page.correction.homography is not None
    source = original
    to_source = None
    if joint:
        k = page.correction.rot90_k
        source = np.rot90(original, k)
        to_source = quarter_turn_matrix(original.shape, k) @ np.linalg.inv(page.matrix)

    lookup = _unique_block_lookup(blocks, pixels.shape[1::-1], vlm)
    crops: BlockCrops = {}
    seen = set()
    for label_id, bbox, points in zip(prediction["labels"], prediction["boxes"], prediction["quads"], strict=True):
        label = PP_DOCLAYOUT_V4_LABELS[int(label_id)]
        if label in {"vertical_text", "header_image", "footer_image"}:
            continue
        if label != "display_formula" and VLM_LAYOUT_LABEL_MAP.get(label) not in PIPELINE_DET_TYPE:
            continue
        key = label, normalize_to_int_bbox(bbox, image_size=pixels.shape[:2])
        box = lookup.get(key)
        if box is None:
            continue
        if box in seen:
            crops.pop(box, None)
            continue
        seen.add(box)
        x, y, r, d = box
        if min(r - x, d - y) < 5 or not np.isfinite(points).all():
            continue
        # 可信直角旋转后，模型给出的角点起点未必仍是左上。
        q = np.asarray(points, dtype=np.float64)
        q = q[np.argsort(q[:, 0])]
        left = q[:2][np.argsort(q[:2, 1])]
        right = q[2:][np.argsort(q[2:, 1])]
        q = np.array([left[0], right[0], right[1], left[1]])
        a = abs(_angle(q))
        dy = abs(q[1, 1] - q[0, 1] + q[2, 1] - q[3, 1]) / 2
        flat = a >= (1.5 if joint else 0.65) and dy >= _MIN_FLAT_DROP
        if a > 30 or not (flat or (joint and r - x > d - y)):
            continue
        sides = np.roll(q, -1, axis=0) - q
        if np.any(sides[:, 0] * np.roll(sides[:, 1], -1) <= sides[:, 1] * np.roll(sides[:, 0], -1)):
            continue
        patch = pixels[y:d, x:r]
        plan = None
        if to_source is not None and r - x > d - y:
            plan = _source_crop(source, patch, q, box, to_source)
        if flat:
            plan = _choose_crop(patch, q - (x, y), label != "text", plan)
        if plan is not None:
            crops[box] = plan
    return crops


def prepare_formula_crops(items: list[dict[str, Any]], pixels: np.ndarray, crops: BlockCrops) -> list[dict[str, Any]]:
    """保留 MFR 原有亮度处理与页级定位，避免把局部像素写进共享的公式遮罩。"""
    from ....model.mfr.pp_formulanet.processors import crop_formula_image

    inputs = items.copy()
    for index, item in enumerate(items):
        if item["label"] != "display_formula":
            continue
        box = tuple(item["bbox"])
        plan = crops.get(box)
        if plan is None:
            continue
        if plan.source is not None:
            image = crop_formula_image(plan.source, (0, 0, *plan.size), item["label"])
        else:
            image = plan.render(crop_formula_image(pixels, box, item["label"]))
        inputs[index] = {**item, "_recognition_crop": image}
    return inputs
