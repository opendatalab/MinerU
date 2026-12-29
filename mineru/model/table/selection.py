# Copyright (c) Opendatalab. All rights reserved.
"""表格结构选择。首选只看图像和 OCR，必要时复用两路几何作交叉检查。"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from docvortex.image import gray_image, morphology, resize_image
from loguru import logger

from ..ocr.image import mask_formula_regions_for_ocr_det

if TYPE_CHECKING:
    from ...types import BBox
    from ..runtime.hybrid import HybridLocalModelContext
    from .rec.lynxtsr.main import LynxGrid, LynxStructure
    from .rec.unet_table.main import UnetTableModel

__all__ = ["PreparedTable", "prepare_table_structure", "recognize_table"]

Route = Literal["UNet", "LynxTSR"]
LINE_ALERT = 0.35
LONG_LINE_RATIO = 0.45
LINE_CONTRAST = 15
CUT_GAIN = 0.20
UNET_MIN_COVERAGE = 0.75
UNET_MAX_CONFLICT = 0.10


@dataclass(frozen=True)
class Evidence:
    """只记录结构和几何指标。首次 OCR 之后不读取候选的补识别文字。"""

    cells: int
    cut: float
    loss: float
    empty: float
    through: float = 0.0

    @property
    def occupied(self) -> int:
        """统计至少接收到一个文字或内联对象的单元格。"""
        return round(self.cells * (1 - self.empty))


def _rects(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """将 N 个四点框转成外接矩形，容许顺时针或逆时针的点序。"""
    coords = np.asarray(points, dtype=float).reshape(-1, 4, 2)
    return coords.min(1), coords.max(1)


def evidence(cells: np.ndarray, ocr: np.ndarray, scale: float, through: float = 0.0) -> Evidence:
    """用 OCR 框中心归格，统计被切断的比例、平均面积损失和未分配文字的格子比例。"""
    start, end = _rects(cells)
    lo, hi = _rects(ocr)
    count = len(start)
    if not count:
        return Evidence(0, 1.0, 1.0, 1.0, through)
    if not len(lo):
        return Evidence(count, 0.0, 0.0, 1.0, through)
    # 与 1024 长边工作坐标一致。按小批次计算，避免大表分配过大的临时矩阵。
    start, end, lo, hi = (x * scale for x in (start, end, lo, hi))
    used = np.zeros(count, dtype=bool)
    retained = np.zeros(len(lo))
    for i in range(0, len(lo), 128):
        a, b = lo[i : i + 128], hi[i : i + 128]
        centers = (a[:, None, :] + b[:, None, :]) * 0.5
        valid = ((centers >= start - 2 * scale) & (centers <= end + 2 * scale)).all(2)
        ix = valid.argmax(1)
        used[ix[valid.any(1)]] = True
        area = np.maximum(0, np.minimum(end[ix], b) - np.maximum(start[ix], a))
        vals = np.prod(area / np.maximum(1, b - a), axis=1)
        retained[i : i + len(a)] = np.where(valid.any(1), vals, 0.0)
    return Evidence(count, float((retained < 0.72).mean()), float((1 - retained).mean()), float((~used).mean()), through)


def _lines(a: np.ndarray) -> np.ndarray:
    """减去表线两侧的背景，排除长度不足该轴 4% 的碎线。"""
    h, w = a.shape
    k = min(5, max(2, round(min(h, w) / 130)))
    pad = np.pad(a, ((k, k), (0, 0)), constant_values=255)
    bg = np.minimum(pad[: -2 * k], pad[2 * k :])
    return morphology(bg - np.minimum(bg, a), (max(5, round(w * 0.04)), 1), operation="erode") >= LINE_CONTRAST


def _border_width(size: int) -> int:
    """首选模型和穿线检查共用同一侧边范围。"""
    return max(3, round(size * 0.04))


def _inner_lines(gray: np.ndarray, lines: np.ndarray) -> slice:
    """仅从穿线评分中排除紧邻裁图留白的外框，保留同一边缘区域内的其他分隔线。"""
    border = _border_width(len(gray))

    def inset(image: np.ndarray, response: np.ndarray) -> int:
        """从首个有墨迹的位置检查连续长线，外侧已有文字或短线时不跳过后面的长线。"""
        ink = np.flatnonzero(image[:border].min(axis=1) <= 255 - LINE_CONTRAST)
        if not len(ink):
            return 0
        end = int(ink[0])
        while end < len(response) and response[end].mean() >= LONG_LINE_RATIO:
            end += 1
        return end

    return slice(inset(gray, lines), len(gray) - inset(gray[::-1], lines[::-1]))


@dataclass(frozen=True)
class LineMap:
    """共享横线、竖线响应，供两套物理格计算穿过格子内部的线长。"""

    horizontal: np.ndarray
    vertical: np.ndarray
    scale: float
    margin: int
    inner_rows: slice
    inner_cols: slice

    @classmethod
    def prepare(cls, rgb: np.ndarray, ocr: np.ndarray | None = None) -> "LineMap":
        """只需原图即可提取横竖线，OCR 就绪后再计算格子内缩量。"""
        scale = min(1.0, 1024 / max(rgb.shape[:2]))
        im = gray_image(rgb)
        if scale < 1:
            im = resize_image(im, None, scale=(scale, scale), interpolation="area")
        horizontal = _lines(im)
        vertical = _lines(im.T.copy()).T
        lines = cls(horizontal, vertical, scale, 0, _inner_lines(im, horizontal), _inner_lines(im.T, vertical.T))
        return lines.with_ocr(ocr) if ocr is not None else lines

    def with_ocr(self, ocr: np.ndarray) -> "LineMap":
        """复用原图的线响应，按真实文字中位高度确定穿线检查的边距。"""
        lo, hi = _rects(ocr)
        text_height = float(np.median(hi[:, 1] * self.scale - lo[:, 1] * self.scale)) if len(lo) else 12.0
        return replace(self, margin=max(2, round(0.3 * text_height)))

    def conflict(self, cells: np.ndarray, *, image_boxes: Collection[BBox] = ()) -> float:
        """计算穿格线占比。复核含图表时排除图片内部，按同一文字尺度保留图框边缘的真实表线。"""
        lo, hi = _rects(cells)
        h, w = self.horizontal.shape
        inside = np.zeros((h, w), bool)
        gap = self.margin
        for (x, y), (r, b) in zip(np.rint(lo * self.scale).astype(int), np.rint(hi * self.scale).astype(int), strict=True):
            if r - x > 2 * gap and b - y > 2 * gap:
                inside[max(0, y + gap) : max(0, b - gap), max(0, x + gap) : max(0, r - gap)] = True
        for box in image_boxes:
            x, y, r, b = np.rint(np.asarray(box) * self.scale).astype(int)
            if r - x > 2 * gap and b - y > 2 * gap:
                inside[max(0, y + gap) : max(0, b - gap), max(0, x + gap) : max(0, r - gap)] = False
        rows = (inside & self.horizontal).sum(1)[self.inner_rows]
        cols = (inside & self.vertical).sum(0)[self.inner_cols]
        return max(float(rows.max(initial=0) / w), float(cols.max(initial=0) / h))

    def restore_lines(self, rgb: np.ndarray, masked: np.ndarray) -> None:
        """遮罩可能压到格线，按原分辨率保留长横竖线所在行列的像素，不延长真实跨格处的断线。"""
        if self.scale == 1:
            rows = self.horizontal.mean(1) >= LONG_LINE_RATIO
            columns = self.vertical.mean(0) >= LONG_LINE_RATIO
        else:
            grey = gray_image(rgb)
            rows = _lines(grey).mean(1) >= LONG_LINE_RATIO
            columns = _lines(grey.T.copy()).mean(1) >= LONG_LINE_RATIO
        masked[rows] = rgb[rows]
        masked[:, columns] = rgb[:, columns]


def unet_quality(polygons: np.ndarray, ocr_boxes: np.ndarray, height: int, width: int) -> tuple[float, float]:
    """用物理格覆盖率和未能容纳的 OCR 框占比，检查 UNet 是否可靠。"""
    cells = np.asarray(polygons, dtype=float).reshape(-1, 4, 2)
    if not len(cells):
        return 0.0, 1.0
    start, end = cells.min(1), cells.max(1)
    cov = float(np.prod(end - start, axis=1).sum() / (height * width))
    words = np.asarray(ocr_boxes, dtype=float).reshape(-1, 4, 2)
    if not len(words):
        return cov, 0.0
    failed = 0
    for chunk in np.array_split(words, max(1, (len(words) + 127) // 128)):
        lo = chunk.min(1)
        hi = chunk.max(1)
        centers = ((lo + hi) * 0.5)[:, None, :]
        valid = ((centers >= start - 2) & (centers <= end + 2)).all(2)
        ix = valid.argmax(1)
        overlap = np.maximum(0, np.minimum(end[ix], hi) - np.maximum(start[ix], lo))
        ok = (overlap >= 0.65 * np.maximum(1, hi - lo)).all(1) & valid.any(1)
        failed += int((~ok).sum())
    return cov, failed / len(words)


def accept_unet(polygons: np.ndarray | None, ocr_boxes: np.ndarray, height: int, width: int) -> bool:
    """检查待复核的 UNet 候选能否覆盖表格并容纳首轮 OCR 框。"""
    if polygons is None or not np.asarray(polygons).size:
        return False
    coverage, conflict = unet_quality(polygons, ocr_boxes, height, width)
    return coverage >= UNET_MIN_COVERAGE and conflict <= UNET_MAX_CONFLICT


def _projection(lines: np.ndarray) -> tuple[float, float, int]:
    """统计内部和两侧最强的直线响应，合并相邻线像素。"""
    h, w = lines.shape
    if min(h, w) < 12:
        return 0.0, 0.0, 0
    scores = lines.mean(1)
    border = _border_width(h)
    gap = min(5, max(2, round(min(h, w) / 130)))
    hits = np.flatnonzero(scores >= LONG_LINE_RATIO)
    n = int(bool(len(hits))) + int(np.count_nonzero(np.diff(hits) > gap))
    return float(scores[border:-border].max(initial=0)), float(max(scores[:border].max(), scores[-border:].max())), n


def first_choice(lines: LineMap, count: int | None, *, joint: bool = False) -> tuple[Route | None, float | None]:
    """返回首选模型及供复核的竖线响应。首选为空时等待 OCR，响应为空时不再请求 UNet。"""
    v, side, nv = _projection(lines.vertical.T)
    h, _, nh = _projection(lines.horizontal)
    # 联合矫正后，单靠竖线不足以确认横向分格，避免复核时把倾斜边框切成空行。
    if h < 0.30:
        return "LynxTSR", None if joint else v
    if v < 0.45:
        return "LynxTSR", v
    if side < 0.45:
        if count is None:
            return None, v
        estimate = max(1, nv - 1) * max(1, nh - 1)
        if count > 2 * estimate:
            return "LynxTSR", v
    # 只收紧原本会首选 UNet 的表。单条强线无法证明矫正后仍有规整网格。
    if joint and min(nh, nv) < 2:
        return "LynxTSR", None
    return "UNet", v


@dataclass(frozen=True)
class PreparedTable:
    """单张表的图像计算结果。首选为 UNet 时，空检测也是已完成的结果。"""

    lines: LineMap
    first: Route | None
    vertical: float | None
    wired: tuple[np.ndarray, np.ndarray] | None = None
    grid: LynxGrid | None = None


def prepare_table_structure(context: HybridLocalModelContext, rgb: np.ndarray, *, joint: bool = False) -> PreparedTable:
    """只提前运行图像已能确定的首选模型，保留双模型复核和补读的原有时机。"""
    lines = LineMap.prepare(rgb)
    first, vertical = first_choice(lines, None, joint=joint)
    if first == "UNet":
        return PreparedTable(lines, first, vertical, wired=context.wired_table_model.detect(rgb))
    if first == "LynxTSR":
        return PreparedTable(lines, first, vertical, grid=context.lynx_table_model.detect_grid(rgb))
    return PreparedTable(lines, first, vertical)


def should_compare(first: Route, primary: Evidence, count: int) -> bool:
    """只有首个结构存在穿线、切字或空格异常时才请求另一模型。"""
    if first == "LynxTSR":
        return primary.through >= LINE_ALERT or primary.cut >= 0.25
    moderate_blank = 0.08 <= primary.empty <= 0.30 and 0.85 * count <= primary.cells <= 1.25 * count
    return primary.cut >= 0.05 or moderate_blank


def choose(first: Route, u: Evidence, lynx: Evidence, count: int) -> Route:
    """交叉核对文字损失与表线冲突，防止过度合并仅靠低切字率赢得选择。"""
    if not u.cells or not lynx.cells:
        return first
    if 2 * u.occupied < lynx.occupied:
        return "LynxTSR"
    if first == "LynxTSR":
        comparable = min(u.cells, lynx.cells) >= 0.6 * max(u.cells, lynx.cells)
        line_repaired = lynx.through - u.through >= 0.15 and comparable and u.through < LINE_ALERT
        text_repaired = lynx.cut - u.cut >= CUT_GAIN
        if u.loss <= lynx.loss + 0.05 and (line_repaired or text_repaired):
            return "UNet"
        return first
    text_repaired = u.cut >= 0.05 and u.loss - lynx.loss > 0.03 and u.cut > lynx.cut and lynx.through < 0.50
    blanks_repaired = (
        0.08 <= u.empty <= 0.30
        and 0.85 * count <= u.cells <= 1.25 * count
        and u.empty - lynx.empty > 0.05
        and lynx.loss < u.loss + 0.01
        and lynx.through < 0.15
    )
    return "LynxTSR" if text_repaired or blanks_repaired else first


def _review_lynx(lynx: Evidence, u: Evidence, lines: LineMap, grid: np.ndarray, boxes: np.ndarray, *, joint: bool) -> Route:
    """联合矫正后，若原格与文字一一对应且没有切字，新增空格需要内部分隔线支持。"""
    pick = choose("LynxTSR", u, lynx, len(boxes))
    if not joint or pick != "UNet" or u.cells <= lynx.cells:
        return pick
    if lynx.cut or not (lynx.cells == lynx.occupied == len(boxes)):
        return pick

    def interior(active: slice, size: int, axis: int) -> slice:
        """只排除靠近裁图边缘且位于全部文字之外的区域，保留紧邻外框的文字和分隔线。"""
        positions = boxes[:, :, axis] * lines.scale
        border = _border_width(size)
        start = min(border, int(np.floor(positions.min())))
        stop = max(size - border, int(np.ceil(positions.max())))
        return slice(max(active.start, start), min(active.stop, stop))

    h, w = lines.horizontal.shape
    core = replace(lines, inner_rows=interior(lines.inner_rows, h, 1), inner_cols=interior(lines.inner_cols, w, 0))
    return "LynxTSR" if core.conflict(grid) < LINE_ALERT else pick


def _review_unet(u: Evidence, lynx: Evidence, count: int, conflict: float, *, standard_review: bool) -> Route:
    """首选 UNet 时区分文字框冲突与可能漏切行列，避免仅凭一项证据改选。"""
    if conflict > UNET_MAX_CONFLICT:
        # Small Det 有时把多个账簿表头连成长框。两项损失都更低时才允许 UNet 继续参选。
        if u.cut >= lynx.cut or u.loss >= lynx.loss:
            return "LynxTSR"
    elif not standard_review:
        # 仅由漏切风险触发时，要求更多格子接收到文字，且不能付出更多切字的代价。
        more = lynx.occupied > u.occupied
        repaired = more and lynx.cut <= u.cut and u.loss - lynx.loss > 0.03 and lynx.through < 0.50
        return "LynxTSR" if repaired else "UNet"
    return choose("UNet", u, lynx, count)


def _split_image_count(cells: np.ndarray, image_boxes: Collection[BBox], boxes: np.ndarray) -> int:
    """仅统计被切出图内空格的图片。框跨过相邻格或表中其他位置有空格都不足以触发复核。"""
    lo, hi = _rects(cells)
    centers = (lo + hi) / 2
    start, end = _rects(boxes)
    words = (start + end) / 2
    count = 0
    for x, y, right, bottom in image_boxes:
        area = (right - x) * (bottom - y)
        overlap = np.maximum(0, np.minimum(hi, (right, bottom)) - np.maximum(lo, (x, y)))
        parts = overlap.prod(axis=1) > 0.1 * area
        if np.count_nonzero(parts) < 2:
            continue
        inside = ((centers >= (x, y)) & (centers <= (right, bottom))).all(axis=1)
        for i in np.flatnonzero(parts & inside):
            if not ((words >= lo[i] - 2) & (words <= hi[i] + 2)).all(axis=1).any():
                count += 1
                break
    return count


def _recover_image_cells(
    model: UnetTableModel,
    rgb: np.ndarray,
    wired: tuple[np.ndarray, np.ndarray],
    image_boxes: Collection[BBox],
    lines: LineMap,
    boxes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """复核表线穿格导致的漏分，以及图内标注线造成的多余空格。两种情况共用一次遮图推理。"""
    missed = lines.conflict(wired[0], image_boxes=image_boxes) >= LINE_ALERT
    before = evidence(wired[0], boxes, lines.scale)
    split_images = _split_image_count(wired[0], image_boxes, boxes) if before.empty else 0
    if not missed and not split_images:
        return wired

    masked = mask_formula_regions_for_ocr_det(rgb, [{"bbox": bbox} for bbox in image_boxes])
    lines.restore_lines(rgb, masked)
    candidate = model.detect(masked)
    if candidate is None or not accept_unet(candidate[0], boxes, *rgb.shape[:2]):
        return wired
    # 图框只用于触发复核，验收仍看完整原图，避免图框覆盖真表线时放过错误合并。
    after = evidence(candidate[0], boxes, lines.scale, lines.conflict(candidate[0]))
    if after.cut > before.cut or after.through >= LINE_ALERT:
        return wired
    if missed and after.occupied > before.occupied:
        return candidate
    # 消除误切只能减少空格，不能减少有效格或以遮掉真表线为代价。
    if (
        split_images
        and after.occupied == before.occupied
        and after.cells < before.cells
        and after.through <= lines.conflict(wired[0])
        and _split_image_count(candidate[0], image_boxes, boxes) < split_images
    ):
        return candidate
    return wired


def recognize_table(
    context: HybridLocalModelContext,
    rgb: np.ndarray,
    tokens: list,
    atomic: frozenset[int],
    *,
    image_boxes: dict[int, BBox] | None = None,
    prepared: PreparedTable | None = None,
    joint: bool = False,
    ocr_engine: Any = None,
) -> str:
    """原图选定结构模型，含图表必要时遮图复核 UNet，最后只在原图上补读一次。"""
    boxes = np.asarray([word[0] for word in tokens], dtype=float).reshape(-1, 4, 2)
    lines = prepared.lines.with_ocr(boxes) if prepared is not None else LineMap.prepare(rgb, boxes)
    if prepared is not None and prepared.first is not None:
        first, vertical = prepared.first, prepared.vertical
    else:
        first, vertical = first_choice(lines, len(boxes), joint=joint)
    wired = None
    lynx: LynxStructure | None = None
    pick = first
    if first == "UNet":
        wired = prepared.wired if prepared is not None and prepared.first == "UNet" else context.wired_table_model.detect(rgb)
        pick = "LynxTSR"
        if wired is not None:
            coverage, conflict = unet_quality(wired[0], boxes, *rgb.shape[:2])
            if coverage >= UNET_MIN_COVERAGE:
                primary = evidence(wired[0], boxes, lines.scale)
                standard = should_compare(first, primary, len(boxes))
                missed_split = len(boxes) > primary.cells and primary.loss >= 0.10
                pick = "UNet"
                if conflict > UNET_MAX_CONFLICT or standard or missed_split:
                    lynx = context.lynx_table_model.detect(rgb, tokens, atomic, image_boxes=image_boxes)
                    grid = lynx.boxes
                    other = evidence(grid, boxes, lines.scale, lines.conflict(grid))
                    pick = _review_unet(primary, other, len(boxes), conflict, standard_review=standard)
    else:
        lynx = context.lynx_table_model.detect(
            rgb, tokens, atomic, image_boxes=image_boxes, prepared_grid=prepared.grid if prepared is not None else None
        )
        if vertical is not None and vertical >= 0.25:
            grid = lynx.boxes
            primary = evidence(grid, boxes, lines.scale, lines.conflict(grid))
            if should_compare(first, primary, len(boxes)):
                wired = context.wired_table_model.detect(rgb)
                if wired is not None and accept_unet(wired[0], boxes, *rgb.shape[:2]):
                    other = evidence(wired[0], boxes, lines.scale, lines.conflict(wired[0]))
                    pick = _review_lynx(primary, other, lines, grid, boxes, joint=joint)
    render_options = {"ocr_engine": ocr_engine} if ocr_engine is not None else {}
    if pick == "UNet" and wired is not None:
        if image_boxes:
            wired = _recover_image_cells(context.wired_table_model, rgb, wired, image_boxes.values(), lines, boxes)
        result = context.wired_table_model.render(rgb, wired, tokens, atomic, image_boxes=image_boxes, **render_options)
        if result:
            return result
        logger.warning("UNet returned an empty table, using LynxTSR")
    if lynx is None:
        lynx = context.lynx_table_model.detect(rgb, tokens, atomic, image_boxes=image_boxes)
    return context.lynx_table_model.render(rgb, lynx, **render_options)
