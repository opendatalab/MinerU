# Adapted from LynxTSR and RapidDoc (Apache-2.0), modified for MinerU. See NOTICE.
"""LynxTSR 的行列切分与合并解码。0 为新格，1 向左合并，2 向上合并，3 同时合并。"""

from __future__ import annotations

from bisect import bisect_left, bisect_right

import numpy as np
from docvortex.image import gray_image, morphology, resize_image

CANVAS = 488.0  # the canvas is 488 x 488 pixels
POS = 244  # the splitter scores 244 positions along each axis
BAND = CANVAS / POS  # one position = 2 canvas pixels
MAX_CELLS = 64 * 40  # the merger reads up to 2,560 cells; a larger grid is returned unmerged
GAP_GUARD = 0.75  # an empty strip this wide (of the median column) is a real empty column
MOVE_WIDTH = 0.6  # an empty gap that can take a cut is this many text lines' heights wide at least
MOVE_MARGIN = 0.5  # and gives a column this much more text (in lines) than the strip that loses its cut
MOVE_POOR = 0.5  # a strip can lose its cut when at most this share of the lines have text in it
MOVES = 3  # at most this many cuts move
DRAWN_STEP = 16  # grey levels a line drawn on the page stands out by
DRAWN_SHARE = 0.5  # and on at least this share of the picture's rows

START, LEFT, UP, CROSS = 0, 1, 2, 3


def canvas_into(im: np.ndarray, dst: np.ndarray) -> tuple[int, int]:
    """把 BGR 图等比缩放到 488 画布左上角，返回有效行、列位置数。"""
    r = CANVAS / max(im.shape[:2])
    w, h = max(1, int(im.shape[1] * r)), max(1, int(im.shape[0] * r))
    dst.fill(0)
    dst[:h, :w] = resize_image(im, (w, h))
    return min(POS, int(h / BAND) + 1), min(POS, int(w / BAND) + 1)


def row_cuts(scores: np.ndarray) -> list[int]:
    """每组连续正分中只保留一个局部峰值。"""
    pos = np.flatnonzero(scores > 0)
    if len(pos) == 0:
        return []
    brk = np.flatnonzero(np.diff(pos) != 1)
    start = np.concatenate(([pos[0]], pos[brk + 1])).tolist()
    end = np.concatenate((pos[brk], [pos[-1]])).tolist()
    return [int(s + np.argmax(scores[s : e + 1])) for s, e in zip(start, end)]


TextMap = tuple[np.ndarray | None, np.ndarray, float, np.ndarray]


def text_map(canvas: np.ndarray, size: tuple[int, int]) -> TextMap:
    """统计有效文字列、文字行和典型行高。"""
    r = CANVAS / max(size)
    w, h = max(1, int(size[1] * r)), max(1, int(size[0] * r))
    grey = gray_image(canvas[:h, :w], color_order="bgr")
    return (_text_columns(grey), *_text_lines(grey), canvas[:h, :w])


def column_cuts(scores: np.ndarray, covered: int, count: int, text: TextMap) -> list[int]:
    """按候选置信度、列数与文字间隙确定列分隔线。"""
    n = min(covered, len(scores))
    sc = scores[:n]
    peaks = (np.flatnonzero((sc[1:-1] >= sc[:-2]) & (sc[1:-1] > sc[2:])) + 1) if n >= 3 else np.zeros(0, np.int64)
    need = max(min(max(int(count), 1), len(peaks) + 1) - 1, 0)
    if need == 0:
        return []
    # 只取内部的正分区间，优先保留置信度高的分隔线。
    step = np.diff(np.concatenate(([0], (sc[1 : n - 1] > 0).astype(np.int8), [0])))
    ends = zip((np.flatnonzero(step == 1) + 1).tolist(), np.flatnonzero(step == -1).tolist())
    runs = [(a, e, a + int(np.argmax(sc[a : e + 1]))) for a, e in ends]
    runs.sort(key=lambda x: -sc[x[2]])
    order = peaks[np.argsort(-sc[peaks], kind="stable")].tolist()
    # 无文字证据时直接使用每段的最高峰。
    used = runs[:need]
    base = [b for _, _, b in used]
    if len(base) < need:
        for q in order:
            if len(base) >= need:
                break
            if q not in base and not any(a <= q <= b for a, b, _ in used):
                base.append(q)
    base = sorted(base)
    has_text, lines, height, crop = text
    cuts = base
    if need > 1 and has_text is not None:
        cuts = _one_cut_per_gap(n, sc, runs, order, base, need, has_text)
    return _into_empty_gaps(sc, cuts, lines, height, crop)


def _one_cut_per_gap(
    n: int, sc: np.ndarray, runs: list[tuple[int, int, int]], order: list[int], base: list[int], need: int, has_text: np.ndarray
) -> list[int]:
    """同一空白带只保留一个切点，保留足够宽的空列。"""
    cum = np.concatenate(([0], np.cumsum(has_text))).tolist()
    wide = GAP_GUARD * _median(np.diff([0] + base + [n]))

    def same_gap(a: int, b: int) -> bool:
        """判断两个切点之间是否缺少文字。"""
        if a > b:
            a, b = b, a
        if b - a >= wide:
            return False
        x0, x1 = (a + 1) * 2, min(b * 2, len(has_text))
        return not (x1 > x0 and cum[x1] - cum[x0] >= 2)

    cuts: list[int] = []
    taken: list[tuple[int, int]] = []
    for q, run in [(b, (a, e)) for a, e, b in runs] + [(q, None) for q in order]:
        if len(cuts) >= need:
            break
        if q in cuts:
            continue
        if run is None and any(a <= q <= e for a, e in taken):
            continue
        left = max([c for c in cuts if c < q], default=None)
        right = min([c for c in cuts if c > q], default=None)
        if (left is not None and same_gap(left, q)) or (right is not None and same_gap(q, right)):
            continue
        cuts.append(q)
        if run is not None:
            taken.append(run)
    return sorted(cuts)


def _text_columns(grey: np.ndarray) -> np.ndarray | None:
    """用二值化区分前景和背景，去掉贯穿表格的实线。"""
    ink = grey <= _otsu(grey)
    if np.count_nonzero(ink) * 2 > ink.size:
        ink = ~ink
    ink[ink.sum(axis=1) * 2 >= ink.shape[1]] = False
    has = ink.any(axis=0).astype(np.int32)
    return has if has.any() else None


def _otsu(image: np.ndarray) -> int:
    """在 8 位灰度直方图上最大化类间方差，空类不参与比较。"""
    hist = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    count = hist.cumsum()
    total = (hist * np.arange(256)).cumsum()
    weight = count * (count[-1] - count)
    value = (total * count[-1] - total[-1] * count) ** 2
    return int(np.argmax(np.divide(value, weight, out=np.zeros_like(value), where=weight > 0)))


def _median(v: np.ndarray) -> float:
    """计算有序中心位置的均值。"""
    s = np.sort(v)
    return 0.5 * (float(s[(len(s) - 1) // 2]) + float(s[len(s) // 2]))


def _text_lines(grey: np.ndarray) -> tuple[np.ndarray, float]:
    """估计文字行高，合并单词内间隙并排除竖线。"""
    h, w = grey.shape
    k = len(range(0, w, 3)) // 2
    back = np.partition(grey[:, ::3], k, axis=1)[:, k : k + 1]  # each pixel row's background = its median grey
    diff = np.maximum(grey, back) - np.minimum(grey, back)
    ink = (diff > max(24, _otsu(diff))).astype(np.uint8)
    if h >= 24:
        ink[:, ink.sum(axis=0) * 10 >= 7 * h] = 0
    rows = np.zeros(h + 2, np.uint8)
    rows[1:-1] = ink.max(axis=1)
    st = np.flatnonzero(rows[1:] != rows[:-1])
    a, b = st[::2], st[1::2]
    keep = b - a >= 2
    a, b = a[keep], b[keep]
    if not len(a):
        return np.zeros((0, w), np.uint8), 8
    med = _median(b - a)
    if len(a) == 1 and med > 24:
        med = 8.0
    if int((b - a).max()) > 1.8 * med:  # touching lines: split evenly
        cut = []
        for p, q in zip(a.tolist(), b.tolist()):
            n = max(1, int(round((q - p) / max(med, 4.0)))) if (q - p) > 1.8 * med else 1
            e = np.linspace(p, q, n + 1).astype(int)
            cut += [(int(e[i]), int(e[i + 1])) for i in range(n) if e[i + 1] > e[i]]
        a, b = np.array([c[0] for c in cut]), np.array([c[1] for c in cut])
    occ = np.empty((len(a), w), np.uint8)
    for i, (p, q) in enumerate(zip(a.tolist(), b.tolist())):
        occ[i] = ink[p:q].max(0)
    hgt = _median(b - a)
    k = max(3, int(round(hgt * 0.8)) | 1)  # fill letter and word spaces
    return morphology(occ, (k, 1), operation="close"), hgt


def _supports(occ: np.ndarray, cum: np.ndarray, hgt: float, strips: list[tuple[int, int]]) -> list[float]:
    """计算分隔线之间包含完整文字块的有效支持度。"""
    width = occ.shape[1]
    lo = np.array([a for a, _ in strips])
    hi = np.array([b for _, b in strips])
    x = cum[:, hi] - cum[:, lo]  # lines x strips
    left = occ[:, np.maximum(lo - 1, 0)] & occ[:, np.minimum(lo, width - 1)]
    right = occ[:, np.maximum(hi - 1, 0)] & occ[:, np.minimum(hi, width - 1)]
    left[:, lo <= 0] = 0
    right[:, hi >= width] = 0
    for line, k in zip(*np.nonzero(left)):
        z = occ[line, lo[k] : hi[k]] == 0
        x[line, k] -= z.argmax() if z.any() else hi[k] - lo[k]
    for line, k in zip(*np.nonzero(right)):
        z = occ[line, lo[k] : hi[k]][::-1] == 0
        x[line, k] -= z.argmax() if z.any() else hi[k] - lo[k]
    out = np.minimum(np.maximum(x / (1.5 * hgt), 0), 1).sum(0)
    out[hi - lo < 2] = 0.0
    return out.tolist()


def _into_empty_gaps(scores: np.ndarray, cuts: list[int], occ: np.ndarray, hgt: float, crop: np.ndarray) -> list[int]:
    """只在文字支持充分时，将穿字的列边界移到未使用的空白带。"""
    n = len(scores)
    cuts = sorted(cuts)
    lines, width = occ.shape
    if not cuts:
        return cuts
    if lines < 2:
        return cuts
    white = np.empty(width + 2, np.int8)
    white[0] = white[-1] = 0
    white[1:-1] = np.add.reduce(occ, axis=0, dtype=np.int32) <= 1  # one line may cross a gap: a spanning header, a section row
    st = np.flatnonzero(white[1:] != white[:-1]).tolist()  # starts and ends, in turn
    least = MOVE_WIDTH * hgt
    gaps = [(a, b) for a, b in zip(st[::2], st[1::2]) if a != 0 and b != width and b - a >= least]
    if not gaps:
        return cuts
    cum = np.zeros((lines, width + 1), np.int32)
    np.cumsum(occ, axis=1, out=cum[:, 1:])
    known: dict[int, bool] = {}

    def is_drawn(q: int) -> bool:
        """缓存候选切点的真实表线判定。"""
        if q not in known:
            known[q] = drawn_at(crop, int(q * BAND + BAND / 2))
        return known[q]

    for _ in range(MOVES):
        px = [0] + [min(int(q * BAND + BAND), width) for q in cuts] + [width]
        inner = px[1:-1]
        free = [(a, b) for a, b in gaps if bisect_left(inner, a - 1) == bisect_right(inner, b + 1)]
        if not free:
            break
        sup = _supports(occ, cum, hgt, list(zip(px[:-1], px[1:])))
        order = sorted((s, i) for i, s in enumerate(sup) if s <= max(1.0, MOVE_POOR * lines))
        if not order:
            break
        at = [bisect_right(px, a) - 1 for a, _ in free]
        new = _supports(
            occ, cum, hgt, [(px[k], a) for k, (a, _) in zip(at, free)] + [(b, px[k + 1]) for k, (_, b) in zip(at, free)]
        )
        best = None
        for f, (a, b) in enumerate(free):
            v = min(new[f], new[f + len(free)])
            if best is None or (v, b - a) > (best[0], best[2] - best[1]):
                best = (v, a, b, at[f])
        done = False
        for s, i in order:
            if best[0] < s + MOVE_MARGIN or i == best[3]:
                continue
            give = [c for c in (i - 1, i) if 0 <= c < len(cuts) and not is_drawn(cuts[c])]
            if not give:
                continue
            j = min(give, key=lambda c: scores[cuts[c]])
            qs = [q for q in range(max(int(np.ceil(best[1] / BAND)), 1), min(int(best[2] // BAND), n - 1)) if q not in cuts]
            if not qs:
                break
            cuts = sorted(cuts[:j] + cuts[j + 1 :] + [max(qs, key=lambda v: scores[v])])
            done = True
            break
        if not done:
            break
    return cuts


def drawn_at(crop: np.ndarray, x: int) -> bool:
    """检测窄线条或相邻底色的阶跃变化。"""
    h, w = crop.shape[:2]
    a, b = max(6, x - 3), min(w - 7, x + 3)
    if b < a:
        return False
    lo, hi = a - 6, b + 7
    p = crop[:, lo:hi].astype(np.int16)
    grey = p.mean(2)
    n = hi - lo
    hit = np.zeros((h, n), bool)
    for s in (2, 4):  # a stripe up to about 4 pixels wide
        c, left, r = grey[:, s : n - s], grey[:, : n - 2 * s], grey[:, 2 * s :]
        hit[:, s : n - s] |= (np.minimum(left, r) - c > DRAWN_STEP) | (c - np.maximum(left, r) > DRAWN_STEP)
    near = hit.copy()
    near[:, 1:] |= hit[:, :-1]
    near[:, :-1] |= hit[:, 1:]
    if near[:, a - lo : b - lo + 1].mean(0).max() >= DRAWN_SHARE:
        return True
    cs = np.concatenate((np.zeros((h, 1, 3)), np.cumsum(p, 1, dtype=np.float64)), 1)
    for x_ in range(a - lo, b - lo + 1):  # a step: the mean of 4 pixels on each side, 1 pixel skipped
        left = (cs[:, x_ - 1] - cs[:, x_ - 5]) / 4
        r = (cs[:, x_ + 6] - cs[:, x_ + 2]) / 4
        if (np.abs(left - r).max(1) > DRAWN_STEP).mean() >= DRAWN_SHARE:
            return True
    return False


def cell_boxes(xe: list[float], ye: list[float]) -> np.ndarray:
    """将行列切点展开为合并模型的矩形输入。"""
    xe_, ye_ = np.asarray(xe), np.asarray(ye)
    b = np.empty((len(ye_) - 1, len(xe_) - 1, 4), np.float32)
    b[..., 0] = xe_[:-1][None, :]
    b[..., 1] = ye_[:-1][:, None]
    b[..., 2] = xe_[1:][None, :]
    b[..., 3] = ye_[1:][:, None]
    return b


def legalize(grid: np.ndarray) -> np.ndarray:
    """修正首行首列和不满足合并条件的网格标记。"""
    rs, cs = np.nonzero(grid)
    for r, c in zip(rs.tolist(), cs.tolist()):
        v = grid[r, c]
        if r == 0 and v in (2, 3):
            grid[r, c] = 0 if v == 2 else (1 if c > 0 else 0)
        if c == 0 and grid[r, c] in (1, 3):
            grid[r, c] = 0 if grid[r, c] == 1 else (2 if r > 0 else 0)
        v = grid[r, c]
        if v == 3:
            up_ok = r > 0 and grid[r - 1, c] in (2, 3, 1)
            left_ok = c > 0 and grid[r, c - 1] in (1, 3, 2)
            if not (up_ok and left_ok):
                grid[r, c] = 2 if up_ok else (1 if left_ok else 0)
        elif v == 2 and r > 0 and grid[r - 1, c] == 1:
            grid[r, c] = 0
        elif v == 1 and c > 0 and grid[r, c - 1] == 2:
            grid[r, c] = 0
    return grid


def collapse(grid: np.ndarray) -> tuple[np.ndarray, list[int], list[int]]:
    """删除没有独立单元格起点的行列并保留索引映射。"""
    rows, cols = np.arange(grid.shape[0]), np.arange(grid.shape[1])
    changed = True
    while changed and grid.shape[0] > 1 and grid.shape[1] > 1:
        changed = False
        kr = ~((grid == UP) | (grid == CROSS)).all(1)
        if kr.sum() < grid.shape[0] and kr.any():
            grid, rows, changed = grid[kr], rows[kr], True
        kc = ~((grid == LEFT) | (grid == CROSS)).all(0)
        if kc.sum() < grid.shape[1] and kc.any():
            grid, cols, changed = grid[:, kc], cols[kc], True
        if changed:
            grid = legalize(grid)
    return grid, rows.tolist(), cols.tolist()


def printer(
    scores: np.ndarray, row: np.ndarray, cell_threshold: float = 0.6, column_guard: float = 0.9, row_threshold: float = 0.5
) -> tuple[np.ndarray, list[int], list[int]]:
    """根据合并头置信度生成合法网格并返回保留的行列。"""
    lg = scores.astype(np.float32)
    join_row = 1.0 / (1.0 + np.exp(-row.astype(np.float32)))
    e = np.exp(lg - lg.max(-1, keepdims=True))
    pr = e / e.sum(-1, keepdims=True)
    join_left = pr[..., 1] + pr[..., 3]
    if cell_threshold > 0:
        weak = join_left < cell_threshold
        lg[..., 1][weak] = -1e9
        lg[..., 3][weak] = -1e9
    p = lg.argmax(-1).astype(np.int64)
    if row_threshold > 0:
        idx = np.flatnonzero(join_row.reshape(-1)[1:] >= row_threshold) + 1  # the rows that join the row above
        if len(idx):
            sub = p[idx]
            p[idx] = np.where((sub == LEFT) | (sub == CROSS), CROSS, UP)
    g = legalize(p)
    if column_guard > 0:
        # a column whose every cell joins left, but not surely enough, keeps its cells
        m = ((g == LEFT) | (g == CROSS)).all(0) & (join_left.min(0).astype(np.float64) < column_guard)
        m[0] = False
        cols = np.flatnonzero(m)
        if len(cols):
            sub = g[:, cols]
            sub[sub == LEFT] = START
            sub[sub == CROSS] = UP
            g[:, cols] = sub
        g = legalize(g)
    return collapse(g)
