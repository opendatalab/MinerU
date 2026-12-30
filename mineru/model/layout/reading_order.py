# Copyright (c) Opendatalab. All rights reserved.
"""用 V4 的直接后继和相对顺序两个输出恢复页面阅读顺序。"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .pp_doclayout_v4_base import PP_DOCLAYOUT_V4_LABEL_TO_ID, PPDocLayoutV4PostProcessor

__all__ = ["decode_layout"]

# 图片恢复、同查询公式竞争和 OCR 漏框复核共用的最低分数。
_RECOVERY_SCORE = 0.2
_RECOVERY_LABELS = tuple(PP_DOCLAYOUT_V4_LABEL_TO_ID[name] for name in ("image", "text", "paragraph_title", "table"))


def _cycle(graph: list[set[int]]) -> list[int]:
    """按查询顺序寻找首个环，保证重叠环的断边次序稳定。"""
    visited: set[int] = set()
    visiting: list[int] = []

    def visit(node: int) -> list[int]:
        """返回回边所在的当前路径片段。"""
        if node in visiting:
            return visiting[visiting.index(node) :]
        if node in visited:
            return []
        visited.add(node)
        visiting.append(node)
        for target in sorted(graph[node]):
            path = visit(target)
            if path:
                return path
        visiting.pop()
        return []

    for index in range(len(graph)):
        path = visit(index)
        if path:
            return path
    return []


def _ranks(relative: np.ndarray, successor: np.ndarray) -> np.ndarray:
    """逐环去掉置信度最低的后继关系，再对各连通分量按相对顺序投票。"""
    n = len(relative)
    adjacent = successor > 0
    np.fill_diagonal(adjacent, False)
    graph = [set(np.flatnonzero(row).tolist()) for row in adjacent]
    while cycle := _cycle(graph):
        weakest = min(zip(cycle, cycle[1:] + cycle[:1], strict=True), key=lambda edge: successor[edge])
        graph[weakest[0]].remove(weakest[1])
        adjacent[weakest] = False
    neighbors = adjacent | adjacent.T
    exp = np.exp(-np.abs(relative))
    scores = np.where(relative >= 0, 1 / (1 + exp), exp / (1 + exp))
    np.fill_diagonal(scores, 0)
    votes = scores.sum(axis=0)
    pending = set(range(n))
    components = []
    while pending:
        stack = [min(pending)]
        pending.remove(stack[0])
        group = []
        while stack:
            node = stack.pop()
            group.append(node)
            linked = pending.intersection(np.flatnonzero(neighbors[node]))
            pending.difference_update(linked)
            stack.extend(linked)
        components.append(sorted(group))
    ranks = np.empty(n, dtype=np.int64)
    degree = adjacent.sum(axis=0)
    position = 0
    for group in sorted(components, key=lambda g: float(votes[g].mean())):
        available = [i for i in group if not degree[i]]
        while available:
            # 只在同时可读的节点间比较，平票时采用较小的查询下标。
            node = max(available, key=lambda i: (scores[i, available].sum(), -i))
            available.remove(node)
            ranks[node] = position
            position += 1
            for nxt in sorted(graph[node]):
                degree[nxt] -= 1
                if degree[nxt] == 0:
                    available.append(nxt)
    return ranks


def _select_layout_labels(
    labels: np.ndarray,
    scores: np.ndarray,
    corners: np.ndarray,
    queries: np.ndarray,
    thresholds: list[float],
) -> np.ndarray:
    """逐类筛选，只在同一查询的横长图片与行间公式竞争时复核类别。"""
    keep = scores >= np.asarray(thresholds, dtype=scores.dtype)[labels]
    image = PP_DOCLAYOUT_V4_LABEL_TO_ID["image"]
    formula = PP_DOCLAYOUT_V4_LABEL_TO_ID["display_formula"]
    text = PP_DOCLAYOUT_V4_LABEL_TO_ID["text"]
    # V4 有时给一行算式同时输出图片、正文和公式。三者共用查询，不能互当父框。
    # 仅复核已准入的低置信图片，不扩大普通公式的候选范围，也不改动其他查询的阅读顺序。
    images = np.flatnonzero(keep & (labels == image) & (scores < 0.7))
    if not len(images):
        return keep
    candidates = np.flatnonzero((labels == formula) & (scores >= _RECOVERY_SCORE))
    for index in candidates[np.isin(queries[candidates], queries[images])]:
        width, height = np.ptp(corners[index], axis=0)
        if height <= 0 or width < 4 * height:
            continue
        others = keep & (queries == queries[index]) & (labels != formula)
        if np.any((labels[others] != image) & (labels[others] != text)) or np.any(scores[others] >= 0.7):
            continue
        keep[others] = False
        keep[index] = True
    return keep


def _recover_embedded_images(labels: np.ndarray, scores: np.ndarray, corners: np.ndarray, keep: np.ndarray) -> None:
    """同一题干中已有多幅独立小图时，补回大小相近且不与已识别内容冲突的漏图。"""
    image = labels == PP_DOCLAYOUT_V4_LABEL_TO_ID["image"]
    anchors = np.flatnonzero(image & keep)
    weak = np.flatnonzero(image & ~keep & (scores >= _RECOVERY_SCORE))
    if len(anchors) < 2 or not len(weak):
        return

    boxes = np.concatenate([corners.min(1), corners.max(1)], axis=1)
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    overlap = PPDocLayoutV4PostProcessor._calculate_intersection_area
    for parent in np.flatnonzero(keep & (labels == PP_DOCLAYOUT_V4_LABEL_TO_ID["text"])):
        inside = np.maximum(0, np.minimum(boxes[:, 2:], boxes[parent, 2:]) - np.maximum(boxes[:, :2], boxes[parent, :2]))
        small = (areas > 0) & (areas <= areas[parent] / 4) & (inside.prod(axis=1) >= 0.7 * areas)
        siblings = anchors[small[anchors]]
        if len(siblings) < 2 or any(overlap(boxes[a], boxes[b]) for a, b in combinations(siblings, 2)):
            continue
        # 同一题中的圈号也可能报成图片。排除明显更小的符号和横跨多图的总框。
        typical = np.median(areas[siblings])
        candidates = weak[small[weak]]
        for index in candidates[np.argsort(-scores[candidates], kind="stable")]:
            if not typical / 2 <= areas[index] <= typical * 2:
                continue
            if not any(overlap(boxes[index], boxes[i]) for i in np.flatnonzero(keep) if i != parent):
                keep[index] = True


def decode_layout(
    labels: np.ndarray,
    scores: np.ndarray,
    corners: np.ndarray,
    queries: np.ndarray,
    relative: np.ndarray,
    successor: np.ndarray,
    thresholds: list[float],
    *,
    retain_candidates: bool = False,
) -> dict[str, np.ndarray]:
    """两后端共用 V4 解码，按原候选查询计算阅读顺序，再保留选中类别的外接框。"""
    if (labels < 0).any() or (labels >= len(thresholds)).any():
        raise ValueError("Unexpected PP-DocLayoutV4 label")
    accepted = _select_layout_labels(labels, scores, corners, queries, thresholds)
    _recover_embedded_images(labels, scores, corners, accepted)
    selected = np.flatnonzero((scores >= min(thresholds)) | accepted)
    ids, inverse = np.unique(queries[selected], return_inverse=True)
    if len(ids) and (ids[0] < 0 or ids[-1] >= len(relative)):
        raise ValueError("Invalid PP-DocLayoutV4 query index")
    index = np.ix_(ids, ids)
    ranks = _ranks(relative[index], successor[index])[inverse]
    order = np.argsort(ranks, kind="stable")
    selected = selected[order]
    keep = accepted[selected]
    final = selected[keep]
    quads = corners[final].reshape(-1, 4, 2)
    if quads.dtype.kind != "f":
        quads = quads.astype(np.float64)
    result = {
        "scores": scores[final],
        "labels": labels[final],
        "quads": quads,
        "boxes": np.concatenate([quads.min(1), quads.max(1)], axis=1),
        "order_seq": ranks[order][keep],
    }
    if retain_candidates and np.isin(labels[scores >= _RECOVERY_SCORE], _RECOVERY_LABELS).any():
        # 原图结果仍用于定框。只保存可能参与筛选的查询子矩阵，避免持有整批顺序头。
        eligible = scores >= min(_RECOVERY_SCORE, min(thresholds))
        ids, inverse = np.unique(queries[eligible], return_inverse=True)
        if len(ids) and (ids[0] < 0 or ids[-1] >= len(relative)):
            raise ValueError("Invalid PP-DocLayoutV4 query index")
        index = np.ix_(ids, ids)
        result.update(
            candidate_labels=labels[eligible],
            candidate_scores=scores[eligible],
            candidate_quads=corners[eligible],
            candidate_queries=inverse,
            candidate_relative=relative[index],
            candidate_successor=successor[index],
        )
    return result
