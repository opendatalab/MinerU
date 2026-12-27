# Copyright (c) Opendatalab. All rights reserved.
"""PP-OCRv6 CTC 解码中土耳其语 ı/İ 与拉丁 i/I 的消歧，供 ONNX 与 torch 后端共用。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

# 顺序固定：前两个为易被误选的拉丁字母，后两个为土耳其语字母。
_I_FAMILY = ("i", "I", "ı", "İ")
# 改写所需的最低概率比（相对首选字符）。扫描件中 i 的点易与邻字粘连，ı 的要求须比 İ 更严。
_MIN_DOTLESS_RATIO = 1e-2
_MIN_DOTTED_CAPITAL_RATIO = 1e-3


def turkish_i_class_ids(characters: Sequence[str]) -> tuple[int, ...]:
    """返回 i、I、ı、İ 的类别编号，字符表缺少任一字符时返回空元组并关闭消歧。"""
    index = {char: i for i, char in enumerate(characters)}
    if any(char not in index for char in _I_FAMILY):
        return ()
    return tuple(index[char] for char in _I_FAMILY)


def restore_turkish_i(ids: np.ndarray, class_probs: np.ndarray, class_ids: tuple[int, ...]) -> np.ndarray:
    """按 CTC 连续段恢复单行文本中的 ı/İ，不修改输入。

    ids 形状为 [T]，class_probs 形状为 [T, 4]，列顺序与 class_ids 一致。
    整段使用同一结果，避免同一字符因逐帧改写而重复输出。i 可恢复为 ı 或 İ，I 仅可恢复为 İ。
    """
    latin_i, latin_capital_i, dotless_i, dotted_capital_i = class_ids
    if not np.isin(ids, (latin_i, latin_capital_i)).any():
        return ids
    restored = ids.copy()
    bounds = np.flatnonzero(np.diff(ids)) + 1
    for start, stop in zip((0, *bounds), (*bounds, len(ids)), strict=True):
        current = ids[start]
        if current != latin_i and current != latin_capital_i:
            continue
        i_prob, capital_i_prob, dotless_prob, dotted_prob = class_probs[start:stop].max(axis=0)
        if current == latin_capital_i:
            top_prob, dotless_prob = capital_i_prob, 0.0
        else:
            top_prob = i_prob
        # 两者均达标时，取超出各自门槛更多的一方。
        dotless_margin = dotless_prob / _MIN_DOTLESS_RATIO
        dotted_margin = dotted_prob / _MIN_DOTTED_CAPITAL_RATIO
        if max(dotless_margin, dotted_margin) > top_prob:
            restored[start:stop] = dotless_i if dotless_margin >= dotted_margin else dotted_capital_i
    return restored


__all__ = ["restore_turkish_i", "turkish_i_class_ids"]
