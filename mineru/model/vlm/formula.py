# Copyright (c) Opendatalab. All rights reserved.
"""VLM 行间公式的循环检测与保守恢复。"""

from __future__ import annotations

import re

# 只处理独立、单层的常规 array，不尝试解析任意 LaTeX。
_ARRAY = re.compile(r"\\begin\{array\}\s*\{[lcr |]+\}")
_PERIOD = re.compile(r"([^\\&\n]{1,24}?)\1{9,}")
_WINDOW = 512


def recover_repeated_array(content: str) -> str | None:
    """仅当短周期复读持续占据未闭合数组时，保留复读前最后一个完整行。"""
    if len(content) < _WINDOW or r"\end" in content or content.count(r"\begin") != 1:
        return None
    body = content.strip().removeprefix(r"\[").removesuffix(r"\]").strip()
    opening = _ARRAY.match(body)
    if opening is None:
        return None
    # 只在最后一行仍在复读时回看前文，保留复读后恢复的正常推导。
    last_row = body[-_WINDOW:].rsplit(r"\\", 1)[-1]
    if not any(len(run[0]) >= 96 and run[1].strip() for run in _PERIOD.finditer(last_row)):
        return None

    # 精确 n-gram 限制会迫使模型改变循环单元。用短片段多样性判断退化是否持续，
    # 同时排除正常矩阵的重复行、列分隔符与排版命令。
    for match in _PERIOD.finditer(body, opening.end()):
        if match.end() - match.start() < 96 or not match[1].strip():
            continue
        window = body[match.start() : match.start() + _WINDOW]
        if len(window) < _WINDOW:
            break
        if window.count(r"\\") > 2 or len({window[i : i + 8] for i in range(_WINDOW - 7)}) > 64:
            continue
        boundary = body.rfind(r"\\", opening.end(), match.start())
        if boundary < 0 or not body[opening.end() : boundary].strip():
            return None
        prefix = body[:boundary].rstrip()
        if prefix.count("{") != prefix.count("}") or prefix.count(r"\left") != prefix.count(r"\right"):
            return None
        return prefix + r" \end{array}"
    return None
