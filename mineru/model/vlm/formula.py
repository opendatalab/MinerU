# Copyright (c) Opendatalab. All rights reserved.
"""VLM 行间公式的循环检测与保守恢复。"""

from __future__ import annotations

import re

# 只处理独立、单层的常规 array，不尝试解析任意 LaTeX。
_ARRAY = re.compile(r"\\begin\{array\}\s*\{[lcr |]+\}")
_PERIOD = re.compile(r"([^\\&\n]{1,24}?)\1{9,}")
_WINDOW = 512

# 只接受无参数的标点转义，避免把重音命令和它的参数拆开。
_ESCAPE = r"\\[%&_#$ {},;!:+-]"
_TEXT_CHAR = rf"(?:[^\\{{}}$^_]|{_ESCAPE})"
_INNER_GROUP = rf"(?:(?:\\text|[_^])\s*+)?\{{{_TEXT_CHAR}*+\}}"
_SCRIPT = rf"[_^]\s*+\{{{_TEXT_CHAR}*+(?:{_INNER_GROUP}{_TEXT_CHAR}*+)?\}}"
_TEXT = re.compile(rf"\\\\|\\text\s*+\{{((?:{_TEXT_CHAR}|{_SCRIPT})*+)\}}")
# 一次消费整段数字或单词，只有上下标可以省略底。
_TEXT_TOKEN = re.compile(rf"({_ESCAPE}|\d+|[^\W\d_]+|[^\s^_]|(?=[_^]))((?:{_SCRIPT})*)")


def move_text_scripts_to_math(content: str) -> str:
    """仅将简单文本参数中的带括号上下标移回数学模式，保持参数边界。"""
    if r"\text" not in content or ("^" not in content and "_" not in content):
        return content

    def rewrite(match: re.Match[str]) -> str:
        """保留未带脚标的原文，数字直接作底，文字和符号仍用正体。"""
        body = match[1]
        if not body:
            return match[0]
        parts: list[str] = []
        start = 0
        for token in _TEXT_TOKEN.finditer(body):
            base, scripts = token.groups()
            if not scripts:
                continue
            if start < token.start():
                parts.append(r"\text{" + body[start : token.start()] + "}")
            if base and not base.isdecimal():
                base = r"\text{" + base + "}"
            parts.append((base or "{}") + scripts)
            start = token.end()
        if not parts:
            return match[0]
        if start < len(body):
            parts.append(r"\text{" + body[start:] + "}")
        return "{" + "".join(parts) + "}"

    return _TEXT.sub(rewrite, content)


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
