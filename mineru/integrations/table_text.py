"""将共享正文词界规则应用于 MinerU 表格模型产出的物理 OCR 行与 HTML 素材。"""

import html
import re
from collections.abc import Iterable

from docvortex.content.text import resolve_text_line_boundary

__all__ = ["join_cell_lines"]


# OCR 正文已做 HTML 转义。公式和图片是独立载荷，只有行内样式标签对词界透明。
_CELL_MARKUP_RE = re.compile(r"""(<eq>.*?</eq>|<(?:[^<>"']|"[^"]*"|'[^']*')+>)""", re.DOTALL | re.IGNORECASE)
_CELL_STYLE_RE = re.compile(r"</?(?:b|strong|i|em|u|s|del|strike|sub|sup)\b", re.IGNORECASE)


def _cell_line_text_runs(chunks: list[str]) -> tuple[list[str], int | None]:
    """投影行内连续的可见文字；遇到原子载荷断开上下文，并记录末尾可写文字在原串中的位置。"""
    runs = [""]
    last_text = None
    for index, chunk in enumerate(chunks):
        if index % 2:
            if not _CELL_STYLE_RE.match(chunk):
                runs.append("")
                last_text = None
        elif chunk:
            runs[-1] += html.unescape(chunk)
            last_text = index
    return runs, last_text


def _cell_line_boundary(context: str, previous: str, following: str) -> tuple[str, str]:
    """采用正文词界；窄格中的小数、分组数字及拆到下一行的单个数字仍紧连。"""
    if context[-1].isspace() or following[0].isspace():
        return context, ""
    # 表格中的可见连字符可能是型号或复合词的一部分。只有显式软连字符才可删除。
    if context.endswith("\u00ad"):
        return context[:-1], ""
    _, separator = resolve_text_line_boundary(context, next_content=following)
    if not separator or not following[0].isdigit():
        return context, separator
    tail = previous[-1]
    if tail.isdigit() and not (tail.isascii() and following[0].isascii()):
        return context, ""
    continuation = following.strip()
    if continuation.isascii() and continuation.isdecimal():
        # 小数后缀接纯数字尾段；两个完整小数仍各占一个词。末位数字可来自任意语言的编号。
        if re.search(r"(?:[0-9][0-9,]*\.[0-9]*|\.[0-9]+)$", previous):
            return context, ""
        if len(continuation) == 1 and tail.isascii() and tail.isdigit():
            return context, ""
    if previous.strip() in ("+", "-", "−") or (tail in ",;" and not re.search(r"[A-Za-z]{3,}", previous)):
        return context, ""
    return context, separator


def join_cell_lines(lines: Iterable[str]) -> str:
    """按正文词界拼接单元格物理行，只在原 HTML 文字节点上删除明确的行末软连字符 U+00AD。"""
    rows = [line for line in lines if line]
    if len(rows) < 2:
        return "".join(rows)
    output: list[str] = []
    context = previous = ""
    last_text = None
    for line in rows:
        chunks = _CELL_MARKUP_RE.split(line) if "<" in line else [line]
        runs, last_index = _cell_line_text_runs(chunks)
        if context and runs[0]:
            processed, separator = _cell_line_boundary(context, previous, runs[0])
            if processed != context and last_text is not None:
                raw = output[last_text]
                # 源字符可能写成 HTML 实体，截掉原来的断词符，保留周围的转义拼写。
                entity = raw.rfind("&") if raw.endswith(";") else -1
                end = entity if entity >= 0 and html.unescape(raw[entity:]) == context[-1] else -1
                output[last_text] = raw[:end]
            if separator:
                output.append(separator)
            context = processed + separator
        if last_index is not None:
            last_text = len(output) + last_index
        output.extend(chunks)
        if len(runs) > 1:
            context = runs[-1]
            previous = runs[-1]
        elif runs[0]:
            context += runs[0]
            previous = runs[0]
    return "".join(output)
