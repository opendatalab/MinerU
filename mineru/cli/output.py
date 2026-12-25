"""Primitive output functions for MinerU CLI runtimes."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, is_dataclass
from typing import Any

from pydantic import BaseModel
from pydantic_core import to_json
from rich.cells import cell_len
from rich.console import Console, ConsoleOptions, RenderResult
from rich.measure import Measurement
from rich.table import Table
from rich.text import Text

from ..utils.i18n import t
from .contracts import RenderableObject

console = Console(markup=False)
stderr_console = Console(stderr=True, markup=False)


def create_table(*, title: str | None = None, show_header: bool = True) -> Table:
    """统一使用无边框表格，仅在相邻列间保留两个空格。"""
    return Table(
        title=title,
        title_justify="left",
        box=None,
        show_header=show_header,
        header_style="bold",
        padding=(0, 2, 0, 0),
        pad_edge=False,
    )


def create_kv_table(*, title: str | None = None) -> Table:
    """详情表由首列标明字段名，无需额外表头。"""
    return create_table(title=title, show_header=False)


class CompactPath(str):
    """列表路径在终端优先显示文件名，重定向时保留原文。"""

    MIN_WIDTH = 16

    def __rich_measure__(self, console: Console, options: ConsoleOptions) -> Measurement:
        """按显示单元格测量路径，终端中允许压缩路径列。"""
        full = cell_len(str(self))
        return Measurement(min(full, self.MIN_WIDTH) if console.is_terminal else full, full)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        """从右向左按字符显示宽度截取，避免截断中文宽字符。"""
        raw = str(self)
        if not console.is_terminal:
            yield Text(raw, no_wrap=True, overflow="ignore")
            return

        limit = options.max_width
        if limit <= 0:
            raw = ""
        elif limit == 1 and cell_len(raw) > 1:
            raw = "…"
        elif cell_len(raw) > limit:
            start = len(raw)
            remaining = limit - 1
            while start:
                width = cell_len(raw[start - 1])
                if width > remaining:
                    break
                remaining -= width
                start -= 1
            raw = "…" + raw[start:]
        yield Text(raw, no_wrap=True)


def _print_unbounded_table(target_console: Console, table: Table) -> None:
    """按表格与标题的自然宽度输出，去除重定向时每行末尾的填充。"""
    unbounded = target_console.options.update(max_width=max(target_console.width, 100_000))
    table_width = target_console.measure(table, options=unbounded).maximum
    title_width = target_console.measure(table.title, options=unbounded).maximum if table.title else 0
    natural_width = max(target_console.width, table_width, title_width)
    options = target_console.options.update(max_width=natural_width)
    for line in target_console.render_lines(table, options, pad=False, new_lines=False):
        text = Text.assemble(*((seg.text, seg.style or "") for seg in line if not seg.control))
        text.rstrip()
        target_console.print(text, soft_wrap=True)


def print_rich(*objects: RenderableObject) -> None:
    """终端沿用 Rich 的布局，管道中的表格不受终端默认宽度限制。"""
    if console.is_terminal:
        console.print(*objects)
        return
    for obj in objects:
        if isinstance(obj, Table):
            _print_unbounded_table(console, obj)
        else:
            console.print(obj)


def print_text(value: object) -> None:
    sys.stdout.write(f"{value}\n")


def print_success(msg: str) -> None:
    if console:
        console.print(msg, style="green")
    else:
        print_text(msg)


def print_info(msg: str) -> None:
    if console:
        console.print(msg, style="dim")
    else:
        print_text(msg)


def print_notice(msg: str) -> None:
    stderr_console.print(msg, style="dim")


def print_error(msg: str) -> None:
    text = Text(t("Error:"), style="red")
    text.append(f" {msg}")
    stderr_console.print(text, soft_wrap=True)


def print_json(data: Any) -> None:
    if isinstance(data, BaseModel):
        print_text(to_json(data, indent=2).decode("utf-8"))
        return
    if is_dataclass(data) and not isinstance(data, type):
        print_text(json.dumps(asdict(data), ensure_ascii=False, indent=2))
        return
    print_text(json.dumps(data, ensure_ascii=False, indent=2))
