"""验证资源表格在窄终端和管道输出中保留完整路径。"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from rich.console import Console
from rich.table import Table

from mineru.cli import output
from mineru.cli.commands import config, list_resources, show, watch
from mineru.doclib import types

PATH = "/Users/me/Documents/projects/quarterly-reports/finance/acme-annual-statement-2025-signed.csv"
FILE = types.FileInfo(
    path=PATH,
    filename="acme.csv",
    ext="csv",
    status="active",
    size_bytes=1,
    mtime_ms=0,
    first_seen_at=0,
    updated_at=0,
)

CASES: list[tuple[str, Callable[[], Table]]] = [
    (
        "list files",
        lambda: list_resources._render_list_files(types.ListFilesResponse(files=[FILE], total=1, limit=50, offset=0)),
    ),
    (
        "list scans",
        lambda: list_resources._render_list_scans(
            types.ScanListResponse(
                scans=[types.ScanInfo(id=1, path=PATH, kind="manual", source="cli", status="done", created_at=0, updated_at=0)],
                total=1,
                limit=50,
                offset=0,
            )
        ),
    ),
    (
        "watch list",
        lambda: watch._render_watch_list(types.WatchListResponse(watches=[types.WatchInfo(id=1, path=PATH, status="active")])),
    ),
    ("show file", lambda: show._render_file_info(types.FileInfoResponse(file=FILE))),
    (
        "show doc",
        lambda: show._render_doc_info(
            types.DocInfo(sha256="a" * 64, short_id="aaaaaaa", size_bytes=1, first_seen_at=0, updated_at=0, files=[FILE])
        ),
    ),
    (
        "exclude rules",
        lambda: config._render_exclude_rules(
            types.ExcludeRuleListResponse(rules=[types.ExcludeRuleInfo(id=1, pattern=PATH, priority=0)])
        ),
    ),
    (
        "parsing rules",
        lambda: config._render_parsing_rules(types.ParsingRuleListResponse(rules=[types.ParsingRuleInfo(id=1, pattern=PATH)])),
    ),
]


@pytest.mark.parametrize("render", [case for _, case in CASES], ids=[name for name, _ in CASES])
def test_resource_tables_keep_full_path_at_80_columns(render: Callable[[], Table], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(output, "console", Console(markup=False, width=80))
    table = render()

    with output.console.capture() as capture:
        output.print_rich(table)

    # 按列拼接换行后的单元格内容，路径必须逐字保留。
    rows = [line.split("│")[1:-1] for line in capture.get().splitlines() if line.startswith("│")]
    columns = ["".join(cell.strip() for cell in cells) for cells in zip(*rows)]
    assert any(PATH in column for column in columns)
