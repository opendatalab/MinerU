"""用实际 Rich 渲染检查 CLI 表格在终端和管道中的布局。"""

from __future__ import annotations

from io import StringIO

import pytest
from rich.cells import cell_len
from rich.console import Console
from rich.measure import Measurement
from rich.panel import Panel
from rich.table import Table

from mineru.cli import output
from mineru.cli.commands import config, list_resources, server, show, watch
from mineru.doclib import types as models
from mineru.utils import i18n

MARKUP_PATH = "/tmp/[bold]/[/invalid]/report.pdf"
LONG_DIR = "/tmp/[bold]/[/invalid]/" + "部门档案/年度报告/" * 9
LONG_PATH = LONG_DIR + "汇总2024.pdf"


def _render(monkeypatch: pytest.MonkeyPatch, table: Table, *, tty: bool, width: int = 80) -> list[str]:
    """走真实输出入口，保留行尾空格供管道断言检查。"""
    stream = StringIO()
    console = Console(file=stream, width=width, height=24, markup=False, color_system=None, force_terminal=tty)
    monkeypatch.setattr(output, "console", console)
    output.print_rich(table)
    lines = stream.getvalue().splitlines()
    if tty:
        assert all(cell_len(line) <= width for line in lines)
    else:
        assert all(line == line.rstrip() for line in lines)
    return lines


def _file(path: str) -> models.FileInfo:
    """构造带真实文件名与短文档 ID 的文件记录。"""
    return models.FileInfo(
        filename=path.rsplit("/", 1)[-1],
        path=path,
        ext="pdf",
        size_bytes=1,
        mtime_ms=1,
        short_id="abcdef1",
        status="active",
        first_seen_at=1,
        updated_at=2,
    )


def _scan(path: str) -> models.ScanInfo:
    """用不同计数检查扫描指标与路径的相对位置。"""
    return models.ScanInfo(
        id=1,
        path=path,
        kind="manual",
        source="cli",
        status="done",
        files_seen=3,
        files_refreshed=2,
        files_error=1,
        created_at=1,
        updated_at=2,
    )


def _check_layout(table: Table, headers: list[str], *, kv: bool = False, wrap: set[str] | None = None) -> None:
    """核对样式、表头顺序和允许换行的列，默认仅末列允许换行。"""
    assert table.box is None and table.pad_edge is False
    assert table.padding == (0, 2, 0, 0)
    assert table.title_justify == "left" and table.header_style == "bold"
    assert table.show_header == (not kv)
    assert [column.header for column in table.columns] == headers
    expected_wrap = wrap if wrap is not None else {headers[-1]}
    assert {column.header for column in table.columns if not column.no_wrap} == expected_wrap


@pytest.mark.parametrize("kind", ["files", "scans"])
def test_list_paths_keep_distinct_tails_and_align_by_cell(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """中英文混排时每条记录占一行，保留可区分的年份和完整短路径。"""
    paths = [LONG_PATH, LONG_DIR + "汇总2025.pdf", "/短/a.pdf", MARKUP_PATH]
    if kind == "files":
        table = list_resources._render_list_files(
            models.ListFilesResponse(files=[_file(path) for path in paths], total=len(paths), limit=50)
        )
        headers = ["Status", "Ext", "Doc ID", "Path"]
    else:
        table = list_resources._render_list_scans(
            models.ScanListResponse(scans=[_scan(path) for path in paths], total=len(paths), limit=50)
        )
        headers = ["ID", "Status", "Kind", "Seen", "Refreshed", "Errors", "Path"]
    assert isinstance(table, Table)
    _check_layout(table, headers)
    assert all(isinstance(path, output.CompactPath) for path in table.columns[-1].cells)

    lines = _render(monkeypatch, table, tty=True)
    assert len(lines) == len(paths) + 2
    start = lines[1].index("Path")
    for row, path in zip(lines[2:], paths):
        tail = row[start:].rstrip()
        if path.startswith(LONG_DIR):
            assert tail.startswith("…") and tail.endswith(path.rsplit("/", 1)[-1])
            assert path.endswith(tail[1:])
            assert cell_len(row.rstrip()) >= 79
        else:
            assert tail == path

    for tty in (False, True):
        lines = _render(monkeypatch, table, tty=tty, width=320 if tty else 80)
        assert len(lines) == len(paths) + 2
        assert [line[start:].rstrip() for line in lines[2:]] == paths


def test_chinese_headers_align_with_path_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    """中文表头和英文数据的字符数不同，路径列仍从同一显示位置开始。"""
    monkeypatch.setenv("MINERU_LANG", "zh")
    i18n.reset_language_cache()
    table = list_resources._render_list_files(
        models.ListFilesResponse(files=[_file(LONG_PATH), _file("/短/a.pdf")], total=2, limit=50)
    )
    assert isinstance(table, Table)
    _, header, long_row, short_row = _render(monkeypatch, table, tty=True)
    start = cell_len(header[: header.index("路径")])
    assert cell_len(long_row[: long_row.index("…")]) == start
    assert cell_len(short_row[: short_row.index("/短")]) == start


@pytest.mark.parametrize("width, expected", [(0, ""), (1, "…"), (2, "…b"), (3, "…b"), (4, "…中b"), (5, "a/中b")])
def test_compact_path_cell_boundaries(width: int, expected: str) -> None:
    """检查极窄路径列、宽字符边界及字符串兼容性。"""
    path = output.CompactPath("a/中b")
    assert path == "a/中b"
    console = Console(force_terminal=True)
    (text,) = path.__rich_console__(console, console.options.update(max_width=width))
    assert text.plain == expected


@pytest.mark.parametrize("tty", [True, False])
def test_compact_path_measurement(tty: bool) -> None:
    """终端允许压缩长路径，管道测量保留完整显示宽度。"""
    console = Console(force_terminal=tty)
    for raw in ("/短/a", LONG_PATH):
        full = cell_len(raw)
        expected = Measurement(min(full, 16) if tty else full, full)
        assert output.CompactPath(raw).__rich_measure__(console, console.options) == expected


def _doc() -> models.DocInfo:
    """构造有长标题和关联路径的文档。"""
    return models.DocInfo(
        sha256="a" * 64,
        short_id="abcdef1",
        size_bytes=1,
        file_type="pdf",
        page_count=5,
        title="年度报告" * 20,
        files=[_file(LONG_PATH)],
        first_seen_at=1,
        updated_at=2,
    )


def _parse() -> models.ParseInfo:
    """解析错误中包含需要完整展示的路径。"""
    return models.ParseInfo(
        id=3,
        sha256="a" * 64,
        short_id="abcdef1",
        tier="basic",
        page_range="1",
        status="failed",
        privacy="local",
        error_code="IO",
        error_msg=LONG_PATH,
        created_at=1,
        updated_at=2,
    )


def test_single_line_lists_and_scan_metrics(monkeypatch: pytest.MonkeyPatch) -> None:
    """文档标题仅在终端右侧省略，解析列表和扫描详情的短列不折行。"""
    doc = _doc()
    docs = list_resources._render_list_docs(models.ListDocsResponse(docs=[doc], total=1, limit=50))
    parses = list_resources._render_list_parses(models.ListParsesResponse(parses=[_parse()], total=1, limit=50))
    scan = show._render_scan(_scan(LONG_PATH))
    assert isinstance(docs, Table) and isinstance(parses, Table) and isinstance(scan, Table)
    _check_layout(docs, ["Doc ID", "Type", "Pages", "Title"], wrap=set())
    _check_layout(parses, ["ID", "Status", "Tier", "Pages", "Doc ID"], wrap={"Pages"})
    _check_layout(scan, ["Metric", "Value"], kv=True, wrap=set())
    assert scan.columns[-1].justify == "right"
    lines = _render(monkeypatch, docs, tty=True)
    assert len(lines) == 3 and lines[-1].rstrip().endswith("…")
    assert lines[-1].split()[:3] == ["abcdef1", "pdf", "5"]
    assert _render(monkeypatch, docs, tty=False)[-1].endswith(doc.title)


def test_list_parses_keeps_ids_with_long_page_range(monkeypatch: pytest.MonkeyPatch) -> None:
    """离散页码在窄终端中可省略，但两个 ID 必须完整，管道中还要保留所有页码。"""
    pages = ",".join(str(i) for i in range(1, 100, 4))
    parse = _parse().model_copy(update={"id": 102, "page_range": pages})
    table = list_resources._render_list_parses(models.ListParsesResponse(parses=[parse], total=1, limit=50))
    assert isinstance(table, Table)
    _, _, row = _render(monkeypatch, table, tty=True)
    task_id, status, tier, selection, doc_id = row.split()
    assert (task_id, status, tier, doc_id) == ("102", "failed", "basic", "abcdef1")
    assert selection.startswith("1,5,") and selection.endswith("…") and pages.startswith(selection[:-1])
    _, _, piped = _render(monkeypatch, table, tty=False)
    assert piped.split() == ["102", "failed", "basic", pages, "abcdef1"]


@pytest.mark.parametrize("kind", ["file", "doc", "parse", "watch", "config", "exclude", "parsing"])
def test_folded_columns_preserve_long_values(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    """详情、监听与规则在终端可逐行还原原文，管道中完整保留在同一行。"""
    headers = ["Field", "Value"]
    wrap = None
    value = LONG_PATH
    if kind == "file":
        table = show._render_file_info(models.FileInfoResponse(file=_file(value)))
    elif kind == "doc":
        table = show._render_doc_info(_doc())
    elif kind == "parse":
        table = show._render_parse_info(_parse())
    elif kind == "watch":
        headers = ["ID", "Status", "Removable", "Label", "Path"]
        wrap = {"Label", "Path"}
        table = watch._render_watch_list(
            models.WatchListResponse(watches=[models.WatchInfo(id=1, path=value, status="active", label="归档")])
        )
    elif kind == "config":
        headers = ["Key", "Source", "Value"]
        table = config._render_config(models.ConfigResponse(config={"data_dir": value}))
    elif kind == "exclude":
        headers = ["ID", "Priority", "Pattern"]
        value = LONG_DIR + "*.tmp"
        table = config._render_exclude_rules(
            models.ExcludeRuleListResponse(rules=[models.ExcludeRuleInfo(id=1, pattern=value)])
        )
    else:
        headers = ["ID", "Tier", "Pages", "Remote", "Name", "Pattern"]
        wrap = {"Pages", "Name", "Pattern"}
        value = LONG_DIR + "*.pdf"
        table = config._render_parsing_rules(
            models.ParsingRuleListResponse(rules=[models.ParsingRuleInfo(id=1, pattern=value, tier="basic")])
        )
    assert isinstance(table, Table)
    _check_layout(table, headers, kv=kind in ("file", "doc", "parse"), wrap=wrap)
    assert table.columns[-1].overflow == "fold"
    lines = _render(monkeypatch, table, tty=True)
    assert value in "".join(line.strip() for line in lines)
    piped = _render(monkeypatch, table, tty=False)
    assert len(piped) == table.row_count + 1 + int(table.show_header)
    assert sum(value in line for line in piped) == 1


def test_server_sections_and_path_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """服务器各节之间只空一行，统计和近期扫描的完整路径位于最后一列。"""
    status = models.ServerStatusResponse(
        running=True,
        uptime_seconds=1,
        socket_path="/tmp/sock",
        data_dir=LONG_PATH,
        sqlite_path="/tmp/db",
        log_path="/tmp/log",
        parse_server=models.ParseServerStatus(),
        watch_stats=[models.WatchStats(watch_id=1, path=LONG_PATH, status="active")],
        recent_scans=[_scan(LONG_PATH)],
        app_logs=["ok"],
        access_logs=["ok"],
        error_summary=models.ErrorSummary(file_errors=[models.ErrorBucket(code="IO", count=1)]),
    )
    rendered = list(server._render_server_status(status))
    sections = rendered[::2]
    assert rendered[1::2] == [""] * (len(sections) - 1)
    assert all(isinstance(section, Panel) for section in sections[-2:])
    tables = sections[:-2]
    assert [table.title for table in tables] == [
        "MinerU Server",
        "Workers",
        "Watch Stats",
        "Error Summary",
        "Recent Scans",
        "Parse Server",
    ]
    main, workers, stats, errors, scans, parse_server = tables
    _check_layout(main, ["Field", "Current"], kv=True)
    _check_layout(workers, ["Component", "Running", "Workers"], wrap=set())
    stats_headers = [
        "Status",
        "Files",
        "Active",
        "Deleted",
        "Unreachable",
        "Pending ingest",
        "Errors",
        "Docs",
        "Parses done/pending/parsing/failed",
        "Path",
    ]
    _check_layout(stats, stats_headers, wrap=set(stats_headers))
    _check_layout(errors, ["Scope", "Code", "Count"], wrap=set())
    scan_headers = [
        "ID",
        "Kind",
        "Source",
        "Status",
        "Seen",
        "New",
        "Changed",
        "Deleted",
        "Errors",
        "Error code",
        "Path",
    ]
    _check_layout(scans, scan_headers, wrap=set(scan_headers[1:]))
    _check_layout(
        parse_server,
        [
            "Target",
            "Healthy",
            "Endpoint",
            "Managed",
            "Restart",
            "Last probe",
            "Last ok",
            "Last fail",
            "Tiers",
        ],
        wrap={"Target", "Endpoint", "Managed", "Last probe", "Last ok", "Last fail", "Tiers"},
    )
    assert parse_server.columns[2].overflow == "fold"
    assert main.columns[-1].overflow == parse_server.columns[-1].overflow == "fold"
    assert stats.columns[-1].overflow == "fold"
    assert type(next(iter(stats.columns[-1].cells))) is str
    assert isinstance(next(iter(scans.columns[-1].cells)), output.CompactPath)
    for table in (stats, scans):
        assert _render(monkeypatch, table, tty=False)[-1].endswith(LONG_PATH)

    lines = _render(monkeypatch, stats, tty=True)
    header = next(i for i, line in enumerate(lines) if "Path" in line)
    start = lines[header].index("Path")
    assert "".join(line[start:].strip() for line in lines[header + 1 :]) == LONG_PATH

    lines = _render(monkeypatch, scans, tty=True)
    header = next(i for i, line in enumerate(lines) if "Path" in line)
    (row,) = lines[header + 1 :]
    assert row.split()[0] == "1"
    tail = row[lines[header].index("Path") :].strip()
    assert tail.startswith("…") and tail.endswith("24.pdf") and LONG_PATH.endswith(tail[1:])


def test_watch_stats_preserves_roots_with_large_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """五位数统计挤占列宽时，终端仍能逐行还原同名监听目录，管道中每条记录独占一行。"""
    watches = [
        models.WatchStats(
            watch_id=1,
            path="/vol/sales/contracts",
            status="unreachable",
            total_files=15000,
            active_files=14000,
            doc_count=13000,
            parse_done_count=14321,
            parse_pending_count=1204,
            parse_parsing_count=4,
            parse_failed_count=112,
        ),
        models.WatchStats(
            watch_id=2,
            path="/vol/legal/contracts",
            status="active",
            total_files=15800,
            active_files=14800,
            doc_count=13800,
            parse_done_count=14621,
            parse_pending_count=804,
            parse_parsing_count=4,
            parse_failed_count=112,
        ),
    ]
    status = models.ServerStatusResponse(
        running=True,
        uptime_seconds=1,
        socket_path="/tmp/sock",
        data_dir="/tmp/data",
        sqlite_path="/tmp/db",
        log_path="/tmp/log",
        watch_stats=watches,
    )
    monkeypatch.setattr(output, "console", Console(width=80, force_terminal=True, markup=False))
    table = next(
        item for item in server._render_server_status(status) if isinstance(item, Table) and item.title == "Watch Stats"
    )
    lines = _render(monkeypatch, table, tty=True, width=80)
    start = next(line.index("Path") for line in lines if "Path" in line)
    sales = next(i for i, line in enumerate(lines) if "15000" in line)
    legal = next(i for i, line in enumerate(lines) if "15800" in line)
    assert "".join(line[start:].strip() for line in lines[sales:legal]) == watches[0].path
    assert "".join(line[start:].strip() for line in lines[legal:]) == watches[1].path

    _, _, sales_row, legal_row = _render(monkeypatch, table, tty=False)
    assert sales_row.split()[-2:] == ["14321/1204/4/112", watches[0].path]
    assert legal_row.split()[-2:] == ["14621/804/4/112", watches[1].path]


def test_parse_server_keeps_health_and_tiers(monkeypatch: pytest.MonkeyPatch) -> None:
    """窄终端按服务展示健康状态与档位，管道中每个服务的完整信息独占一行。"""
    status = models.ServerStatusResponse(
        running=True,
        uptime_seconds=1,
        socket_path="/tmp/sock",
        data_dir="/tmp/data",
        sqlite_path="/tmp/db",
        log_path="/tmp/log",
        parse_server=models.ParseServerStatus(
            local=models.LocalParseServerStatus(
                mode="managed",
                url="http://127.0.0.1:18000",
                managed_tier="basic",
                managed_pid=45678,
                managed_running=True,
                healthy=True,
                supported_tiers=["flash", "basic", "standard"],
            ),
            remote=models.RemoteParseServerStatus(
                url="https://mineru.net/api",
                healthy=False,
                supported_tiers=["flash", "basic", "standard", "advanced"],
            ),
        ),
    )
    table = next(
        item for item in server._render_server_status(status) if isinstance(item, Table) and item.title == "Parse Server"
    )
    lines = _render(monkeypatch, table, tty=True)
    header = next(line for line in lines if "Healthy" in line)
    health = header.index("Healthy")
    tiers = header.index("Tiers")
    local = next(i for i, line in enumerate(lines) if line.startswith("Local"))
    remote = next(i for i, line in enumerate(lines) if line.startswith("Remote"))
    assert lines[local][health : health + len("Healthy")].strip() == "yes"
    assert lines[remote][health : health + len("Healthy")].strip() == "no"
    assert "".join(line[tiers:].strip() for line in lines[local:remote]) == "flash,basic,standard"
    assert "".join(line[tiers:].strip() for line in lines[remote:]) == "flash,basic,standard,advanced"

    _, _, local_row, remote_row = _render(monkeypatch, table, tty=False)
    assert " ".join(local_row.split()) == (
        "Local (managed) yes http://127.0.0.1:18000 tier=basic, pid=45678, running=yes 0/0 - - - flash, basic, standard"
    )
    assert " ".join(remote_row.split()) == "Remote no https://mineru.net/api - - - - - flash, basic, standard, advanced"
