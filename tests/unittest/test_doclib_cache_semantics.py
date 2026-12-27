from __future__ import annotations

from doclib_test_utils import create_content_read_service
from doclib_test_utils import create_doclib_server
from doclib_test_utils import create_health_check
from mineru.doclib.parse_server_state import ParseServerHealth, ProbeResult, ProbeState

from mineru.doclib.services.parse_errors import ParseFailure
from mineru.doclib.services.parse_execution_svc import _local_parse_server_url
from mineru.doclib.services.parse_execution_svc import _remap_api_result_pages_to_page_range
from mineru.doclib.services.parse_policy import resolve_default_tier
from mineru.parser.page_range import expand_page_range

from doclib_test_utils import create_parse_services
from mineru.doclib.services import ingest_svc as ingest_svc_module
from mineru.doclib.services.ingest_svc import FileRefreshResult
from mineru.doclib.services.parse_policy import resolve_parsing_rule_default_tier
from docvortex.schema import Producer
from mineru.integrations.docvortex import build_metadata
from _span_test_utils import inline as _inline, inline_text

import asyncio
import hashlib
import json
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from PIL import Image

from mineru.config import LogConfig, ManagedParseServerConfig
from mineru.doclib.background.compaction import Compaction
from mineru.doclib.background.device_monitor import DeviceMonitor
from mineru.doclib.background.ingest import IngestWorkerPool
from mineru.doclib.background.parse_server_health import (
    MAX_RESTART_ATTEMPTS,
    _managed_parse_server_needs_restart,
    api_server_args_for_tier,
    select_available_managed_port,
    start_managed_parse_server,
    stop_managed_parse_server,
)
from mineru.doclib.background.watch import WatchLoop
from mineru.doclib.config_defaults import CONFIG_DEFAULTS
from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.core.file_io import FileStat, get_file_stat
from mineru.doclib.core.fts import FTSManager
from mineru.doclib.locators import ContentCursor
from mineru.doclib.services.content_read_svc import (
    _find_block_by_no,
    _LocatorParts,
    _make_doclib_image_renderer,
    _ReadPlan,
    _locator_after,
)
from mineru.doclib.core import parse_artifacts as parse_artifacts_module
from mineru.doclib.services.cleanup_svc import CleanupService
from mineru.doclib.services.config_svc import ConfigService

from mineru.doclib.core.parse_artifacts import filter_pages_by_user_range, load_pages_from_done_batches, parse_batch_json_path
from mineru.doclib.services.scan_svc import ScanService
from mineru.doclib.services.search_svc import SearchService
from mineru.doclib.types import DocContentExportRequest, FileInfo, InvalidateRequest, ParseResponse, WatchRequest
from mineru.errors import InvalidRequestError, MineruError, NotFoundError
from mineru.filetypes import file_type_for_extension
from mineru.parser.api_client import _APITransportError, _V1APIError
from mineru.parser.base import ParseResult
from mineru.parser import MIDDLE_JSON_SCHEMA_VERSION
from mineru.types import (
    BlockBase,
    BlockType,
    ChartBlock,
    ChartBodyBlock,
    EquationBlock,
    ImageAnnotationBlock,
    ImageBlock,
    ImageBodyBlock,
    MiddleJson,
    PageInfo,
    TableBlock,
    TableBodyBlock,
    TextBlock,
    Tier,
)
from mineru.version import __version__


class _Cursor:
    def __init__(self, rowcount: int, lastrowid: int | None = None) -> None:
        self.rowcount = rowcount
        self.lastrowid = lastrowid


class _FakeDB:
    def __init__(
        self,
        *,
        parses: list[dict[str, Any]],
        file_row: dict[str, Any] | None,
        doc_row: dict[str, Any] | None = None,
    ) -> None:
        self.parses = parses
        self.file_row = file_row
        self.doc_row = doc_row
        self.updated_priorities: list[int] = []

    async def execute(self, sql: str, params: tuple[Any, ...]) -> _Cursor:
        if sql.startswith("UPDATE parses SET status=?, updated_at=?"):
            status, _, sha256, done_status, *rest = params
            tier = rest[0] if rest else None
            rowcount = 0
            for row in self.parses:
                if row["sha256"] != sha256 or row["status"] != done_status:
                    continue
                if tier and row["tier"] != tier:
                    continue
                row["status"] = status
                rowcount += 1
            return _Cursor(rowcount)
        if sql.startswith("UPDATE parses SET priority=1"):
            parse_id = params[1]
            self.updated_priorities.append(parse_id)
            for row in self.parses:
                if row["id"] == parse_id:
                    row["priority"] = 1
                    return _Cursor(1)
        if sql.startswith("UPDATE parses SET status=?, error_code=?, error_msg=?"):
            status, error_code, error_msg, updated_at, parse_id = params
            for row in self.parses:
                if row["id"] == parse_id:
                    row["status"] = status
                    row["error_code"] = error_code
                    row["error_msg"] = error_msg
                    row["locked_at"] = None
                    row["updated_at"] = updated_at
                    return _Cursor(1)
        if sql.startswith("UPDATE parses SET status=?, done_at=?"):
            status, done_at, via, updated_at, parse_id = params
            for row in self.parses:
                if row["id"] == parse_id:
                    row["status"] = status
                    row["done_at"] = done_at
                    row["via"] = via
                    row["locked_at"] = None
                    row["updated_at"] = updated_at
                    return _Cursor(1)
        if sql.startswith("UPDATE parses SET status=?, page_range=?, done_at=?"):
            status, page_range, done_at, via, updated_at, plan_digest, parse_id = params
            for row in self.parses:
                if row["id"] == parse_id:
                    row["status"] = status
                    row["page_range"] = page_range
                    row["pagination_plan_sha256"] = plan_digest
                    row["done_at"] = done_at
                    row["via"] = via
                    row["locked_at"] = None
                    row["updated_at"] = updated_at
                    return _Cursor(1)
        if sql.startswith("UPDATE docs SET page_count=?"):
            page_count, updated_at, sha256 = params
            if self.doc_row and self.doc_row["sha256"] == sha256:
                self.doc_row["page_count"] = page_count
                self.doc_row["updated_at"] = updated_at
                return _Cursor(1)
        return _Cursor(0)

    async def execute_atomic(self, statements: list[tuple[str, tuple]]) -> int:
        """在当前测试的单协程内应用完整批次发布，沿用逐条 SQL 的记录方式。"""
        for sql, params in statements:
            await self.execute(sql, params)
        return len(statements)

    async def fetchone_write(self, sql: str, params: tuple[Any, ...]) -> dict[str, int] | None:
        """模拟带页数快照条件的入队语句，并返回真实协议中的任务编号。"""
        assert sql.startswith("INSERT INTO parses") and sql.endswith("RETURNING id")
        sha, count = params[-2:]
        if not self.doc_row or (self.doc_row["sha256"], self.doc_row["page_count"]) != (sha, count):
            return None
        return {"id": await self.execute_insert(sql, params[:-2])}

    async def execute_insert(self, sql: str, params: tuple[Any, ...]) -> int:
        if sql.startswith("INSERT INTO parses"):
            parse_id = max((row.get("id", 0) for row in self.parses), default=0) + 1
            sha256, tier, page_range, status, privacy, created_at, updated_at = params
            self.parses.append(
                {
                    "id": parse_id,
                    "sha256": sha256,
                    "tier": tier,
                    "page_range": page_range,
                    "status": status,
                    "privacy": privacy,
                    "priority": 1,
                    "created_at": created_at,
                    "updated_at": updated_at,
                    "done_at": None,
                }
            )
            return parse_id
        return 0

    async def fetchone(self, sql: str, params: tuple[Any, ...]) -> dict[str, Any] | None:
        if sql.startswith("SELECT * FROM files WHERE path="):
            path = params[0]
            if self.file_row and self.file_row["path"] == path and self.file_row["status"] == "active":
                return self.file_row
        if sql.startswith("SELECT page_count FROM docs WHERE sha256=") or sql.startswith("SELECT * FROM docs WHERE sha256="):
            sha256 = params[0]
            if self.doc_row and self.doc_row["sha256"] == sha256:
                return self.doc_row
        if sql.startswith("SELECT * FROM files WHERE sha256="):
            sha256 = params[0]
            if self.file_row and self.file_row["sha256"] == sha256 and self.file_row["status"] == "active":
                return self.file_row
        if sql.startswith("SELECT status FROM parses WHERE id=") or sql.startswith("SELECT * FROM parses WHERE id="):
            parse_id = params[0]
            for row in self.parses:
                if row["id"] == parse_id:
                    return row
        return None

    async def fetchall(self, sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        if sql.startswith("SELECT * FROM files WHERE sha256=? AND status=? ORDER BY updated_at DESC"):
            sha256 = params[0]
            if self.file_row and self.file_row.get("sha256") == sha256 and self.file_row["status"] == "active":
                return [self.file_row]
            return []
        if sql.startswith("SELECT * FROM parses WHERE id IN"):
            ids = set(params)
            return [row for row in self.parses if row["id"] in ids]
        if sql.startswith("SELECT * FROM parses WHERE sha256=? AND tier=? AND status=?"):
            sha256, tier, status = params
            rows = [row for row in self.parses if row["sha256"] == sha256 and row["tier"] == tier and row["status"] == status]
            return sorted(rows, key=lambda row: row["done_at"] or 0, reverse=True)
        if sql.startswith(
            "SELECT page_range, done_at, pagination_plan_sha256 FROM parses WHERE sha256=? AND tier=? AND status=?"
        ):
            sha256, tier, status = params
            rows = [
                {
                    "page_range": row["page_range"],
                    "done_at": row["done_at"],
                    "pagination_plan_sha256": row.get("pagination_plan_sha256"),
                }
                for row in self.parses
                if row["sha256"] == sha256 and row["tier"] == tier and row["status"] == status
            ]
            return sorted(rows, key=lambda row: row["done_at"] or 0, reverse=True)
        if sql.startswith("SELECT * FROM parses WHERE sha256=? AND tier=? AND status IN (?, ?)"):
            sha256, tier, *statuses = params
            return [row for row in self.parses if row["sha256"] == sha256 and row["tier"] == tier and row["status"] in statuses]
        if sql.startswith("SELECT * FROM parses WHERE sha256=? AND status=?"):
            sha256, status = params
            rows = [row for row in self.parses if row["sha256"] == sha256 and row["status"] == status]
            return sorted(rows, key=lambda row: row["done_at"], reverse=True)
        return []


class _FakeFTS:
    replacement_statements = staticmethod(FTSManager.replacement_statements)

    def __init__(self) -> None:
        self.deleted: list[str] = []
        self.replaced: list[dict[str, Any]] = []

    async def delete(self, sha256: str) -> None:
        self.deleted.append(sha256)

    async def replace(self, **kwargs: Any) -> None:
        self.replaced.append(kwargs)


class _FilenameOnlyFTS:
    async def upsert_filename(self, file_id: int, stem: str, ext: str) -> None:
        pass


def _write_batch(
    data_dir: Path,
    sha256: str,
    tier: Tier,
    page_range: str,
    done_at: int,
    json_pages: list[dict],
    *,
    file_suffix: str = "pdf",
    is_full_document: bool = True,
) -> None:
    path = Path(parse_batch_json_path(str(data_dir), sha256, tier, page_range, done_at))
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": MIDDLE_JSON_SCHEMA_VERSION,
        "pages": json_pages,
        "is_full_document": is_full_document,
        "metadata": {"file_suffix": file_suffix, "producer": {"name": "mineru", "version": __version__}},
        "schema": "docvortex.middle",
        "extensions": {"mineru": {"tier": "basic", "parse_mode": "txt"}},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=4), encoding="utf-8")


def _image_page(image_path: str) -> PageInfo:
    body = ImageBodyBlock(type=BlockType.IMAGE_BODY, index=0, bbox=(0.1, 0.1, 0.2, 0.2), content="", image_path=image_path)
    image_block = ImageBlock(type=BlockType.IMAGE, index=0, bbox=(0.1, 0.1, 0.2, 0.2), content=[body])
    return PageInfo(page_idx=0, blocks=[image_block])


def _text_page(text: str) -> PageInfo:
    block = TextBlock(type=BlockType.TEXT, index=0, bbox=(0.0, 0.0, 0.1, 0.1), content=_inline(text))
    return PageInfo(page_idx=0, blocks=[block])


def test_load_pages_from_done_batches_keeps_newest_page_idx(tmp_path: Path) -> None:
    sha256 = "a" * 64
    tier = "standard"
    older_page = {"page_idx": 1, "blocks": []}
    older_duplicate = {
        "page_idx": 2,
        "blocks": [{"type": "text", "index": 0, "bbox": [0.0, 0.0, 0.1, 0.1], "content": _inline("older")}],
    }
    newer_duplicate = {
        "page_idx": 2,
        "blocks": [{"type": "text", "index": 0, "bbox": [0.0, 0.0, 0.1, 0.1], "content": _inline("newer")}],
    }

    _write_batch(tmp_path, sha256, tier, "1-2", 1000, [older_page, older_duplicate])
    _write_batch(tmp_path, sha256, tier, "2", 2000, [newer_duplicate])

    done_rows = [
        {"page_range": "2", "done_at": 2000},
        {"page_range": "1-2", "done_at": 1000},
    ]

    pages = load_pages_from_done_batches(str(tmp_path), sha256, tier, done_rows)

    assert [page.page_idx for page in pages] == [1, 2]
    assert inline_text(pages[1].blocks[0].content) == "newer"  # type: ignore[union-attr]


def test_managed_api_server_args_use_tier_and_selected_port_for_process_start() -> None:
    assert api_server_args_for_tier("standard", host="127.0.0.1", port=16580) == [
        "--tier",
        "standard",
        "--host",
        "127.0.0.1",
        "--port",
        "16580",
        "--preload-models",
        "--log-level",
        "warning",
    ]
    assert api_server_args_for_tier("basic", host="127.0.0.2", port=16581) == [
        "--tier",
        "basic",
        "--host",
        "127.0.0.2",
        "--port",
        "16581",
        "--preload-models",
        "--log-level",
        "warning",
    ]


def test_managed_parse_server_port_selection_tries_configured_range(monkeypatch: pytest.MonkeyPatch) -> None:
    bind_calls: list[tuple[str, int]] = []

    class _Socket:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.bound_port: int | None = None

        def setsockopt(self, *args: object) -> None:
            return None

        def bind(self, address: tuple[str, int]) -> None:
            bind_calls.append(address)
            _host, port = address
            if port in (16580, 16581):
                raise OSError(98, "in use")
            self.bound_port = port

        def getsockname(self) -> tuple[str, int]:
            assert self.bound_port is not None
            return ("127.0.0.1", self.bound_port)

        def close(self) -> None:
            return None

    monkeypatch.setattr("mineru.doclib.background.parse_server_health.socket.socket", _Socket)
    monkeypatch.setattr("mineru.doclib.background.parse_server_health.errno.EADDRINUSE", 98)

    port = select_available_managed_port("127.0.0.1", 16580, strict_port=False, port_probe_count=3)

    assert port == 16582
    assert bind_calls == [("127.0.0.1", 16580), ("127.0.0.1", 16581), ("127.0.0.1", 16582)]


def test_default_tier_error_mentions_remote_when_remote_is_healthy(monkeypatch: pytest.MonkeyPatch) -> None:
    health = ParseServerHealth(
        local=ProbeState(probe=ProbeResult(tiers=["flash"])),
        remote=ProbeState(probe=ProbeResult(healthy=True, tiers=["standard", "advanced"])),
    )

    with pytest.raises(ParseFailure) as exc_info:
        resolve_default_tier(remote=False, health=health)

    assert exc_info.value.code == "quality_tier_unavailable"
    assert "--remote" in exc_info.value.message
    assert "local parse-server" in exc_info.value.message
    assert "--tier flash" in exc_info.value.message


def test_default_tier_error_omits_remote_when_remote_is_unhealthy(monkeypatch: pytest.MonkeyPatch) -> None:
    health = ParseServerHealth(
        local=ProbeState(probe=ProbeResult(tiers=["flash"])),
        remote=ProbeState(probe=ProbeResult()),
    )

    with pytest.raises(ParseFailure) as exc_info:
        resolve_default_tier(remote=False, health=health)

    assert exc_info.value.code == "quality_tier_unavailable"
    assert "--remote" not in exc_info.value.message
    assert "local parse-server" in exc_info.value.message
    assert "--tier flash" in exc_info.value.message


def test_remote_default_tier_preserves_probe_invalid_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    health = ParseServerHealth(
        remote=ProbeState(probe=ProbeResult(error_code="invalid_api_key", error_msg="Invalid or missing API key")),
    )

    with pytest.raises(ParseFailure) as exc_info:
        resolve_default_tier(remote=True, health=health)

    assert exc_info.value.code == "invalid_api_key"
    assert exc_info.value.message == "Remote parse-server authentication failed: Invalid or missing API key"
    assert exc_info.value.param == "parse_server.remote.api_key"


def test_self_hosted_default_tier_preserves_probe_invalid_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    health = ParseServerHealth(
        local=ProbeState(probe=ProbeResult(error_code="invalid_api_key", error_msg="Invalid or missing API key")),
        local_mode="self_hosted",
    )

    with pytest.raises(ParseFailure) as exc_info:
        resolve_default_tier(remote=False, health=health)

    assert exc_info.value.code == "invalid_api_key"
    assert exc_info.value.message == "Local self-hosted parse-server authentication failed: Invalid or missing API key"
    assert exc_info.value.param == "parse_server.local.self_hosted_api_key"


def test_parsing_rule_default_tier_allows_flash_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    health = ParseServerHealth(local=ProbeState(probe=ProbeResult(tiers=["basic", "advanced"])))

    assert resolve_parsing_rule_default_tier(health=health) == "basic"

    health.local.probe = ProbeResult(tiers=["basic", "standard", "advanced"])
    assert resolve_parsing_rule_default_tier(health=health) == "standard"

    health.local.probe = ProbeResult(tiers=["flash"])
    assert resolve_parsing_rule_default_tier(health=health) == "flash"


def test_read_without_tier_uses_highest_cached_tier(tmp_path: Path) -> None:
    """默认档位仅从有效协议缓存选择，忽略更高档位的历史结果。"""
    sha256 = "a" * 64
    rows = []
    for tier in ["flash", "basic", "standard", "advanced"]:
        _write_batch(tmp_path, sha256, tier, "1", 1000, [_text_page(tier).to_dict()])
        rows.append({"sha256": sha256, "tier": tier, "page_range": "1", "done_at": 1000, "status": "done"})
    server = create_doclib_server(SimpleNamespace(db=_FakeDB(parses=rows, file_row=None), data_dir=str(tmp_path)))
    assert (
        asyncio.run(create_content_read_service(server.state.db, data_dir=server.state.data_dir)._default_read_tier(sha256))
        == "advanced"
    )
    stale = Path(parse_batch_json_path(str(tmp_path), sha256, "advanced", "1", 1000))
    stale.write_text('{"schema_version":"1.0","pages":[]}')
    assert (
        asyncio.run(create_content_read_service(server.state.db, data_dir=server.state.data_dir)._default_read_tier(sha256))
        == "standard"
    )


def test_managed_local_parse_server_url_uses_health_managed_url() -> None:
    health = ParseServerHealth(managed_url="http://127.0.0.1:16582")

    assert _local_parse_server_url("managed", health) == "http://127.0.0.1:16582"


def test_parse_server_health_probe_disables_env_proxy_for_local_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[bool] = []

    class _Response:
        status_code = 200

        def json(self) -> dict[str, list[dict[str, str]]]:
            return {"data": [{"id": "standard"}]}

    class _AsyncClient:
        def __init__(self, *, timeout: int, trust_env: bool) -> None:
            calls.append(trust_env)

        async def __aenter__(self) -> "_AsyncClient":
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def get(self, url: str, headers: dict[str, str] | None = None) -> _Response:
            return _Response()

    monkeypatch.setattr("mineru.doclib.background.parse_server_health.httpx.AsyncClient", _AsyncClient)
    checker = create_health_check(None, interval_sec=1, probe_timeout_sec=2, startup_grace_sec=3, stop_timeout_sec=4)

    assert asyncio.run(checker._probe("http://127.0.0.1:16580")) == ProbeResult(healthy=True, tiers=["standard"])
    assert asyncio.run(checker._probe("https://mineru.net/api")) == ProbeResult(healthy=True, tiers=["standard"])
    assert calls == [False, True]


def test_parse_server_health_probe_maps_auth_error_and_passes_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_headers: list[dict[str, str] | None] = []

    class _Response:
        status_code = 401
        text = '{"error":{"code":"invalid_api_key","message":"Invalid or missing API key"}}'

        def json(self) -> dict[str, dict[str, str]]:
            return {"error": {"code": "invalid_api_key", "message": "Invalid or missing API key"}}

    class _AsyncClient:
        def __init__(self, *, timeout: int, trust_env: bool) -> None:
            return None

        async def __aenter__(self) -> "_AsyncClient":
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def get(self, url: str, headers: dict[str, str] | None = None) -> _Response:
            seen_headers.append(headers)
            return _Response()

    monkeypatch.setattr("mineru.doclib.background.parse_server_health.httpx.AsyncClient", _AsyncClient)
    checker = create_health_check(None, interval_sec=1, probe_timeout_sec=2, startup_grace_sec=3, stop_timeout_sec=4)

    result = asyncio.run(checker._probe("https://mineru.net/api", api_key="bad-key"))

    assert result == ProbeResult(error_code="invalid_api_key", error_msg="Invalid or missing API key")
    assert seen_headers == [{"Authorization": "Bearer bad-key"}]


def test_managed_parse_server_does_not_restart_live_child_before_startup_timeout() -> None:
    proc = SimpleNamespace(poll=lambda: None)
    health = ParseServerHealth(
        local=ProbeState(probe=ProbeResult(error_code="parse_server_unavailable")),
        local_starting=True,
        local_started_at=100.0,
        managed_proc=proc,  # type: ignore[arg-type]
    )

    assert _managed_parse_server_needs_restart(health, now=109.0, startup_timeout_sec=10) is False


def test_managed_parse_server_restarts_live_child_after_startup_timeout() -> None:
    proc = SimpleNamespace(poll=lambda: None)
    health = ParseServerHealth(
        local=ProbeState(probe=ProbeResult(error_code="parse_server_unavailable")),
        local_starting=True,
        local_started_at=100.0,
        managed_proc=proc,  # type: ignore[arg-type]
    )

    assert _managed_parse_server_needs_restart(health, now=110.0, startup_timeout_sec=10) is True


@pytest.mark.parametrize(
    "error_code",
    ["model_preload_dependency_missing", "model_preload_files_missing", "model_preload_device_unavailable"],
)
def test_managed_parse_server_does_not_restart_deterministic_model_preload_failure(error_code: str) -> None:
    health = ParseServerHealth(
        local=ProbeState(probe=ProbeResult(error_code=error_code, error_msg="runtime unavailable")),
        local_starting=False,
    )

    assert _managed_parse_server_needs_restart(health, now=100.0, startup_timeout_sec=10) is False


def test_managed_parse_server_restarts_transient_model_preload_failure() -> None:
    health = ParseServerHealth(
        local=ProbeState(probe=ProbeResult(error_code="model_preload_failed", error_msg="engine boot failed")),
        local_starting=False,
    )

    assert _managed_parse_server_needs_restart(health, now=100.0, startup_timeout_sec=10) is True


def test_managed_parse_server_restarts_after_starting_child_exits() -> None:
    proc = SimpleNamespace(poll=lambda: 1)
    health = ParseServerHealth(
        local=ProbeState(probe=ProbeResult(error_code="parse_server_unavailable")),
        local_starting=True,
        managed_proc=proc,  # type: ignore[arg-type]
    )

    assert _managed_parse_server_needs_restart(health, now=100.0, startup_timeout_sec=10) is True


def test_start_managed_parse_server_selects_port_and_writes_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    parse_stdout_log_path = tmp_path / "doclib.parse-server.stdout.log"
    parse_stderr_log_path = tmp_path / "doclib.parse-server.stderr.log"
    popen_calls: list[dict[str, Any]] = []

    class _Proc:
        pid = 12345

    def _popen(*args: Any, **kwargs: Any) -> _Proc:
        popen_calls.append({"args": args, "kwargs": kwargs})
        cmd = args[0]
        assert "--tier" in cmd
        assert cmd[cmd.index("--tier") + 1] == "standard"
        assert "--host" in cmd
        assert cmd[cmd.index("--host") + 1] == "127.0.0.2"
        assert "--port" in cmd
        assert cmd[cmd.index("--port") + 1] == "16582"
        assert cmd[cmd.index("--log-level") + 1] == "warning"
        assert kwargs["stdout"] is not subprocess.DEVNULL
        assert kwargs["stderr"] is not subprocess.DEVNULL
        assert kwargs["stdout"] is not kwargs["stderr"]
        assert kwargs["stdin"] is subprocess.DEVNULL
        assert kwargs["env"]["MINERU_MANAGED_CONTROL"]
        assert kwargs["env"]["PYTHONIOENCODING"] == "utf-8:backslashreplace"
        kwargs["stdout"].write("parse helper stdout\n")
        kwargs["stdout"].flush()
        kwargs["stderr"].write("parse helper stderr\n")
        kwargs["stderr"].flush()
        return _Proc()

    monkeypatch.setattr(
        "mineru.doclib.background.parse_server_health.select_available_managed_port", lambda *args, **kwargs: 16582
    )
    monkeypatch.setattr("mineru.doclib.background.parse_server_health.subprocess.Popen", _popen)

    proc, url, control = start_managed_parse_server(
        tier="standard",
        managed_cfg=ManagedParseServerConfig(host="127.0.0.2", port=16580, port_probe_count=3),
        log_cfg=LogConfig(
            parse_server_stdout_path=str(parse_stdout_log_path),
            parse_server_stderr_path=str(parse_stderr_log_path),
        ),
        marker="test",
    )

    assert proc.pid == 12345
    assert url == "http://127.0.0.2:16582"
    assert popen_calls
    assert parse_stdout_log_path.read_text(encoding="utf-8").endswith("parse helper stdout\n")
    assert parse_stderr_log_path.read_text(encoding="utf-8").endswith("parse helper stderr\n")
    control.close()


def test_stop_managed_parse_server_uses_one_total_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str | tuple[str, float]] = []
    now = 100.0

    def _monotonic() -> float:
        return now

    monkeypatch.setattr("mineru.doclib.background.parse_server_health.time.monotonic", _monotonic)

    class _Control:
        def request_shutdown(self, timeout_sec: float) -> bool:
            events.append(("control.shutdown", timeout_sec))
            return True

        def close(self) -> None:
            events.append("control.close")

    class _Proc:
        pid = 12345
        waits = 0

        def poll(self) -> None:
            return None

        def wait(self, timeout: float) -> None:
            nonlocal now
            self.waits += 1
            events.append(("wait", timeout))
            now += timeout
            if self.waits < 3:
                raise subprocess.TimeoutExpired(cmd=["parse-server"], timeout=timeout)

        def terminate(self) -> None:
            events.append("terminate")

        def kill(self) -> None:
            events.append("kill")

    stop_managed_parse_server(_Proc(), control=_Control(), timeout_sec=4, reason="test")

    assert [event for event in events if isinstance(event, str)] == ["terminate", "kill", "control.close"]
    waits = [event[1] for event in events if isinstance(event, tuple) and event[0] == "wait"]
    assert waits == pytest.approx([2.0, 1.2, 0.8])
    assert sum(waits) == pytest.approx(4.0)


def test_stop_managed_parse_server_shortens_startup_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    waits: list[float] = []

    class _Control:
        def request_shutdown(self, timeout_sec: float) -> bool:
            return True

        def close(self) -> None:
            pass

    class _Proc:
        pid = 12345

        def poll(self) -> None:
            return None

        def wait(self, timeout: float) -> None:
            waits.append(timeout)

    monkeypatch.setattr("mineru.doclib.background.parse_server_health.time.monotonic", lambda: 100.0)

    stop_managed_parse_server(_Proc(), control=_Control(), timeout_sec=10, reason="startup", startup_in_progress=True)

    assert waits == [2.0]


def test_managed_parse_server_restart_writes_stdout_and_stderr_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    parse_stdout_log_path = tmp_path / "doclib.parse-server.stdout.log"
    parse_stderr_log_path = tmp_path / "doclib.parse-server.stderr.log"

    class _ConfigSvc:
        async def get(self, key: str) -> str:
            assert key == "parse_server.local.managed_tier"
            return "standard"

    class _Proc:
        pid = 12345

    def _popen(*args: Any, **kwargs: Any) -> _Proc:
        cmd = args[0]
        assert "--host" in cmd
        assert cmd[cmd.index("--host") + 1] == "127.0.0.2"
        assert "--port" in cmd
        assert cmd[cmd.index("--port") + 1] == "16582"
        assert kwargs["stdout"] is not None
        assert kwargs["stderr"] is not None
        assert kwargs["stdout"] is not subprocess.DEVNULL
        assert kwargs["stderr"] is not subprocess.DEVNULL
        assert kwargs["stdout"] is not kwargs["stderr"]
        kwargs["stdout"].write("parse restart stdout\n")
        kwargs["stdout"].flush()
        kwargs["stderr"].write("parse restart stderr\n")
        kwargs["stderr"].flush()
        return _Proc()

    monkeypatch.setattr(
        "mineru.doclib.background.parse_server_health.select_available_managed_port", lambda *args, **kwargs: 16582
    )
    monkeypatch.setattr("mineru.doclib.background.parse_server_health.subprocess.Popen", _popen)

    checker = create_health_check(
        _ConfigSvc(),
        log_cfg=LogConfig(
            parse_server_stdout_path=str(parse_stdout_log_path), parse_server_stderr_path=str(parse_stderr_log_path)
        ),
        interval_sec=1,
        probe_timeout_sec=2,
        startup_grace_sec=3,
        stop_timeout_sec=4,
        managed_parse_server=ManagedParseServerConfig(host="127.0.0.2", port=16580, port_probe_count=3),
    )
    health = ParseServerHealth()

    try:
        asyncio.run(checker._try_restart_managed(health))
    finally:
        if health.managed_control is not None:
            health.managed_control.close()

    assert health.managed_url == "http://127.0.0.2:16582"
    assert parse_stdout_log_path.read_text(encoding="utf-8").endswith("parse restart stdout\n")
    assert parse_stderr_log_path.read_text(encoding="utf-8").endswith("parse restart stderr\n")


def test_managed_parse_server_restart_ignores_invalid_tier_override(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class _ConfigSvc:
        def __init__(self) -> None:
            self.value = "ultra"

        async def get(self, key: str) -> str:
            assert key == "parse_server.local.managed_tier"
            return self.value

    class _Proc:
        pid = 67890

    config_svc = _ConfigSvc()

    def _popen(*args: Any, **kwargs: Any) -> _Proc:
        cmd = args[0]
        assert "--tier" in cmd
        assert cmd[cmd.index("--tier") + 1] == "standard"
        events.append("start")
        return _Proc()

    monkeypatch.setattr(
        "mineru.doclib.background.parse_server_health.select_available_managed_port", lambda *args, **kwargs: 16582
    )
    monkeypatch.setattr(
        "mineru.doclib.background.parse_server_health.open_managed_parse_server_logs",
        lambda *args, **kwargs: nullcontext((None, None)),
    )
    monkeypatch.setattr("mineru.doclib.background.parse_server_health.subprocess.Popen", _popen)

    checker = create_health_check(
        config_svc,
        interval_sec=1,
        probe_timeout_sec=2,
        startup_grace_sec=3,
        stop_timeout_sec=4,
        managed_parse_server=ManagedParseServerConfig(host="127.0.0.2", port=16580, port_probe_count=3),
    )
    health = ParseServerHealth()

    try:
        asyncio.run(checker._try_restart_managed(health))
    finally:
        if health.managed_control is not None:
            health.managed_control.close()

    assert events == ["start"]
    assert config_svc.value == "ultra"
    assert health.running_managed_tier == "standard"


def test_managed_parse_server_restart_stops_recorded_proc_before_start(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    old_proc = object()

    class _ConfigSvc:
        async def get(self, key: str) -> str:
            assert key == "parse_server.local.managed_tier"
            return "standard"

    class _Proc:
        pid = 67890

    def _stop(proc: object, *, control: object, timeout_sec: int, reason: str, startup_in_progress: bool) -> None:
        assert proc is old_proc
        assert control is None
        assert timeout_sec == 4
        assert reason == "restart"
        assert startup_in_progress is True
        events.append("stop")

    def _popen(*args: Any, **kwargs: Any) -> _Proc:
        assert events == ["stop"]
        events.append("start")
        return _Proc()

    monkeypatch.setattr("mineru.doclib.background.parse_server_health.stop_managed_parse_server", _stop)
    monkeypatch.setattr(
        "mineru.doclib.background.parse_server_health.select_available_managed_port", lambda *args, **kwargs: 16582
    )
    monkeypatch.setattr(
        "mineru.doclib.background.parse_server_health.open_managed_parse_server_logs",
        lambda *args, **kwargs: nullcontext((None, None)),
    )
    monkeypatch.setattr("mineru.doclib.background.parse_server_health.subprocess.Popen", _popen)

    checker = create_health_check(
        _ConfigSvc(),
        interval_sec=1,
        probe_timeout_sec=2,
        startup_grace_sec=3,
        stop_timeout_sec=4,
        managed_parse_server=ManagedParseServerConfig(host="127.0.0.2", port=16580, port_probe_count=3),
    )
    health = ParseServerHealth(managed_proc=old_proc, local_starting=True)

    asyncio.run(checker._try_restart_managed(health))

    assert events == ["stop", "start"]
    assert health.managed_proc.pid == 67890
    health.managed_control.close()


def test_managed_parse_server_tier_change_detection_triggers_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, bool]] = []

    class _ConfigSvc:
        async def get(self, key: str) -> str:
            raise AssertionError(f"unexpected config read: {key}")

    checker = create_health_check(
        _ConfigSvc(),
        interval_sec=1,
        probe_timeout_sec=2,
        startup_grace_sec=3,
        stop_timeout_sec=4,
        managed_parse_server=ManagedParseServerConfig(host="127.0.0.2", port=16580, port_probe_count=3),
    )

    async def _restart(
        health_arg: ParseServerHealth,
        *,
        reason: str,
        marker: str | None,
        count_restart: bool,
    ) -> None:
        assert health_arg is health
        calls.append((reason, marker or "", count_restart))

    monkeypatch.setattr(checker, "_try_restart_managed", _restart)
    health = ParseServerHealth(running_managed_tier="standard")

    restarted = asyncio.run(checker._try_restart_managed_for_tier_change(health, "basic"))
    unchanged = asyncio.run(checker._try_restart_managed_for_tier_change(health, "standard"))

    assert restarted is True
    assert unchanged is False
    assert calls == [("tier-change", "tier change standard->basic", False)]


def test_managed_parse_server_tier_change_restart_uses_desired_tier(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    old_proc = object()

    class _ConfigSvc:
        async def get(self, key: str) -> str:
            assert key == "parse_server.local.managed_tier"
            return "basic"

    class _Proc:
        pid = 24680

    def _stop(proc: object, *, control: object, timeout_sec: int, reason: str, startup_in_progress: bool) -> None:
        assert proc is old_proc
        assert control is None
        assert timeout_sec == 4
        assert reason == "tier-change"
        assert startup_in_progress is False
        events.append("stop")

    def _start(
        *, tier: Tier, managed_cfg: ManagedParseServerConfig, log_cfg: LogConfig | None, marker: str
    ) -> tuple[_Proc, str, None]:
        assert tier == "basic"
        assert managed_cfg.host == "127.0.0.2"
        assert isinstance(log_cfg, LogConfig)
        assert marker == "tier change standard->basic"
        events.append("start")
        return _Proc(), "http://127.0.0.2:16582", None

    monkeypatch.setattr("mineru.doclib.background.parse_server_health.stop_managed_parse_server", _stop)
    monkeypatch.setattr("mineru.doclib.background.parse_server_health.start_managed_parse_server", _start)

    checker = create_health_check(
        _ConfigSvc(),
        interval_sec=1,
        probe_timeout_sec=2,
        startup_grace_sec=3,
        stop_timeout_sec=4,
        managed_parse_server=ManagedParseServerConfig(host="127.0.0.2", port=16580, port_probe_count=3),
    )
    health = ParseServerHealth(managed_proc=old_proc, running_managed_tier="standard", restart_count=2)

    asyncio.run(
        checker._try_restart_managed(
            health,
            reason="tier-change",
            marker="tier change standard->basic",
            count_restart=False,
        )
    )

    assert events == ["stop", "start"]
    assert health.managed_proc.pid == 24680
    assert health.running_managed_tier == "basic"
    assert health.restart_count == 2


def test_healthy_probe_resets_managed_restart_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """健康探测清零托管重启预算，使 MAX_RESTART_ATTEMPTS 只约束连续恢复失败。"""
    health = ParseServerHealth(
        local=ProbeState(url="http://127.0.0.1:16582"),
        local_mode="managed",
        managed_url="http://127.0.0.1:16582",
        running_managed_tier="standard",
        restart_count=MAX_RESTART_ATTEMPTS - 1,
    )

    class _ConfigSvc:
        async def get(self, key: str) -> str:
            values = {
                "parse_server.local.mode": "managed",
                "parse_server.local.managed_tier": "standard",
                "parse_server.remote.url": "https://mineru.net/api",
            }
            return values.get(key, "")

    class _RemoteApiKey:
        value = "remote-key"

    async def _resolve_remote_key(_svc: object) -> _RemoteApiKey:
        return _RemoteApiKey()

    checker = create_health_check(
        _ConfigSvc(),
        interval_sec=0,
        probe_timeout_sec=2,
        startup_grace_sec=3,
        stop_timeout_sec=4,
        startup_timeout_sec=30,
        health=health,
    )

    async def _probe(_url: str, *, api_key: str | None = None) -> ProbeResult:
        checker.running = False
        return ProbeResult(healthy=True, tiers=["standard"])

    monkeypatch.setattr(checker, "_probe", _probe)

    monkeypatch.setattr("mineru.doclib.background.parse_server_health.resolve_remote_api_key", _resolve_remote_key)

    asyncio.run(checker.run())

    assert health.restart_count == 0


def test_get_file_stat_returns_typed_file_stat(tmp_path: Path) -> None:
    source = tmp_path / "note.txt"
    source.write_text("content", encoding="utf-8")

    stat = asyncio.run(get_file_stat(str(source)))

    assert isinstance(stat, FileStat)
    assert stat.size_bytes == source.stat().st_size
    assert stat.mtime_ms == int(source.stat().st_mtime * 1000)


def test_config_defaults_are_code_backed_and_unset_removes_override(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = ConfigService(db)

        seeded_rows = await db.fetchall("SELECT key, value FROM config ORDER BY key")
        assert seeded_rows == []

        assert await service.get("parse_server.local.mode") == CONFIG_DEFAULTS["parse_server.local.mode"]
        config, sources = await service.get_all_with_sources()
        assert config["parse_server.local.mode"] == CONFIG_DEFAULTS["parse_server.local.mode"]
        assert sources["parse_server.local.mode"] == "default"

        await service.set("parse_server.local.mode", "managed")
        assert await service.get("parse_server.local.mode") == "managed"
        config, sources = await service.get_all_with_sources()
        assert config["parse_server.local.mode"] == "managed"
        assert sources["parse_server.local.mode"] == "override"

        await service.unset("parse_server.local.mode")
        assert await service.get("parse_server.local.mode") == CONFIG_DEFAULTS["parse_server.local.mode"]
        config, sources = await service.get_all_with_sources()
        assert config["parse_server.local.mode"] == CONFIG_DEFAULTS["parse_server.local.mode"]
        assert sources["parse_server.local.mode"] == "default"
        assert await db.fetchall("SELECT key, value FROM config ORDER BY key") == []

    asyncio.run(_run())


def test_config_service_rejects_invalid_known_config_values(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = ConfigService(db)

        invalid_values = [
            ("parse_server.local.mode", "totally-invalid-mode"),
            ("parse_server.local.managed_tier", "ultra"),
            ("parse_server.remote.url", "not-a-url"),
            ("parse_server.remote.url", "ftp://example.com/api"),
            ("parse_server.local.self_hosted_url", "not-a-url"),
        ]
        for key, value in invalid_values:
            with pytest.raises(InvalidRequestError) as exc_info:
                await service.set(key, value)
            assert exc_info.value.code == "invalid_config_value"
            assert exc_info.value.param == "value"

        assert await service.get("parse_server.local.mode") == CONFIG_DEFAULTS["parse_server.local.mode"]
        assert await service.get("parse_server.local.managed_tier") == CONFIG_DEFAULTS["parse_server.local.managed_tier"]
        assert await service.get("parse_server.remote.url") == CONFIG_DEFAULTS["parse_server.remote.url"]
        assert await service.get("parse_server.local.self_hosted_url") == CONFIG_DEFAULTS["parse_server.local.self_hosted_url"]
        assert await db.fetchall("SELECT key, value FROM config ORDER BY key") == []

    asyncio.run(_run())


def test_config_service_accepts_valid_url_config_values(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = ConfigService(db)

        await service.set("parse_server.remote.url", "https://example.com/api")
        await service.set("parse_server.local.self_hosted_url", "http://127.0.0.1:16580")
        await service.set("parse_server.local.self_hosted_url", "")

        assert await service.get("parse_server.remote.url") == "https://example.com/api"
        assert await service.get("parse_server.local.self_hosted_url") == ""

    asyncio.run(_run())


def test_remote_api_target_prefers_config_api_key_over_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class _ConfigService:
        async def get(self, key: str) -> str:
            values = {
                "parse_server.remote.url": "https://mineru.net/api",
                "parse_server.remote.api_key": "config-key",
            }
            return values[key]

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=_ConfigService(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
            health=injected_health,
        )

        base_url, api_key, via = await service.execution._resolve_api_target("remote", "standard")

        assert base_url == "https://mineru.net/api"
        assert api_key == "config-key"
        assert via == "remote"

    monkeypatch.setenv("MINERU_API_KEY", "env-key")
    injected_health = ParseServerHealth(remote=ProbeState(probe=ProbeResult(healthy=True)))

    asyncio.run(_run())


def test_remote_api_target_fallback_uses_local_self_hosted_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """远程不可用时回退本地 self-hosted，凭证应取本地 key 而非远程 key。"""

    class _ConfigService:
        async def get(self, key: str) -> str:
            values = {
                "parse_server.remote.url": "https://mineru.net/api",
                "parse_server.remote.api_key": "remote-key",
                "parse_server.local.mode": "self_hosted",
                "parse_server.local.self_hosted_api_key": "local-key",
            }
            return values[key]

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=_ConfigService(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
            health=injected_health,
        )

        base_url, api_key, via = await service.execution._resolve_api_target("remote", "standard")

        assert base_url == "http://127.0.0.1:16580"
        assert api_key == "local-key"
        assert via == "local"

    injected_health = ParseServerHealth(
        remote=ProbeState(probe=ProbeResult(error_code="parse_server_unavailable")),
        local=ProbeState(url="http://127.0.0.1:16580", probe=ProbeResult(healthy=True)),
        local_mode="self_hosted",
        self_hosted_url="http://127.0.0.1:16580",
    )

    asyncio.run(_run())


def test_remote_api_target_fallback_managed_mode_sends_no_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """managed 本地回退不带凭证（managed server 未配置 key，不校验 Bearer）。"""

    class _ConfigService:
        async def get(self, key: str) -> str:
            values = {
                "parse_server.remote.url": "https://mineru.net/api",
                "parse_server.remote.api_key": "remote-key",
                "parse_server.local.mode": "managed",
            }
            return values.get(key, "")

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=_ConfigService(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
            health=injected_health,
        )

        base_url, api_key, via = await service.execution._resolve_api_target("remote", "standard")

        assert base_url == "http://127.0.0.1:16582"
        assert api_key is None
        assert via == "local"

    injected_health = ParseServerHealth(
        remote=ProbeState(probe=ProbeResult(error_code="parse_server_unavailable")),
        local=ProbeState(url="http://127.0.0.1:16582", probe=ProbeResult(healthy=True)),
        local_mode="managed",
        managed_url="http://127.0.0.1:16582",
    )

    asyncio.run(_run())


def test_remote_api_target_preserves_probe_invalid_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class _ConfigService:
        async def get(self, key: str) -> str:
            values = {
                "parse_server.remote.url": "https://mineru.net/api",
                "parse_server.remote.api_key": "bad-key",
            }
            return values[key]

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=_ConfigService(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
            health=injected_health,
        )

        with pytest.raises(ParseFailure) as exc_info:
            await service.execution._resolve_api_target("remote", "standard")

        assert exc_info.value.code == "invalid_api_key"
        assert exc_info.value.message == "Remote parse-server authentication failed: Invalid or missing API key"
        assert exc_info.value.param == "parse_server.remote.api_key"

    injected_health = ParseServerHealth(
        remote=ProbeState(probe=ProbeResult(error_code="invalid_api_key", error_msg="Invalid or missing API key"))
    )

    asyncio.run(_run())


def test_self_hosted_api_target_preserves_probe_invalid_api_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class _ConfigService:
        async def get(self, key: str) -> str:
            values = {
                "parse_server.local.mode": "self_hosted",
                "parse_server.local.self_hosted_api_key": "bad-key",
            }
            return values[key]

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=_ConfigService(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
            health=injected_health,
        )

        with pytest.raises(ParseFailure) as exc_info:
            await service.execution._resolve_api_target("local", "standard")

        assert exc_info.value.code == "invalid_api_key"
        assert exc_info.value.message == "Local self-hosted parse-server authentication failed: Invalid or missing API key"
        assert exc_info.value.param == "parse_server.local.self_hosted_api_key"

    injected_health = ParseServerHealth(
        local=ProbeState(
            url="http://127.0.0.1:16580",
            probe=ProbeResult(error_code="invalid_api_key", error_msg="Invalid or missing API key"),
        ),
        local_mode="self_hosted",
        self_hosted_url="http://127.0.0.1:16580",
    )

    asyncio.run(_run())


def test_data_dir_is_not_runtime_kv_config(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = ConfigService(db)

        config, sources = await service.get_all_with_sources()

        assert "data_dir" not in CONFIG_DEFAULTS
        assert "data_dir" not in config
        assert "data_dir" not in sources

        with pytest.raises(InvalidRequestError, match="Unknown config key: data_dir"):
            await service.get("data_dir")
        with pytest.raises(InvalidRequestError, match="Unknown config key: data_dir"):
            await service.set("data_dir", "/tmp/mineru")
        with pytest.raises(InvalidRequestError, match="Unknown config key: data_dir"):
            await service.unset("data_dir")

    asyncio.run(_run())


def test_remote_parse_server_default_url_is_declared_once() -> None:
    default_url = CONFIG_DEFAULTS["parse_server.remote.url"]
    doclib_dir = Path(__file__).parents[2] / "mineru" / "doclib"
    occurrences = [path for path in doclib_dir.rglob("*.py") if default_url in path.read_text(encoding="utf-8")]

    assert occurrences == [doclib_dir / "config_defaults.py"]


def test_compaction_uses_configured_data_dir(tmp_path: Path) -> None:
    sha256 = "b" * 64
    tier = "standard"
    older_page = {
        "page_idx": 0,
        "blocks": [{"type": "text", "index": 0, "bbox": [0.0, 0.0, 0.1, 0.1], "content": _inline("old")}],
    }
    older_duplicate = {"page_idx": 1, "blocks": older_page["blocks"]}
    newer_duplicate = {
        "page_idx": 1,
        "blocks": [{"type": "text", "index": 0, "bbox": [0.0, 0.0, 0.1, 0.1], "content": _inline("new")}],
    }

    _write_batch(tmp_path, sha256, tier, "1-2", 1000, [older_page, older_duplicate])
    _write_batch(tmp_path, sha256, tier, "2", 2000, [newer_duplicate])

    compaction = Compaction(db=None, interval_sec=600, data_dir=str(tmp_path))
    done_rows = [
        {"page_range": "2", "done_at": 2000},
        {"page_range": "1-2", "done_at": 1000},
    ]

    asyncio.run(compaction._compact_json(sha256, tier, ["1-2"], done_rows, 2000))

    compacted_path = Path(parse_batch_json_path(str(tmp_path), sha256, tier, "1-2", 2000))
    compacted = json.loads(compacted_path.read_text(encoding="utf-8"))

    assert compacted["schema_version"] == MIDDLE_JSON_SCHEMA_VERSION
    assert compacted["is_full_document"] is True
    assert compacted["pages"] == [older_page, newer_duplicate]
    assert sorted(path.name for path in compacted_path.parent.glob("*.json")) == ["1-2_2000.json"]


def test_compaction_repairs_underreported_full_document_ranges(tmp_path: Path) -> None:
    """验证历史整本 JSON 超出 recorded range 时按实际 page_idx 修复且不丢页。"""

    async def _run() -> None:
        """创建真实缓存和数据库行并执行一次文档级压缩。"""
        sha256 = "d" * 64
        tier = "flash"
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, file_type, page_count, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sha256, "ddddddd", 1, "epub", 10, 1, 1),
        )
        for done_at in (1000, 2000):
            await db.execute(
                "INSERT INTO parses (sha256, tier, page_range, status, done_at, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (sha256, tier, "1-10", "done", done_at, done_at, done_at),
            )
            _write_batch(
                tmp_path,
                sha256,
                tier,
                "1-10",
                done_at,
                [{"page_idx": page_idx, "blocks": []} for page_idx in range(12)],
                file_suffix="epub",
            )

        compaction = Compaction(db=db, interval_sec=600, data_dir=str(tmp_path))
        assert await compaction._compact_doc_tier(sha256, tier) == 1

        rows = await db.fetchall("SELECT page_range, done_at FROM parses WHERE sha256=? AND tier=?", (sha256, tier))
        doc = await db.fetchone("SELECT page_count FROM docs WHERE sha256=?", (sha256,))
        compacted_path = Path(parse_batch_json_path(str(tmp_path), sha256, tier, "1-12", 2000))
        compacted = json.loads(compacted_path.read_text(encoding="utf-8"))
        assert rows == [{"page_range": "1-12", "done_at": 2000}]
        assert doc == {"page_count": 12}
        assert compacted["is_full_document"] is True
        assert [page["page_idx"] for page in compacted["pages"]] == list(range(12))
        assert sorted(path.name for path in compacted_path.parent.glob("*.json")) == ["1-12_2000.json"]

    asyncio.run(_run())


def test_compaction_keeps_rows_when_any_source_batch_is_missing(tmp_path: Path) -> None:
    """验证源 batch 不完整时 compaction 不修改数据库或现存 JSON。"""

    async def _run() -> None:
        """构造一条缺失 JSON 的 done row 并确认压缩被跳过。"""
        sha256 = "e" * 64
        tier = "flash"
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, file_type, page_count, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sha256, "eeeeeee", 1, "epub", 12, 1, 1),
        )
        for page_range, done_at in (("1-10", 1000), ("11-12", 2000)):
            await db.execute(
                "INSERT INTO parses (sha256, tier, page_range, status, done_at, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (sha256, tier, page_range, "done", done_at, done_at, done_at),
            )
        _write_batch(
            tmp_path,
            sha256,
            tier,
            "1-10",
            1000,
            [{"page_idx": page_idx, "blocks": []} for page_idx in range(10)],
            file_suffix="epub",
        )

        compaction = Compaction(db=db, interval_sec=600, data_dir=str(tmp_path))
        assert await compaction._compact_doc_tier(sha256, tier) == 0
        rows = await db.fetchall(
            "SELECT page_range, done_at FROM parses WHERE sha256=? AND tier=? ORDER BY done_at",
            (sha256, tier),
        )
        assert rows == [{"page_range": "1-10", "done_at": 1000}, {"page_range": "11-12", "done_at": 2000}]
        assert Path(parse_batch_json_path(str(tmp_path), sha256, tier, "1-10", 1000)).is_file()

    asyncio.run(_run())


def test_invalidate_deletes_fts_when_no_done_batches_remain(tmp_path: Path) -> None:
    sha256 = "c" * 64
    parses = [{"sha256": sha256, "tier": "standard", "page_range": "1", "status": "done", "done_at": 1000}]
    db = _FakeDB(parses=parses, file_row={"sha256": sha256, "status": "active", "filename": "doc.pdf"})
    fts = _FakeFTS()
    service = create_parse_services(db=db, fts=fts, config_svc=None, data_dir=str(tmp_path), parse_lock_timeout_sec=1800)

    count = asyncio.run(service.queue.invalidate(sha256, "standard"))

    assert count == 1
    assert parses[0]["status"] == "superseded"
    assert fts.deleted == [sha256]
    assert fts.replaced == []


def test_invalidate_rebuilds_fts_from_highest_remaining_done_tier(tmp_path: Path) -> None:
    sha256 = "d" * 64
    _write_batch(tmp_path, sha256, "flash", "1", 1000, [{"page_idx": 0, "blocks": []}])
    _write_batch(tmp_path, sha256, "standard", "1", 2000, [{"page_idx": 0, "blocks": []}])
    parses = [
        {"sha256": sha256, "tier": "flash", "page_range": "1", "status": "done", "done_at": 1000},
        {"sha256": sha256, "tier": "standard", "page_range": "1", "status": "done", "done_at": 2000},
    ]
    db = _FakeDB(parses=parses, file_row={"sha256": sha256, "status": "active", "filename": "doc.pdf"})
    fts = _FakeFTS()
    service = create_parse_services(db=db, fts=fts, config_svc=None, data_dir=str(tmp_path), parse_lock_timeout_sec=1800)

    count = asyncio.run(service.queue.invalidate(sha256, "standard"))

    assert count == 1
    assert fts.deleted == []
    assert len(fts.replaced) == 1
    assert fts.replaced[0]["sha256"] == sha256
    assert fts.replaced[0]["tier"] == "flash"


def test_ingest_binds_file_sha_before_creating_parse_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _NoRulesConfig:
        async def match_rules(self, path: str, rule_type: str) -> list[dict[str, Any]]:
            return []

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        # 直接检查插入瞬间的文件绑定，在同一事务内也能验证先绑定再入队。
        await db.execute(
            "CREATE TRIGGER require_bound_file BEFORE INSERT ON parses "
            "WHEN NOT EXISTS (SELECT 1 FROM files WHERE sha256=NEW.sha256 AND status='active') "
            "BEGIN SELECT RAISE(ABORT, 'missing file binding'); END"
        )
        service = create_parse_services(
            db=db,
            fts=_FilenameOnlyFTS(),
            config_svc=_NoRulesConfig(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / "doc.pdf"
        source.write_bytes(b"%PDF-1.4\n")

        async def _metadata(path: str) -> dict[str, Any]:
            return {
                "page_count": 1,
                "title": None,
                "author": None,
                "subject": None,
                "keywords": None,
                "is_image_based": 0,
            }

        monkeypatch.setattr(ingest_svc_module, "extract_metadata", _metadata)

        row = await service.ingest.ingest_file(str(source))
        dangling_parses = await db.fetchall(
            "SELECT p.id FROM parses p LEFT JOIN files f ON f.sha256=p.sha256 AND f.status='active' WHERE f.id IS NULL",
        )

        assert row is not None
        assert await db.fetchall("SELECT sha256 FROM parses") == [{"sha256": row["sha256"]}]
        assert dangling_parses == []

    asyncio.run(_run())


def test_ingest_moved_file_retargets_to_new_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _NoRulesConfig:
        async def match_rules(self, path: str, rule_type: str) -> list[dict[str, Any]]:
            return []

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=_FilenameOnlyFTS(),
            config_svc=_NoRulesConfig(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )

        async def _metadata(path: str) -> dict[str, Any]:
            return {
                "page_count": 1,
                "title": None,
                "author": None,
                "subject": None,
                "keywords": None,
                "is_image_based": 0,
            }

        monkeypatch.setattr(ingest_svc_module, "extract_metadata", _metadata)

        old_dir = tmp_path / "old"
        new_dir = tmp_path / "new"
        old_dir.mkdir()
        new_dir.mkdir()
        source = old_dir / "doc.pdf"
        source.write_bytes(b"%PDF-1.4\n")
        first_row = await service.ingest.ingest_file(str(source))

        source.rename(new_dir / "doc.pdf")
        second_row = await service.ingest.ingest_file(str(new_dir / "doc.pdf"))

        assert first_row is not None
        assert second_row is not None
        assert second_row["path"] == str(new_dir / "doc.pdf")
        stale = await db.fetchone("SELECT status FROM files WHERE id=?", (first_row["id"],))
        assert stale["status"] == "deleted"
        accessible = await parse_artifacts_module.accessible_file_for_sha256(db, second_row["sha256"])
        assert accessible is not None
        assert accessible["path"] == str(new_dir / "doc.pdf")

    asyncio.run(_run())


def test_accessible_file_for_sha256_skips_missing_paths(tmp_path: Path) -> None:
    sha256 = "e" * 64
    existing = tmp_path / "kept.pdf"
    existing.write_bytes(b"%PDF-1.4\n")
    missing = tmp_path / "moved.pdf"

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, first_seen_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (sha256, "sh0rt1d", 10, 1000, 1000),
        )
        insert_sql = (
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, watch_id, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?)"
        )
        await db.execute(insert_sql, (str(missing), "moved.pdf", "pdf", 10, 10, sha256, 2000, 2000))
        await db.execute(insert_sql, (str(existing), "kept.pdf", "pdf", 10, 10, sha256, 1000, 1000))

        row = await parse_artifacts_module.accessible_file_for_sha256(db, sha256)
        assert row is not None
        assert row["path"] == str(existing)

        existing.unlink()
        assert await parse_artifacts_module.accessible_file_for_sha256(db, sha256) is None

    asyncio.run(_run())


def test_request_parse_explicit_image_ingests_and_queues_parse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _NoRulesConfig:
        async def match_rules(self, path: str, rule_type: str) -> list[dict[str, Any]]:
            return []

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=_NoRulesConfig(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / "scan.png"
        source.write_bytes(b"png-bytes")

        async def _metadata(path: str) -> dict[str, Any]:
            return {
                "page_count": 1,
                "title": None,
                "author": None,
                "subject": None,
                "keywords": None,
                "is_image_based": 1,
            }

        monkeypatch.setattr(ingest_svc_module, "extract_metadata", _metadata)

        result = await service.queue.request_parse(str(source), tier="flash")
        with pytest.raises(InvalidRequestError) as range_exc:
            await service.queue.request_parse(str(source), tier="flash", page_range="1")
        file_row = await db.fetchone("SELECT path, ext, sha256, status FROM files WHERE path=?", (str(source),))
        doc_row = await db.fetchone(
            "SELECT short_id, file_type, page_count, is_image_based FROM docs WHERE sha256=?",
            (result.sha256,),
        )
        parse_rows = await db.fetchall("SELECT tier, page_range, status FROM parses WHERE sha256=?", (result.sha256,))

        assert result.status == "pending"
        assert result.tier == "flash"
        assert range_exc.value.code == "page_range_invalid"
        assert range_exc.value.param == "page_range"
        assert doc_row is not None
        assert result.short_id == doc_row["short_id"]
        assert file_row is not None
        assert file_row["ext"] == "png"
        assert file_row["sha256"] == result.sha256
        assert file_row["status"] == "active"
        assert doc_row == {"short_id": result.short_id, "file_type": "image", "page_count": 1, "is_image_based": 1}
        assert parse_rows == [{"tier": "flash", "page_range": "1", "status": "pending"}]

    asyncio.run(_run())


@pytest.mark.parametrize("ext", ["html", "csv", "tsv", "docx", "pptx", "xlsx"])
@pytest.mark.parametrize("tier", ["standard", "advanced"])
def test_request_parse_rejects_quality_tiers_for_non_pdf_image_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ext: str,
    tier: Tier,
) -> None:
    class _NoRulesConfig:
        async def match_rules(self, path: str, rule_type: str) -> list[dict[str, Any]]:
            return []

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=_NoRulesConfig(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / f"sample.{ext}"
        source.write_text("content", encoding="utf-8")

        async def _metadata(path: str) -> dict[str, Any]:
            return {
                "page_count": 1,
                "title": None,
                "author": None,
                "subject": None,
                "keywords": None,
                "is_image_based": 0,
            }

        monkeypatch.setattr(ingest_svc_module, "extract_metadata", _metadata)

        with pytest.raises(InvalidRequestError) as exc_info:
            await service.queue.request_parse(str(source), tier=tier)

        assert exc_info.value.code == "tier_unsupported_for_file_type"
        assert exc_info.value.param == "tier"
        assert tier in exc_info.value.message
        assert ext in exc_info.value.message

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("ext", "expected_tier", "expected_privacy"),
    [
        ("pdf", "standard", "remote"),
        ("html", "flash", "local"),
        ("csv", "flash", "local"),
        ("tsv", "flash", "local"),
    ],
)
def test_refresh_file_applies_parsing_rule_effective_tier_and_privacy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ext: str,
    expected_tier: Tier,
    expected_privacy: str,
) -> None:
    class _RuleConfig:
        async def match_rules(self, path: str, rule_type: str) -> list[dict[str, Any]]:
            return [{"tier": "standard", "page_range": "1", "remote": True}]

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=_RuleConfig(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / f"sample.{ext}"
        source.write_text("%PDF-1.7\n" if ext == "pdf" else "<p>content</p>", encoding="utf-8")

        async def _metadata(path: str) -> dict[str, Any]:
            return {
                "page_count": 1,
                "title": None,
                "author": None,
                "subject": None,
                "keywords": None,
                "is_image_based": 0,
            }

        monkeypatch.setattr(ingest_svc_module, "extract_metadata", _metadata)

        refreshed = await service.ingest.refresh_file(str(source), ensure_ingested=True)
        assert refreshed.file is not None
        parse_rows = await db.fetchall("SELECT tier, privacy, page_range FROM parses")

        assert parse_rows == [{"tier": expected_tier, "privacy": expected_privacy, "page_range": "1"}]

    asyncio.run(_run())


@pytest.mark.parametrize("ext", ["html", "csv", "tsv", "docx", "pptx", "xlsx"])
def test_request_parse_rejects_remote_for_non_pdf_image_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ext: str,
) -> None:
    class _NoRulesConfig:
        async def match_rules(self, path: str, rule_type: str) -> list[dict[str, Any]]:
            return []

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=_NoRulesConfig(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / f"sample.{ext}"
        source.write_text("content", encoding="utf-8")

        async def _metadata(path: str) -> dict[str, Any]:
            return {
                "page_count": 1,
                "title": None,
                "author": None,
                "subject": None,
                "keywords": None,
                "is_image_based": 0,
            }

        monkeypatch.setattr(ingest_svc_module, "extract_metadata", _metadata)

        with pytest.raises(InvalidRequestError) as exc_info:
            await service.queue.request_parse(str(source), remote=True)

        assert exc_info.value.code == "remote_unsupported_for_file_type"
        assert exc_info.value.param == "remote"
        assert ext in exc_info.value.message

    asyncio.run(_run())


@pytest.mark.parametrize("ext", ["txt", "md", "markdown", "rst", "tex"])
@pytest.mark.parametrize(
    ("tier", "force", "remote"),
    [
        (None, False, False),
        ("flash", True, False),
        ("standard", False, False),
        (None, False, True),
    ],
)
def test_request_parse_reports_text_files_do_not_require_parsing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ext: str,
    tier: Tier | None,
    force: bool,
    remote: bool,
) -> None:
    class _NoRulesConfig:
        async def match_rules(self, path: str, rule_type: str) -> list[dict[str, Any]]:
            return []

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        fts = FTSManager(db)
        service = create_parse_services(
            db=db,
            fts=fts,
            config_svc=_NoRulesConfig(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / f"sample.{ext}"
        source.write_text("unique searchable content", encoding="utf-8")

        async def _metadata(path: str) -> dict[str, Any]:
            return {
                "page_count": 1,
                "title": None,
                "author": None,
                "subject": None,
                "keywords": None,
                "is_image_based": 0,
            }

        monkeypatch.setattr(ingest_svc_module, "extract_metadata", _metadata)

        with pytest.raises(InvalidRequestError) as exc_info:
            await service.queue.request_parse(str(source), tier=tier, force=force, remote=remote)

        assert exc_info.value.code == "parse_not_required"
        assert exc_info.value.param == "path"
        assert "Read the file directly" in exc_info.value.message
        file_row = await db.fetchone("SELECT sha256 FROM files WHERE path=?", (str(source),))
        assert file_row is not None
        assert await db.fetchall("SELECT id FROM parses WHERE sha256=?", (file_row["sha256"],)) == []
        assert await fts.search("searchable")

    asyncio.run(_run())


def test_csv_doclib_parse_creates_flash_cache_and_rendered_fts(
    tmp_path: Path,
) -> None:
    """验证 CSV 不再走文本直读，而是生成 flash 缓存并用表格 Markdown 建立 FTS。"""

    class _NoRulesConfig:
        """为 CSV Doclib 集成测试关闭解析规则。"""

        async def match_rules(self, path: str, rule_type: str) -> list[dict[str, Any]]:
            """返回空规则集合，使测试只覆盖默认本地 flash 路径。"""
            return []

    async def _run() -> None:
        """完成 CSV 入库、排队、执行、缓存和 FTS 的完整生命周期。"""
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        fts = FTSManager(db)
        service = create_parse_services(
            db=db,
            fts=fts,
            config_svc=_NoRulesConfig(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / "sample.csv"
        source.write_text("name,score\nAlice,001\nBob,002\n", encoding="utf-8")
        try:
            response = await service.queue.request_parse(str(source))
            assert response.status == "pending"
            assert response.tier == "flash"
            assert response.page_range == "1"
            assert not await fts.search("Alice")

            task = await service.queue.acquire_task()
            assert task is not None
            assert task["tier"] == "flash"
            assert await service.execution.process_doc(task)

            parse_row = await db.fetchone("SELECT status, tier, page_range FROM parses WHERE id=?", (task["id"],))
            assert parse_row == {"status": "done", "tier": "flash", "page_range": "1"}
            assert await fts.search("Alice")
            cached_files = list((tmp_path / "data" / "parsed").rglob("*.json"))
            assert len(cached_files) == 1
            cached_payload = json.loads(cached_files[0].read_text(encoding="utf-8"))
            assert cached_payload["metadata"]["file_suffix"] == "csv"
            assert cached_payload["extensions"]["mineru"]["tier"] == "flash"
        finally:
            await db.close()

    asyncio.run(_run())


def test_tsv_doclib_parse_creates_flash_cache_with_independent_file_type(
    tmp_path: Path,
) -> None:
    """验证 TSV 入库记录独立 file_type，并生成 file_suffix=tsv 的 flash 缓存与 FTS。"""

    class _NoRulesConfig:
        """为 TSV Doclib 集成测试关闭解析规则。"""

        async def match_rules(self, path: str, rule_type: str) -> list[dict[str, Any]]:
            """返回空规则集合，使测试只覆盖默认本地 flash 路径。"""
            return []

    async def _run() -> None:
        """完成 TSV 入库、排队、执行、缓存和 FTS 的完整生命周期。"""
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        fts = FTSManager(db)
        service = create_parse_services(
            db=db,
            fts=fts,
            config_svc=_NoRulesConfig(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / "sample.tsv"
        source.write_text("name\tscore\nAlice\t001\nBob\t002\n", encoding="utf-8")
        try:
            response = await service.queue.request_parse(str(source))
            assert response.status == "pending"
            assert response.tier == "flash"
            assert response.page_range == "1"
            assert not await fts.search("Alice")

            doc_row = await db.fetchone("SELECT file_type FROM docs")
            assert doc_row == {"file_type": "tsv"}

            task = await service.queue.acquire_task()
            assert task is not None
            assert task["tier"] == "flash"
            assert await service.execution.process_doc(task)

            parse_row = await db.fetchone("SELECT status, tier, page_range FROM parses WHERE id=?", (task["id"],))
            assert parse_row == {"status": "done", "tier": "flash", "page_range": "1"}
            assert await fts.search("Alice")
            cached_files = list((tmp_path / "data" / "parsed").rglob("*.json"))
            assert len(cached_files) == 1
            cached_payload = json.loads(cached_files[0].read_text(encoding="utf-8"))
            assert cached_payload["metadata"]["file_suffix"] == "tsv"
            assert cached_payload["extensions"]["mineru"]["tier"] == "flash"
        finally:
            await db.close()

    asyncio.run(_run())


@pytest.mark.parametrize("ext", ["pdf", "png"])
def test_request_parse_rejects_flash_tier_for_remote_quality_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ext: str,
) -> None:
    class _NoRulesConfig:
        async def match_rules(self, path: str, rule_type: str) -> list[dict[str, Any]]:
            return []

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=_NoRulesConfig(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / f"sample.{ext}"
        source.write_bytes(b"%PDF-1.4\n" if ext == "pdf" else b"png-bytes")

        async def _metadata(path: str) -> dict[str, Any]:
            return {
                "page_count": 1,
                "title": None,
                "author": None,
                "subject": None,
                "keywords": None,
                "is_image_based": int(ext != "pdf"),
            }

        monkeypatch.setattr(ingest_svc_module, "extract_metadata", _metadata)

        with pytest.raises(InvalidRequestError) as exc_info:
            await service.queue.request_parse(str(source), tier="flash", remote=True)

        assert exc_info.value.code == "tier_unsupported_for_remote"
        assert exc_info.value.param == "tier"
        assert "flash" in exc_info.value.message
        assert "remote" in exc_info.value.message

    asyncio.run(_run())


def test_request_parse_rejects_unsupported_file_type_before_parse_response(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=None,
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / "sample.unsupported"
        source.write_text("content", encoding="utf-8")

        with pytest.raises(InvalidRequestError) as exc_info:
            await service.queue.request_parse(str(source), tier="flash")

        assert exc_info.value.code == "file_type_unsupported"
        assert exc_info.value.param == "path"

    asyncio.run(_run())


@pytest.mark.parametrize(
    "ext",
    ["doc", "ppt", "xls"],
)
def test_request_parse_accepts_legacy_office_formats(tmp_path: Path, ext: str) -> None:
    """legacy Office 二进制格式端到端可解析：request_parse 应接受并按 flash tier 排队。"""

    class _NoRulesConfig:
        async def match_rules(self, path: str, rule_type: str) -> list[dict[str, Any]]:
            return []

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=_NoRulesConfig(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / f"sample.{ext}"
        source.write_bytes(b"office")

        response = await service.queue.request_parse(str(source), tier="flash")

        assert response.tier == "flash"
        assert response.status == "pending"
        assert response.created_parse_ids or response.reused_parse_ids

    asyncio.run(_run())


def test_request_parse_reuses_ingested_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """绕过 SDK 直接提交相对路径，入库和排队仍应复用绝对路径对应的记录。"""
    monkeypatch.chdir(tmp_path)
    source = Path("scan.png")
    Image.new("RGB", (32, 32), "white").save(source)

    async def _run() -> None:
        """使用真实 SQLite 文件表和任务队列检查路径、任务复用与缺失文件错误。"""
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        try:
            service = create_parse_services(
                db, FTSManager(db), ConfigService(db), str(tmp_path / "data"), parse_lock_timeout_sec=1800
            )
            first = await service.queue.request_parse(str(source), tier="standard")
            second = await service.queue.request_parse(str(source.absolute()), tier="standard")
            assert first.wait_parse_ids
            assert second.reused_parse_ids == first.wait_parse_ids
            assert not second.created_parse_ids
            assert await db.fetchall("SELECT path FROM files") == [{"path": str(source.absolute())}]
            with pytest.raises(InvalidRequestError) as exc:
                await service.queue.request_parse("missing.png", tier="standard")
            assert exc.value.code == "file_not_found"
        finally:
            await db.close()

    asyncio.run(_run())


@pytest.mark.parametrize("alias", ["relative", "home", "dot_segments"])
def test_by_path_queries_find_normalized_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, alias: str) -> None:
    """按路径查询文件和文档时，相对路径、~ 与 .. 均应命中入库时登记的绝对路径。"""
    source = tmp_path / "notes.txt"
    source.write_text("hello", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    path = {"relative": "notes.txt", "home": "~/notes.txt", "dot_segments": f"{tmp_path}/sub/../notes.txt"}[alias]

    async def _run() -> None:
        """使用真实 SQLite 和入库服务直接调用服务端接口，绕过客户端的路径展开。"""
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        try:
            services = create_parse_services(
                db, FTSManager(db), ConfigService(db), str(tmp_path / "data"), parse_lock_timeout_sec=1800
            )
            server = create_doclib_server(SimpleNamespace(db=db, ingest_svc=services.ingest, data_dir=str(tmp_path / "data")))
            file_info = await server.get_file_by_path(path)
            doc_info = await server.get_doc_by_path(path)
            assert file_info.file is not None
            assert file_info.file.path == str(source)
            assert doc_info.sha256 == file_info.file.sha256
            with pytest.raises(NotFoundError):
                await server.get_file_by_path("missing.txt")
        finally:
            await db.close()

    asyncio.run(_run())


def test_request_parse_raises_ingest_failed_when_file_row_has_no_sha(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=None,
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / "sample.pdf"
        source.write_bytes(b"%PDF-1.4\n")
        stat = source.stat()
        now = 1000
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?)",
            (str(source), source.name, "pdf", stat.st_size, int(stat.st_mtime * 1000), "active", now, now),
        )

        async def _refresh_file(*args: Any, **kwargs: Any) -> FileRefreshResult:
            return FileRefreshResult(
                file=FileInfo(
                    path=str(source),
                    filename=source.name,
                    ext="pdf",
                    size_bytes=stat.st_size,
                    mtime_ms=int(stat.st_mtime * 1000),
                    sha256=None,
                    status="active",
                    first_seen_at=now,
                    updated_at=now,
                ),
                status="known",
            )

        service.ingest.refresh_file = _refresh_file  # type: ignore[method-assign]

        with pytest.raises(MineruError) as exc_info:
            await service.queue.request_parse(str(source), tier="flash")

        assert exc_info.value.code == "ingest_failed"
        assert exc_info.value.param == "path"

    asyncio.run(_run())


def test_force_request_reuses_active_and_creates_only_uncovered_parse(tmp_path: Path) -> None:
    sha256 = "e" * 64
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    stat = source.stat()
    path = str(source)
    parses = [
        {
            "id": 10,
            "sha256": sha256,
            "tier": "standard",
            "page_range": "1-5",
            "status": "done",
            "priority": 0,
            "done_at": 1000,
            "created_at": 900,
        },
        {
            "id": 11,
            "sha256": sha256,
            "tier": "standard",
            "page_range": "6-8",
            "status": "pending",
            "priority": 0,
            "done_at": None,
            "created_at": 1100,
        },
    ]
    db = _FakeDB(
        parses=parses,
        file_row={
            "path": path,
            "filename": "doc.pdf",
            "sha256": sha256,
            "status": "active",
            "ext": "pdf",
            "mtime_ms": int(stat.st_mtime * 1000),
            "size_bytes": stat.st_size,
            "first_seen_at": 100,
            "updated_at": 100,
        },
        doc_row={"sha256": sha256, "short_id": "eeeeeee", "page_count": 10},
    )
    service = create_parse_services(db=db, fts=_FakeFTS(), config_svc=None, data_dir=str(tmp_path), parse_lock_timeout_sec=1800)

    result = asyncio.run(service.queue.request_parse(path, tier="standard", page_range="1-10", force=True))

    assert isinstance(result, ParseResponse)
    assert result.wait_parse_ids == [11, 12]
    assert result.reused_parse_ids == [11]
    assert result.created_parse_ids == [12]
    assert result.page_range == "1-10"
    assert result.short_id == "eeeeeee"
    assert result.status == "pending"
    assert result.cache_hit is False
    assert db.updated_priorities == [11]
    assert parses[-1]["page_range"] == "1-5,9-10"


def test_non_pdf_requests_use_one_full_document_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证非 PDF 初始、历史 partial 和 active 路径始终使用一个整本 batch。"""

    class _NoRulesConfig:
        """关闭解析规则，让测试只观察默认整本调度。"""

        async def match_rules(self, path: str, rule_type: str) -> list[dict[str, Any]]:
            """返回空规则列表。"""
            return []

    async def _run() -> None:
        """依次验证初始任务、历史 partial 修复和 active 复用。"""
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=_NoRulesConfig(),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / "book.epub"
        source.write_bytes(b"epub-placeholder")

        async def _metadata(path: str) -> dict[str, Any]:
            """返回十二个逻辑 spine 页的确定性 metadata。"""
            return {
                "page_count": 12,
                "title": "Book",
                "author": None,
                "subject": None,
                "keywords": None,
                "is_image_based": 0,
            }

        monkeypatch.setattr(ingest_svc_module, "extract_metadata", _metadata)

        initial = await service.queue.request_parse(str(source))
        assert initial.page_range == "1-12"
        assert initial.created_parse_ids == []
        assert len(initial.reused_parse_ids) == 1
        initial_id = initial.reused_parse_ids[0]
        file_row = await db.fetchone("SELECT sha256 FROM files WHERE path=?", (str(source),))
        assert file_row is not None
        sha256 = file_row["sha256"]

        await db.execute(
            "UPDATE parses SET page_range=?, status=?, done_at=?, updated_at=? WHERE id=?",
            ("1-10", "done", 1000, 1000, initial_id),
        )
        _write_batch(
            tmp_path / "data",
            sha256,
            "flash",
            "1-10",
            1000,
            [{"page_idx": page_idx, "blocks": []} for page_idx in range(12)],
            file_suffix="epub",
        )

        repaired = await service.queue.request_parse(str(source))
        assert repaired.page_range == "1-12"
        assert len(repaired.created_parse_ids) == 1
        repaired_id = repaired.created_parse_ids[0]
        repaired_row = await db.fetchone("SELECT page_range, status FROM parses WHERE id=?", (repaired_id,))
        assert repaired_row == {"page_range": "1-12", "status": "pending"}

        reused = await service.queue.request_parse(str(source), force=True)
        assert reused.created_parse_ids == []
        assert reused.reused_parse_ids == [repaired_id]
        assert reused.page_range == "1-12"

    asyncio.run(_run())


def test_list_parse_records_by_ids_returns_precise_status(tmp_path: Path) -> None:
    parses = [
        {"id": 1, "sha256": "f" * 64, "tier": "standard", "page_range": "1-5", "status": "done", "done_at": 1000},
        {
            "id": 2,
            "sha256": "f" * 64,
            "tier": "standard",
            "page_range": "6-10",
            "status": "failed",
            "error_code": "parse_failed",
            "error_msg": "boom",
        },
    ]
    db = _FakeDB(parses=parses, file_row=None)
    service = create_parse_services(db=db, fts=_FakeFTS(), config_svc=None, data_dir=str(tmp_path), parse_lock_timeout_sec=1800)

    result = asyncio.run(service.queue.list_parse_records(ids=[2, 1]))

    assert result["parses"] == [
        {
            "id": 2,
            "sha256": "f" * 64,
            "tier": "standard",
            "page_range": "6-10",
            "status": "failed",
            "done_at": None,
            "created_at": None,
            "updated_at": None,
            "error": {"code": "parse_failed", "message": "boom"},
        },
        {
            "id": 1,
            "sha256": "f" * 64,
            "tier": "standard",
            "page_range": "1-5",
            "status": "done",
            "done_at": 1000,
            "created_at": None,
            "updated_at": None,
            "error": None,
        },
    ]


def test_filter_pages_by_user_range_uses_one_based_page_numbers() -> None:
    pages = [PageInfo(page_idx=0), PageInfo(page_idx=1), PageInfo(page_idx=2)]

    selected = filter_pages_by_user_range(pages, "1")

    assert [page.page_idx for page in selected] == [0]


def test_expand_page_range_uses_available_subset_and_merges_ranges() -> None:
    assert expand_page_range("1-10,3,4-5", 5) == "1-5"


def test_expand_page_range_rejects_empty_available_subset() -> None:
    with pytest.raises(InvalidRequestError) as exc_info:
        expand_page_range("6-10", 5)

    assert exc_info.value.code == "page_range_invalid"


def test_remap_api_result_pages_to_non_contiguous_page_range() -> None:
    result = ParseResult(
        middle_json=MiddleJson(
            pages=[PageInfo(page_idx=0), PageInfo(page_idx=1), PageInfo(page_idx=2)],
            is_full_document=False,
            metadata={"file_suffix": "pdf", "producer": Producer(name="mineru", version=__version__)},
            extensions=build_metadata(
                effort="medium",
                parse_mode="txt",
            ),
        )
    )

    _remap_api_result_pages_to_page_range(result, "11,13-14")

    assert [page.page_idx for page in result.pages] == [10, 12, 13]


def test_remap_api_result_pages_remaps_page_indices() -> None:
    result = ParseResult.from_dict(
        {
            "schema_version": MIDDLE_JSON_SCHEMA_VERSION,
            "pages": [{"page_idx": 0, "blocks": []}],
            "is_full_document": False,
            "metadata": {"file_suffix": "pdf", "producer": {"name": "mineru", "version": __version__}},
            "schema": "docvortex.middle",
            "extensions": {"mineru": {"tier": "basic", "parse_mode": "txt"}},
        }
    )

    _remap_api_result_pages_to_page_range(result, "5")

    assert result.to_dict()["pages"][0]["page_idx"] == 4


def test_remap_api_result_pages_rejects_count_mismatch() -> None:
    result = ParseResult(
        middle_json=MiddleJson(
            pages=[PageInfo(page_idx=0), PageInfo(page_idx=1)],
            is_full_document=False,
            metadata={"file_suffix": "pdf", "producer": Producer(name="mineru", version=__version__)},
            extensions=build_metadata(
                effort="medium",
                parse_mode="txt",
            ),
        )
    )

    with pytest.raises(ParseFailure) as exc:
        _remap_api_result_pages_to_page_range(result, "11-13")

    assert exc.value.code == "parse_page_remap_failed"


def test_ensure_doc_record_extends_short_id_on_prefix_conflict(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        sha_a = "a" * 64
        sha_b = ("a" * 7) + ("b" * 57)

        for sha256 in (sha_a, sha_b):
            await ingest_svc_module.ensure_doc_record(
                db,
                sha256=sha256,
                size_bytes=10,
                file_type="pdf",
                page_count=1,
                title=None,
                author=None,
                subject=None,
                keywords=None,
                error_code=None,
                error_msg=None,
                first_seen_at=1000,
                updated_at=1000,
            )

        first = await db.fetchone("SELECT short_id FROM docs WHERE sha256=?", (sha_a,))
        second = await db.fetchone("SELECT short_id FROM docs WHERE sha256=?", (sha_b,))

        assert first == {"short_id": "a" * 7}
        assert second == {"short_id": ("a" * 7) + "b"}

    asyncio.run(_run())


def test_ensure_ingested_rebinds_changed_text_file_to_new_sha(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=None, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        source = tmp_path / "note.txt"

        source.write_text("old", encoding="utf-8")
        first = await service.ingest.ensure_ingested(str(source))

        assert first is not None
        assert first["sha256"] == hashlib.sha256(b"old").hexdigest()

        source.write_text("new content", encoding="utf-8")
        discovered = await service.ingest.refresh_file(str(source))
        changed_row = await db.fetchone("SELECT * FROM files WHERE path=?", (str(source),))

        assert discovered.status == "changed"
        assert discovered.needs_ingest is True
        assert discovered.file is not None
        assert discovered.file.sha256 is None
        assert changed_row is not None
        assert changed_row["sha256"] is None

        second = await service.ingest.ensure_ingested(str(source))

        assert second is not None
        assert second["sha256"] == hashlib.sha256(b"new content").hexdigest()
        fts_row = await db.fetchone("SELECT sha256, tier FROM fts_contents WHERE sha256=?", (second["sha256"],))
        assert fts_row == {"sha256": second["sha256"], "tier": None}

    asyncio.run(_run())


def test_refresh_file_normalizes_lexical_path_aliases(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=None, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        root = tmp_path / "docs"
        root.mkdir()
        source = root / "note.txt"
        source.write_text("content", encoding="utf-8")
        alias = root / "." / "nested" / ".." / "note.txt"

        first = await service.ingest.refresh_file(str(alias))
        second = await service.ingest.refresh_file(str(source))
        rows = await db.fetchall("SELECT path FROM files ORDER BY id")

        assert first.status == "new"
        assert second.status == "known"
        assert rows == [{"path": str(source)}]

    asyncio.run(_run())


def test_refresh_file_accepts_concurrent_registration_of_new_file(tmp_path: Path) -> None:
    """并发登记同一新文件只允许首次插入成功，其余调用复用已登记的行。"""

    async def _run() -> None:
        """使用真实数据库校验文件和解析任务均只创建一次。"""
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=ConfigService(db),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / "page.html"
        source.write_text("<html><body>content</body></html>", encoding="utf-8")

        refreshed = await asyncio.gather(*(service.ingest.refresh_file(str(source), ensure_ingested=True) for _ in range(3)))
        rows = await db.fetchall("SELECT path FROM files")
        parses = await db.fetchall("SELECT id FROM parses")

        assert sorted(result.status for result in refreshed) == ["known", "known", "new"]
        assert [result.file.path for result in refreshed if result.file is not None] == [str(source)] * 3
        assert rows == [{"path": str(source)}]
        assert len(parses) == 1

    asyncio.run(_run())


def test_refresh_file_keeps_symlink_and_real_paths_as_distinct_file_entries(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=None, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        real_root = tmp_path / "real-root"
        real_root.mkdir()
        alias_root = tmp_path / "alias-root"
        alias_root.symlink_to(real_root, target_is_directory=True)
        source = real_root / "note.txt"
        source.write_text("content", encoding="utf-8")

        alias_result = await service.ingest.refresh_file(str(alias_root / "note.txt"))
        real_result = await service.ingest.refresh_file(str(source))
        rows = await db.fetchall("SELECT path FROM files ORDER BY path")

        assert alias_result.status == "new"
        assert real_result.status == "new"
        assert rows == [{"path": str(alias_root / "note.txt")}, {"path": str(source)}]

    asyncio.run(_run())


def test_refresh_file_marks_missing_known_path_deleted(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=None, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        source = tmp_path / "note.txt"

        source.write_text("content", encoding="utf-8")
        ingested = await service.ingest.ensure_ingested(str(source))
        assert ingested is not None
        original_sha = ingested["sha256"]

        source.unlink()
        refreshed = await service.ingest.refresh_file(str(source))
        row = await db.fetchone("SELECT sha256, status, deleted_at FROM files WHERE path=?", (str(source),))

        assert refreshed.status == "deleted"
        assert refreshed.file is not None
        assert refreshed.file.sha256 == original_sha
        assert refreshed.file.status == "deleted"
        assert row is not None
        assert row["sha256"] == original_sha
        assert row["status"] == "deleted"
        assert row["deleted_at"] is not None

    asyncio.run(_run())


def test_ensure_ingested_maps_read_permission_error_to_file_permission_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=None, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        source = tmp_path / "locked.pdf"
        source.write_bytes(b"%PDF-1.7\n")

        async def _permission_denied(path: str) -> str:
            raise PermissionError("permission denied")

        monkeypatch.setattr(ingest_svc_module, "compute_sha256", _permission_denied)

        with pytest.raises(InvalidRequestError) as exc_info:
            await service.ingest.ensure_ingested(str(source))

        row = await db.fetchone("SELECT sha256, error_code, error_msg FROM files WHERE path=?", (str(source),))

        assert exc_info.value.code == "file_permission_denied"
        assert exc_info.value.param == "path"
        assert row is not None
        assert row["sha256"] is None
        assert row["error_code"] == "file_permission_denied"
        assert row["error_msg"] == "permission denied"

    asyncio.run(_run())


def test_refresh_file_records_stat_error_without_marking_deleted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=None, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        source = tmp_path / "note.txt"

        source.write_text("content", encoding="utf-8")
        ingested = await service.ingest.ensure_ingested(str(source))
        assert ingested is not None

        async def _permission_denied(path: str) -> dict[str, Any]:
            raise PermissionError("permission denied")

        monkeypatch.setattr(ingest_svc_module, "get_file_stat", _permission_denied)

        refreshed = await service.ingest.refresh_file(str(source))
        row = await db.fetchone("SELECT status, error_code, error_msg, deleted_at FROM files WHERE path=?", (str(source),))

        assert refreshed.status == "error"
        assert refreshed.file is not None
        assert refreshed.file.status == "active"
        assert refreshed.file.error_code == "file_permission_denied"
        assert row is not None
        assert row["status"] == "active"
        assert row["error_code"] == "file_permission_denied"
        assert row["error_msg"] == "permission denied"
        assert row["deleted_at"] is None

    asyncio.run(_run())


def test_request_parse_maps_stat_permission_error_without_existing_file_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=None, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        source = tmp_path / "no_exec_dir" / "inside.pdf"

        async def _permission_denied(path: str) -> dict[str, Any]:
            raise PermissionError(f"permission denied: {path}")

        monkeypatch.setattr(ingest_svc_module, "get_file_stat", _permission_denied)

        with pytest.raises(InvalidRequestError) as exc_info:
            await service.queue.request_parse(str(source), tier="flash")

        assert exc_info.value.code == "file_permission_denied"
        assert exc_info.value.param == "path"
        assert str(source) in exc_info.value.message

    asyncio.run(_run())


def test_ingest_worker_skips_files_with_blocking_stat_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=None, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        source = tmp_path / "note.txt"

        source.write_text("content", encoding="utf-8")
        assert await service.ingest.ensure_ingested(str(source)) is not None

        async def _permission_denied(path: str) -> dict[str, Any]:
            raise PermissionError("permission denied")

        monkeypatch.setattr(ingest_svc_module, "get_file_stat", _permission_denied)

        await service.ingest.refresh_file(str(source))

        worker = IngestWorkerPool(service.ingest, num_workers=1, lock_timeout_sec=60)
        assert await worker._acquire_task() is None

        row = await db.fetchone("SELECT error_code, error_msg, locked_at FROM files WHERE path=?", (str(source),))
        assert row is not None
        assert row["error_code"] == "file_permission_denied"
        assert row["error_msg"] == "permission denied"
        assert row["locked_at"] is None

    asyncio.run(_run())


def test_ingest_worker_preserves_mineru_permission_errors(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=None, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        source = tmp_path / "note.txt"
        now = 1000
        file_id = await db.execute_insert(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (str(source), source.name, "txt", 10, now, now, now),
        )

        worker = IngestWorkerPool(service.ingest, num_workers=1, lock_timeout_sec=60)
        await worker._handle_ingest_error(
            {"id": file_id, "path": str(source), "watch_id": None},
            InvalidRequestError("file_permission_denied", "permission denied", "path"),
        )

        row = await db.fetchone("SELECT error_code, error_msg, locked_at FROM files WHERE id=?", (file_id,))
        assert row is not None
        assert row["error_code"] == "file_permission_denied"
        assert row["error_msg"] == "permission denied"
        assert row["locked_at"] is None
        assert await worker._acquire_task() is None

    asyncio.run(_run())


def test_ingest_worker_preserves_precise_file_access_errors(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=None, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        source = tmp_path / "note.txt"
        now = 1000
        file_id = await db.execute_insert(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (str(source), source.name, "txt", 10, now, now, now),
        )

        worker = IngestWorkerPool(service.ingest, num_workers=1, lock_timeout_sec=60)
        await worker._handle_ingest_error(
            {"id": file_id, "path": str(source), "watch_id": None},
            PermissionError("permission denied"),
        )

        row = await db.fetchone("SELECT error_code, error_msg, locked_at FROM files WHERE id=?", (file_id,))
        assert row is not None
        assert row["error_code"] == "file_permission_denied"
        assert row["error_msg"] == "permission denied"
        assert row["locked_at"] is None
        assert await worker._acquire_task() is None

    asyncio.run(_run())


def test_ingest_worker_skips_any_file_with_existing_error(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=None, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        source = tmp_path / "note.txt"
        now = 1000
        await db.execute_insert(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, error_code, error_msg, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(source), source.name, "txt", 10, now, "ingest_failed", "boom", now, now),
        )

        worker = IngestWorkerPool(service.ingest, num_workers=1, lock_timeout_sec=60)

        assert await worker._acquire_task() is None
        row = await db.fetchone("SELECT error_code, locked_at FROM files WHERE path=?", (str(source),))
        assert row == {"error_code": "ingest_failed", "locked_at": None}

    asyncio.run(_run())


def test_search_filters_by_tier_min_tier_and_file_type(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        fts = FTSManager(db)
        service = SearchService(db, fts)
        now = 1000
        docs = [
            ("1" * 64, "flash", "pdf", "flash.pdf", 2),
            ("2" * 64, "standard", "pdf", "standard.pdf", 12),
            ("3" * 64, "flash", "docx", "flash.docx", 23),
            ("4" * 64, "advanced", "pdf", "advanced.pdf", 34),
            ("5" * 64, None, "text", "note.txt", 1),
        ]

        for sha256, tier, file_type, filename, page_count in docs:
            await db.execute(
                "INSERT INTO docs (sha256, short_id, size_bytes, file_type, page_count, first_seen_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (sha256, sha256[:7], 10, file_type, page_count, now, now),
            )
            await db.execute(
                "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (str(tmp_path / filename), filename, filename.rsplit(".", 1)[1], 10, now, sha256, "active", now, now),
            )
            await fts.replace(sha256=sha256, tier=tier, text="needle content", title="", author="")

        all_results, all_total = await service.search("needle")
        exact_results, exact_total = await service.search("needle", tier="standard")
        flash_results, flash_total = await service.search("needle", tier="flash")
        min_results, min_total = await service.search("needle", min_tier="standard")
        min_flash_results, min_flash_total = await service.search("needle", min_tier="flash")
        type_results, type_total = await service.search("needle", file_type="docx")
        text_results, text_total = await service.search("needle", file_type="text")

        assert all_total == 5
        assert {row["tier"] for row in all_results} == {None, "flash", "standard", "advanced"}
        assert exact_total == 1
        assert [row["tier"] for row in exact_results] == ["standard"]
        assert [row["short_id"] for row in exact_results] == ["2" * 7]
        assert [row["page_count"] for row in exact_results] == [12]
        assert flash_total == 2
        assert {row["short_id"] for row in flash_results} == {"1" * 7, "3" * 7}
        assert min_total == 2
        assert {row["tier"] for row in min_results} == {"standard", "advanced"}
        assert min_flash_total == 4
        assert None not in {row["tier"] for row in min_flash_results}
        assert type_total == 1
        assert [[file["filename"] for file in row["files"]] for row in type_results] == [["flash.docx"]]
        assert [row["short_id"] for row in type_results] == ["3" * 7]
        assert [row["page_count"] for row in type_results] == [23]
        assert text_total == 1
        assert [row["tier"] for row in text_results] == [None]

    asyncio.run(_run())


def test_content_search_does_not_match_filename_but_find_does(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        fts = FTSManager(db)
        service = SearchService(db, fts)
        sha256 = "f" * 64
        now = 1000
        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, file_type, first_seen_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (sha256, sha256[:7], 10, "pdf", now, now),
        )
        file_id = await db.execute_insert(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(tmp_path / "filenameonly.pdf"), "filenameonly.pdf", "pdf", 10, now, sha256, "active", now, now),
        )
        await fts.replace(sha256=sha256, tier="standard", text="body content", title="", author="")
        await fts.upsert_filename(file_id, "filenameonly.pdf", "pdf")

        content_results, content_total = await service.search("filenameonly")
        filename_results, filename_total = await service.search_filenames("filenameonly")

        assert content_results == []
        assert content_total == 0
        assert filename_total == 1
        assert [result["filename"] for result in filename_results] == ["filenameonly.pdf"]

    asyncio.run(_run())


def test_search_returns_all_files_in_reverse_insertion_order(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        fts = FTSManager(db)
        service = SearchService(db, fts)
        now = 1000
        sha_active = "4" * 64
        sha_deleted = "5" * 64
        sha_orphan = "6" * 64

        for sha256 in (sha_active, sha_deleted, sha_orphan):
            await db.execute(
                "INSERT INTO docs (sha256, short_id, size_bytes, file_type, page_count, first_seen_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (sha256, sha256[:7], 10, "pdf", 7 if sha256 == sha_active else 9, now, now),
            )
            await fts.replace(sha256=sha256, tier="standard", text="fallback needle", title="", author="")

        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(tmp_path / "active.pdf"), "active.pdf", "pdf", 10, now, sha_active, "active", now, now),
        )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(tmp_path / "deleted-copy.pdf"), "deleted-copy.pdf", "pdf", 10, now, sha_active, "deleted", now, now),
        )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(tmp_path / "deleted-only.pdf"), "deleted-only.pdf", "pdf", 10, now, sha_deleted, "deleted", now, now),
        )

        results, total = await service.search("fallback")
        files_by_sha = {row["sha256"]: row["files"] for row in results}

        assert total == 3
        assert [(file["filename"], file["status"]) for file in files_by_sha[sha_active]] == [
            ("deleted-copy.pdf", "deleted"),
            ("active.pdf", "active"),
        ]
        assert [(file["filename"], file["status"]) for file in files_by_sha[sha_deleted]] == [("deleted-only.pdf", "deleted")]
        assert files_by_sha[sha_orphan] == []
        assert {row["sha256"]: row["page_count"] for row in results} == {
            sha_active: 7,
            sha_deleted: 9,
            sha_orphan: 9,
        }

    asyncio.run(_run())


def test_find_filters_by_ext(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        fts = FTSManager(db)
        service = SearchService(db, fts)
        now = 1000
        sha_pdf = "a" * 64
        sha_docx = "b" * 64

        for sha256, filename, ext in ((sha_pdf, "report.pdf", "pdf"), (sha_docx, "report.docx", "docx")):
            await db.execute(
                "INSERT INTO docs (sha256, short_id, size_bytes, file_type, page_count, first_seen_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (sha256, sha256[:7], 10, ext, 11 if ext == "pdf" else 5, now, now),
            )
            file_id = await db.execute_insert(
                "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (str(tmp_path / filename), filename, ext, 10, now, sha256, "active", now, now),
            )
            await fts.upsert_filename(file_id, filename, ext)

        results, total = await service.search_filenames("report", ext="pdf")

        assert total == 1
        assert [row["filename"] for row in results] == ["report.pdf"]
        assert [row["page_count"] for row in results] == [11]

    asyncio.run(_run())


def test_find_probes_and_filters_deleted_paths_without_rescan(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        fts = FTSManager(db)
        config_svc = ConfigService(db)
        parse_svc = create_parse_services(
            db=db,
            fts=fts,
            config_svc=config_svc,
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        server = create_doclib_server(
            SimpleNamespace(
                db=db,
                fts=fts,
                parse_queue_svc=parse_svc.queue,
                search_svc=SearchService(db, fts),
                telemetry_svc=None,
                ingest_svc=parse_svc.ingest,
            )
        )
        source = tmp_path / "bench1.txt"
        source.write_text("hello", encoding="utf-8")
        assert await parse_svc.ingest.ensure_ingested(str(source)) is not None

        source.unlink()
        result = await server.find("bench1")
        row = await db.fetchone("SELECT status, deleted_at FROM files WHERE path=?", (str(source),))

        assert result.total == 0
        assert result.results == []
        assert row is not None
        assert row["status"] == "deleted"
        assert row["deleted_at"] is not None

    asyncio.run(_run())


def test_find_reactivates_restored_deleted_path_without_rescan(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        fts = FTSManager(db)
        config_svc = ConfigService(db)
        parse_svc = create_parse_services(
            db=db,
            fts=fts,
            config_svc=config_svc,
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        server = create_doclib_server(
            SimpleNamespace(
                db=db,
                fts=fts,
                parse_queue_svc=parse_svc.queue,
                search_svc=SearchService(db, fts),
                telemetry_svc=None,
                ingest_svc=parse_svc.ingest,
            )
        )
        source = tmp_path / "stale_restore.txt"
        source.write_text("hello", encoding="utf-8")
        assert await parse_svc.ingest.ensure_ingested(str(source)) is not None

        source.unlink()
        deleted = await server.find("stale_restore")
        source.write_text("hello again", encoding="utf-8")
        restored = await server.find("stale_restore")
        row = await db.fetchone("SELECT status, deleted_at FROM files WHERE path=?", (str(source),))

        assert deleted.total == 0
        assert restored.total == 1
        assert [result.filename for result in restored.results] == ["stale_restore.txt"]
        assert row is not None
        assert row["status"] == "active"
        assert row["deleted_at"] is None

    asyncio.run(_run())


def test_refresh_file_marks_only_current_file_unreachable_when_watch_root_is_missing(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        root = tmp_path / "removable"
        root.mkdir()
        watch = await config_svc.add_watch(str(root), removable=True)
        source = root / "note.txt"
        other = root / "other.txt"

        source.write_text("content", encoding="utf-8")
        other.write_text("other", encoding="utf-8")
        assert await service.ingest.ensure_ingested(str(source), watch_id=watch["id"]) is not None
        assert await service.ingest.ensure_ingested(str(other), watch_id=watch["id"]) is not None

        source.unlink()
        other.unlink()
        root.rmdir()
        refreshed = await service.ingest.refresh_file(str(source), watch_id=watch["id"])

        source_row = await db.fetchone(
            "SELECT status, error_code, error_msg, deleted_at FROM files WHERE path=?", (str(source),)
        )
        other_row = await db.fetchone("SELECT status FROM files WHERE path=?", (str(other),))
        watch_row = await db.fetchone("SELECT status, unreachable_at FROM watches WHERE id=?", (watch["id"],))

        assert refreshed.status == "unreachable"
        assert source_row is not None
        assert source_row["status"] == "unreachable"
        assert source_row["error_code"] is None
        assert source_row["error_msg"] is None
        assert source_row["deleted_at"] is None
        assert other_row == {"status": "active"}
        assert watch_row is not None
        assert watch_row["status"] == "unreachable"
        assert watch_row["unreachable_at"] is not None

    asyncio.run(_run())


def test_remove_watch_converts_unreachable_files_to_deleted_and_unbinds_watch(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        root = tmp_path / "removable"
        root.mkdir()
        watch = await config_svc.add_watch(str(root), removable=True)
        source = root / "note.txt"
        source.write_text("content", encoding="utf-8")

        assert await service.ingest.ensure_ingested(str(source), watch_id=watch["id"]) is not None
        now = 123456
        await db.execute(
            "INSERT INTO scans (path, kind, source, watch_id, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (str(root), "watch", "cli", watch["id"], "done", now, now),
        )
        await db.execute("UPDATE files SET status=? WHERE path=?", ("unreachable", str(source)))

        await config_svc.remove_watch(str(root))
        row = await db.fetchone("SELECT watch_id, status, deleted_at FROM files WHERE path=?", (str(source),))
        watch_row = await db.fetchone("SELECT * FROM watches WHERE id=?", (watch["id"],))
        scan_row = await db.fetchone("SELECT path, kind, watch_id FROM scans WHERE path=?", (str(root),))

        assert row is not None
        assert row["watch_id"] is None
        assert row["status"] == "deleted"
        assert row["deleted_at"] is not None
        assert watch_row is None
        assert scan_row == {"path": str(root), "kind": "watch", "watch_id": None}

    asyncio.run(_run())


def test_watch_scan_refreshes_known_active_paths_before_walk(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        fts = FTSManager(db)
        service = create_parse_services(
            db=db, fts=fts, config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        watch_loop = WatchLoop(db=db, config_svc=config_svc, ingest_svc=service.ingest, scan_interval_sec=300)
        root = tmp_path / "watched"
        root.mkdir()
        watch = await config_svc.add_watch(str(root), removable=False)
        source = root / "note.txt"

        source.write_text("content", encoding="utf-8")
        ingested = await service.ingest.ensure_ingested(str(source), watch_id=watch["id"])
        assert ingested is not None

        source.unlink()
        await watch_loop._initial_scan(str(root), watch["id"])
        row = await db.fetchone("SELECT status, deleted_at FROM files WHERE path=?", (str(source),))

        assert row is not None
        assert row["status"] == "deleted"
        assert row["deleted_at"] is not None

    asyncio.run(_run())


def test_watch_scan_binds_unchanged_existing_file_to_watch(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        fts = FTSManager(db)
        parse_svc = create_parse_services(
            db=db, fts=fts, config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        scan_svc = ScanService(db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_lock_timeout_sec=1800)
        root = tmp_path / "watched"
        root.mkdir()
        source = root / "note.txt"
        source.write_text("content", encoding="utf-8")

        initial = await parse_svc.ingest.refresh_file(str(source))
        watch = await config_svc.add_watch(str(root), removable=False)
        scan = await scan_svc.create_scan(str(root), kind="watch", source="cli", watch_id=watch["id"])
        task = await scan_svc.acquire_task()

        assert initial.status == "new"
        assert task is not None
        assert task["id"] == scan.id
        assert await scan_svc.process_scan(task) is True

        row = await db.fetchone("SELECT watch_id, status FROM files WHERE path=?", (str(source),))
        done = await scan_svc.get_scan(scan.id)

        assert row == {"watch_id": watch["id"], "status": "active"}
        assert done.files_seen == 1
        assert done.files_refreshed == 1

    asyncio.run(_run())


def test_watch_scan_marks_root_unreachable_without_refreshing_all_files(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        fts = FTSManager(db)
        service = create_parse_services(
            db=db, fts=fts, config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        watch_loop = WatchLoop(db=db, config_svc=config_svc, ingest_svc=service.ingest, scan_interval_sec=300)
        root = tmp_path / "removable"
        root.mkdir()
        watch = await config_svc.add_watch(str(root), removable=True)
        source = root / "note.txt"

        source.write_text("content", encoding="utf-8")
        ingested = await service.ingest.ensure_ingested(str(source), watch_id=watch["id"])
        assert ingested is not None

        source.unlink()
        root.rmdir()
        await watch_loop._initial_scan(str(root), watch["id"])
        file_row = await db.fetchone("SELECT status FROM files WHERE path=?", (str(source),))
        watch_row = await db.fetchone("SELECT status, unreachable_at FROM watches WHERE id=?", (watch["id"],))

        assert file_row == {"status": "active"}
        assert watch_row is not None
        assert watch_row["status"] == "unreachable"
        assert watch_row["unreachable_at"] is not None

    asyncio.run(_run())


def test_device_monitor_queues_watch_scan_when_removable_watch_recovers(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        fts = FTSManager(db)
        parse_svc = create_parse_services(
            db=db, fts=fts, config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        scan_svc = ScanService(db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_lock_timeout_sec=1800)
        monitor = DeviceMonitor(db=db, config_svc=config_svc, interval_sec=5, scan_svc=scan_svc)
        root = tmp_path / "removable"
        root.mkdir()
        watch = await config_svc.add_watch(str(root), removable=True)
        source = root / "note.txt"

        source.write_text("content", encoding="utf-8")
        ingested = await parse_svc.ingest.ensure_ingested(str(source), watch_id=watch["id"])
        assert ingested is not None

        source.unlink()
        root.rmdir()
        await monitor._poll_once()
        unreachable_watch = await db.fetchone("SELECT status FROM watches WHERE id=?", (watch["id"],))
        unreachable_file = await db.fetchone("SELECT status FROM files WHERE path=?", (str(source),))

        assert unreachable_watch == {"status": "unreachable"}
        assert unreachable_file == {"status": "unreachable"}

        root.mkdir()
        await monitor._poll_once()
        recovered_watch = await db.fetchone("SELECT status FROM watches WHERE id=?", (watch["id"],))
        recovered_file = await db.fetchone("SELECT status FROM files WHERE path=?", (str(source),))
        scan = await db.fetchone(
            "SELECT path, kind, source, watch_id, status FROM scans WHERE watch_id=?",
            (watch["id"],),
        )

        assert recovered_watch == {"status": "active"}
        assert recovered_file == {"status": "active"}
        assert scan == {
            "path": str(root),
            "kind": "watch",
            "source": "system",
            "watch_id": watch["id"],
            "status": "pending",
        }

    asyncio.run(_run())


@pytest.mark.parametrize("scan_running", [False, True])
def test_device_recovery_restarts_watcher_and_scans_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scan_running: bool
) -> None:
    """在监听循环两次轮询之间完成拔插，旧监听应被替换且恢复扫描只能有一次。"""

    async def _run() -> None:
        """保留真实设备检查和扫描队列，仅用等待中的任务代替操作系统监听。"""
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config = ConfigService(db)
        services = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        scans = ScanService(db, config, services.ingest, scan_lock_timeout_sec=1800)
        loop = WatchLoop(db, config, services.ingest, scan_interval_sec=300, scan_svc=scans)
        monitor = DeviceMonitor(db, config, interval_sec=5, scan_svc=scans, on_change=loop.device_changed)
        root = tmp_path / "drive"
        root.mkdir()
        wid = (await config.add_watch(str(root), removable=True))["id"]

        async def watch_one(path: str, watch_id: int) -> None:
            """模拟设备离线后仍未自行退出的监听。"""
            await asyncio.Event().wait()

        monkeypatch.setattr(loop, "_watch_one", watch_one)
        try:
            await loop._sync_watchers()
            old = loop._active_watchers[wid]
            initial = await scans.acquire_task()
            assert initial
            if not scan_running:
                assert await scans.process_scan(initial)
            root.rmdir()
            await monitor._poll_once()
            root.mkdir()
            (root / "new.md").write_text("new", encoding="utf-8")
            await monitor._poll_once()
            assert loop._wakeup_event.is_set()
            # 监听重建前不应另行提交一次扫描，避免靠 pending 任务复用掩盖重复提交。
            assert await scans.acquire_task() is None
            await loop._sync_watchers()
            assert old.cancelled() and not loop._active_watchers[wid].done()
            if scan_running:
                # 旧扫描已枚举过目录，不能覆盖离线时新增的文件。结束前仍只保留一个活动扫描。
                assert await scans.count_scans(watch_id=wid) == 1
                await db.execute("UPDATE scans SET status='done' WHERE id=?", (initial["id"],))
                await loop._sync_watchers()
            recovery = await scans.acquire_task()
            assert recovery and await scans.process_scan(recovery)
            await loop._sync_watchers()
            assert await scans.count_scans(watch_id=wid) == 2
            assert await db.fetchall("SELECT filename FROM files WHERE watch_id=?", (wid,)) == [{"filename": "new.md"}]
        finally:
            await loop.stop()

    asyncio.run(_run())


def test_scan_service_creates_and_processes_manual_file_scan(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        parse_svc = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        scan_svc = ScanService(db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_lock_timeout_sec=1800)
        source = tmp_path / "note.txt"
        source.write_text("content", encoding="utf-8")

        scan = await scan_svc.create_scan(str(source), kind="manual", source="cli")
        task = await scan_svc.acquire_task()

        assert task is not None
        assert task["id"] == scan.id
        assert await scan_svc.process_scan(task) is True

        done = await scan_svc.get_scan(scan.id)
        file_row = await db.fetchone("SELECT path, sha256, status FROM files WHERE path=?", (str(source),))

        assert done.status == "done"
        assert done.files_seen == 1
        assert done.files_refreshed == 1
        assert done.files_new == 1
        assert file_row is not None
        assert file_row["sha256"] is None
        assert file_row["status"] == "active"

    asyncio.run(_run())


def test_scan_service_directory_scan_applies_excludes_and_counts_unsupported(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        parse_svc = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        scan_svc = ScanService(db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_lock_timeout_sec=1800)
        root = tmp_path / "docs"
        root.mkdir()
        included = root / "included.txt"
        excluded = root / "excluded.txt"
        unsupported = root / "image.png"
        included.write_text("included", encoding="utf-8")
        excluded.write_text("excluded", encoding="utf-8")
        unsupported.write_text("unsupported", encoding="utf-8")
        await config_svc.add_rule("exclude-test", "exclude", f"*{excluded.name}")

        scan = await scan_svc.create_scan(str(root), kind="manual", source="cli")
        task = await scan_svc.acquire_task()
        assert task is not None
        assert await scan_svc.process_scan(task) is True

        done = await scan_svc.get_scan(scan.id)
        rows = await db.fetchall("SELECT path FROM files ORDER BY path")

        assert done.files_seen == 3
        assert done.files_refreshed == 1
        assert done.files_new == 1
        assert done.files_excluded == 1
        assert done.files_unsupported == 1
        assert rows == [{"path": str(included)}]

    asyncio.run(_run())


def test_refresh_file_ignores_office_temp_lock_files(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=ConfigService(db),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / "~$package-size.xlsx"
        source.write_bytes(b"\x15Microsoft Office lock")

        refreshed = await service.ingest.refresh_file(str(source), ensure_ingested=True)
        row = await db.fetchone("SELECT path FROM files WHERE path=?", (str(source),))

        assert refreshed.status == "unsupported"
        assert refreshed.file is None
        assert row is None

    asyncio.run(_run())


def test_ensure_ingested_ignores_existing_office_temp_lock_file_row(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db,
            fts=FTSManager(db),
            config_svc=ConfigService(db),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        source = tmp_path / "~$package-size.xlsx"
        source.write_bytes(b"\x15Microsoft Office lock")
        now = 1000
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, watch_id, status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(source), source.name, "xlsx", source.stat().st_size, now, None, "active", now, now),
        )

        ingested = await service.ingest.ensure_ingested(str(source))

        assert ingested is None

    asyncio.run(_run())


def test_scan_service_directory_scan_ignores_office_temp_lock_files(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        parse_svc = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        scan_svc = ScanService(db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_lock_timeout_sec=1800)
        root = tmp_path / "docs"
        root.mkdir()
        regular = root / "regular.txt"
        lock_file = root / "~$package-size.xlsx"
        regular.write_text("regular", encoding="utf-8")
        lock_file.write_bytes(b"\x15Microsoft Office lock")

        scan = await scan_svc.create_scan(str(root), kind="manual", source="cli")
        task = await scan_svc.acquire_task()
        assert task is not None
        assert await scan_svc.process_scan(task) is True

        done = await scan_svc.get_scan(scan.id)
        rows = await db.fetchall("SELECT path FROM files ORDER BY path")

        assert done.files_seen == 2
        assert done.files_refreshed == 1
        assert done.files_new == 1
        assert done.files_unsupported == 1
        assert rows == [{"path": str(regular)}]

    asyncio.run(_run())


def test_watch_event_ignores_office_temp_lock_files(tmp_path: Path) -> None:
    async def _run() -> None:
        class _ConfigService:
            async def is_path_excluded(self, path: str) -> bool:
                return False

        class _ParseService:
            def __init__(self) -> None:
                self.refreshed: list[str] = []

            async def refresh_file(self, filepath: str, watch_id: int) -> None:
                self.refreshed.append(filepath)

        parse_svc = _ParseService()
        watch_loop = WatchLoop(
            db=SimpleNamespace(),
            config_svc=_ConfigService(),
            ingest_svc=parse_svc,
            scan_interval_sec=300,
        )
        lock_file = tmp_path / "~$package-size.xlsx"
        lock_file.write_bytes(b"\x15Microsoft Office lock")

        await watch_loop._handle_event(str(lock_file), watch_id=1)

        assert parse_svc.refreshed == []

    asyncio.run(_run())


def test_watch_event_ignores_image_files(tmp_path: Path) -> None:
    async def _run() -> None:
        class _ConfigService:
            async def is_path_excluded(self, path: str) -> bool:
                return False

        class _ParseService:
            def __init__(self) -> None:
                self.refreshed: list[str] = []

            async def refresh_file(self, filepath: str, watch_id: int) -> None:
                self.refreshed.append(filepath)

        parse_svc = _ParseService()
        watch_loop = WatchLoop(
            db=SimpleNamespace(),
            config_svc=_ConfigService(),
            ingest_svc=parse_svc,
            scan_interval_sec=300,
        )
        image_file = tmp_path / "scan.png"
        image_file.write_bytes(b"png-bytes")

        await watch_loop._handle_event(str(image_file), watch_id=1)

        assert parse_svc.refreshed == []

    asyncio.run(_run())


def test_watch_event_rebases_realpath_alias_to_watch_root_namespace(tmp_path: Path) -> None:
    async def _run() -> None:
        class _ConfigService:
            async def is_path_excluded(self, path: str) -> bool:
                return False

        class _ParseService:
            def __init__(self) -> None:
                self.refreshed: list[str] = []

            async def refresh_file(self, filepath: str, watch_id: int) -> None:
                self.refreshed.append(filepath)

        real_root = tmp_path / "real-root"
        real_root.mkdir()
        alias_parent = tmp_path / "aliases"
        alias_parent.mkdir()
        alias_root = alias_parent / "watched"
        alias_root.symlink_to(real_root, target_is_directory=True)
        event_path = real_root / "a.txt"
        event_path.write_text("content", encoding="utf-8")

        parse_svc = _ParseService()
        watch_loop = WatchLoop(
            db=SimpleNamespace(),
            config_svc=_ConfigService(),
            ingest_svc=parse_svc,
            scan_interval_sec=300,
        )

        await watch_loop._handle_event(str(event_path), watch_id=1, watch_root=str(alias_root))

        assert parse_svc.refreshed == [str(alias_root / "a.txt")]

    asyncio.run(_run())


def test_watch_event_skips_new_files_in_hidden_directories_like_scan(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        parse_svc = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        watch_loop = WatchLoop(db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_interval_sec=300)
        # 只跳过监控根下的隐藏目录，监控根和文件名本身可以以点号开头。
        root = tmp_path / ".vault"
        root.mkdir()
        watch_id = (await config_svc.add_watch(str(root)))["id"]
        note = root / "note.md"
        hidden_file = root / "sub" / ".hidden.md"
        for path in (
            note,
            hidden_file,
            root / ".trash/old.md",
            root / "sub/.drafts/deep/s.md",
            root / ".venv/readme.md",
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("content", encoding="utf-8")
            await watch_loop._handle_event(str(path), watch_id=watch_id, watch_root=str(root))

        rows = await db.fetchall("SELECT path, status FROM files")
        rule = await db.fetchone("SELECT hit_count FROM exclude_rules WHERE pattern=?", ("*/.venv/*",))

        # 用户显式处理过的隐藏目录文件已入库，删除事件仍需更新状态。
        tracked = root / ".trash" / "tracked.md"
        tracked.write_text("tracked", encoding="utf-8")
        await parse_svc.ingest.refresh_file(str(tracked))
        tracked.unlink()
        await watch_loop._handle_event(str(tracked), watch_id=watch_id, watch_root=str(root))
        deleted = await db.fetchone("SELECT status FROM files WHERE path=?", (str(tracked),))

        # 同一路径再次出现新文件时，不能重新激活保留的删除记录。
        tracked.write_text("replacement", encoding="utf-8")
        await watch_loop._handle_event(str(tracked), watch_id=watch_id, watch_root=str(root))
        recreated = await db.fetchone("SELECT status FROM files WHERE path=?", (str(tracked),))
        await db.close()

        assert {row["path"]: row["status"] for row in rows} == {str(note): "active", str(hidden_file): "active"}
        assert rule is not None and rule["hit_count"] == 0
        assert deleted is not None and deleted["status"] == "deleted"
        assert recreated is not None and recreated["status"] == "deleted"

    asyncio.run(_run())


def test_watch_follows_directories_moved_as_a_whole(tmp_path: Path) -> None:
    """目录改名、移入和移出时系统只上报目录，其中的文件仍须登记或标记删除。"""

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        parse_svc = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        watch_loop = WatchLoop(db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_interval_sec=300)
        root = tmp_path / "library"
        outside = tmp_path / "outside"
        for path in (
            root / "old/a.md",
            root / "old/sub/b.md",
            root / "leaving/c.md",
            root / "older/kept.md",
            outside / "incoming/d.md",
            outside / "incoming/.drafts/hidden.md",
            outside / "incoming/.venv/excluded.md",
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(path.name, encoding="utf-8")
        watch_id = (await config_svc.add_watch(str(root)))["id"]
        await watch_loop._initial_scan(str(root), watch_id)

        async def active() -> set[str]:
            rows = await db.fetchall("SELECT path FROM files WHERE status='active'")
            return {str(Path(row["path"]).relative_to(root)) for row in rows}

        async def wait_until_active(expected: set[str]) -> None:
            for _ in range(100):
                if await active() == expected:
                    return
                await asyncio.sleep(0.1)
            assert await active() == expected

        await wait_until_active({"old/a.md", "old/sub/b.md", "leaving/c.md", "older/kept.md"})
        watch_loop.running = True
        watcher = asyncio.create_task(watch_loop._watch_one(str(root), watch_id))
        try:
            # 文件事件到达说明监听已经就绪。
            for index in range(50):
                (root / "ready.md").write_text(str(index), encoding="utf-8")
                await asyncio.sleep(0.2)
                if "ready.md" in await active():
                    break
            (root / "old").rename(root / "new")
            (root / "leaving").rename(outside / "leaving")
            (outside / "incoming").rename(root / "incoming")
            await wait_until_active({"ready.md", "new/a.md", "new/sub/b.md", "older/kept.md", "incoming/d.md"})
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            await db.close()

    asyncio.run(_run())


def test_scan_service_reuses_pending_scan_for_same_kind_and_path(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        parse_svc = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        scan_svc = ScanService(db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_lock_timeout_sec=1800)
        root = tmp_path / "docs"
        root.mkdir()

        first = await scan_svc.create_scan(str(root), kind="manual", source="cli")
        second = await scan_svc.create_scan(str(root), kind="manual", source="sdk")
        scans = await scan_svc.list_scans()

        assert second.id == first.id
        assert len(scans) == 1

    asyncio.run(_run())


def test_scan_service_does_not_reuse_stale_running_scan_for_same_kind_and_path(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        parse_svc = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        scan_svc = ScanService(db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_lock_timeout_sec=1)
        root = tmp_path / "docs"
        root.mkdir()

        await db.execute(
            "INSERT INTO scans (path, kind, source, status, locked_at, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (str(root), "manual", "cli", "running", 1, 10, 10),
        )

        fresh = await scan_svc.create_scan(str(root), kind="manual", source="sdk")
        scans = await scan_svc.list_scans()

        assert len(scans) == 2
        assert fresh.id != scans[-1].id

    asyncio.run(_run())


def test_watch_ids_are_non_negative_for_cli_arguments(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        root = tmp_path / "watch-root"
        root.mkdir()

        watch = await config_svc.add_watch(str(root))

        assert watch["id"] >= 0

    asyncio.run(_run())


def test_watch_ids_are_stable_standard_library_hashes(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        root = tmp_path / "watch-root"
        root.mkdir()

        watch = await config_svc.add_watch(str(root))
        expected = int.from_bytes(hashlib.blake2b(str(root).encode("utf-8"), digest_size=8).digest(), "big") & ((1 << 63) - 1)

        assert watch["id"] == expected

    asyncio.run(_run())


def test_doclib_server_list_responses_include_pagination_metadata(tmp_path: Path) -> None:
    class _NoopParseService:
        async def ensure_ingested(self, path: str) -> None:
            return None

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        parse_svc = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        scan_svc = ScanService(db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_lock_timeout_sec=1800)
        server = create_doclib_server(SimpleNamespace(db=db, scan_svc=scan_svc, ingest_svc=_NoopParseService()))

        for index in range(3):
            sha256 = str(index + 1) * 64
            now = 1000 + index
            await db.execute(
                "INSERT INTO docs (sha256, short_id, size_bytes, file_type, first_seen_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (sha256, sha256[:7], 10 + index, "pdf", now, now),
            )
            await db.execute(
                "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (str(tmp_path / f"doc-{index}.pdf"), f"doc-{index}.pdf", "pdf", 10 + index, now, sha256, "active", now, now),
            )
            await db.execute(
                "INSERT INTO parses (sha256, tier, page_range, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (sha256, "standard", "1", "pending", now, now),
            )
            await db.execute(
                "INSERT INTO scans (path, kind, source, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (str(tmp_path / f"doc-{index}.pdf"), "manual", "cli", "done", now, now),
            )

        parses = await server.list_parses(limit=1, offset=1)
        files = await server.list_files(limit=1, offset=1)
        scans = await server.list_scans(limit=1, offset=1)
        docs = await server.list_docs(file_type="pdf", limit=1, offset=1)

        assert parses.total == 3
        assert parses.limit == 1
        assert parses.offset == 1
        assert len(parses.parses) == 1
        assert parses.parses[0].short_id == "2" * 7

        assert files.total == 3
        assert files.limit == 1
        assert files.offset == 1
        assert len(files.files) == 1
        assert files.files[0].short_id == "2" * 7

        file_detail = await server.get_file_by_path(str(tmp_path / "doc-1.pdf"))
        assert file_detail.file.short_id == "2" * 7
        assert len(file_detail.active_parses) == 1
        assert file_detail.active_parses[0].short_id == "2" * 7

        assert scans.total == 3
        assert scans.limit == 1
        assert scans.offset == 1
        assert len(scans.scans) == 1

        assert docs.total == 3
        assert docs.limit == 1
        assert docs.offset == 1
        assert len(docs.docs) == 1

    asyncio.run(_run())


def test_doclib_server_accepts_short_id_for_sha256_doc_inputs(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        fts = FTSManager(db)
        parse_svc = create_parse_services(
            db=db,
            fts=fts,
            config_svc=config_svc,
            data_dir=str(tmp_path),
            parse_lock_timeout_sec=1800,
        )
        server = create_doclib_server(
            SimpleNamespace(db=db, data_dir=str(tmp_path), parse_queue_svc=parse_svc.queue, ingest_svc=parse_svc.ingest)
        )
        now = 1000
        sha256 = "a" * 64
        short_id = "aaaaaaa"
        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, file_type, page_count, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sha256, short_id, 12, "pdf", 1, now, now),
        )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(tmp_path / "doc.pdf"), "doc.pdf", "pdf", 12, now, sha256, "active", now, now),
        )
        await db.execute(
            "INSERT INTO parses (sha256, tier, page_range, status, privacy, done_at, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (sha256, "standard", "1", "done", "local", now, now, now),
        )
        _write_batch(
            tmp_path,
            sha256,
            "standard",
            "1",
            now,
            [_text_page("hello short id").to_dict(skip_defaults=True)],
        )

        doc_by_short_id = await server.get_doc(short_id, expand_files=True)
        doc_by_sha256 = await server.get_doc(sha256, expand_files=True)
        parses_by_short_id = await server.list_parses(doc_ref=short_id)
        parses_by_sha256 = await server.list_parses(doc_ref=sha256)
        missing_parses = await server.list_parses(doc_ref="ccccccc")
        content = await server.get_doc_content(short_id, tier="standard", page_range="1")
        export_path = tmp_path / "out.md"
        exported = await server.export_doc_content(
            short_id,
            DocContentExportRequest(tier="standard", page_range="1", output=str(export_path)),
        )
        invalidated = await server.invalidate(InvalidateRequest(doc_ref=short_id, tier="standard"))

        assert doc_by_short_id.sha256 == sha256
        assert doc_by_short_id.short_id == short_id
        assert doc_by_short_id.files is not None
        assert doc_by_short_id.files[0].short_id == short_id
        assert doc_by_sha256.short_id == short_id
        assert parses_by_short_id.total == 1
        assert parses_by_short_id.parses[0].sha256 == sha256
        assert parses_by_sha256.total == 1
        assert parses_by_sha256.parses[0].short_id == short_id
        assert missing_parses.total == 0
        assert content.sha256 == sha256
        assert content.short_id == short_id
        assert "hello short id" in content.content
        assert exported.sha256 == sha256
        assert exported.short_id == short_id
        assert export_path.read_text(encoding="utf-8")
        assert invalidated.sha256 == sha256
        assert invalidated.short_id == short_id
        assert invalidated.invalidated_count == 1

        with pytest.raises(NotFoundError) as missing_doc_exc:
            await server.get_doc("ccccccc")
        assert missing_doc_exc.value.code == "doc_not_found"
        assert missing_doc_exc.value.param == "doc_ref"

    asyncio.run(_run())


@pytest.mark.parametrize("ext", ["txt", "md", "markdown", "rst", "tex"])
def test_doclib_server_reports_text_invalidation_not_required(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ext: str,
) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        fts = FTSManager(db)
        parse_svc = create_parse_services(
            db=db,
            fts=fts,
            config_svc=ConfigService(db),
            data_dir=str(tmp_path / "data"),
            parse_lock_timeout_sec=1800,
        )
        server = create_doclib_server(
            SimpleNamespace(db=db, data_dir=str(tmp_path), parse_queue_svc=parse_svc.queue, ingest_svc=parse_svc.ingest)
        )
        source = tmp_path / f"note.{ext}"
        source.write_text("unique searchable content", encoding="utf-8")

        async def _metadata(path: str) -> dict[str, Any]:
            return {
                "page_count": 1,
                "title": None,
                "author": None,
                "subject": None,
                "keywords": None,
                "is_image_based": 0,
            }

        monkeypatch.setattr(ingest_svc_module, "extract_metadata", _metadata)

        with pytest.raises(InvalidRequestError) as exc_info:
            await server.invalidate(InvalidateRequest(path=str(source)))

        assert exc_info.value.code == "parse_not_required"
        assert exc_info.value.param == "path"
        assert "Read the file directly" in exc_info.value.message
        file_row = await db.fetchone("SELECT sha256 FROM files WHERE path=?", (str(source),))
        assert file_row is not None
        doc_row = await db.fetchone("SELECT short_id FROM docs WHERE sha256=?", (file_row["sha256"],))
        assert doc_row is not None

        with pytest.raises(InvalidRequestError) as doc_ref_exc_info:
            await server.invalidate(InvalidateRequest(doc_ref=doc_row["short_id"]))

        assert doc_ref_exc_info.value.code == "parse_not_required"
        assert doc_ref_exc_info.value.param == "doc_ref"
        assert "Read the file directly" in doc_ref_exc_info.value.message
        assert await db.fetchall("SELECT id FROM parses WHERE sha256=?", (file_row["sha256"],)) == []
        assert await fts.search("searchable")

    asyncio.run(_run())


def test_doc_content_invalid_after_cursor_returns_invalid_locator(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.sqlite"))
        await db.initialize()
        server = create_doclib_server(SimpleNamespace(db=db, data_dir=str(tmp_path)))
        now = 1000
        sha256 = "a" * 64
        short_id = "aaaaaaa"
        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, file_type, page_count, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sha256, short_id, 12, "pdf", 1, now, now),
        )
        try:
            with pytest.raises(InvalidRequestError) as exc_info:
                await server.get_doc_content(short_id, tier="standard", after="invalid-cursor-for-param-test")

            assert exc_info.value.code == "invalid_locator"
            assert exc_info.value.param == "after"
            assert "Invalid doclib content cursor" in exc_info.value.message
        finally:
            await db.close()

    asyncio.run(_run())


@pytest.mark.parametrize("ext", ["txt", "md", "markdown", "rst", "tex"])
def test_read_text_locator_reports_parse_not_required(tmp_path: Path, ext: str) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.sqlite"))
        await db.initialize()
        server = create_doclib_server(SimpleNamespace(db=db, data_dir=str(tmp_path)))
        now = 1000
        sha256 = "a" * 64
        short_id = "aaaaaaa"
        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, file_type, page_count, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sha256, short_id, 12, file_type_for_extension(ext), 1, now, now),
        )
        try:
            for locator in (f"doc:{short_id}", f"doc:{short_id}/tier:flash/page:1"):
                with pytest.raises(InvalidRequestError) as exc_info:
                    await server.read_content(locator)

                assert exc_info.value.code == "parse_not_required"
                assert exc_info.value.param == "locator"
                assert "Read the file directly" in exc_info.value.message
        finally:
            await db.close()

    asyncio.run(_run())


def test_read_locator_out_of_range_page_returns_page_range_invalid(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.sqlite"))
        await db.initialize()
        server = create_doclib_server(SimpleNamespace(db=db, data_dir=str(tmp_path)))
        now = 1000
        sha256 = "a" * 64
        short_id = "aaaaaaa"
        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, file_type, page_count, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sha256, short_id, 12, "pdf", 4, now, now),
        )
        try:
            with pytest.raises(InvalidRequestError) as exc_info:
                await server.read_content(f"doc:{short_id}/tier:flash/page:500")

            assert exc_info.value.code == "page_range_invalid"
            assert exc_info.value.param == "page_range"
            assert "500" in exc_info.value.message and "available pages" in exc_info.value.message
        finally:
            await db.close()

    asyncio.run(_run())


def test_get_file_by_path_missing_doclib_record_message_is_not_disk_file_not_found(tmp_path: Path) -> None:
    class _ParseSvc:
        async def ensure_ingested(self, path: str) -> None:
            return None

    async def _run() -> None:
        db = _FakeDB(parses=[], file_row=None)
        server = create_doclib_server(SimpleNamespace(db=db, ingest_svc=_ParseSvc()))

        with pytest.raises(NotFoundError) as exc_info:
            await server.get_file_by_path(str(tmp_path / "sample.png"))

        assert exc_info.value.code == "file_not_found"
        assert exc_info.value.param == "path"
        assert "File record" in exc_info.value.message
        assert "doclib" in exc_info.value.message

    asyncio.run(_run())


def test_get_file_by_path_maps_stat_permission_error_without_existing_file_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        parse_svc = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=None, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        server = create_doclib_server(SimpleNamespace(db=db, parse_queue_svc=parse_svc.queue, ingest_svc=parse_svc.ingest))
        source = tmp_path / "no_exec_dir" / "inside.pdf"

        async def _permission_denied(path: str) -> dict[str, Any]:
            raise PermissionError(f"permission denied: {path}")

        monkeypatch.setattr(ingest_svc_module, "get_file_stat", _permission_denied)

        try:
            with pytest.raises(InvalidRequestError) as exc_info:
                await server.get_file_by_path(str(source))

            assert exc_info.value.code == "file_permission_denied"
            assert exc_info.value.param == "path"
            assert str(source) in exc_info.value.message
        finally:
            await db.close()

    asyncio.run(_run())


def test_scan_service_cleanup_keeps_latest_terminal_scans_and_active_tasks(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        parse_svc = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        scan_svc = ScanService(db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_lock_timeout_sec=1800)

        for index in range(1002):
            status = "done" if index % 2 == 0 else "failed"
            await db.execute(
                "INSERT INTO scans (path, kind, source, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (f"/tmp/doc-{index}.pdf", "manual", "cli", status, index, index),
            )
        await db.execute(
            "INSERT INTO scans (path, kind, source, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("/tmp/pending.pdf", "manual", "cli", "pending", 2000, 2000),
        )
        await db.execute(
            "INSERT INTO scans (path, kind, source, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("/tmp/running.pdf", "manual", "cli", "running", 2001, 2001),
        )

        await scan_svc.cleanup_terminal_scan_logs()

        terminal_count = await db.fetchone("SELECT COUNT(*) AS cnt FROM scans WHERE status IN (?, ?)", ("done", "failed"))
        active_count = await db.fetchone("SELECT COUNT(*) AS cnt FROM scans WHERE status IN (?, ?)", ("pending", "running"))
        oldest = await db.fetchone("SELECT MIN(created_at) AS created_at FROM scans WHERE status IN (?, ?)", ("done", "failed"))

        assert terminal_count == {"cnt": 1000}
        assert active_count == {"cnt": 2}
        assert oldest == {"created_at": 2}

    asyncio.run(_run())


def test_watch_loop_queues_watch_scan_when_scan_service_is_available(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        parse_svc = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=config_svc, data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        scan_svc = ScanService(db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_lock_timeout_sec=1800)
        watch_loop = WatchLoop(
            db=db, config_svc=config_svc, ingest_svc=parse_svc.ingest, scan_interval_sec=300, scan_svc=scan_svc
        )
        root = tmp_path / "watched"
        root.mkdir()
        watch = await config_svc.add_watch(str(root), removable=False)

        await watch_loop._initial_scan(str(root), watch["id"])
        scans = await scan_svc.list_scans(kind="watch", watch_id=watch["id"])

        assert len(scans) == 1
        assert scans[0].path == str(root)
        assert scans[0].status == "pending"

    asyncio.run(_run())


def test_cleanup_deleted_files_does_not_cleanup_orphan_docs(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        cleanup_svc = CleanupService(db=db, data_dir=str(tmp_path / "data"))
        now = 1000
        sha256 = "1" * 64

        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, first_seen_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (sha256, sha256[:7], 7, now, now),
        )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, "
            "status, deleted_at, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(tmp_path / "deleted.txt"), "deleted.txt", "txt", 7, now, sha256, "deleted", now, now, now),
        )
        file_row = await db.fetchone("SELECT id FROM files WHERE sha256=?", (sha256,))
        assert file_row is not None
        await db.execute(
            "INSERT INTO fts_filenames (file_id, filename, ext) VALUES (?, ?, ?)",
            (file_row["id"], "deleted", "txt"),
        )

        count = await cleanup_svc.cleanup_deleted(dry_run=False)
        doc = await db.fetchone("SELECT sha256 FROM docs WHERE sha256=?", (sha256,))
        fts_name = await db.fetchone("SELECT file_id FROM fts_filenames WHERE file_id=?", (file_row["id"],))
        file_after = await db.fetchone("SELECT id FROM files WHERE id=?", (file_row["id"],))

        assert count == 1
        assert file_after is None
        assert fts_name is None
        assert doc == {"sha256": sha256}

    asyncio.run(_run())


def test_cleanup_orphans_keeps_docs_referenced_by_deleted_or_unreachable_files(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        cleanup_svc = CleanupService(db=db, data_dir=str(tmp_path / "data"))
        now = 1000
        deleted_sha = "2" * 64
        unreachable_sha = "3" * 64
        orphan_sha = "4" * 64

        for sha256 in (deleted_sha, unreachable_sha, orphan_sha):
            await db.execute(
                "INSERT INTO docs (sha256, short_id, size_bytes, first_seen_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (sha256, sha256[:7], 7, now, now),
            )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, "
            "status, deleted_at, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(tmp_path / "deleted.txt"), "deleted.txt", "txt", 7, now, deleted_sha, "deleted", now, now, now),
        )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(tmp_path / "unreachable.txt"), "unreachable.txt", "txt", 7, now, unreachable_sha, "unreachable", now, now),
        )

        count = await cleanup_svc.cleanup_orphans(dry_run=False)
        deleted_doc = await db.fetchone("SELECT sha256 FROM docs WHERE sha256=?", (deleted_sha,))
        unreachable_doc = await db.fetchone("SELECT sha256 FROM docs WHERE sha256=?", (unreachable_sha,))
        orphan_doc = await db.fetchone("SELECT sha256 FROM docs WHERE sha256=?", (orphan_sha,))

        assert count == 1
        assert deleted_doc == {"sha256": deleted_sha}
        assert unreachable_doc == {"sha256": unreachable_sha}
        assert orphan_doc is None

    asyncio.run(_run())


def test_watch_loop_starts_watcher_before_initial_scan() -> None:
    async def _run() -> None:
        class _ConfigService:
            async def list_watches(self) -> list[dict[str, Any]]:
                return [{"id": 1, "path": "/watched", "status": "active"}]

        order: list[str] = []
        watch_loop = WatchLoop(
            db=None,
            config_svc=_ConfigService(),
            ingest_svc=None,
            scan_interval_sec=0,
        )

        async def _watch_one(path: str, watch_id: int) -> None:
            order.append("watch")
            await asyncio.Event().wait()

        async def _initial_scan(path: str, watch_id: int) -> None:
            order.append("initial")
            watch_loop.running = False

        watch_loop._watch_one = _watch_one
        watch_loop._initial_scan = _initial_scan

        await watch_loop.run()
        await watch_loop.stop()

        assert order[:2] == ["watch", "initial"]

    asyncio.run(_run())


def test_watch_loop_wakeup_triggers_next_poll_without_interval_delay() -> None:
    async def _run() -> None:
        poll_count = 0
        second_poll = asyncio.Event()

        class _ConfigService:
            async def list_watches(self) -> list[dict[str, Any]]:
                nonlocal poll_count
                poll_count += 1
                if poll_count == 2:
                    second_poll.set()
                return []

        watch_loop = WatchLoop(
            db=None,
            config_svc=_ConfigService(),
            ingest_svc=None,
            scan_interval_sec=300,
        )
        task = asyncio.create_task(watch_loop.run())

        while poll_count == 0:
            await asyncio.sleep(0)

        watch_loop.wakeup()
        await asyncio.wait_for(second_poll.wait(), timeout=1)
        await watch_loop.stop()
        await asyncio.wait_for(task, timeout=1)

        assert poll_count == 2

    asyncio.run(_run())


def test_add_watch_wakes_background_watch_loop() -> None:
    async def _run() -> None:
        class _ConfigService:
            async def add_watch(self, path: str, removable: bool, label: str | None) -> dict[str, Any]:
                return {
                    "id": 1,
                    "path": path,
                    "label": label,
                    "removable": int(removable),
                    "enabled": 1,
                    "recursive": 1,
                    "status": "active",
                }

        class _WatchLoop:
            def __init__(self) -> None:
                self.wakeup_count = 0

            def wakeup(self) -> None:
                self.wakeup_count += 1

        watch = _WatchLoop()
        state = SimpleNamespace(config_svc=_ConfigService(), telemetry_svc=None, watch=watch)
        server = create_doclib_server(state)

        info = await server.add_watch(WatchRequest(path="/watched", removable=True, label="Docs"))

        assert info.id == 1
        assert watch.wakeup_count == 1

    asyncio.run(_run())


def test_add_watch_queues_initial_watch_scan() -> None:
    async def _run() -> None:
        class _ConfigService:
            async def add_watch(self, path: str, removable: bool, label: str | None) -> dict[str, Any]:
                return {
                    "id": 1,
                    "path": path,
                    "label": label,
                    "removable": int(removable),
                    "enabled": 1,
                    "recursive": 1,
                    "status": "active",
                }

        class _ScanService:
            def __init__(self) -> None:
                self.created_scans: list[dict[str, Any]] = []

            async def create_scan(self, path: str, *, kind: str, source: str, watch_id: int) -> object:
                self.created_scans.append({"path": path, "kind": kind, "source": source, "watch_id": watch_id})
                return object()

        scan_svc = _ScanService()
        state = SimpleNamespace(config_svc=_ConfigService(), telemetry_svc=None, watch=None, scan_svc=scan_svc)
        server = create_doclib_server(state)

        await server.add_watch(WatchRequest(path="/watched", removable=True, label="Docs"))

        assert scan_svc.created_scans == [{"path": "/watched", "kind": "watch", "source": "watch", "watch_id": 1}]

    asyncio.run(_run())


def test_remove_watch_wakes_background_watch_loop() -> None:
    async def _run() -> None:
        class _DB:
            async def fetchone(self, sql: str, params: tuple[Any, ...]) -> dict[str, Any] | None:
                return {"id": params[0]}

        class _ConfigService:
            def __init__(self) -> None:
                self.removed_watch_ids: list[int] = []

            async def remove_watch_by_id(self, watch_id: int) -> None:
                self.removed_watch_ids.append(watch_id)

        class _WatchLoop:
            def __init__(self) -> None:
                self.wakeup_count = 0

            def wakeup(self) -> None:
                self.wakeup_count += 1

        config_svc = _ConfigService()
        watch = _WatchLoop()
        state = SimpleNamespace(db=_DB(), config_svc=config_svc, telemetry_svc=None, watch=watch)
        server = create_doclib_server(state)

        response = await server.remove_watch(42)

        assert response.removed is True
        assert config_svc.removed_watch_ids == [42]
        assert watch.wakeup_count == 1

    asyncio.run(_run())


def test_server_status_includes_watch_stats_and_error_summary(tmp_path: Path) -> None:
    class _ParseQueue:
        async def get_queue_length(self) -> int:
            return 2

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        (tmp_path / "watched").mkdir()
        watch = await config_svc.add_watch(str(tmp_path / "watched"), removable=True)
        now = 1000
        sha_done = "5" * 64
        sha_pending = "6" * 64

        for sha256 in (sha_done, sha_pending):
            await db.execute(
                "INSERT INTO docs (sha256, short_id, size_bytes, first_seen_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (sha256, sha256[:7], 7, now, now),
            )
        await db.execute(
            "UPDATE docs SET error_code=? WHERE sha256=?",
            ("open_failed", sha_pending),
        )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, watch_id, "
            "status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(tmp_path / "watched" / "done.pdf"), "done.pdf", "pdf", 7, now, sha_done, watch["id"], "active", now, now),
        )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, watch_id, "
            "status, error_code, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                str(tmp_path / "watched" / "pending.pdf"),
                "pending.pdf",
                "pdf",
                7,
                now,
                sha_pending,
                watch["id"],
                "active",
                "stat_failed",
                now,
                now,
            ),
        )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, watch_id, status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(tmp_path / "watched" / "need-ingest.pdf"), "need-ingest.pdf", "pdf", 7, now, watch["id"], "active", now, now),
        )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, watch_id, "
            "status, error_code, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                str(tmp_path / "watched" / "blocked-ingest.pdf"),
                "blocked-ingest.pdf",
                "pdf",
                7,
                now,
                watch["id"],
                "active",
                "ingest_failed",
                now,
                now,
            ),
        )
        await db.execute(
            "INSERT INTO parses (sha256, tier, page_range, status, privacy, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sha_done, "standard", "1", "done", "local", now, now),
        )
        await db.execute(
            "INSERT INTO parses (sha256, tier, page_range, status, privacy, error_code, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (sha_pending, "standard", "1", "failed", "local", "parse_failed", now, now),
        )
        for index in range(6):
            await db.execute(
                "INSERT INTO scans (path, kind, source, "
                "status, files_seen, files_new, error_code, error_msg, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(tmp_path / f"scan-{index}.pdf"),
                    "manual",
                    "cli",
                    "done",
                    index,
                    index + 1,
                    "scan_failed" if index == 5 else None,
                    "hidden message",
                    now + index,
                    now + index,
                ),
            )
        await db.execute(
            "INSERT INTO scans (path, kind, source, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (str(tmp_path / "still-running.pdf"), "manual", "cli", "running", now + 99, now + 99),
        )

        state = SimpleNamespace(
            db=db,
            config_svc=config_svc,
            parse_queue_svc=_ParseQueue(),
            start_time=0,
            pid=123,
            socket_path="/tmp/doclib.sock",
            data_dir=str(tmp_path / "data"),
            watch=SimpleNamespace(running=False),
            scan_workers=SimpleNamespace(running=False, num_workers=1),
            ingest_workers=SimpleNamespace(running=False, num_workers=2),
            parse_workers=SimpleNamespace(running=False, num_workers=2),
            device_monitor=SimpleNamespace(running=False),
            compaction=SimpleNamespace(running=False),
            health_check=SimpleNamespace(running=False),
        )
        status = await create_doclib_server(state).get_server_status()

        assert status.watch_count == 1
        assert status.ingest_queue_length == 1
        assert len(status.watch_stats) == 1
        stats = status.watch_stats[0]
        assert stats.watch_id == watch["id"]
        assert stats.total_files == 4
        assert stats.active_files == 4
        assert stats.pending_ingest_files == 1
        assert stats.file_error_count == 2
        assert stats.doc_count == 2
        assert stats.parse_done_count == 1
        assert stats.parse_failed_count == 1
        assert [scan.path for scan in status.recent_scans] == [
            str(tmp_path / "still-running.pdf"),
            *[str(tmp_path / f"scan-{index}.pdf") for index in range(5, 1, -1)],
        ]
        assert status.recent_scans[0].status == "running"
        assert status.recent_scans[1].error_code == "scan_failed"
        assert status.recent_scans[1].error_msg == "hidden message"
        assert status.last_scan_at == now + 5
        assert status.error_summary is not None
        assert [(bucket.code, bucket.count) for bucket in status.error_summary.file_errors] == [
            ("ingest_failed", 1),
            ("stat_failed", 1),
        ]
        assert [(bucket.code, bucket.count) for bucket in status.error_summary.doc_errors] == [("open_failed", 1)]
        assert [(bucket.code, bucket.count) for bucket in status.error_summary.parse_errors] == [("parse_failed", 1)]

    asyncio.run(_run())


def test_forget_path_deletes_file_row_and_filename_fts_without_deleting_doc(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        cleanup_svc = CleanupService(db=db, data_dir=str(tmp_path / "data"))
        now = 1000
        sha256 = "7" * 64
        path = str(tmp_path / "doc.pdf")

        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, first_seen_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (sha256, sha256[:7], 7, now, now),
        )
        await db.execute(
            "INSERT INTO parses (sha256, tier, page_range, status, privacy, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (sha256, "standard", "1", "done", "local", now, now),
        )
        await db.execute("INSERT INTO fts_contents (sha256, tier, text) VALUES (?, ?, ?)", (sha256, "standard", "content"))
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (path, "doc.pdf", "pdf", 7, now, sha256, "active", now, now),
        )
        file_row = await db.fetchone("SELECT id FROM files WHERE path=?", (path,))
        assert file_row is not None
        await db.execute(
            "INSERT INTO fts_filenames (file_id, filename, ext) VALUES (?, ?, ?)",
            (file_row["id"], "doc", "pdf"),
        )

        dry_run = await cleanup_svc.forget_path(path, dry_run=True)
        assert dry_run["matched_as"] == "file"
        assert dry_run["forgotten_files"] == 1
        assert await db.fetchone("SELECT id FROM files WHERE path=?", (path,)) is not None

        result = await cleanup_svc.forget_path(path, dry_run=False)

        assert result["matched_as"] == "file"
        assert result["forgotten_files"] == 1
        assert await db.fetchone("SELECT id FROM files WHERE path=?", (path,)) is None
        assert await db.fetchone("SELECT file_id FROM fts_filenames WHERE file_id=?", (file_row["id"],)) is None
        assert await db.fetchone("SELECT sha256 FROM docs WHERE sha256=?", (sha256,)) == {"sha256": sha256}
        assert await db.fetchone("SELECT sha256 FROM parses WHERE sha256=?", (sha256,)) == {"sha256": sha256}
        assert await db.fetchone("SELECT sha256 FROM fts_contents WHERE sha256=?", (sha256,)) == {"sha256": sha256}

    asyncio.run(_run())


def test_forget_directory_matches_historical_prefix_rows(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        cleanup_svc = CleanupService(db=db, data_dir=str(tmp_path / "data"))
        now = 1000
        root = tmp_path / "project"
        sha_a = "8" * 64
        sha_b = "9" * 64

        for sha256 in (sha_a, sha_b):
            await db.execute(
                "INSERT INTO docs (sha256, short_id, size_bytes, first_seen_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (sha256, sha256[:7], 7, now, now),
            )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(root / "a.pdf"), "a.pdf", "pdf", 7, now, sha_a, "active", now, now),
        )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (str(root / "nested" / "b.pdf"), "b.pdf", "pdf", 7, now, sha_b, "deleted", now, now),
        )

        result = await cleanup_svc.forget_path(str(root), dry_run=False)

        assert result["matched_as"] == "directory"
        assert result["forgotten_files"] == 2
        rows = await db.fetchall("SELECT path FROM files")
        assert rows == []

    asyncio.run(_run())


def test_forget_rejects_watch_root_and_warns_under_active_watch(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config_svc = ConfigService(db)
        cleanup_svc = CleanupService(db=db, data_dir=str(tmp_path / "data"))
        root = tmp_path / "watched"
        root.mkdir()
        watch = await config_svc.add_watch(str(root), removable=False)
        path = str(root / "doc.pdf")
        now = 1000

        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, first_seen_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("a" * 64, "a" * 7, 7, now, now),
        )
        await db.execute(
            "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, watch_id, "
            "status, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (path, "doc.pdf", "pdf", 7, now, "a" * 64, watch["id"], "active", now, now),
        )

        try:
            await cleanup_svc.forget_path(str(root), dry_run=True)
        except InvalidRequestError as exc:
            assert exc.param == "path"
        else:
            raise AssertionError("watch root forget should be rejected")

        result = await cleanup_svc.forget_path(path, dry_run=True)

        assert result["matched_as"] == "file"
        assert result["forgotten_files"] == 1
        assert result["warnings"] == ["Path is under an active watch and may be rediscovered on the next scan."]

    asyncio.run(_run())


def test_ingest_records_doc_error_when_metadata_extraction_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class _NoRulesConfig:
        async def match_rules(self, path: str, rule_type: str) -> list:
            return []

    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        service = create_parse_services(
            db=db, fts=FTSManager(db), config_svc=_NoRulesConfig(), data_dir=str(tmp_path / "data"), parse_lock_timeout_sec=1800
        )
        source = tmp_path / "broken.pdf"
        source.write_bytes(b"%PDF-1.4\nnot actually a valid pdf")

        async def _fail_metadata(path: str) -> dict[str, Any]:
            raise ingest_svc_module.MetadataExtractionError("open_failed", "metadata boom")

        monkeypatch.setattr(ingest_svc_module, "extract_metadata", _fail_metadata)

        row = await service.ingest.ingest_file(str(source))

        doc = await db.fetchone("SELECT error_code, error_msg FROM docs WHERE sha256=?", (row["sha256"],))
        assert doc is not None
        assert doc["error_code"] == "open_failed"
        assert doc["error_msg"] == "metadata boom"

    asyncio.run(_run())


def test_process_doc_rejects_existing_office_temp_lock_file_task(tmp_path: Path) -> None:
    sha256 = "c" * 64
    task = {
        "id": 1,
        "sha256": sha256,
        "tier": "flash",
        "page_range": "1",
        "status": "parsing",
        "privacy": "local",
    }
    parses = [
        {
            **task,
            "error_code": None,
            "error_msg": None,
            "done_at": None,
            "locked_at": 123,
            "updated_at": 123,
        }
    ]
    lock_file = tmp_path / "~$package-size.xlsx"
    lock_file.write_bytes(b"")
    db = _FakeDB(
        parses=parses,
        file_row={
            "path": str(lock_file),
            "sha256": sha256,
            "status": "active",
            "filename": "~$package-size.xlsx",
            "title": "",
            "author": "",
        },
    )
    service = create_parse_services(db=db, fts=_FakeFTS(), config_svc=None, data_dir=str(tmp_path), parse_lock_timeout_sec=1800)

    async def _unexpected_parse(file_row: dict, tier: Tier, page_range: str) -> ParseResult:
        raise AssertionError("temporary lock files should not reach parser execution")

    service.execution._parse_via_local = _unexpected_parse  # type: ignore[method-assign]

    success = asyncio.run(service.execution.process_doc(task))

    assert success is False
    assert parses[0]["status"] == "failed"
    assert parses[0]["error_code"] == "file_type_unsupported"
    assert "temporary lock" in parses[0]["error_msg"]


def test_process_doc_marks_empty_page_result_failed(tmp_path: Path) -> None:
    sha256 = "a" * 64
    task = {
        "id": 1,
        "sha256": sha256,
        "tier": "flash",
        "page_range": "1",
        "status": "parsing",
        "privacy": "local",
    }
    parses = [
        {
            **task,
            "error_code": None,
            "error_msg": None,
            "done_at": None,
            "locked_at": 123,
            "updated_at": 123,
        }
    ]
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    db = _FakeDB(
        parses=parses,
        file_row={
            "path": str(source),
            "sha256": sha256,
            "status": "active",
            "filename": "doc.pdf",
            "title": "",
            "author": "",
        },
    )
    service = create_parse_services(db=db, fts=_FakeFTS(), config_svc=None, data_dir=str(tmp_path), parse_lock_timeout_sec=1800)

    async def _empty_parse(file_row: dict, tier: Tier, page_range: str) -> ParseResult:
        return ParseResult(
            middle_json=MiddleJson(
                pages=[],
                is_full_document=False,
                metadata={"file_suffix": "pdf", "producer": Producer(name="mineru", version=__version__)},
                extensions=build_metadata(
                    effort="medium",
                    parse_mode="txt",
                ),
            )
        )

    service.execution._parse_via_local = _empty_parse  # type: ignore[method-assign]

    success = asyncio.run(service.execution.process_doc(task))

    assert success is False
    assert parses[0]["status"] == "failed"
    assert parses[0]["error_code"] == "parse_empty"
    assert list(tmp_path.rglob("*.json")) == []


def test_process_doc_preserves_remote_api_error_code(tmp_path: Path) -> None:
    sha256 = "b" * 64
    task = {
        "id": 1,
        "sha256": sha256,
        "tier": "standard",
        "page_range": "1",
        "status": "parsing",
        "privacy": "remote",
    }
    parses = [
        {
            **task,
            "error_code": None,
            "error_msg": None,
            "done_at": None,
            "locked_at": 123,
            "updated_at": 123,
        }
    ]
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    db = _FakeDB(
        parses=parses,
        file_row={
            "path": str(source),
            "sha256": sha256,
            "status": "active",
            "filename": "doc.pdf",
            "title": "",
            "author": "",
        },
    )
    service = create_parse_services(db=db, fts=_FakeFTS(), config_svc=None, data_dir=str(tmp_path), parse_lock_timeout_sec=1800)

    async def _parse_via_api(
        file_row: dict[str, object],
        tier: Tier,
        page_range: str,
        privacy: str,
    ) -> tuple[ParseResult, str]:
        raise _V1APIError(
            "invalid_api_key",
            "Remote authentication failed: user authenticate failed",
            param="parse_server.remote.api_key",
        )

    service.execution._parse_via_api = _parse_via_api  # type: ignore[method-assign]

    success = asyncio.run(service.execution.process_doc(task))

    assert success is False
    assert parses[0]["status"] == "failed"
    assert parses[0]["error_code"] == "invalid_api_key"
    assert parses[0]["error_msg"] == "Remote authentication failed: user authenticate failed"


@pytest.mark.parametrize(
    ("cause", "expected_code"),
    [
        (httpx.ReadTimeout("timed out"), "remote_timeout"),
        (httpx.ReadError("connection closed"), "remote_unreachable"),
    ],
)
def test_parse_via_api_maps_transport_errors_by_type(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    cause: httpx.TransportError,
    expected_code: str,
) -> None:
    service = create_parse_services(
        db=_FakeDB(parses=[], file_row=None),
        fts=_FakeFTS(),
        config_svc=None,
        data_dir=str(tmp_path),
        parse_lock_timeout_sec=1800,
    )

    async def _resolve_api_target(_privacy: str, _tier: Tier) -> tuple[str, str | None, str]:
        return "https://mineru.net/api", "test-key", "remote"

    class _FakeApiParser:
        def __init__(self, **_: object) -> None:
            pass

        async def parse_async(self, _path: str, *, page_range: str = "") -> ParseResult:
            raise _APITransportError(stage="job polling", method="GET", attempts=3, cause=cause)

    service.execution._resolve_api_target = _resolve_api_target  # type: ignore[method-assign]
    service.execution._resolve_tier = lambda tier, _via: tier  # type: ignore[method-assign]
    monkeypatch.setattr("mineru.parser.api_client.MinerUApiParser", _FakeApiParser)

    with pytest.raises(ParseFailure) as exc_info:
        asyncio.run(service.execution._parse_via_api({"path": "/tmp/doc.pdf"}, "standard", "1", "remote"))

    assert exc_info.value.code == expected_code
    assert "job polling" in exc_info.value.message
    assert type(cause).__name__ in exc_info.value.message


@pytest.mark.parametrize(
    ("path", "expected_include_images", "expected_page_range"),
    [
        ("/tmp/doc.docx", True, ""),
        ("/tmp/doc.pdf", False, "1"),
        ("/tmp/image.png", False, ""),
    ],
)
def test_parse_via_api_requests_image_cache_only_for_office(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    path: str,
    expected_include_images: bool,
    expected_page_range: str,
) -> None:
    calls: list[bool] = []
    service = create_parse_services(
        db=_FakeDB(parses=[], file_row=None),
        fts=_FakeFTS(),
        config_svc=None,
        data_dir=str(tmp_path),
        parse_lock_timeout_sec=1800,
    )

    async def _resolve_api_target(_privacy: str, _tier: Tier) -> tuple[str, str | None, str]:
        return "http://localhost:8000/api", "test-key", "local"

    class _FakeApiParser:
        def __init__(
            self,
            *,
            api_url: str,
            api_key: str | None,
            tier: Tier,
            include_images: bool = False,
        ) -> None:
            assert api_url == "http://localhost:8000/api"
            assert api_key == "test-key"
            assert tier == "standard"
            calls.append(include_images)

        async def parse_async(self, _path: str, *, page_range: str = "") -> ParseResult:
            assert _path == path
            assert page_range == expected_page_range
            return ParseResult(
                middle_json=MiddleJson(
                    pages=[],
                    is_full_document=True,
                    metadata={"file_suffix": "pdf", "producer": Producer(name="mineru", version=__version__)},
                    extensions=build_metadata(
                        effort="medium",
                        parse_mode="txt",
                    ),
                )
            )

    service.execution._resolve_api_target = _resolve_api_target  # type: ignore[method-assign]
    service.execution._resolve_tier = lambda tier, _via: tier  # type: ignore[method-assign]
    monkeypatch.setattr("mineru.parser.api_client.MinerUApiParser", _FakeApiParser)

    result, via = asyncio.run(
        service.execution._parse_via_api(
            {"path": path},
            "standard",
            "1",
            "local",
        )
    )

    assert result.pages == []
    assert via == "local"
    assert calls == [expected_include_images]


def test_process_doc_fails_when_batch_json_cannot_be_written(tmp_path: Path) -> None:
    sha256 = "b" * 64
    task = {
        "id": 1,
        "sha256": sha256,
        "tier": "flash",
        "page_range": "1",
        "status": "parsing",
        "privacy": "local",
    }
    parses = [
        {
            **task,
            "error_code": None,
            "error_msg": None,
            "done_at": None,
            "locked_at": 123,
            "updated_at": 123,
        }
    ]
    source = tmp_path / "doc.pdf"
    source.write_bytes(b"%PDF-1.4\n")
    db = _FakeDB(
        parses=parses,
        file_row={
            "path": str(source),
            "sha256": sha256,
            "status": "active",
            "filename": "doc.pdf",
            "title": "",
            "author": "",
        },
    )
    fts = _FakeFTS()
    service = create_parse_services(db=db, fts=fts, config_svc=None, data_dir=str(tmp_path), parse_lock_timeout_sec=1800)
    blocked_output_dir = tmp_path / "parsed" / sha256[:2] / sha256 / "flash"
    blocked_output_dir.parent.mkdir(parents=True)
    blocked_output_dir.write_text("not a directory", encoding="utf-8")

    async def _parse(file_row: dict, tier: Tier, page_range: str) -> ParseResult:
        return ParseResult(
            middle_json=MiddleJson(
                pages=[PageInfo(page_idx=0)],
                is_full_document=False,
                metadata={"file_suffix": "pdf", "producer": Producer(name="mineru", version=__version__)},
                extensions=build_metadata(
                    effort="medium",
                    parse_mode="txt",
                ),
            )
        )

    service.execution._parse_via_local = _parse  # type: ignore[method-assign]

    success = asyncio.run(service.execution.process_doc(task))

    assert success is False
    assert parses[0]["status"] == "failed"
    assert parses[0]["error_code"] == "parse_json_write_failed"
    assert parses[0]["done_at"] is None
    assert fts.replaced == []


def test_process_doc_normalizes_full_document_range_from_actual_pages(tmp_path: Path) -> None:
    """验证整本结果按实际逻辑页重命名 JSON，并同步 parse row 与 docs.page_count。"""
    sha256 = "f" * 64
    task = {
        "id": 1,
        "sha256": sha256,
        "tier": "flash",
        "page_range": "1-10",
        "status": "parsing",
        "privacy": "local",
    }
    parses = [
        {
            **task,
            "error_code": None,
            "error_msg": None,
            "done_at": None,
            "locked_at": 123,
            "updated_at": 123,
        }
    ]
    doc_row = {"sha256": sha256, "short_id": "fffffff", "page_count": 10, "meta_tier": None}
    source = tmp_path / "book.epub"
    source.write_bytes(b"epub")
    db = _FakeDB(
        parses=parses,
        file_row={
            "path": str(source),
            "ext": "epub",
            "sha256": sha256,
            "status": "active",
            "filename": "book.epub",
            "title": "",
            "author": "",
        },
        doc_row=doc_row,
    )
    service = create_parse_services(db=db, fts=_FakeFTS(), config_svc=None, data_dir=str(tmp_path), parse_lock_timeout_sec=1800)

    async def _parse(file_row: dict, tier: Tier, page_range: str) -> ParseResult:
        """返回十二页整本 EPUB 结果。"""
        assert page_range == "1-10"
        return ParseResult(
            middle_json=MiddleJson(
                pages=[PageInfo(page_idx=page_idx) for page_idx in range(12)],
                is_full_document=True,
                metadata={"file_suffix": "epub", "producer": Producer(name="mineru", version=__version__)},
                extensions=build_metadata(
                    effort="flash",
                    parse_mode="txt",
                ),
            )
        )

    async def _skip(*args: object, **kwargs: object) -> None:
        """跳过与范围归一无关的 FTS 和 metadata tier 更新。"""
        return None

    service.execution._parse_via_local = _parse  # type: ignore[method-assign]
    service.execution._update_source_metadata = _skip  # type: ignore[method-assign]
    service.execution._maybe_update_docs_meta = _skip  # type: ignore[method-assign]

    assert asyncio.run(service.execution.process_doc(task)) is True
    assert parses[0]["status"] == "done"
    assert parses[0]["page_range"] == "1-12"
    assert doc_row["page_count"] == 12
    batch_path = Path(parse_batch_json_path(str(tmp_path), sha256, "flash", "1-12", parses[0]["done_at"]))
    assert batch_path.is_file()
    assert not Path(parse_batch_json_path(str(tmp_path), sha256, "flash", "1-10", parses[0]["done_at"])).exists()
    assert len(json.loads(batch_path.read_text(encoding="utf-8"))["pages"]) == 12


def test_locator_after_uses_resolved_tier_when_locator_tier_is_absent() -> None:
    locator = _LocatorParts(short_id="eeeeeee", tier=None, page_no=1, block_no=2, char_offset=8)

    assert _locator_after(locator, "advanced") == "doc:eeeeeee/tier:advanced/page:1/block:2/char:8"


def test_progressive_markdown_uses_readable_pdf_block_locator(tmp_path: Path) -> None:
    sha256 = "e" * 64
    tier = "standard"
    page = _image_page("figures/rendered.jpg")
    _write_batch(tmp_path, sha256, tier, "1", 1000, [page.to_dict(skip_defaults=True)])
    db = _FakeDB(
        parses=[
            {
                "sha256": sha256,
                "tier": tier,
                "status": "done",
                "page_range": "1",
                "done_at": 1000,
            }
        ],
        file_row=None,
        doc_row={"sha256": sha256, "short_id": "eeeeeee", "file_type": "pdf", "page_count": 1},
    )
    server = create_doclib_server(SimpleNamespace(data_dir=str(tmp_path), db=db))
    plan = _ReadPlan(
        sha256=sha256,
        short_id="eeeeeee",
        tier=tier,
        page_range=None,
        after=None,
        locator=None,
        context=0,
        limit=30000,
        format="markdown",
        no_marker=False,
    )

    response = asyncio.run(
        create_content_read_service(server.state.db, data_dir=server.state.data_dir)._execute_read_plan(plan)
    )

    assert "![Image block](doc:eeeeeee/tier:standard/page:1/block:1)" in response.content
    assert "figures/rendered.jpg" not in response.content


@pytest.mark.parametrize(
    ("page_count", "expected_marker"),
    [(100, "<!-- page 5 of 100 -->"), (None, "<!-- page 5 -->")],
)
def test_doc_content_marker_uses_document_page_count_only(
    tmp_path: Path,
    page_count: int | None,
    expected_marker: str,
) -> None:
    sha256 = "e" * 64
    tier = "standard"
    page = _text_page("selected page")
    page.page_idx = 4
    _write_batch(tmp_path, sha256, tier, "5", 1000, [page.to_dict(skip_defaults=True)])
    db = _FakeDB(
        parses=[{"sha256": sha256, "tier": tier, "status": "done", "page_range": "5", "done_at": 1000}],
        file_row=None,
        doc_row={"sha256": sha256, "short_id": "eeeeeee", "file_type": "pdf", "page_count": page_count},
    )
    server = create_doclib_server(SimpleNamespace(data_dir=str(tmp_path), db=db))

    content = asyncio.run(
        create_content_read_service(server.state.db, data_dir=server.state.data_dir)._render_doc_content(
            sha256,
            tier=tier,
            page_range="5",
            format="markdown",
            no_marker=False,
        )
    )

    assert expected_marker in content
    assert "<!-- page 5 of 1 -->" not in content


@pytest.mark.parametrize(
    ("block_type", "label"),
    [
        (BlockType.IMAGE, "Image block"),
        (BlockType.TABLE, "Table block"),
        (BlockType.CHART, "Chart block"),
        (BlockType.EQUATION, "Formula block"),
    ],
)
def test_doclib_image_renderer_uses_type_label_and_canonical_locator(
    block_type: str,
    label: str,
) -> None:
    renderer = _make_doclib_image_renderer(
        short_id="eeeeeee",
        tier="standard",
        page_no=2,
    )
    block = BlockBase(type=block_type, index=3, bbox=(0.1, 0.2, 0.3, 0.4))

    assert renderer(block) == f"![{label}](doc:eeeeeee/tier:standard/page:2/block:4)"


def test_doclib_image_renderer_rejects_non_finite_bbox() -> None:
    renderer = _make_doclib_image_renderer(
        short_id="eeeeeee",
        tier="standard",
        page_no=1,
    )
    block = BlockBase(type=BlockType.IMAGE, index=0, bbox=None)

    assert renderer(block) == "![Image block]()"


def test_find_block_by_no_ignores_conflicting_child_indexes() -> None:
    first = ImageBlock(
        type=BlockType.IMAGE,
        index=0,
        bbox=(0.0, 0.0, 0.05, 0.05),
        content=[
            ImageBodyBlock(type=BlockType.IMAGE_BODY, index=0, bbox=(0.0, 0.0, 0.05, 0.05), content=""),
            ImageAnnotationBlock(
                type=BlockType.IMAGE_CAPTION, index=1, bbox=(0.01, 0.01, 0.02, 0.02), content=_inline("caption")
            ),
        ],
    )
    second = ImageBlock(
        type=BlockType.IMAGE,
        index=1,
        bbox=(0.1, 0.1, 0.2, 0.2),
        content=[ImageBodyBlock(type=BlockType.IMAGE_BODY, index=1, bbox=(0.1, 0.1, 0.2, 0.2), content="")],
    )
    page = PageInfo(page_idx=0, blocks=[first, second])

    assert _find_block_by_no(page, 2) is second


@pytest.mark.parametrize(
    ("has_base64", "expected_target"),
    [(True, "doc:eeeeeee/tier:standard/page:1/block:1"), (False, "")],
)
def test_progressive_markdown_uses_base64_availability_for_bboxless_blocks(
    tmp_path: Path,
    has_base64: bool,
    expected_target: str,
) -> None:
    sha256 = "e" * 64
    tier = "standard"
    data_uri = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    )
    body = ImageBodyBlock(
        type=BlockType.IMAGE_BODY,
        index=0,
        bbox=None,
        content="",
        image_base64=data_uri if has_base64 else None,
    )
    page = PageInfo(page_idx=0, blocks=[ImageBlock(type=BlockType.IMAGE, index=0, bbox=None, content=[body])])
    _write_batch(tmp_path, sha256, tier, "1", 1000, [page.to_dict(skip_defaults=True)], file_suffix="docx")
    db = _FakeDB(
        parses=[{"sha256": sha256, "tier": tier, "status": "done", "page_range": "1", "done_at": 1000}],
        file_row=None,
        doc_row={"sha256": sha256, "short_id": "eeeeeee", "file_type": "docx", "page_count": 1},
    )
    server = create_doclib_server(SimpleNamespace(data_dir=str(tmp_path), db=db))
    plan = _ReadPlan(
        sha256=sha256,
        short_id="eeeeeee",
        tier=tier,
        page_range=None,
        after=None,
        locator=None,
        context=0,
        limit=30000,
        format="markdown",
        no_marker=False,
    )

    response = asyncio.run(
        create_content_read_service(server.state.db, data_dir=server.state.data_dir)._execute_read_plan(plan)
    )

    assert f"![Image block]({expected_target})" in response.content


def test_doclib_office_image_asset_reads_base64(tmp_path: Path) -> None:
    sha256 = "f" * 64
    tier = "standard"
    data_uri = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    )

    body = ImageBodyBlock(type=BlockType.IMAGE_BODY, index=0, bbox=None, content="", image_base64=data_uri)
    image_block = ImageBlock(type=BlockType.IMAGE, index=0, bbox=None, content=[body])
    page = PageInfo(page_idx=0, blocks=[image_block])
    server = create_doclib_server(SimpleNamespace(data_dir=str(tmp_path), db=None))
    plan = _ReadPlan(
        sha256=sha256,
        short_id="fffffff",
        tier=tier,
        page_range=None,
        after=None,
        locator="doc:fffffff/tier:standard/page:1/block:1",
        context=0,
        limit=30000,
        format="image",
        no_marker=False,
        image_format="png",
        target=ContentCursor(short_id="fffffff", tier=tier, page_no=1, block_no=1),
    )

    asset = asyncio.run(
        create_content_read_service(server.state.db, data_dir=server.state.data_dir)._render_image_response(plan, [page])
    ).asset

    assert asset is not None
    assert asset.mime_type == "image/png"
    assert Path(asset.path).suffix == ".png"
    with Image.open(asset.path) as image:
        assert image.format == "PNG"


@pytest.mark.parametrize(
    ("block_type", "body_type"),
    [
        (BlockType.TABLE, BlockType.TABLE_BODY),
        (BlockType.CHART, BlockType.CHART_BODY),
        (BlockType.EQUATION, None),
    ],
)
def test_doclib_visual_block_asset_reads_base64(
    tmp_path: Path,
    block_type: str,
    body_type: str | None,
) -> None:
    sha256 = "f" * 64
    tier = "standard"
    data_uri = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    )
    if body_type is None:
        visual_block = EquationBlock(type=BlockType.EQUATION, index=0, bbox=None, content="", image_base64=data_uri)
    elif block_type == BlockType.TABLE:
        body = TableBodyBlock(type=BlockType.TABLE_BODY, index=0, bbox=None, content="", image_base64=data_uri)
        visual_block = TableBlock(type=BlockType.TABLE, index=0, bbox=None, content=[body])
    else:
        body = ChartBodyBlock(type=BlockType.CHART_BODY, index=0, bbox=None, content="", image_base64=data_uri)
        visual_block = ChartBlock(type=BlockType.CHART, index=0, bbox=None, content=[body])
    page = PageInfo(page_idx=0, blocks=[visual_block])
    server = create_doclib_server(SimpleNamespace(data_dir=str(tmp_path), db=None))
    plan = _ReadPlan(
        sha256=sha256,
        short_id="fffffff",
        tier=tier,
        page_range=None,
        after=None,
        locator="doc:fffffff/tier:standard/page:1/block:1",
        context=0,
        limit=30000,
        format="image",
        no_marker=False,
        image_format="png",
        target=ContentCursor(short_id="fffffff", tier=tier, page_no=1, block_no=1),
    )

    asset = asyncio.run(
        create_content_read_service(server.state.db, data_dir=server.state.data_dir)._render_image_response(plan, [page])
    ).asset

    assert asset is not None
    assert asset.mime_type == "image/png"
    with Image.open(asset.path) as image:
        assert image.format == "PNG"


def test_doclib_pdf_block_locator_crops_source_pdf(tmp_path: Path) -> None:
    sha256 = "a" * 64
    tier = "standard"
    source_path = tmp_path / "source.pdf"
    Image.new("RGB", (100, 100), color="white").save(source_path, "PDF")
    page = _image_page("internal/not-persisted.png")
    db = _FakeDB(
        parses=[],
        file_row={"path": str(source_path), "ext": "pdf", "sha256": sha256, "status": "active"},
        doc_row={"sha256": sha256, "short_id": "aaaaaaa", "file_type": "pdf", "page_count": 1},
    )
    server = create_doclib_server(SimpleNamespace(data_dir=str(tmp_path), db=db))
    plan = _ReadPlan(
        sha256=sha256,
        short_id="aaaaaaa",
        tier=tier,
        page_range=None,
        after=None,
        locator="doc:aaaaaaa/tier:standard/page:1/block:1",
        context=0,
        limit=30000,
        format="image",
        no_marker=False,
        image_format="png",
        target=ContentCursor(short_id="aaaaaaa", tier=tier, page_no=1, block_no=1),
    )

    asset = asyncio.run(
        create_content_read_service(server.state.db, data_dir=server.state.data_dir)._render_image_response(plan, [page])
    ).asset

    assert asset is not None
    assert asset.mime_type == "image/png"
    with Image.open(asset.path) as image:
        assert image.format == "PNG"
        assert image.width > 0
        assert image.height > 0


@pytest.mark.parametrize("with_caption", [False, True])
def test_doclib_image_block_locator_crops_source_image_at_original_resolution(tmp_path: Path, with_caption: bool) -> None:
    """一级定位符按原图分辨率裁取主体，外框中的题注不重复出现在截图里。"""
    sha256 = "b" * 64
    tier = "standard"
    source_path = tmp_path / "source.png"
    Image.new("RGB", (1000, 500), color="white").save(source_path)
    page = _image_page("internal/not-persisted.png")
    page.blocks[0].content[0].bbox = (0.0, 0.2 if with_caption else 0.0, 1.0, 1.0)  # type: ignore[union-attr]
    if with_caption:
        page.blocks[0].content.insert(
            0,
            ImageAnnotationBlock(
                type=BlockType.IMAGE_CAPTION,
                index=1,
                bbox=(0.0, 0.0, 1.0, 0.15),
                content=_inline("Figure"),
            ),
        )
    page.blocks[0].bbox = (0.0, 0.0, 1.0, 1.0)
    db = _FakeDB(
        parses=[],
        file_row={"path": str(source_path), "ext": "png", "sha256": sha256, "status": "active"},
        doc_row={"sha256": sha256, "short_id": "bbbbbbb", "file_type": "image", "page_count": 1},
    )
    server = create_doclib_server(SimpleNamespace(data_dir=str(tmp_path), db=db))
    plan = _ReadPlan(
        sha256=sha256,
        short_id="bbbbbbb",
        tier=tier,
        page_range=None,
        after=None,
        locator="doc:bbbbbbb/tier:standard/page:1/block:1",
        context=0,
        limit=30000,
        format="image",
        no_marker=False,
        image_format="png",
        target=ContentCursor(short_id="bbbbbbb", tier=tier, page_no=1, block_no=1),
    )

    asset = asyncio.run(
        create_content_read_service(server.state.db, data_dir=server.state.data_dir)._render_image_response(plan, [page])
    ).asset

    assert asset is not None
    assert asset.mime_type == "image/png"
    with Image.open(asset.path) as image:
        assert image.size == (1000, 400 if with_caption else 500)


def test_doclib_office_image_asset_transcodes_to_requested_format(tmp_path: Path) -> None:
    sha256 = "f" * 64
    tier = "standard"
    data_uri = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADUlEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    )

    body = ImageBodyBlock(type=BlockType.IMAGE_BODY, index=0, bbox=None, content="", image_base64=data_uri)
    image_block = ImageBlock(type=BlockType.IMAGE, index=0, bbox=None, content=[body])
    page = PageInfo(page_idx=0, blocks=[image_block])
    server = create_doclib_server(SimpleNamespace(data_dir=str(tmp_path), db=None))
    plan = _ReadPlan(
        sha256=sha256,
        short_id="fffffff",
        tier=tier,
        page_range=None,
        after=None,
        locator="doc:fffffff/tier:standard/page:1/block:1",
        context=0,
        limit=30000,
        format="image",
        no_marker=False,
        image_format="jpeg",
        target=ContentCursor(short_id="fffffff", tier=tier, page_no=1, block_no=1),
    )

    asset = asyncio.run(
        create_content_read_service(server.state.db, data_dir=server.state.data_dir)._render_image_response(plan, [page])
    ).asset

    assert asset is not None
    assert asset.mime_type == "image/jpeg"
    assert Path(asset.path).suffix == ".jpg"
    with Image.open(asset.path) as image:
        assert image.format == "JPEG"


def test_doclib_office_image_asset_missing_payload_reports_asset_not_available(tmp_path: Path) -> None:
    sha256 = "f" * 64
    tier = "basic"
    body = ImageBodyBlock(type=BlockType.IMAGE_BODY, index=0, bbox=None, content="")
    image_block = ImageBlock(type=BlockType.IMAGE, index=0, bbox=None, content=[body])
    page = PageInfo(page_idx=0, blocks=[image_block])
    server = create_doclib_server(SimpleNamespace(data_dir=str(tmp_path), db=None))
    plan = _ReadPlan(
        sha256=sha256,
        short_id="fffffff",
        tier=tier,
        page_range=None,
        after=None,
        locator="doc:fffffff/tier:basic/page:1/block:1",
        context=0,
        limit=30000,
        format="image",
        no_marker=False,
        image_format="png",
        target=ContentCursor(short_id="fffffff", tier=tier, page_no=1, block_no=1),
    )

    with pytest.raises(NotFoundError) as exc_info:
        asyncio.run(
            create_content_read_service(server.state.db, data_dir=server.state.data_dir)._render_image_response(plan, [page])
        )

    assert exc_info.value.code == "asset_not_available"
    assert exc_info.value.param == "locator"


@pytest.mark.parametrize("image_format", ["jpeg", "png", "webp"])
@pytest.mark.parametrize("source_available", [False, True])
def test_doclib_bbox_precedes_embedded_image(
    tmp_path: Path,
    image_format: str,
    source_available: bool,
) -> None:
    """同时有 bbox 和内嵌图片时仍截图源文件，源文件缺失不回退。"""
    from io import BytesIO
    from docvortex.foundation.image_encoding import image_to_b64str

    source_path = tmp_path / "source.pdf"
    with Image.new("RGB", (100, 100), "white") as source:
        source.save(source_path, "PDF")
    with Image.new("RGB", (1, 1), "red") as embedded:
        data_uri = image_to_b64str(embedded, "PNG")
    page = _image_page("internal/not-persisted.png")
    page.blocks[0].content[0].image_base64 = data_uri
    db = _FakeDB(
        parses=[],
        file_row={"path": str(source_path), "ext": "pdf", "sha256": "a" * 64, "status": "active"} if source_available else None,
    )
    server = create_doclib_server(SimpleNamespace(data_dir=str(tmp_path), db=db))
    plan = _ReadPlan(
        sha256="a" * 64,
        short_id="aaaaaaa",
        tier="standard",
        page_range="1",
        after=None,
        locator="doc:aaaaaaa/tier:standard/page:1/block:1",
        context=0,
        limit=30000,
        format="image",
        no_marker=False,
        image_format=image_format,
        target=ContentCursor(short_id="aaaaaaa", tier="standard", page_no=1, block_no=1),
    )
    if not source_available:
        with pytest.raises(NotFoundError) as error:
            asyncio.run(
                create_content_read_service(server.state.db, data_dir=server.state.data_dir)._render_image_response(
                    plan, [page]
                )
            )
        assert error.value.code == "no_accessible_file"
        return
    asset = asyncio.run(
        create_content_read_service(server.state.db, data_dir=server.state.data_dir)._render_image_response(plan, [page])
    ).asset
    assert asset is not None
    assert asset.mime_type == f"image/{image_format}"
    with Image.open(BytesIO(Path(asset.path).read_bytes())) as actual:
        assert actual.format == image_format.upper()
        assert actual.size == (asset.width, asset.height)
        assert actual.width > 1
        assert min(actual.convert("RGB").getpixel((0, 0))) > 240
