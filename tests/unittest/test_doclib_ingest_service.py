"""验证独立入库服务和宿主实例中的共享依赖，不执行后台解析模型。"""

from __future__ import annotations

from doclib_test_utils import DOCLIB_AUTH_HEADERS, authenticated_doclib_config, create_parse_services

from mineru.doclib.parse_server_state import ParseServerHealth

from mineru.doclib.services.parse_queue_svc import ParseQueueService
from mineru.doclib.services.parse_execution_svc import ParseExecutionService

import asyncio
import codecs
import os
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from mineru.config import PatchedConfig
from mineru.doclib import app as doclib_app
from mineru.doclib.background.ingest import IngestWorkerPool
from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.core.file_io import read_text_file
from mineru.doclib.core.fts import FTSManager
from mineru.doclib.core.parse_artifacts import parse_batch_json_path, write_parse_payload
from mineru.doclib.services import ingest_svc
from mineru.doclib.services.config_svc import ConfigService
from mineru.doclib.services.ingest_svc import IngestService
from mineru.types import MiddleJson, PageInfo, Tier


async def _new_ingest(tmp_path: Path, *, data_dir: str | None = None) -> IngestService:
    """使用隔离的 SQLite 文件创建真实入库、配置和检索服务。"""
    db = DatabaseManager(str(tmp_path / "library.sqlite"))
    await db.initialize()
    return IngestService(db, FTSManager(db), ConfigService(db), health=ParseServerHealth(), data_dir=data_dir)


def _write_pdf(path: Path, pages: int) -> None:
    """写入指定页数的真实 PDF，供规则和分页覆盖测试使用。"""
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    writer.write(path)


def _touch(path: Path) -> None:
    """只修改时间戳，保证毫秒粒度也能识别变化。"""
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))


@pytest.mark.parametrize("change", ["touched", "restored"])
@pytest.mark.parametrize("status", ["pending", "parsing", "done", "failed", "superseded"])
def test_rebind_reuses_only_active_or_done_parses(tmp_path: Path, change: str, status: str) -> None:
    """时间戳变化和删除恢复均保留可复用任务，失败或失效的任务需重新排队。"""

    async def scenario() -> None:
        """以整文件格式验证真实文件刷新、哈希重绑和队列状态。"""
        ingest = await _new_ingest(tmp_path)
        path = tmp_path / "note.html"
        data = b"<html><body>Same document</body></html>"
        path.write_bytes(data)
        first = await ingest.ensure_ingested(str(path))
        assert first and first["sha256"]
        await ingest.db.execute("UPDATE parses SET status=?", (status,))
        if change == "touched":
            _touch(path)
        else:
            path.unlink()
            assert (await ingest.refresh_file(str(path))).status == "deleted"
            path.write_bytes(data)
        refreshed = await ingest.refresh_file(str(path), ensure_ingested=True)
        assert refreshed.status == "changed" and refreshed.file and refreshed.file.sha256 == first["sha256"]
        rows = await ingest.db.fetchall("SELECT status FROM parses ORDER BY id")
        expected = [status, "pending"] if status in {"failed", "superseded"} else [status]
        assert [row["status"] for row in rows] == expected

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "old_tier,old_status,uncovered",
    [("flash", "done", "1-4"), ("standard", "done", "3-4"), ("standard", "parsing", "3-4")],
)
def test_rebind_applies_new_pdf_rule(tmp_path: Path, old_tier: Tier, old_status: str, uncovered: str) -> None:
    """唯一文件时间戳变化后重新匹配规则，跨档位重排，同档位只补未覆盖页。"""

    async def scenario() -> None:
        """读取真实 PDF 页数，验证新旧规则和后续重复刷新不会重复入队。"""
        ingest = await _new_ingest(tmp_path)
        path = tmp_path / "paper.pdf"
        _write_pdf(path, 4)
        await ingest.config_svc.add_rule("old", "parsing_rule", str(path), tier=old_tier, page_range="1-2")
        first = await ingest.ensure_ingested(str(path))
        assert first and first["sha256"]
        await ingest.db.execute("UPDATE parses SET status=?", (old_status,))
        _touch(path)
        await ingest.config_svc.add_rule(
            "new", "parsing_rule", str(path.parent / "*.pdf"), tier="standard", page_range="1-4", priority=5
        )
        rebound = await ingest.ensure_ingested(str(path))
        assert rebound and rebound["sha256"] == first["sha256"]
        _touch(path)
        await ingest.ensure_ingested(str(path))
        assert await ingest.db.fetchall("SELECT tier, page_range, status FROM parses ORDER BY id") == [
            {"tier": old_tier, "page_range": "1-2", "status": old_status},
            {"tier": "standard", "page_range": uncovered, "status": "pending"},
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize("moved", [False, True])
def test_duplicate_pdf_does_not_trigger_remote_rule(tmp_path: Path, moved: bool) -> None:
    """复制或移动已入库的 PDF 只登记路径，不因目标目录的规则追加远端任务。"""

    async def scenario() -> None:
        """验证新路径的文件名索引、原路径状态和原有本地队列。"""
        ingest = await _new_ingest(tmp_path)
        source = tmp_path / "private.pdf"
        _write_pdf(source, 2)
        first = await ingest.ensure_ingested(str(source))
        assert first and first["sha256"]
        dest = tmp_path / "archive" / "public.pdf"
        dest.parent.mkdir()
        await ingest.config_svc.add_rule("remote", "parsing_rule", str(dest.parent / "*.pdf"), tier="standard", remote=True)
        if moved:
            source.rename(dest)
        else:
            dest.write_bytes(source.read_bytes())
        alias = await ingest.ingest_file(str(dest))
        assert alias and alias["sha256"] == first["sha256"]
        assert [hit["file_id"] for hit in await ingest.fts.search_filenames("public")] == [alias["id"]]
        assert await ingest.db.fetchone("SELECT status FROM files WHERE id=?", (first["id"],)) == {
            "status": "deleted" if moved else "active"
        }
        assert await ingest.db.fetchall("SELECT tier, privacy FROM parses") == [{"tier": "flash", "privacy": "local"}]

    asyncio.run(scenario())


@pytest.mark.parametrize("duplicate", [False, True])
def test_explicit_parse_ignores_out_of_bounds_auto_rule(tmp_path: Path, duplicate: bool) -> None:
    """自动规则超出文档页数时，新文件和已索引副本都可显式请求第一页。"""

    async def scenario() -> None:
        """经实际解析队列验证哈希绑定和显式请求，避免自动规则阻断解析。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        config = ConfigService(db)
        services = create_parse_services(db, FTSManager(db), config, str(tmp_path), parse_lock_timeout_sec=60)
        path = tmp_path / "archive" / "copy.pdf"
        path.parent.mkdir()
        await config.add_rule("later", "parsing_rule", str(path.parent / "*.pdf"), tier="standard", page_range="3-10")
        if duplicate:
            source = tmp_path / "paper.pdf"
            _write_pdf(source, 2)
            assert await services.ingest.ensure_ingested(str(source))
            path.write_bytes(source.read_bytes())
        else:
            _write_pdf(path, 2)
        result = await services.queue.request_parse(str(path), tier="basic", page_range="1")
        assert result.page_range == "1" and result.created_parse_ids
        assert await db.fetchone("SELECT sha256 FROM files WHERE path=?", (str(path),)) == {"sha256": result.sha256}
        assert await db.fetchall("SELECT tier, page_range FROM parses WHERE tier!='flash'") == [
            {"tier": "basic", "page_range": "1"}
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["duplicate", "html", "txt"])
def test_direct_ingest_clears_errors_and_binds_watch(tmp_path: Path, kind: str) -> None:
    """直接入库也要清理旧错误、解锁并绑定目录，副本还需刷新路径属性。"""

    async def scenario() -> None:
        """模拟已登记但上次入库失败的文件，通过实际数据库检查每个绑定分支。"""
        ingest = await _new_ingest(tmp_path)
        watch_id = (await ingest.config_svc.add_watch(str(tmp_path)))["id"]
        path = tmp_path / ("copy.html" if kind == "duplicate" else f"doc.{kind}")
        path.write_text("<html>document</html>", encoding="utf-8")
        if kind == "duplicate":
            source = tmp_path / "original.html"
            source.write_bytes(path.read_bytes())
            assert await ingest.ensure_ingested(str(source))
        await ingest.refresh_file(str(path))
        await ingest.db.execute(
            "UPDATE files SET error_code='stat_failed', error_msg='busy', locked_at=1 WHERE path=?", (str(path),)
        )
        if kind == "duplicate":
            await ingest.db.execute("UPDATE files SET filename='', ext='', size_bytes=0, mtime_ms=0 WHERE path=?", (str(path),))
        row = await ingest.ingest_file(str(path), watch_id=watch_id)
        assert row and row["sha256"] and row["watch_id"] == watch_id
        assert row["error_code"] is row["error_msg"] is row["locked_at"] is None
        assert (row["filename"], row["ext"]) == (path.name, path.suffix[1:])
        assert (row["size_bytes"], row["mtime_ms"]) == (path.stat().st_size, int(path.stat().st_mtime * 1000))

    asyncio.run(scenario())


def test_touch_uses_frozen_page_count_for_rule_coverage(tmp_path: Path) -> None:
    """唯一文件重绑时以冻结分页后的页数为准，即使原始 PDF 只有一页。"""

    async def scenario() -> None:
        """模拟分页提交后第一页已有结果，全文规则应补齐其余三页。"""
        ingest = await _new_ingest(tmp_path)
        path = tmp_path / "poster.pdf"
        _write_pdf(path, 1)
        await ingest.config_svc.add_rule("all", "parsing_rule", str(path), tier="flash", page_range="all")
        assert await ingest.ensure_ingested(str(path))
        await ingest.db.execute("UPDATE docs SET page_count=4")
        await ingest.db.execute("UPDATE parses SET status='done'")
        _touch(path)
        await ingest.ensure_ingested(str(path))
        assert await ingest.db.fetchall("SELECT page_range, status FROM parses ORDER BY id") == [
            {"page_range": "1", "status": "done"},
            {"page_range": "2-4", "status": "pending"},
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize("readable", [False, True])
def test_touch_requires_readable_done_batch(tmp_path: Path, readable: bool) -> None:
    """配置缓存目录后，只有能读出实际页面的完成批次才算已覆盖。"""

    async def scenario() -> None:
        """用相同完成记录分别验证缺失缓存补排和有效缓存复用。"""
        ingest = await _new_ingest(tmp_path, data_dir=str(tmp_path))
        path = tmp_path / "paper.pdf"
        _write_pdf(path, 1)
        first = await ingest.ensure_ingested(str(path))
        assert first and first["sha256"]
        await ingest.db.execute("UPDATE parses SET status='done', done_at=123")
        if readable:
            batch = Path(parse_batch_json_path(str(tmp_path), first["sha256"], "flash", "1", 123))
            batch.parent.mkdir(parents=True)
            middle = MiddleJson(
                pages=[PageInfo(page_idx=0)],
                is_full_document=True,
                metadata={"file_suffix": "pdf", "producer": {"name": "mineru", "version": "test"}},
                extensions={"mineru": {"tier": "flash", "parse_mode": "txt"}},
            )
            write_parse_payload(batch, middle.to_dict())
        _touch(path)
        await ingest.ensure_ingested(str(path))
        pending = await ingest.db.fetchall("SELECT page_range FROM parses WHERE status='pending'")
        assert pending == ([] if readable else [{"page_range": "1"}])

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "data,expected,query",
    [
        ("合同 invoice".encode(), "合同 invoice", "invoice"),
        ("合同 invoice".encode("utf-8-sig"), "合同 invoice", "invoice"),
        ("合同 invoice".encode("utf-16"), "合同 invoice", "invoice"),
        (codecs.BOM_UTF16_BE + "合同 invoice".encode("utf-16-be"), "合同 invoice", "invoice"),
        ("合同 invoice".encode("utf-32"), "合同 invoice", "invoice"),
        (codecs.BOM_UTF32_BE + "合同 invoice".encode("utf-32-be"), "合同 invoice", "invoice"),
        ("季度采购合同 invoice".encode("gb18030"), "季度采购合同 invoice", "采购"),
        ("café résumé — naïve".encode("cp1252"), "café résumé — naïve", "résumé"),
        ("façade".encode("cp1252"), "façade", "façade"),
        ("季度采购合同。".encode()[:-1], "季度采购合同\ufffd", "采购"),
        ("Café résumé —".encode()[:-1], "Café résumé \ufffd", "résumé"),
        (("Café résumé " * 3).encode() + b"\xc3", "Café résumé " * 3 + "�", "résumé"),
        (b"invoice \xff\xff total", "invoice ÿÿ total", "total"),
        (b"invoice \x81 total", "invoice � total", "invoice"),
        (codecs.BOM_UTF8 + b"invoice \xff total", "invoice � total", "total"),
    ],
)
def test_text_ingest_decodes_before_indexing(tmp_path: Path, data: bytes, expected: str, query: str) -> None:
    """验证 BOM、旧编码评分、同分偏好和损坏字节降级后的实际全文检索。"""

    async def scenario() -> None:
        """对照原始解码内容，并确认 FTS 命中已绑定的文档。"""
        ingest = await _new_ingest(tmp_path)
        path = tmp_path / "note.txt"
        path.write_bytes(data)
        assert await read_text_file(str(path)) == expected
        row = await ingest.ensure_ingested(str(path))
        assert row and row["sha256"]
        assert [hit["sha256"] for hit in await ingest.fts.search(query)] == [row["sha256"]]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "error,code", [(PermissionError("locked"), "file_permission_denied"), (OSError("busy"), "stat_failed")]
)
def test_unreadable_file_retries_only_after_open_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: OSError, code: str
) -> None:
    """持续不可读时刷新不写库、不产生重试循环，恢复后后台恰好领取一次。"""

    async def scenario() -> None:
        """模拟后台读取失败和再次打开，使用真实队列领取并完成索引。"""
        ingest = await _new_ingest(tmp_path)
        pool = IngestWorkerPool(ingest, num_workers=1, lock_timeout_sec=60)
        path = tmp_path / "locked.txt"
        path.write_text("invoice", encoding="utf-8")
        await ingest.refresh_file(str(path))
        task = await pool._acquire_task()
        assert task
        await pool._handle_ingest_error(task, error)
        await ingest.db.execute("UPDATE files SET updated_at=1")
        before = await ingest.db.fetchone("SELECT * FROM files")
        assert before and before["error_code"] == code
        with monkeypatch.context() as patch:
            probe = Mock(side_effect=error)
            patch.setattr(ingest_svc, "open", probe, raising=False)
            for ensure_ingested in (False, True):
                result = await ingest.refresh_file(str(path), ensure_ingested=ensure_ingested)
                assert result.file and result.file.error_code == code
                assert await ingest.db.fetchone("SELECT * FROM files") == before
                assert await pool._acquire_task() is None
            assert probe.call_count == 2
        restored = await ingest.refresh_file(str(path))
        assert restored.file and restored.file.error_code is None and restored.file.error_msg is None
        retry = await pool._acquire_task()
        assert retry and retry["id"] == task["id"]
        row = await ingest.ingest_file(retry["path"], trigger="background")
        assert row and row["sha256"] and row["locked_at"] is None and row["error_code"] is None
        assert await pool._acquire_task() is None

    asyncio.run(scenario())


def test_ingestion_queues_native_document_without_constructing_parse_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """独立入库可保存 HTML 属性和文本索引，不需要构造解析执行服务。"""

    def forbidden_parse_service(*args: object, **kwargs: object) -> None:
        """任何隐式解析服务组装都使本用例失败。"""
        raise AssertionError("IngestService constructed a ParseService")

    monkeypatch.setattr(ParseQueueService, "__init__", forbidden_parse_service)
    monkeypatch.setattr(ParseExecutionService, "__init__", forbidden_parse_service)

    async def scenario() -> None:
        """真实 SQLite 和 FTS 覆盖文件刷新、纯文本索引以及初始原生任务登记。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        try:
            fts = FTSManager(db)
            ingest = IngestService(db, fts, ConfigService(db), health=ParseServerHealth())
            html = tmp_path / "source.html"
            html.write_text("<html><head><title>Independent ingest</title></head><body>Native source</body></html>")
            plain = tmp_path / "note.txt"
            plain.write_text("Independent indexed text", encoding="utf-8")
            document = await ingest.ensure_ingested(str(html))
            text = await ingest.ensure_ingested(str(plain))
            assert document is not None and text is not None
            row = await db.fetchone("SELECT title FROM docs WHERE sha256=?", (document["sha256"],))
            assert row["title"] == "Independent ingest"
            queue = await db.fetchall("SELECT sha256, tier, page_range, status FROM parses")
            assert queue == [{"sha256": document["sha256"], "tier": "flash", "page_range": "1", "status": "pending"}]
            indexed = await fts.search("Independent")
            assert {row["sha256"] for row in indexed} == {text["sha256"]}
        finally:
            await db.close()

    asyncio.run(scenario())


def test_initial_parse_failure_rolls_back_file_binding(tmp_path: Path) -> None:
    """初始任务写入失败时文件仍可重试，并发重试只创建一次解析任务。"""

    async def scenario() -> None:
        """用 SQLite 触发器仅阻止解析任务写入，检查真实事务回滚和恢复。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        ingest = IngestService(db, FTSManager(db), ConfigService(db), health=ParseServerHealth())
        path = tmp_path / "source.html"
        path.write_text("<html><body>Retry</body></html>", encoding="utf-8")
        await db.execute("CREATE TRIGGER fail_enqueue BEFORE INSERT ON parses BEGIN SELECT RAISE(ABORT, 'enqueue failed'); END")
        with pytest.raises(sqlite3.IntegrityError, match="enqueue failed"):
            await ingest.ensure_ingested(str(path))
        assert await db.fetchone("SELECT sha256 FROM files WHERE path=?", (str(path),)) == {"sha256": None}
        assert await db.fetchall("SELECT id FROM parses") == []

        await db.execute("DROP TRIGGER fail_enqueue")
        rows = await asyncio.gather(*(ingest.ensure_ingested(str(path)) for _ in range(3)))
        first = rows[0]
        assert first and first["sha256"]
        assert all(row and row["sha256"] == first["sha256"] for row in rows)
        assert await db.fetchall("SELECT sha256, status FROM parses") == [{"sha256": first["sha256"], "status": "pending"}]

    asyncio.run(scenario())


def test_by_path_http_reuses_ingested_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """绕过 SDK 直接查询时，不同写法的路径也应命中同一条文件记录和文档。"""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MINERU_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(doclib_app, "_create_background_task", lambda *args: None)
    source = tmp_path / "note.txt"
    source.write_text("same document", encoding="utf-8")
    cfg = PatchedConfig(doclib={"data_dir": str(tmp_path / "data"), "sqlite": {"path": str(tmp_path / "db.sqlite")}})
    with TestClient(doclib_app.create_app(authenticated_doclib_config(cfg)), headers=DOCLIB_AUTH_HEADERS) as client:
        for path in ("note.txt", "~/note.txt", str(tmp_path / "sub" / ".." / "note.txt"), str(source)):
            file_response = client.get("/api/v1/files/by-path", params={"path": path})
            doc_response = client.get("/api/v1/docs/by-path", params={"path": path})
            assert file_response.status_code == doc_response.status_code == 200
            file_info = file_response.json()["file"]
            assert file_info["path"] == str(source)
            assert file_info["sha256"] == doc_response.json()["sha256"]
        assert client.get("/api/v1/files").json()["total"] == 1

        source.unlink()
        for resource, code in (("files", "file_not_found"), ("docs", "doc_not_found")):
            missing = client.get(f"/api/v1/{resource}/by-path", params={"path": "note.txt"})
            assert missing.status_code == 404
            assert missing.json()["error"]["code"] == code


def test_doclib_instances_share_ingest_only_with_their_own_components(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """同一应用各入口共用入库服务，两个应用的数据库和入库状态保持隔离。"""
    monkeypatch.setenv("MINERU_HOME", str(tmp_path / "home"))

    def skip_background(*args: object, **kwargs: object) -> None:
        """保留真实生命周期组装，仅关闭周期后台调度以固定检查时序。"""

    monkeypatch.setattr(doclib_app, "_create_background_task", skip_background)
    configurations = [
        PatchedConfig(doclib={"data_dir": str(tmp_path / name), "sqlite": {"path": str(tmp_path / name / "db.sqlite")}})
        for name in ("first", "second")
    ]
    with TestClient(
        doclib_app.create_app(authenticated_doclib_config(configurations[0])), headers=DOCLIB_AUTH_HEADERS
    ) as first:
        with TestClient(
            doclib_app.create_app(authenticated_doclib_config(configurations[1])), headers=DOCLIB_AUTH_HEADERS
        ) as second:
            left, right = first.app.state.doclib_state, second.app.state.doclib_state
            for state in (left, right):
                assert state.ingest_svc is state.parse_queue_svc.ingest_svc
                assert state.parse_workers.queue_svc is state.parse_queue_svc
                assert state.parse_workers.execution_svc is state.parse_execution_svc
                assert state.parse_execution_svc.db is state.db
                assert state.parse_execution_svc.fts is state.fts
                assert state.ingest_svc is state.scan_svc.ingest_svc
                assert state.ingest_svc is state.watch.ingest_svc
                assert state.ingest_svc is state.ingest_workers.ingest_svc
                assert state.ingest_svc.db is state.db and state.ingest_svc.fts is state.fts
                assert state.ingest_svc.config_svc is state.config_svc
                assert state.ingest_svc.telemetry_svc is state.telemetry_svc
                assert state.ingest_svc.data_dir == state.parse_queue_svc.data_dir
            assert left.ingest_svc is not right.ingest_svc and left.db is not right.db
            source = tmp_path / "one.txt"
            source.write_text("Only the first application stores this text", encoding="utf-8")
            assert first.portal.call(left.ingest_svc.ensure_ingested, str(source)) is not None
            assert second.portal.call(right.db.fetchall, "SELECT * FROM files") == []
