"""验证独立入库服务和宿主实例中的共享依赖，不执行后台解析模型。"""

from __future__ import annotations

from doclib_test_utils import DOCLIB_AUTH_HEADERS, authenticated_doclib_config

from mineru.doclib.parse_server_state import ParseServerHealth

from mineru.doclib.services.parse_queue_svc import ParseQueueService
from mineru.doclib.services.parse_execution_svc import ParseExecutionService

import asyncio
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from mineru.config import PatchedConfig
from mineru.doclib import app as doclib_app
from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.core.fts import FTSManager
from mineru.doclib.services.config_svc import ConfigService
from mineru.doclib.services.ingest_svc import IngestService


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


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "gb18030"])
def test_plain_text_is_searchable_in_common_encodings(tmp_path: Path, encoding: str) -> None:
    """常见中文文本编码入库后，中英文内容均可检索。"""

    async def scenario() -> None:
        """使用真实文件和全文索引查询。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        fts = FTSManager(db)
        ingest = IngestService(db, fts, ConfigService(db), health=ParseServerHealth())
        path = tmp_path / "note.txt"
        path.write_bytes("季度采购合同 invoice".encode(encoding))
        row = await ingest.ensure_ingested(str(path))
        assert row is not None
        for query in ("合同", "invoice"):
            assert [match["sha256"] for match in await fts.search(query)] == [row["sha256"]]

    asyncio.run(scenario())


def test_undecodable_plain_text_keeps_readable_words(tmp_path: Path) -> None:
    """无法严格解码的文本仍入库，有效的单词保持可检索。"""

    async def scenario() -> None:
        """混入在 UTF-8 和 GB18030 中均无效的字节。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        fts = FTSManager(db)
        ingest = IngestService(db, fts, ConfigService(db), health=ParseServerHealth())
        path = tmp_path / "note.txt"
        path.write_bytes(b"invoice \xff\xff total")
        row = await ingest.ensure_ingested(str(path))
        assert row is not None and row["error_code"] is None
        assert [match["sha256"] for match in await fts.search("invoice total")] == [row["sha256"]]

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
            assert left.ingest_svc is not right.ingest_svc and left.db is not right.db
            source = tmp_path / "one.txt"
            source.write_text("Only the first application stores this text", encoding="utf-8")
            assert first.portal.call(left.ingest_svc.ensure_ingested, str(source)) is not None
            assert second.portal.call(right.db.fetchall, "SELECT * FROM files") == []
