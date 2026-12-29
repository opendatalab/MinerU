"""覆盖原生文档按需升级、发现、导航和正文索引发布。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from doclib_test_utils import create_content_read_service, create_parse_services

from mineru.doclib.background.watch import WatchLoop
from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.core.fts import FTSManager
from mineru.doclib.core.middle_json import read_cached_middle_json
from mineru.doclib.core.parse_artifacts import parse_artifact_directory
from mineru.doclib.services.config_svc import ConfigService
from mineru.doclib.services.scan_svc import ScanService
from mineru.errors import InvalidRequestError

_SAMPLES = Path(__file__).parents[1] / "fixtures/native_documents"


@pytest.mark.parametrize("ext", ["tex", "latex", "doc", "docx", "wps", "key", "numbers", "pages"])
def test_doclib_native_upgrade_and_read(tmp_path: Path, ext: str) -> None:
    """旧 TeX 直接索引下次解析时升级，旧 Word 缓存仅主动重解析后更新，iWork 记录实际页数。"""

    async def scenario() -> None:
        """用真实数据库和解析器验证入队、缓存、读取、搜索及失效。"""
        db = DatabaseManager(str(tmp_path / "library.db"))
        await db.initialize()
        try:
            fts = FTSManager(db)
            config = ConfigService(db)
            services = create_parse_services(db, fts, config, str(tmp_path), parse_lock_timeout_sec=60)
            source = tmp_path / f"sample.{ext}"
            word = ext in {"doc", "docx", "wps"}
            tex = ext in {"tex", "latex"}
            if tex:
                source.write_text(r"\section{Introduction}Nebula $x^2$", encoding="utf-8")
            else:
                stem = "review" if word else "sample"
                fixture_ext = "doc" if ext == "wps" else ext
                source.write_bytes((_SAMPLES / f"{stem}.{fixture_ext}").read_bytes())
            row = await services.ingest.ensure_ingested(str(source))
            assert row and row["sha256"]
            sha = row["sha256"]
            assert await db.fetchall("SELECT tier,privacy FROM parses") == [{"tier": "flash", "privacy": "local"}]
            if tex:
                # 还原旧版本已经入库但没有任何解析批次的状态。
                await db.execute("DELETE FROM parses")
                await db.execute("UPDATE docs SET page_count=NULL")
                await fts.replace(sha256=sha, tier=None, text="oldsource", title="", author="")
                assert (await services.ingest.refresh_file(str(source))).status == "known"
                assert await fts.search("oldsource")
            request = await services.queue.request_parse(str(source))
            assert request.tier == "flash"
            task = await services.queue.acquire_task()
            assert task and await services.execution.process_doc(task)
            if word:
                await fts.replace(sha256=sha, tier="flash", text="oldword", title="", author="")
                assert (await services.queue.request_parse(str(source))).cache_hit
                assert await fts.search("oldword")
                await services.queue.request_parse(str(source), force=True)
                task = await services.queue.acquire_task()
                assert task and await services.execution.process_doc(task)
                assert not await fts.search("oldword")
            assert not await fts.search("oldsource")
            assert await db.fetchall("SELECT tier FROM fts_contents") == [{"tier": "flash"}]
            assert await db.fetchone("SELECT file_type, page_count FROM docs") == {
                "file_type": "tex" if tex else ext,
                "page_count": 2 if ext == "key" else 1,
            }
            reader = create_content_read_service(db, data_dir=str(tmp_path))
            doc = await reader.read_locator(f"doc:{request.short_id}/tier:flash")
            needle = {"key": "演讲者备注", "pages": "emoji", "numbers": "Zürich"}.get(ext, "Nebula" if tex else "请确认")
            assert needle in doc.content and await fts.search(needle)
            assert (await services.queue.request_parse(str(source))).cache_hit
            if ext == "wps":
                # 同一内容的 DOC 与 WPS 命中同一缓存，不能共享文件名后缀。
                other = tmp_path / "alias.DOC"
                other.write_bytes(source.read_bytes())
                await services.ingest.ensure_ingested(str(other))
                assert (await services.queue.request_parse(str(other))).cache_hit
                directory = Path(parse_artifact_directory(str(tmp_path), sha, "flash"))
                batch = next(directory.glob("*.json"))
                assert "source_file_suffix" not in json.loads(batch.read_text(encoding="utf-8"))["extensions"]
                for path, suffix in ((source, "wps"), (other, "doc"), (None, None)):
                    cached = read_cached_middle_json(batch, source_path=path)
                    assert cached.metadata.file_suffix == "doc"
                    assert cached.extensions.get("source_file_suffix") == suffix
            for options, code in [
                ({"tier": "standard"}, "tier_unsupported_for_file_type"),
                ({"remote": True}, "remote_unsupported_for_file_type"),
                ({"page_range": "1"}, "page_range_invalid"),
            ]:
                with pytest.raises(InvalidRequestError) as exc:
                    await services.queue.request_parse(str(source), **options)
                assert exc.value.code == code
            assert await services.queue.invalidate(sha) >= 1
            assert not await fts.search(needle)
        finally:
            await db.close()

    asyncio.run(scenario())


def test_word_index_is_atomic_and_preserves_higher_tier(tmp_path: Path) -> None:
    """注入索引写入失败，确认旧正文仍可搜，更高档位的索引不会被 Flash 覆盖。"""

    async def scenario() -> None:
        """用 SQLite 触发器中断批次发布，随后恢复正常重解析。"""
        db = DatabaseManager(str(tmp_path / "library.db"))
        await db.initialize()
        try:
            fts = FTSManager(db)
            services = create_parse_services(db, fts, ConfigService(db), str(tmp_path), parse_lock_timeout_sec=60)
            path = str(_SAMPLES / "review.docx")
            request = await services.queue.request_parse(path)
            await fts.replace(sha256=request.sha256, tier="flash", text="previous", title="", author="")
            await db.execute(
                "CREATE TRIGGER fail_publish BEFORE UPDATE OF status ON parses WHEN NEW.status='done' "
                "BEGIN SELECT RAISE(ABORT, 'publication failed'); END"
            )
            task = await services.queue.acquire_task()
            assert task and not await services.execution.process_doc(task)
            assert await fts.search("previous")
            await db.execute("DROP TRIGGER fail_publish")
            await fts.replace(sha256=request.sha256, tier="standard", text="protected", title="", author="")
            await services.queue.request_parse(path, force=True)
            task = await services.queue.acquire_task()
            assert task and await services.execution.process_doc(task)
            assert await fts.search("protected")
        finally:
            await db.close()

    asyncio.run(scenario())


def test_iwork_scan_and_watch_skip_packages_and_keys(tmp_path: Path) -> None:
    """整目录扫描和增量事件只接收可用的 Keynote，不进入目录包或登记密钥文件。"""

    async def scenario() -> None:
        """先扫描再重放移动目录和内部文件变更事件。"""
        db = DatabaseManager(str(tmp_path / "library.db"))
        await db.initialize()
        try:
            config = ConfigService(db)
            services = create_parse_services(db, FTSManager(db), config, str(tmp_path), parse_lock_timeout_sec=60)
            root = tmp_path / "docs"
            package = root / "book.pages"
            package.mkdir(parents=True)
            inner = package / "preview.pdf"
            inner.write_bytes(b"unused")
            key = root / "private.key"
            key.write_text("-----BEGIN PRIVATE KEY-----")
            (root / "slides.key").write_bytes((_SAMPLES / "sample.key").read_bytes())
            scan = ScanService(db, config, services.ingest, scan_lock_timeout_sec=60)
            await scan.create_scan(str(root))
            task = await scan.acquire_task()
            assert task and await scan.process_scan(task)
            watcher = WatchLoop(db, config, services.ingest, scan_interval_sec=60)
            watch = await config.add_watch(str(root))
            for path in (inner, key):
                await watcher._handle_event(str(path), watch["id"], watch_root=str(root))
            assert await watcher._files_in_directory(str(package), watch_root=str(root)) == []
            assert await db.fetchall("SELECT filename FROM files") == [{"filename": "slides.key"}]
            with pytest.raises(InvalidRequestError):
                await config.add_watch(str(package))

            # 模拟旧版已登记的包内文件。补扫不能清空旧哈希，重新触发后台入库。
            old = await services.ingest.ensure_ingested(str(inner), watch_id=watch["id"])
            assert old and old["sha256"]
            inner.write_bytes(b"changed preview")
            await scan.create_scan(str(root))
            task = await scan.acquire_task()
            assert task and await scan.process_scan(task)
            await watcher._initial_scan(str(root), watch["id"])
            current = await db.fetchone("SELECT sha256 FROM files WHERE id=?", (old["id"],))
            assert current == {"sha256": old["sha256"]}

            # 点名文件的 scan 仍按普通队列刷新，不受目录发现过滤影响。
            await scan.create_scan(str(inner))
            task = await scan.acquire_task()
            assert task and await scan.process_scan(task)
            assert await db.fetchone("SELECT sha256 FROM files WHERE id=?", (old["id"],)) == {"sha256": None}
        finally:
            await db.close()

    asyncio.run(scenario())


def test_tex_parse_failure_preserves_text_index(tmp_path: Path) -> None:
    """旧版能按纯文本索引的非 UTF-8 源码解析失败后保留索引和明确输入错误。"""

    async def scenario() -> None:
        """在真实队列执行失败的 TeX 解析，核对错误与旧 FTS 正文。"""
        db = DatabaseManager(str(tmp_path / "library.db"))
        await db.initialize()
        try:
            fts = FTSManager(db)
            services = create_parse_services(db, fts, ConfigService(db), str(tmp_path), parse_lock_timeout_sec=60)
            source = tmp_path / "old.tex"
            source.write_bytes(b"oldsource\xff")
            request = await services.queue.request_parse(str(source))
            await fts.replace(sha256=request.sha256, tier=None, text="oldsource", title="", author="")
            task = await services.queue.acquire_task()
            assert task and not await services.execution.process_doc(task)
            assert await db.fetchone("SELECT status,error_code FROM parses") == {
                "status": "failed",
                "error_code": "file_corrupted",
            }
            assert await fts.search("oldsource")
        finally:
            await db.close()

    asyncio.run(scenario())
