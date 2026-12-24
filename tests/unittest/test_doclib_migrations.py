from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path

import pytest
from docvortex.options import LatexDelimitersConfig

from mineru.doclib.core import db as db_module
from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.core.fts import FTS_SEP, FTSManager, tokenize_for_index
from mineru.doclib.core.fts_content import _drain_tokenizer_v5, migrate_fts_contents
from mineru.doclib.server import _doc_info, _parse_info, _parsing_rule_info
from mineru.doclib.services.config_svc import ConfigService


def test_fresh_database_records_all_schema_migrations(tmp_path: Path) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))

        await db.initialize()

        rows = await db.fetchall("SELECT version FROM _migrations ORDER BY version")
        assert rows == [{"version": version} for version in range(1, 6)]
        definitions = await db.fetchall("SELECT sql FROM sqlite_master WHERE name IN ('fts_contents', 'fts_filenames')")
        assert len(definitions) == 2
        assert all("unicode61 remove_diacritics 2 categories 'L* N* Co Mn Mc'" in row["sql"] for row in definitions)
        await _start_v5(db, tmp_path)
        assert not await db.fetchall("SELECT name FROM sqlite_master WHERE name GLOB 'fts_*_migration_v5'")

    asyncio.run(_run())


def test_v2_migration_invalidates_legacy_cached_data_and_maps_user_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        monkeypatch.setattr(db_module, "SCHEMA_VERSION", 1)
        await db.initialize()

        now = 1
        legacy_sha = "a" * 64
        current_sha = "b" * 64
        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, meta_tier, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (legacy_sha, "aaaaaaa", 1, "xhigh", now, now),
        )
        await db.execute(
            "INSERT INTO docs (sha256, short_id, size_bytes, meta_tier, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (current_sha, "bbbbbbb", 1, "standard", now, now),
        )
        for tier, status in (("medium", "done"), ("high", "pending"), ("xhigh", "done"), ("unknown", "done")):
            await db.execute(
                "INSERT INTO parses (sha256, tier, page_range, status, privacy, created_at, updated_at) "
                "VALUES (?, ?, '1', ?, 'local', ?, ?)",
                (legacy_sha, tier, status, now, now),
            )
        await db.execute(
            "INSERT INTO parses (sha256, tier, page_range, status, privacy, created_at, updated_at) "
            "VALUES (?, 'standard', '1', 'done', 'local', ?, ?)",
            (current_sha, now, now),
        )
        for tier, sha256 in (("medium", legacy_sha), ("unknown", legacy_sha), ("standard", current_sha)):
            await db.execute(
                "INSERT INTO fts_contents (sha256, tier, text, title, author) VALUES (?, ?, 'text', '', '')",
                (sha256, tier),
            )
        for index, tier in enumerate(("medium", "high", "xhigh", "unknown", "standard"), start=1):
            await db.execute(
                "INSERT INTO parsing_rules (id, pattern, tier, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (index, f"*.{index}.pdf", tier, now, now),
            )
        await db.execute(
            "INSERT INTO config (key, value) VALUES ('parse_server.local.managed_tier', 'xhigh')"
        )

        monkeypatch.setattr(db_module, "SCHEMA_VERSION", 2)
        await db.initialize()

        assert await db.fetchall("SELECT tier FROM parses ORDER BY id") == [{"tier": "standard"}]
        assert await db.fetchall("SELECT tier FROM fts_contents ORDER BY rowid") == [{"tier": "standard"}]
        assert await db.fetchall("SELECT short_id, meta_tier FROM docs ORDER BY short_id") == [
            {"short_id": "aaaaaaa", "meta_tier": None},
            {"short_id": "bbbbbbb", "meta_tier": "standard"},
        ]
        assert await db.fetchall("SELECT id, tier FROM parsing_rules ORDER BY id") == [
            {"id": 1, "tier": "basic"},
            {"id": 2, "tier": "standard"},
            {"id": 3, "tier": "advanced"},
            {"id": 4, "tier": None},
            {"id": 5, "tier": "standard"},
        ]
        assert await db.fetchone("SELECT value FROM config WHERE key='parse_server.local.managed_tier'") is None
        assert await ConfigService(db).get("parse_server.local.managed_tier") == "standard"
        assert await db.fetchall("SELECT version FROM _migrations ORDER BY version") == [
            {"version": 1},
            {"version": 2},
        ]

        doc_rows = await db.fetchall("SELECT * FROM docs ORDER BY short_id")
        parse_rows = await db.fetchall(
            "SELECT p.*, d.short_id FROM parses p JOIN docs d ON d.sha256=p.sha256 ORDER BY p.id"
        )
        rule_rows = await db.fetchall("SELECT * FROM parsing_rules ORDER BY id")
        assert [_doc_info(row).meta_tier for row in doc_rows] == [None, "standard"]
        assert [_parse_info(row).tier for row in parse_rows] == ["standard"]
        assert [_parsing_rule_info(row).tier for row in rule_rows] == [
            "basic",
            "standard",
            "advanced",
            None,
            "standard",
        ]

        snapshot = {
            "parses": await db.fetchall("SELECT * FROM parses ORDER BY id"),
            "fts": await db.fetchall("SELECT * FROM fts_contents ORDER BY rowid"),
            "docs": await db.fetchall("SELECT * FROM docs ORDER BY short_id"),
            "rules": await db.fetchall("SELECT * FROM parsing_rules ORDER BY id"),
            "config": await db.fetchall("SELECT * FROM config ORDER BY key"),
        }
        await db.initialize()
        assert await db.fetchall("SELECT * FROM parses ORDER BY id") == snapshot["parses"]
        assert await db.fetchall("SELECT * FROM fts_contents ORDER BY rowid") == snapshot["fts"]
        assert await db.fetchall("SELECT * FROM docs ORDER BY short_id") == snapshot["docs"]
        assert await db.fetchall("SELECT * FROM parsing_rules ORDER BY id") == snapshot["rules"]
        assert await db.fetchall("SELECT * FROM config ORDER BY key") == snapshot["config"]

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("legacy_tier", "expected_override", "expected_tier"),
    (
        ("medium", "basic", "basic"),
        ("high", None, "standard"),
        ("xhigh", None, "standard"),
        ("unknown", None, "standard"),
    ),
)
def test_v2_migration_normalizes_managed_server_tier(
    legacy_tier: str,
    expected_override: str | None,
    expected_tier: str,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def _run() -> None:
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        monkeypatch.setattr(db_module, "SCHEMA_VERSION", 1)
        await db.initialize()
        await db.execute(
            "INSERT INTO config (key, value) VALUES ('parse_server.local.managed_tier', ?)",
            (legacy_tier,),
        )

        monkeypatch.setattr(db_module, "SCHEMA_VERSION", 2)
        await db.initialize()

        row = await db.fetchone("SELECT value FROM config WHERE key='parse_server.local.managed_tier'")
        assert (row["value"] if row else None) == expected_override
        assert await ConfigService(db).get("parse_server.local.managed_tier") == expected_tier

    asyncio.run(_run())


async def _legacy_fts_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int = 4) -> DatabaseManager:
    """使用旧版 unicode61 建库，避免新版初始定义掩盖换表遗漏。"""
    db = DatabaseManager(str(tmp_path / "doclib.db"))
    with monkeypatch.context() as patch:
        patch.setattr(db_module, "SCHEMA_VERSION", version)
        tokenizer = "unicode61 remove_diacritics 2 categories 'L* N* Co Mn Mc'"
        legacy_sql = [sql.replace(f'tokenize="{tokenizer}"', "tokenize='unicode61'") for sql in db_module._CREATE_TABLES_SQL]
        patch.setattr(db_module, "_CREATE_TABLES_SQL", legacy_sql)
        await db.initialize()
    return db


async def _start_v5(db: DatabaseManager, tmp_path: Path) -> None:
    """按应用启动顺序初始化架构并恢复未提交批次。"""
    await db.initialize()
    await migrate_fts_contents(db, FTSManager(db), data_dir=str(tmp_path), latex_delimiters=LatexDelimitersConfig())


@pytest.mark.parametrize("version", [3, 4])
def test_v5_retokenizes_stored_rows_without_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: int) -> None:
    """解析、直读和孤立索引都只需库内原文，重复启动不重写已迁移的行。"""

    async def run() -> None:
        """用错误的旧词界和缺失的源文件验证正文、元数据及文件名。"""
        db = await _legacy_fts_db(tmp_path, monkeypatch, version)
        for sha, tier, text in [("parsed", "basic", "отпуск"), ("text", None, "Nguyễn"), ("orphan", "flash", "계약서를")]:
            await db.execute(
                "INSERT INTO docs (sha256, short_id, size_bytes, first_seen_at, updated_at) VALUES (?, ?, 1, 1, 1)",
                (sha, sha),
            )
            await db.execute(
                "INSERT INTO fts_contents VALUES (?, ?, ?, ?, ?)",
                (sha, tier, FTS_SEP.join(text), "项目报告", "Nguyễn"),
            )
        await db.execute(
            "INSERT INTO parses (sha256,tier,page_range,status,done_at,created_at,updated_at) "
            "VALUES ('parsed','basic','1','done',1,1,1)"
        )
        filename = "Nguyễn データベース.pdf"
        await db.execute(
            "INSERT INTO files (id, path, filename, ext, size_bytes, mtime_ms, sha256, first_seen_at, updated_at) "
            "VALUES (1, ?, ?, 'pdf', 1, 1, 'parsed', 1, 1)",
            (str(tmp_path / filename), filename),
        )
        await db.execute("INSERT INTO fts_filenames VALUES (1, ?, 'pdf')", (FTS_SEP.join(filename),))

        await _start_v5(db, tmp_path)
        fts = FTSManager(db)
        contents = await db.fetchall("SELECT rowid, * FROM fts_contents ORDER BY sha256")
        filenames = await db.fetchall("SELECT rowid, * FROM fts_filenames")
        assert [(row["sha256"], row["tier"], row["text"]) for row in contents] == [
            ("orphan", "flash", tokenize_for_index("계약서를")),
            ("parsed", "basic", "отпуск"),
            ("text", None, "Nguyễn"),
        ]
        assert all(row["title"] == tokenize_for_index("项目报告") and row["author"] == "Nguyễn" for row in contents)
        assert [row["sha256"] for row in await fts.search("отпуск")] == ["parsed"]
        assert [row["sha256"] for row in await fts.search("계약")] == ["orphan"]
        assert len(await fts.search("Nguyen 项目")) == 3
        assert [row["file_id"] for row in await fts.search_filenames("Nguyen データ")] == [1]
        assert filenames == [{"rowid": 1, "file_id": 1, "filename": tokenize_for_index(filename), "ext": "pdf"}]
        assert not await db.fetchall("SELECT * FROM fts_rebuild_queue")
        assert not await db.fetchall("SELECT name FROM sqlite_master WHERE name GLOB 'fts_*_migration_v5'")
        await _start_v5(db, tmp_path)
        assert await db.fetchall("SELECT rowid, * FROM fts_contents ORDER BY sha256") == contents
        assert await db.fetchall("SELECT rowid, * FROM fts_filenames") == filenames

    asyncio.run(run())


def test_v5_schema_change_rolls_back_with_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """在登记版本时中断，确保换表及首次暂存表创建均可回滚。"""

    async def run() -> None:
        """直接检查旧表定义和内容，再解除故障并重试。"""
        db = await _legacy_fts_db(tmp_path, monkeypatch)
        await db.execute("INSERT INTO fts_contents (sha256, text) VALUES ('doc', 'old')")
        await db.execute(
            "CREATE TRIGGER fail_version BEFORE INSERT ON _migrations WHEN NEW.version=5 "
            "BEGIN SELECT RAISE(ABORT, 'interrupted'); END"
        )
        with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
            await db.initialize()
        assert await db.fetchone("SELECT text FROM fts_contents") == {"text": "old"}
        assert "remove_diacritics" not in (await db.fetchone("SELECT sql FROM sqlite_master WHERE name='fts_contents'"))["sql"]
        assert not await db.fetchall("SELECT name FROM sqlite_master WHERE name GLOB 'fts_*_migration_v5'")
        await db.execute("DROP TRIGGER fail_version")
        await _start_v5(db, tmp_path)
        assert await db.fetchone("SELECT text, title, author FROM fts_contents") == {"text": "old", "title": "", "author": ""}

    asyncio.run(run())


def test_v5_resume_both_batches_and_preserve_newer_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """分别中断正文和文件名的第二批，恢复后不重复、不漏行、不覆盖新值。"""

    async def run() -> None:
        """用暂存表删除触发器验证同一批的插入也随故障回滚。"""
        db = await _legacy_fts_db(tmp_path, monkeypatch)
        await db.execute_atomic(
            [("INSERT INTO fts_contents (sha256, text) VALUES (?, '계약서')", (f"{i:03}",)) for i in range(102)]
            + [("INSERT INTO fts_filenames VALUES (?, 'データ.pdf', 'pdf')", (i,)) for i in range(502)]
        )
        await db.initialize()
        for table, key, last in [("fts_contents", "sha256", 101), ("fts_filenames", "file_id", 501)]:
            await db.execute(
                f"CREATE TRIGGER fail_batch BEFORE DELETE ON {table}_migration_v5 WHEN OLD.{key}='{last}' "
                "BEGIN SELECT RAISE(ABORT, 'interrupted'); END"
            )
            with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
                await _start_v5(db, tmp_path)
            assert await db.fetchone(f"SELECT count(*) AS n FROM {table}") == {"n": last - 1}
            assert await db.fetchone(f"SELECT count(*) AS n FROM {table}_migration_v5") == {"n": 2}
            await db.execute("DROP TRIGGER fail_batch")
            if table == "fts_contents":
                await FTSManager(db).replace(sha256="101", tier="flash", text="new", title="", author="")
            else:
                await FTSManager(db).upsert_filename(501, "new.txt", "txt")

        db = DatabaseManager(db.db_path)
        await _start_v5(db, tmp_path)
        assert await db.fetchall("SELECT sha256, text FROM fts_contents ORDER BY sha256") == [
            {"sha256": f"{i:03}", "text": tokenize_for_index("계약서") if i < 101 else "new"} for i in range(102)
        ]
        assert await db.fetchall("SELECT file_id, filename FROM fts_filenames ORDER BY file_id") == [
            {"file_id": i, "filename": tokenize_for_index("データ.pdf") if i < 501 else "new.txt"} for i in range(502)
        ]
        assert not await db.fetchall("SELECT name FROM sqlite_master WHERE name GLOB 'fts_*_migration_v5'")

    asyncio.run(run())


def test_v5_skips_invalid_identifiers_and_keeps_best_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """旧索引的空标识不应阻塞升级或生成虚假文件，同档和同名记录以最新行为准。"""

    async def run() -> None:
        """将低档行放在高档行之后，验证迁移结果不依赖扫描顺序。"""
        db = await _legacy_fts_db(tmp_path, monkeypatch)
        await db.execute(
            "INSERT INTO fts_contents (sha256, tier, text) VALUES "
            "(NULL, 'advanced', 'missing'), ('', 'advanced', 'empty'), "
            "('doc', 'advanced', 'old'), ('doc', 'advanced', 'best'), ('doc', 'flash', 'last'), "
            "('other', 'flash', 'known'), ('other', NULL, 'unknown')"
        )
        await db.execute(
            "INSERT INTO fts_filenames VALUES "
            "(7, 'old', 'txt'), (7, 'latest', 'pdf'), (NULL, 'missing', 'pdf'), ('', 'empty', 'pdf'), ('bad', 'text', 'pdf')"
        )
        await _start_v5(db, tmp_path)
        assert await db.fetchall("SELECT sha256, tier, text FROM fts_contents ORDER BY sha256") == [
            {"sha256": "doc", "tier": "advanced", "text": "best"},
            {"sha256": "other", "tier": "flash", "text": "known"},
        ]
        assert await db.fetchall("SELECT * FROM fts_filenames") == [{"file_id": 7, "filename": "latest", "ext": "pdf"}]

    asyncio.run(run())


def test_v5_concurrent_drains_preserve_newer_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """两个独立数据库管理器同时恢复多批暂存数据，不能重复插入、丢行或覆盖新值。"""

    async def run() -> None:
        """绕开进程内共用写锁，检查真实数据库的事务隔离、原始元数据和清表结果。"""
        db = await _legacy_fts_db(tmp_path, monkeypatch)
        raw = f"one{FTS_SEP}two"
        await db.execute_atomic(
            [("INSERT INTO fts_contents VALUES (?, 'basic', ?, ?, ?)", (f"{i:03}", raw, raw, raw)) for i in range(205)]
            + [("INSERT INTO fts_filenames VALUES (?, ?, 'pdf')", (i, raw)) for i in range(505)]
        )
        await db.initialize()
        fts = FTSManager(db)
        await fts.replace(sha256="204", tier="advanced", text="new", title="", author="")
        await fts.upsert_filename(504, "new", "txt")
        # 首批提交时再发布一条后续批次的正文，验证首次读取键集合之后出现的新值也能保留。
        await db.execute(
            "CREATE TRIGGER publish_later AFTER DELETE ON fts_contents_migration_v5 WHEN OLD.sha256='000' "
            "BEGIN INSERT INTO fts_contents VALUES ('203', 'advanced', 'new', '', ''); END"
        )
        other = DatabaseManager(db.db_path)
        await asyncio.gather(_drain_tokenizer_v5(db, fts), _drain_tokenizer_v5(other, FTSManager(other)))
        assert await db.fetchall("SELECT sha256, text FROM fts_contents ORDER BY sha256") == [
            {"sha256": f"{i:03}", "text": "onetwo" if i < 203 else "new"} for i in range(205)
        ]
        assert await db.fetchone("SELECT title, author FROM fts_contents WHERE sha256='000'") == {"title": raw, "author": raw}
        assert await db.fetchall("SELECT file_id, filename FROM fts_filenames ORDER BY file_id") == [
            {"file_id": i, "filename": "onetwo" if i < 504 else "new"} for i in range(505)
        ]
        assert not await db.fetchall("SELECT name FROM sqlite_master WHERE name GLOB 'fts_*_migration_v5'")

    asyncio.run(run())
