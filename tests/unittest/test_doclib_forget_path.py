"""验证大目录遗忘时的路径边界、事务和实际删除计数。"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.services.cleanup_svc import CleanupService


async def _track(db: DatabaseManager, path: Path) -> None:
    """写入文件及其对应的真实 FTS 文件名记录。"""
    file_id = await db.execute_insert(
        "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, first_seen_at, updated_at) "
        "VALUES (?, ?, 'pdf', 1, 1, 1, 1)",
        (str(path), path.name),
    )
    await db.execute("INSERT INTO fts_filenames (file_id, filename, ext) VALUES (?, ?, 'pdf')", (file_id, path.name))


def test_forget_directory_with_low_variable_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """目录和子目录共用三个绑定参数，实际删除数包含预查后新增的文件。"""
    connect = sqlite3.connect

    def limited_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        """在 SQLite 所属线程内压低每条语句的参数上限。"""
        conn = connect(*args, **kwargs)
        conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 8)
        return conn

    async def scenario() -> None:
        """用真实目录前缀、低参数上限及预查时序验证遗忘结果。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        cleanup = CleanupService(db, str(tmp_path))
        root = tmp_path / "papers"
        sibling = tmp_path / "papers-kept" / "keep.pdf"
        paths = [root / f"{i}.pdf" for i in range(20)] + [root / "sub" / "nested.pdf"]
        for path in [*paths, sibling]:
            await _track(db, path)
        monkeypatch.setattr(sqlite3, "connect", limited_connect)
        preview = await cleanup.forget_path(str(root))
        assert preview["matched_as"] == "directory" and preview["forgotten_files"] == len(paths)
        original = cleanup._forget_file_ids

        async def insert_after_preview(path: str) -> list[int]:
            """模拟预查与写事务之间又有一个文件被登记。"""
            ids = await original(path)
            await _track(db, root / "new.pdf")
            return ids

        monkeypatch.setattr(cleanup, "_forget_file_ids", insert_after_preview)
        result = await cleanup.forget_path(str(root), dry_run=False)
        assert result["forgotten_files"] == len(paths) + 1
        assert await db.fetchall("SELECT path FROM files") == [{"path": str(sibling)}]
        assert await db.fetchall("SELECT file_id, filename FROM fts_filenames") == await db.fetchall(
            "SELECT id AS file_id, filename FROM files"
        )

    asyncio.run(scenario())


def test_forget_rolls_back_filename_index(tmp_path: Path) -> None:
    """文件删除失败时，先前删除的文件名索引也必须回滚。"""

    async def scenario() -> None:
        """通过真实触发器使第二条删除语句失败。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        path = tmp_path / "paper.pdf"
        await _track(db, path)
        await db.execute("CREATE TRIGGER stop BEFORE DELETE ON files BEGIN SELECT RAISE(ABORT, 'stop'); END")
        with pytest.raises(sqlite3.IntegrityError, match="stop"):
            await CleanupService(db, str(tmp_path)).forget_path(str(path), dry_run=False)
        assert await db.fetchall("SELECT path FROM files") == [{"path": str(path)}]
        assert await db.fetchall("SELECT filename FROM fts_filenames") == [{"filename": path.name}]

    asyncio.run(scenario())
