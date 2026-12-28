"""验证遗忘路径时只删除目标范围内的文件记录和文件名索引。"""

from __future__ import annotations

import asyncio
import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.services.cleanup_svc import CleanupService

_VARIABLE_LIMIT = 20


def test_forget_directory_with_more_files_than_sqlite_variables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """文件数超过 SQLite 变量上限的目录仍可遗忘，且不影响名称相近的目录。"""
    connect = sqlite3.connect

    def limited_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        """调低单条语句的变量上限，用少量文件重现大目录的情况。"""
        connection = connect(*args, **kwargs)
        connection.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, _VARIABLE_LIMIT)
        return connection

    monkeypatch.setattr(sqlite3, "connect", limited_connect)

    async def run() -> None:
        """登记大目录、其子目录和相邻目录后，通过真实服务执行遗忘。"""
        db = DatabaseManager(str(tmp_path / "db" / "doclib.db"))
        await db.initialize()
        folder = str(tmp_path / "papers")
        kept = str(tmp_path / "papers-kept" / "kept.pdf")
        paths = [os.path.join(folder, f"{index}.pdf") for index in range(_VARIABLE_LIMIT)]
        paths += [os.path.join(folder, "sub", "nested.pdf"), kept]
        for path in paths:
            file_id = await db.execute_insert(
                "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, first_seen_at, updated_at) "
                "VALUES (?, ?, 'pdf', 1, 1, 1, 1)",
                (path, os.path.basename(path)),
            )
            await db.execute(
                "INSERT INTO fts_filenames (file_id, filename, ext) VALUES (?, ?, 'pdf')", (file_id, os.path.basename(path))
            )

        result = await CleanupService(db, str(tmp_path)).forget_path(folder, dry_run=False)

        assert result["matched_as"] == "directory"
        assert result["forgotten_files"] == _VARIABLE_LIMIT + 1
        assert [row["path"] for row in await db.fetchall("SELECT path FROM files")] == [kept]
        assert [row["filename"] for row in await db.fetchall("SELECT filename FROM fts_filenames")] == ["kept.pdf"]

    asyncio.run(run())
