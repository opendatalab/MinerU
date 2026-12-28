"""Regression tests for CleanupService: forget_path with large folders."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

from mineru.config import SQLiteConfig
from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.services.cleanup_svc import CleanupService


def test_forget_path_deletes_folder_over_sqlite_variable_limit(tmp_path: Path) -> None:
    """forget_path must remove folders holding more files than SQLite allows
    as variables in one statement (32766 in a standard build).

    Before the fix, the delete built one IN (?,?,...) placeholder per file id
    and raised OperationalError: too many SQL variables. The fix chunks the
    delete so no statement binds more than FORGET_DELETE_CHUNK variables.
    """

    async def _run() -> None:
        db_path = str(tmp_path / "doclib.db")
        db = DatabaseManager(db_path, SQLiteConfig(lock_retry_attempts=0))
        await db.initialize()

        service = CleanupService(db, str(tmp_path / "data"))

        folder = str(tmp_path / "watch" / "folder")

        # More than SQLite's 32766 variable limit.
        file_count = 33_000
        for i in range(file_count):
            path = f"{folder}{os.sep}file_{i:06d}.pdf"
            await db.execute_insert(
                "INSERT INTO files(path, filename, ext, size_bytes, mtime_ms, "
                "first_seen_at, updated_at) VALUES (?, ?, 'pdf', 1000, 1, 1, 1)",
                (path, f"file_{i:06d}.pdf"),
            )

        before = await db.fetchone(
            "SELECT COUNT(*) as cnt FROM files WHERE path LIKE ?",
            (f"{folder}{os.sep}%",),
        )
        assert before["cnt"] == file_count

        result = await service.forget_path(folder, dry_run=False)

        assert result["forgotten_files"] == file_count
        assert result["dry_run"] is False

        after = await db.fetchone(
            "SELECT COUNT(*) as cnt FROM files WHERE path LIKE ?",
            (f"{folder}{os.sep}%",),
        )
        assert after["cnt"] == 0

    asyncio.run(_run())


def test_forget_path_still_works_for_small_folder(tmp_path: Path) -> None:
    """forget_path keeps working for folders below the variable limit."""

    async def _run() -> None:
        db_path = str(tmp_path / "doclib.db")
        db = DatabaseManager(db_path, SQLiteConfig(lock_retry_attempts=0))
        await db.initialize()

        service = CleanupService(db, str(tmp_path / "data"))

        folder = str(tmp_path / "watch" / "small_folder")

        file_count = 50
        for i in range(file_count):
            path = f"{folder}{os.sep}file_{i:06d}.pdf"
            await db.execute_insert(
                "INSERT INTO files(path, filename, ext, size_bytes, mtime_ms, "
                "first_seen_at, updated_at) VALUES (?, ?, 'pdf', 1000, 1, 1, 1)",
                (path, f"file_{i:06d}.pdf"),
            )

        result = await service.forget_path(folder, dry_run=False)

        assert result["forgotten_files"] == file_count

        after = await db.fetchone(
            "SELECT COUNT(*) as cnt FROM files WHERE path LIKE ?",
            (f"{folder}{os.sep}%",),
        )
        assert after["cnt"] == 0

    asyncio.run(_run())
