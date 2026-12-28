"""验证用户解析过的图片被删除或移走后，文档库会更新其状态。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from PIL import Image

from mineru.doclib.background.watch import WatchLoop
from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.core.fts import FTSManager
from mineru.doclib.parse_server_state import ParseServerHealth
from mineru.doclib.services.config_svc import ConfigService
from mineru.doclib.services.ingest_svc import IngestService
from mineru.doclib.services.scan_svc import ScanService


def _run_with_image(tmp_path: Path, scenario: Callable[..., Awaitable[None]]) -> None:
    """登记一张用户主动解析过的图片，再执行具体场景。"""

    async def run() -> None:
        """使用真实 SQLite 和入库服务，不启动后台任务。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        try:
            config = ConfigService(db)
            ingest = IngestService(db, FTSManager(db), config, health=ParseServerHealth())
            image = tmp_path / "docs" / "receipt.png"
            image.parent.mkdir()
            Image.new("RGB", (20, 20), "white").save(image)
            row = await ingest.ensure_ingested(str(image), allow_images=True)
            assert row is not None and row["status"] == "active" and row["sha256"]
            await scenario(db, config, ingest, image)
        finally:
            await db.close()

    asyncio.run(run())


async def _status(db: DatabaseManager, path: Path) -> str:
    """读取文件记录的当前状态。"""
    row = await db.fetchone("SELECT status FROM files WHERE path=?", (str(path),))
    assert row is not None
    return row["status"]


@pytest.mark.parametrize("target", ["file", "folder"])
def test_scan_marks_deleted_image(tmp_path: Path, target: str) -> None:
    """扫描图片路径或其所在目录时，都能发现图片已不存在。"""

    async def scenario(db: DatabaseManager, config: ConfigService, ingest: IngestService, image: Path) -> None:
        """删除前扫描保持原状态，删除后扫描标记为已删除。"""
        scans = ScanService(db, config, ingest, scan_lock_timeout_sec=1800)
        for expected in ("active", "deleted"):
            await scans.create_scan(str(image if target == "file" else image.parent))
            task = await scans.acquire_task()
            assert task is not None and await scans.process_scan(task)
            assert await _status(db, image) == expected
            image.unlink(missing_ok=True)

    _run_with_image(tmp_path, scenario)


def test_watch_event_marks_deleted_image_without_discovering_new_images(tmp_path: Path) -> None:
    """目录监控只更新已登记图片的删除状态，不自动登记新图片。"""

    async def scenario(db: DatabaseManager, config: ConfigService, ingest: IngestService, image: Path) -> None:
        """依次处理新图片、已登记图片的删除和重新出现。"""
        root = image.parent
        watch_id = (await config.add_watch(str(root)))["id"]
        loop = WatchLoop(db=db, config_svc=config, ingest_svc=ingest, scan_interval_sec=300)
        content = image.read_bytes()
        other = root / "other.png"
        other.write_bytes(content)
        await loop._handle_event(str(other), watch_id, watch_root=str(root))
        other.unlink()
        await loop._handle_event(str(other), watch_id, watch_root=str(root))
        assert await db.fetchone("SELECT 1 FROM files WHERE path=?", (str(other),)) is None

        image.unlink()
        await loop._handle_event(str(image), watch_id, watch_root=str(root))
        assert await _status(db, image) == "deleted"

        image.write_bytes(content)
        await loop._handle_event(str(image), watch_id, watch_root=str(root))
        assert await _status(db, image) == "deleted"
        row = await ingest.ensure_ingested(str(image), allow_images=True)
        assert row is not None and row["status"] == "active"

    _run_with_image(tmp_path, scenario)
