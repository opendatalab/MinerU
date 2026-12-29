"""扫描和监控可识别已入库图片的删除，但不自动发现图片。"""

import asyncio
import os
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from mineru.doclib.background.device_monitor import DeviceMonitor
from mineru.doclib.background.watch import WatchLoop
from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.core.fts import FTSManager
from mineru.doclib.parse_server_state import ParseServerHealth
from mineru.doclib.services.config_svc import ConfigService
from mineru.doclib.services.ingest_svc import IngestService
from mineru.doclib.services.scan_svc import ScanService


@pytest.mark.parametrize("mode", ["file", "directory", "watch", "symlink"])
def test_deleted_tracked_image_requires_explicit_restore(tmp_path: Path, mode: str) -> None:
    """验证单文件、目录、监控与断链路径均只更新已跟踪的活动图片。"""

    async def scenario() -> None:
        """从显式图片入库到删除、重新出现和手动恢复均使用同一条文件记录。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        config = ConfigService(db)
        ingest = IngestService(db, FTSManager(db), config, health=ParseServerHealth())
        scan = ScanService(db, config, ingest, scan_lock_timeout_sec=60)
        watch = WatchLoop(db, config, ingest, scan_interval_sec=60)
        root = tmp_path / "images"
        root.mkdir()
        watch_id = (await config.add_watch(str(root)))["id"]
        path = root / "scan.tif"
        target = tmp_path / "source.tif" if mode == "symlink" else path
        Image.new("RGB", (8, 8), "white").save(target)
        if mode == "symlink":
            try:
                path.symlink_to(target)
            except OSError as exc:
                pytest.skip(f"无法创建符号链接：{exc}")

        async def refresh() -> None:
            """按实际入口分发文件事件或执行一次手动扫描。"""
            if mode == "watch":
                await watch._handle_event(str(path), watch_id, watch_root=str(root))
                return
            await scan.create_scan(str(root if mode == "directory" else path))
            task = await scan.acquire_task()
            assert task and await scan.process_scan(task)

        await refresh()
        assert not await db.fetchall("SELECT id FROM files")
        if mode == "watch":
            await watch._handle_event(str(root / "unknown.png"), watch_id, watch_root=str(root))
            assert not await db.fetchall("SELECT id FROM files")
        tracked = await ingest.ensure_ingested(str(path), allow_images=True)
        assert tracked and tracked["sha256"]
        target.unlink()
        await refresh()
        row = await db.fetchone("SELECT status, deleted_at FROM files WHERE id=?", (tracked["id"],))
        assert row and row["status"] == "deleted" and row["deleted_at"] is not None
        Image.new("RGB", (8, 8), "white").save(target)
        await refresh()
        assert await db.fetchone("SELECT status, deleted_at FROM files WHERE id=?", (tracked["id"],)) == row
        restored = await ingest.ensure_ingested(str(path), allow_images=True)
        assert restored and restored["id"] == tracked["id"] and restored["status"] == "active"

    asyncio.run(scenario())


def test_image_stat_permission_error_keeps_tracked_file_active(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """权限错误不能触发图片删除事件，也不能清除已跟踪的哈希。"""

    async def scenario() -> None:
        """分别经过监控和直接刷新入口，确认两者都保留原记录。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        config = ConfigService(db)
        ingest = IngestService(db, FTSManager(db), config, health=ParseServerHealth())
        watch = WatchLoop(db, config, ingest, scan_interval_sec=60)
        path = tmp_path / "private.png"
        Image.new("RGB", (8, 8), "white").save(path)
        tracked = await ingest.ensure_ingested(str(path), allow_images=True)
        assert tracked and tracked["sha256"]
        watch_id = (await config.add_watch(str(tmp_path)))["id"]
        refresh = AsyncMock(wraps=ingest.refresh_file)
        monkeypatch.setattr(ingest, "refresh_file", refresh)
        original_stat = os.stat

        def denied_stat(target: str, *args: object, **kwargs: object) -> os.stat_result:
            """仅模拟目标图片无权访问，其他路径照常读取。"""
            if target == str(path):
                raise PermissionError("denied")
            return original_stat(target, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(os, "stat", denied_stat)
            await watch._handle_event(str(path), watch_id)
            refresh.assert_not_awaited()
            result = await ingest.refresh_file(str(path))
        assert result.status == "unsupported"
        assert await db.fetchone("SELECT * FROM files WHERE id=?", (tracked["id"],)) == tracked

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["refresh", "watch", "duplicate"])
def test_unbound_image_recovers_with_removable_watch(tmp_path: Path, mode: str) -> None:
    """主动入库的图片在移动设备离线时补绑监控，重新挂载后自动恢复。"""

    async def scenario() -> None:
        """验证监控事件、普通刷新和同内容副本入库都能识别原图所在的离线设备。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        config = ConfigService(db)
        ingest = IngestService(db, FTSManager(db), config, health=ParseServerHealth())
        monitor = DeviceMonitor(db, config, interval_sec=60)
        root = tmp_path / "drive"
        root.mkdir()
        watch_id = (await config.add_watch(str(root), removable=True))["id"]
        path = root / "photo.png"
        Image.new("RGB", (8, 8), "white").save(path)
        tracked = await ingest.ensure_ingested(str(path), allow_images=True)
        assert tracked and tracked["watch_id"] is None and tracked["sha256"]
        offline = root.rename(tmp_path / "offline")
        if mode == "watch":
            await monitor._poll_once()
            watch = WatchLoop(db, config, ingest, scan_interval_sec=60)
            await watch._handle_event(str(path), watch_id, watch_root=str(root))
        elif mode == "duplicate":
            copy = tmp_path / "copy.png"
            copy.write_bytes((offline / path.name).read_bytes())
            assert await ingest.ensure_ingested(str(copy), allow_images=True)
        else:
            assert (await ingest.refresh_file(str(path))).status == "unreachable"
        query = "SELECT status, watch_id, deleted_at, sha256 FROM files WHERE id=?"
        expected = {"status": "unreachable", "watch_id": watch_id, "deleted_at": None, "sha256": tracked["sha256"]}
        assert await db.fetchone(query, (tracked["id"],)) == expected

        offline.rename(root)
        await monitor._poll_once()
        assert await db.fetchone(query, (tracked["id"],)) == {**expected, "status": "active"}

    asyncio.run(scenario())
