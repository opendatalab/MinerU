import asyncio
import sqlite3
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import pytest

from mineru.doclib.background import watch as watch_module
from mineru.doclib.background.device_monitor import DeviceMonitor
from mineru.doclib.background.ingest import IngestWorkerPool
from mineru.doclib.background.parse_worker import ParseWorkerPool
from mineru.doclib.background.scan_worker import ScanWorkerPool
from mineru.doclib.background.watch import WatchLoop


def test_parse_worker_survives_acquire_error() -> None:
    async def _run() -> None:
        class _ParseService:
            pool: ParseWorkerPool

            async def acquire_task(self) -> None:
                self.pool.running = False
                raise sqlite3.OperationalError("database is locked")

            async def get_queue_length(self) -> int:
                return 0

        service = _ParseService()
        pool = ParseWorkerPool(service, SimpleNamespace(), num_workers=1)  # type: ignore[arg-type]
        service.pool = pool
        pool.running = True

        await pool._worker(0)

    asyncio.run(_run())


def test_ingest_worker_survives_acquire_error() -> None:
    async def _run() -> None:
        class _ParseService:
            pass

        service = _ParseService()
        pool = IngestWorkerPool(service, num_workers=1, lock_timeout_sec=60)  # type: ignore[arg-type]

        async def _raise_once() -> None:
            pool.running = False
            raise sqlite3.OperationalError("database is locked")

        pool._acquire_task = _raise_once  # type: ignore[method-assign]
        pool.running = True

        await pool._worker(0)

    asyncio.run(_run())


def test_scan_worker_survives_acquire_error() -> None:
    async def _run() -> None:
        class _ScanService:
            pool: ScanWorkerPool

            async def acquire_task(self) -> None:
                self.pool.running = False
                raise sqlite3.OperationalError("database is locked")

        service = _ScanService()
        pool = ScanWorkerPool(service, num_workers=1)  # type: ignore[arg-type]
        service.pool = pool
        pool.running = True

        await pool._worker(0)

    asyncio.run(_run())


class _WatchConfig:
    """只提供一个活动监控目录，可让首次读取配置失败。"""

    def __init__(self, path: Path, *, fail_first: bool = False) -> None:
        self.path = str(path)
        self.fail_first = fail_first

    async def list_watches(self) -> list[dict[str, object]]:
        if self.fail_first:
            self.fail_first = False
            raise sqlite3.OperationalError("database is locked")
        return [{"id": 1, "path": self.path, "status": "active"}]

    async def is_path_excluded(self, path: str) -> bool:
        return False


@pytest.mark.parametrize("failure", ["config", "watcher", "event"])
def test_watch_loop_keeps_watching_after_error(failure: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """配置读取、目录监听或单个文件失败后，后续文件事件仍须处理。"""

    async def _run() -> None:
        starts = 0
        refreshed: list[str] = []
        scans: list[int] = []
        done = asyncio.Event()

        async def fake_awatch(path: str, **_: object) -> AsyncIterator[set[tuple[int, str]]]:
            nonlocal starts
            starts += 1
            if failure == "watcher" and starts == 1:
                raise FileNotFoundError("No such file or directory")
            yield {(1, str(tmp_path / "first.md"))}
            yield {(1, str(tmp_path / "second.md"))}
            await asyncio.Event().wait()

        async def refresh_file(path: str, watch_id: int) -> None:
            name = Path(path).name
            if failure == "event" and name == "first.md":
                raise sqlite3.OperationalError("database is locked")
            refreshed.append(name)
            if name == "second.md":
                done.set()

        async def create_scan(path: str, *, kind: str, source: str, watch_id: int) -> None:
            scans.append(watch_id)

        monkeypatch.setattr(watch_module, "awatch", fake_awatch)
        loop = WatchLoop(
            SimpleNamespace(),  # type: ignore[arg-type]
            _WatchConfig(tmp_path, fail_first=failure == "config"),  # type: ignore[arg-type]
            SimpleNamespace(refresh_file=refresh_file),  # type: ignore[arg-type]
            scan_interval_sec=0.01,  # type: ignore[arg-type]
            scan_svc=SimpleNamespace(create_scan=create_scan),  # type: ignore[arg-type]
        )
        runner = asyncio.create_task(loop.run())
        try:
            await asyncio.wait_for(done.wait(), timeout=5)
        finally:
            await loop.stop()
            await asyncio.wait_for(runner, timeout=5)

        assert refreshed == (["second.md"] if failure == "event" else ["first.md", "second.md"])
        # 重启监听时须重新扫描，正常运行的监听不能重复启动。
        assert len(scans) == starts == (2 if failure == "watcher" else 1)

    asyncio.run(_run())


def test_device_monitor_survives_error_and_reports_changes(tmp_path: Path) -> None:
    """轮询出错后继续运行，并在设备断开和恢复时各通知一次目录监控。"""

    async def _run() -> None:
        drive = tmp_path / "drive"
        changes: list[str] = []
        status = "active"
        failed = False

        async def get_watches_by_status(wanted: str) -> list[dict[str, object]]:
            nonlocal failed
            if not failed:
                failed = True
                raise sqlite3.OperationalError("database is locked")
            return [{"id": 1, "path": str(drive), "removable": 1}] if wanted == status else []

        async def update_watch_status(watch_id: int, value: str) -> None:
            nonlocal status
            status = value

        async def execute(sql: str, params: tuple[object, ...]) -> None:
            return None

        def on_change() -> None:
            changes.append(status)
            if status == "unreachable":
                drive.mkdir()
            else:
                monitor.running = False

        monitor = DeviceMonitor(
            SimpleNamespace(execute=execute),  # type: ignore[arg-type]
            SimpleNamespace(  # type: ignore[arg-type]
                get_watches_by_status=get_watches_by_status, update_watch_status=update_watch_status
            ),
            interval_sec=0,
            on_change=on_change,
        )
        await asyncio.wait_for(monitor.run(), timeout=5)

        assert changes == ["unreachable", "active"]

    asyncio.run(_run())
