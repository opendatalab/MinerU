"""Filesystem watch loop — monitors configured directories for new/changed files."""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path

from watchfiles import Change, awatch

from ...filetypes import (
    DISCOVERABLE_EXTENSIONS,
    IMAGE_EXTENSIONS,
    has_iwork_suffix,
    is_iwork_package_member,
    is_office_temp_lock_file,
)
from ..core.db import DatabaseManager
from ..services.config_svc import ConfigService
from ..services.ingest_svc import IngestService, _is_path_missing
from ..services.scan_svc import ScanService
from ..types import FILE_STATUS_ACTIVE, SCAN_STATUS_RUNNING, WATCH_STATUS_ACTIVE, WATCH_STATUS_UNREACHABLE, ScanInfo
from ..utils.path_utils import normalize_doclib_path, rebase_watch_event_path

logger = logging.getLogger("mineru.watch")


def _in_hidden_directory(filepath: str, watch_root: str) -> bool:
    """判断监控根与文件之间是否存在隐藏目录，监控根自身及上层目录不计。"""
    root = Path(normalize_doclib_path(watch_root))
    try:
        relative = Path(filepath).relative_to(root)
    except ValueError:
        return False
    return any(part.startswith(".") for part in relative.parts[:-1])


class WatchLoop:
    def __init__(
        self,
        db: DatabaseManager,
        config_svc: ConfigService,
        ingest_svc: IngestService,
        *,
        scan_interval_sec: int,
        scan_svc: ScanService | None = None,
    ) -> None:
        """保存目录监控和入库依赖，文件事件交给同一刷新入口。"""
        self.db = db
        self.config_svc = config_svc
        self.ingest_svc = ingest_svc
        self.scan_svc = scan_svc
        self.scan_interval_sec = scan_interval_sec
        self.running = False
        self._active_watchers: dict[int, asyncio.Task] = {}
        self._recovery_scans: set[int] = set()
        self._wakeup_event = asyncio.Event()

    async def run(self) -> None:
        self.running = True
        while self.running:
            try:
                await self._sync_watchers()
            except Exception as exc:
                # 单轮失败（如数据库繁忙）只记录日志，下一轮重试，不能终止全部目录监控。
                logger.error("Watch loop error: %s", exc, exc_info=(type(exc), exc, exc.__traceback__))

            try:
                # 旧扫描尚未结束时只重试补扫请求，不阻塞其他目录，也不等待整个配置检查周期。
                timeout = min(5, self.scan_interval_sec) if self._recovery_scans else self.scan_interval_sec
                await asyncio.wait_for(self._wakeup_event.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
            self._wakeup_event.clear()

    async def _sync_watchers(self) -> None:
        """按当前监控配置启动、重启和取消目录监控任务。"""
        watches = await self.config_svc.list_watches()
        active_ids: set[int] = set()

        for w in watches:
            if w["status"] != WATCH_STATUS_ACTIVE or has_iwork_suffix(w["path"]):
                continue
            active_ids.add(w["id"])

            # 已结束的任务（如启动时目录尚未挂载）需要重启，并重新扫描以补齐中断期间的变化。
            current = self._active_watchers.get(w["id"])
            if current is None or current.done():
                if current is not None:
                    self._recovery_scans.add(w["id"])
                task = asyncio.create_task(self._watch_one(w["path"], w["id"]))
                task.add_done_callback(
                    lambda completed, wid=w["id"], path=w["path"]: self._log_watcher_result(wid, path, completed)
                )
                self._active_watchers[w["id"]] = task
                await asyncio.sleep(0)
            elif w["id"] not in self._recovery_scans:
                continue

            try:
                scan = await self._initial_scan(w["path"], w["id"])
            except Exception:
                # 入队失败后保留实时监听，下轮重试补扫。
                self._recovery_scans.add(w["id"])
                logger.exception("Watch scan failed for watch_id=%s", w["id"])
                continue
            # 复用的运行中扫描可能已枚举过目录，等它结束再补扫；待执行的扫描可直接覆盖中断期。
            if scan is None or scan.status != SCAN_STATUS_RUNNING:
                self._recovery_scans.discard(w["id"])

        self._recovery_scans.intersection_update(active_ids)
        for wid in list(self._active_watchers):
            if wid not in active_ids:
                await self._cancel_watcher(wid)

    async def _cancel_watcher(self, watch_id: int) -> None:
        """等待旧监听退出，防止重新挂载后同一路径被两个任务同时监听。"""
        task = self._active_watchers.get(watch_id)
        if task is not None:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            if self._active_watchers.get(watch_id) is task:
                self._active_watchers.pop(watch_id)

    async def device_changed(self, watch_id: int) -> None:
        """即使两次轮询之间完成拔插，也要丢弃旧监听，由下一轮重建并补扫一次。"""
        await self._cancel_watcher(watch_id)
        self._recovery_scans.add(watch_id)
        self.wakeup()

    async def _initial_scan(self, path: str, watch_id: int) -> ScanInfo | None:
        """返回排队或复用的扫描，未配置扫描服务时直接刷新目录。"""
        if self.scan_svc is not None:
            return await self.scan_svc.create_scan(path, kind="watch", source="watch", watch_id=watch_id)

        try:
            os.stat(path)
        except OSError:
            await self.config_svc.update_watch_status(watch_id, WATCH_STATUS_UNREACHABLE)
            return

        try:
            rows = await self.db.fetchall(
                "SELECT path FROM files WHERE watch_id=? AND status=?",
                (watch_id, FILE_STATUS_ACTIVE),
            )
            for row in rows:
                await self._refresh_file(row["path"], watch_id)

            file_count = 0
            for root, dirs, files in os.walk(path):
                dirs[:] = [d for d in dirs if not d.startswith(".") and not has_iwork_suffix(d)]
                for fname in files:
                    filepath = os.path.join(root, fname)
                    ext = Path(filepath).suffix.lstrip(".").lower()
                    if ext not in DISCOVERABLE_EXTENSIONS or is_office_temp_lock_file(filepath):
                        continue
                    if await self.config_svc.is_path_excluded(filepath):
                        continue
                    await self._refresh_file(filepath, watch_id)
                    file_count += 1
            await self.config_svc.update_watch_scan_stats(watch_id, file_count)
        except Exception as exc:
            logger.error(
                "Watch initial scan failed for watch_id=%s path=%s: %s",
                watch_id,
                path,
                exc,
                exc_info=(type(exc), exc, exc.__traceback__),
            )

    async def _watch_one(self, path: str, watch_id: int) -> None:
        try:
            async for changes in awatch(path, recursive=True, debounce=500):
                if not self.running:
                    break
                for filepath in await self._changed_paths(changes, watch_root=path):
                    try:
                        await self._handle_event(filepath, watch_id, watch_root=path)
                    except Exception as exc:
                        # 单个文件失败不能终止整个目录的监控。
                        logger.error(
                            "Watch event failed for watch_id=%s file=%s: %s",
                            watch_id,
                            filepath,
                            exc,
                            exc_info=(type(exc), exc, exc.__traceback__),
                        )
        except Exception as exc:
            logger.error(
                "Watch loop failed for watch_id=%s path=%s: %s",
                watch_id,
                path,
                exc,
                exc_info=(type(exc), exc, exc.__traceback__),
            )

    async def _changed_paths(self, changes: set[tuple[Change, str]], *, watch_root: str) -> set[str]:
        """目录整体移动或改名时系统只上报目录本身，需要补齐其中的文件；同一批中每个文件只处理一次。"""
        paths = {filepath for _, filepath in changes}
        for change, filepath in changes:
            if change == Change.modified:
                continue
            try:
                paths.update(await self._files_in_directory(filepath, watch_root=watch_root))
            except Exception:
                logger.exception("Watch directory lookup failed for path=%s", filepath)
        return paths

    async def _files_in_directory(self, dirpath: str, *, watch_root: str) -> list[str]:
        """返回目录中的文件；目录已不存在时返回其中仍登记为活动的文件。"""
        dirpath = rebase_watch_event_path(dirpath, watch_root)
        # 监控根自身的状态由扫描和设备监控维护。
        if dirpath == normalize_doclib_path(watch_root):
            return []
        if not os.path.lexists(dirpath):
            prefix = dirpath + os.sep
            rows = await self.db.fetchall(
                "SELECT path FROM files WHERE path>=? AND path<? AND status=?",
                (prefix, prefix + chr(0x10FFFF), FILE_STATUS_ACTIVE),
            )
            return [row["path"] for row in rows]
        # 与目录扫描一致，不进入符号链接和隐藏目录。
        if os.path.islink(dirpath) or has_iwork_suffix(dirpath) or is_iwork_package_member(dirpath):
            return []
        paths: list[str] = []
        for root, dirs, files in os.walk(dirpath):
            dirs[:] = [d for d in dirs if not d.startswith(".") and not has_iwork_suffix(d)]
            paths.extend(os.path.join(root, fname) for fname in files)
        return paths

    async def _handle_event(self, filepath: str, watch_id: int, *, watch_root: str | None = None) -> None:
        filepath = rebase_watch_event_path(filepath, watch_root) if watch_root is not None else normalize_doclib_path(filepath)
        ext = Path(filepath).suffix.lstrip(".").lower()
        deleted_image = ext in IMAGE_EXTENSIONS and await asyncio.to_thread(_is_path_missing, filepath)
        if (ext not in DISCOVERABLE_EXTENSIONS and not deleted_image) or is_office_temp_lock_file(filepath):
            return
        # 与目录扫描一致，先跳过隐藏目录中的新文件，仅刷新仍在跟踪的活动记录。
        if watch_root is not None and _in_hidden_directory(filepath, watch_root):
            active = await self.db.fetchone("SELECT 1 FROM files WHERE path=? AND status=?", (filepath, FILE_STATUS_ACTIVE))
            if active is None:
                return
        if await self.config_svc.is_path_excluded(filepath):
            return
        await self._refresh_file(filepath, watch_id)

    async def _refresh_file(self, filepath: str, watch_id: int) -> None:
        if is_iwork_package_member(filepath):
            return
        await self.ingest_svc.refresh_file(filepath, watch_id=watch_id)

    async def stop(self) -> None:
        self.running = False
        self.wakeup()
        tasks = list(self._active_watchers.values())
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._active_watchers.clear()
        self._recovery_scans.clear()

    def wakeup(self) -> None:
        self._wakeup_event.set()

    @staticmethod
    def _log_watcher_result(watch_id: int, path: str, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            return
        try:
            exc = task.exception()
        except asyncio.CancelledError:
            return
        if exc is not None:
            logger.error(
                "Watch task crashed for watch_id=%s path=%s: %s",
                watch_id,
                path,
                exc,
                exc_info=(type(exc), exc, exc.__traceback__),
            )
