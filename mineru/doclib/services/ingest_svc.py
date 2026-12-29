"""Doclib 源文件刷新、去重入库、元数据和初始解析入队。"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast

from ...errors import InvalidRequestError, MineruError
from ...filetypes import (
    CSV_EXTENSIONS,
    IMAGE_EXTENSIONS,
    INGESTIBLE_EXTENSIONS,
    IWORK_EXTENSIONS,
    PAGE_RANGE_PARSE_EXTENSIONS,
    TEXT_EXTENSIONS,
    TIERED_PARSE_EXTENSIONS,
    WPS_EXTENSIONS,
    file_type_for_extension,
    is_office_temp_lock_file,
    validate_keynote_file,
)
from ...parser.page_range import expand_page_range, format_page_range, parse_page_range_set
from ...types import Tier
from ..core.db import DatabaseManager
from ..core.file_io import (
    FileStat,
    MetadataExtractionError,
    compute_sha256,
    extract_metadata,
    get_file_stat,
    metadata_to_doclib,
    read_text_file,
)
from ..core.fts import FTSManager, truncate_head_tail
from ..core.parse_artifacts import parse_batch_is_readable
from ..parse_server_state import ParseServerHealth
from ..rows import FileRow, ParseBatchRow, Sha256Row, ShortIdRow, WatchTargetRow
from ..types import (
    FILE_STATUS_ACTIVE,
    FILE_STATUS_DELETED,
    FILE_STATUS_UNREACHABLE,
    PARSE_STATUS_DONE,
    PARSE_STATUS_PARSING,
    PARSE_STATUS_PENDING,
    RULE_TYPE_PARSING_RULE,
    WATCH_STATUS_UNREACHABLE,
    FileInfo,
)
from ..utils.path_utils import normalize_doclib_path
from . import parse_policy
from .config_svc import ConfigService

if TYPE_CHECKING:
    import aiosqlite

    from ..telemetry import TelemetryService

_RETRYABLE_FILE_ERRORS = frozenset({"file_permission_denied", "stat_failed"})


def _is_path_missing(path: str) -> bool:
    """仅确认路径或符号链接目标不存在时返回 True，权限等瞬态错误不当作删除。"""
    try:
        os.stat(path)
        return False
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _is_file_readable(path: str) -> bool:
    """实际打开文件探测读取权限，避免对仍被占用的文件反复入队。"""
    try:
        with open(path, "rb"):
            return True
    except OSError:
        return False


def _now_ms() -> int:
    """返回当前毫秒时间，保持文件状态与解析队列的时间单位。"""
    return int(time.time() * 1000)


FileRefreshStatus = Literal["known", "new", "changed", "missing", "deleted", "unreachable", "unsupported", "error"]


@dataclass(frozen=True)
class FileRefreshResult:
    """记录文件刷新分类和入库错误，供扫描、搜索与解析请求共同消费。"""

    file: FileInfo | None
    status: FileRefreshStatus
    error_code: str | None = None
    error_msg: str | None = None

    @property
    def needs_ingest(self) -> bool:
        """文件已登记但尚未绑定内容哈希时需要入库。"""
        return self.file is not None and self.file.sha256 is None


def raise_refresh_error(refreshed: FileRefreshResult) -> None:
    """保持刷新失败的错误码、消息和路径参数语义。"""
    code = (
        (refreshed.file.error_code if refreshed.file and refreshed.file.error_code else None)
        or refreshed.error_code
        or "ingest_failed"
    )
    message = (
        (refreshed.file.error_msg if refreshed.file and refreshed.file.error_msg else None)
        or refreshed.error_msg
        or "File could not be ingested."
    )
    if code == "file_permission_denied":
        raise InvalidRequestError(code, message, "path")
    raise MineruError(code, message, "path")


async def ensure_doc_record(
    db: DatabaseManager,
    *,
    sha256: str,
    size_bytes: int,
    file_type: str,
    page_count: int | None,
    title: str | None,
    author: str | None,
    subject: str | None,
    keywords: str | None,
    is_image_based: int = 0,
    language: str | None = None,
    error_code: str | None,
    error_msg: str | None,
    first_seen_at: int,
    updated_at: int,
) -> None:
    """按内容哈希只创建一次文档，短标识冲突时逐字符扩展。"""
    existing = cast(ShortIdRow | None, await db.fetchone("SELECT short_id FROM docs WHERE sha256=?", (sha256,)))
    if existing is not None:
        return

    for length in range(7, len(sha256) + 1):
        short_id = sha256[:length]
        await db.execute(
            "INSERT OR IGNORE INTO docs (sha256, short_id, size_bytes, file_type, page_count, "
            "title, author, subject, keywords, is_image_based, error_code, error_msg, first_seen_at, updated_at, language) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                sha256,
                short_id,
                size_bytes,
                file_type,
                page_count,
                title,
                author,
                subject,
                keywords,
                is_image_based,
                error_code,
                error_msg,
                first_seen_at,
                updated_at,
                language,
            ),
        )
        inserted = cast(ShortIdRow | None, await db.fetchone("SELECT short_id FROM docs WHERE sha256=?", (sha256,)))
        if inserted is not None:
            return
        conflict = cast(Sha256Row | None, await db.fetchone("SELECT sha256 FROM docs WHERE short_id=?", (short_id,)))
        if conflict is not None and conflict["sha256"] != sha256:
            continue
        break

    raise RuntimeError(f"Failed to allocate unique short_id for document {sha256}")


class IngestService:
    """独立管理源文件与文档入库，解析执行通过单独服务处理。"""

    def __init__(
        self,
        db: DatabaseManager,
        fts: FTSManager,
        config_svc: ConfigService,
        *,
        health: ParseServerHealth,
        data_dir: str | None = None,
        telemetry_svc: TelemetryService | None = None,
    ) -> None:
        """保存显式数据库、索引、规则配置和可选指标记录依赖。"""
        self.health = health
        self.db = db
        self.fts = fts
        self.config_svc = config_svc
        self.data_dir = os.path.expanduser(data_dir) if data_dir is not None else None
        self.telemetry_svc = telemetry_svc

    async def refresh_file(
        self,
        path: str,
        watch_id: int | None = None,
        *,
        ensure_ingested: bool = False,
        allow_images: bool = False,
    ) -> FileRefreshResult:
        """刷新路径对应的文件状态，按需同步完成入库。"""
        path = normalize_doclib_path(path)
        ext = Path(path).suffix.lower().lstrip(".")
        existing = cast(FileRow | None, await self.db.fetchone("SELECT * FROM files WHERE path=?", (path,)))
        if ext not in INGESTIBLE_EXTENSIONS or (ext in IMAGE_EXTENSIONS and not allow_images) or is_office_temp_lock_file(path):
            if (
                ext in IMAGE_EXTENSIONS
                and existing
                and existing["status"] == FILE_STATUS_ACTIVE
                and await asyncio.to_thread(_is_path_missing, path)
            ):
                return await self._refresh_missing_file(path, existing, watch_id=watch_id)
            return FileRefreshResult(file=_file_info(existing), status="unsupported")

        try:
            stat = await get_file_stat(path)
            if ext in IWORK_EXTENSIONS and await asyncio.to_thread(os.path.isdir, path):
                return FileRefreshResult(file=None, status="unsupported")
            if ext == "key":
                await asyncio.to_thread(validate_keynote_file, path)
        except InvalidRequestError as exc:
            if existing is None and exc.code == "file_type_unsupported":
                return FileRefreshResult(file=None, status="unsupported")
            return await self._refresh_stat_error(existing, exc.code, exc.message)
        except FileNotFoundError:
            return await self._refresh_missing_file(path, existing, watch_id=watch_id)
        except PermissionError as exc:
            return await self._refresh_stat_error(existing, "file_permission_denied", str(exc))
        except OSError as exc:
            return await self._refresh_stat_error(existing, "stat_failed", str(exc))

        result = await self._refresh_existing_file_with_stat(path, ext, stat, existing, watch_id)
        if ensure_ingested and result.status != "error" and result.needs_ingest:
            row = await self.ingest_file(path, watch_id=watch_id, allow_images=allow_images)
            return FileRefreshResult(file=_file_info(row), status=result.status)
        return result

    async def _refresh_existing_file_with_stat(
        self,
        path: str,
        ext: str,
        stat: FileStat,
        existing: FileRow | None,
        watch_id: int | None,
    ) -> FileRefreshResult:
        """依据大小、修改时间和历史状态登记新文件或标记变化。"""
        now = _now_ms()
        filename = Path(path).name

        if existing and existing["status"] == FILE_STATUS_ACTIVE:
            unchanged = existing["mtime_ms"] == stat.mtime_ms and existing["size_bytes"] == stat.size_bytes
            if unchanged:
                if existing["sha256"] is None and existing.get("error_code") in _RETRYABLE_FILE_ERRORS:
                    if not await asyncio.to_thread(_is_file_readable, path):
                        return FileRefreshResult(
                            file=_file_info(existing),
                            status="error",
                            error_code=existing["error_code"],
                            error_msg=existing["error_msg"],
                        )
                    await self.db.execute(
                        "UPDATE files SET error_code=NULL, error_msg=NULL, updated_at=? "
                        "WHERE id=? AND sha256 IS NULL AND error_code=?",
                        (now, existing["id"], existing["error_code"]),
                    )
                    existing = cast(FileRow | None, await self.db.fetchone("SELECT * FROM files WHERE id=?", (existing["id"],)))
                    if existing is None:
                        return FileRefreshResult(file=None, status="missing")
                if watch_id is not None and existing["watch_id"] is None:
                    await self.db.execute(
                        "UPDATE files SET watch_id=?, updated_at=? WHERE id=? AND watch_id IS NULL",
                        (watch_id, now, existing["id"]),
                    )
                    existing = cast(FileRow | None, await self.db.fetchone("SELECT * FROM files WHERE id=?", (existing["id"],)))
                return FileRefreshResult(file=_file_info(existing), status="known")

            await self.db.execute(
                "UPDATE files SET filename=?, ext=?, size_bytes=?, mtime_ms=?, "
                "sha256=NULL, watch_id=COALESCE(?, watch_id), locked_at=NULL, error_code=NULL, error_msg=NULL, updated_at=? "
                "WHERE id=?",
                (
                    filename,
                    ext,
                    stat.size_bytes,
                    stat.mtime_ms,
                    watch_id,
                    now,
                    existing["id"],
                ),
            )
            row = cast(FileRow | None, await self.db.fetchone("SELECT * FROM files WHERE id=?", (existing["id"],)))
            return FileRefreshResult(file=_file_info(row), status="changed")

        if existing:
            await self.db.execute(
                "UPDATE files SET filename=?, ext=?, size_bytes=?, mtime_ms=?, "
                "sha256=NULL, watch_id=COALESCE(?, watch_id), status=?, locked_at=NULL, error_code=NULL, error_msg=NULL, "
                "deleted_at=NULL, updated_at=? WHERE id=?",
                (
                    filename,
                    ext,
                    stat.size_bytes,
                    stat.mtime_ms,
                    watch_id,
                    FILE_STATUS_ACTIVE,
                    now,
                    existing["id"],
                ),
            )
            row = cast(FileRow | None, await self.db.fetchone("SELECT * FROM files WHERE id=?", (existing["id"],)))
            return FileRefreshResult(file=_file_info(row), status="changed")

        row = cast(
            FileRow | None,
            await self.db.fetchone_write(
                "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, "
                "watch_id, first_seen_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(path) DO NOTHING RETURNING *",
                (
                    path,
                    filename,
                    ext,
                    stat.size_bytes,
                    stat.mtime_ms,
                    watch_id,
                    now,
                    now,
                ),
            ),
        )
        if row is None:
            # 扫描、目录监控和解析请求可能同时登记同一新文件，后到者按已有记录继续。
            existing = cast(FileRow | None, await self.db.fetchone("SELECT * FROM files WHERE path=?", (path,)))
            return await self._refresh_existing_file_with_stat(path, ext, stat, existing, watch_id)
        return FileRefreshResult(file=_file_info(row), status="new")

    async def _refresh_missing_file(
        self, path: str, existing: FileRow | None, *, watch_id: int | None = None
    ) -> FileRefreshResult:
        """区分已删除路径与不可达的可移动监控目录。"""
        if existing is None:
            return FileRefreshResult(file=None, status="missing")

        now = _now_ms()
        unreachable_watch_id = None
        if existing["status"] != FILE_STATUS_DELETED:
            unreachable_watch_id = await self._unreachable_removable_watch_id(existing, watch_id=watch_id)
        file_status = FILE_STATUS_UNREACHABLE if unreachable_watch_id is not None else FILE_STATUS_DELETED
        deleted_at = None if unreachable_watch_id is not None else now

        await self.db.execute(
            "UPDATE files SET status=?, watch_id=COALESCE(watch_id, ?), locked_at=NULL, "
            "error_code=NULL, error_msg=NULL, deleted_at=?, updated_at=? WHERE id=?",
            (file_status, unreachable_watch_id, deleted_at, now, existing["id"]),
        )
        row = cast(FileRow | None, await self.db.fetchone("SELECT * FROM files WHERE id=?", (existing["id"],)))
        refresh_status: FileRefreshStatus = "unreachable" if file_status == FILE_STATUS_UNREACHABLE else "deleted"
        return FileRefreshResult(file=_file_info(row), status=refresh_status)

    async def _unreachable_removable_watch_id(self, file_row: FileRow, *, watch_id: int | None = None) -> int | None:
        """优先检查文件绑定和事件来源，手动入库的文件按目录补找离线设备。"""
        for candidate_id in (file_row.get("watch_id"), watch_id):
            if candidate_id is None:
                continue
            watch = cast(
                WatchTargetRow | None,
                await self.db.fetchone("SELECT * FROM watches WHERE id=? AND removable=1", (candidate_id,)),
            )
            if watch is not None:
                break
        else:
            watches = cast(
                list[WatchTargetRow], await self.db.fetchall("SELECT * FROM watches WHERE enabled=1 AND removable=1")
            )
            path = Path(file_row["path"])
            watch = next((w for w in watches if path.is_relative_to(normalize_doclib_path(w["path"]))), None)
        if watch is None:
            return None
        if watch["status"] == WATCH_STATUS_UNREACHABLE:
            return watch["id"]
        if not await asyncio.to_thread(os.path.exists, watch["path"]):
            if self.config_svc is not None:
                await self.config_svc.update_watch_status(watch["id"], WATCH_STATUS_UNREACHABLE)
            return watch["id"]
        return None

    async def _refresh_stat_error(self, existing: FileRow | None, error_code: str, error_msg: str) -> FileRefreshResult:
        """保留原有权限和 stat 失败状态，并解除文件锁与哈希绑定。"""
        if existing is None:
            return FileRefreshResult(file=None, status="error", error_code=error_code, error_msg=error_msg)

        now = _now_ms()
        await self.db.execute(
            "UPDATE files SET sha256=NULL, locked_at=NULL, error_code=?, error_msg=?, updated_at=? WHERE id=?",
            (error_code, error_msg[:500], now, existing["id"]),
        )
        row = cast(FileRow | None, await self.db.fetchone("SELECT * FROM files WHERE id=?", (existing["id"],)))
        return FileRefreshResult(file=_file_info(row), status="error", error_code=error_code, error_msg=error_msg)

    async def ensure_ingested(self, path: str, watch_id: int | None = None, *, allow_images: bool = False) -> FileRow | None:
        """确保路径已刷新并入库，保持不支持格式和错误的原有边界。"""
        path = normalize_doclib_path(path)
        refreshed = await self.refresh_file(path, watch_id=watch_id, ensure_ingested=True, allow_images=allow_images)
        if refreshed.status == "error":
            raise_refresh_error(refreshed)
        if refreshed.file is None or refreshed.status == "unsupported":
            return None
        return cast(FileRow | None, await self.db.fetchone("SELECT * FROM files WHERE path=?", (path,)))

    async def ingest_file(
        self,
        path: str,
        watch_id: int | None = None,
        *,
        trigger: str = "parse",
        allow_images: bool = False,
    ) -> FileRow | None:
        """记录入库计数和耗时，将权限错误映射为稳定路径错误。"""
        path = normalize_doclib_path(path)
        start_ms = _now_ms()
        status = "succeeded"
        try:
            return await self._ingest_file(path, watch_id=watch_id, allow_images=allow_images)
        except PermissionError as exc:
            status = "failed"
            await self._mark_file_error(path, "file_permission_denied", str(exc))
            raise InvalidRequestError("file_permission_denied", str(exc), "path") from None
        except Exception:
            status = "failed"
            raise
        finally:
            dimensions = {"status": status, "trigger": trigger}
            await self._record_count("ingest.finished.count", dimensions=dimensions)
            await self._record_duration("ingest.duration_bucket.count", start_ms, dimensions=dimensions)

    async def _mark_file_error(self, path: str, error_code: str, error_msg: str) -> None:
        """保存文件错误并解除入库锁，限制持久化消息长度。"""
        path = normalize_doclib_path(path)
        now = _now_ms()
        await self.db.execute(
            "UPDATE files SET sha256=NULL, locked_at=NULL, error_code=?, error_msg=?, updated_at=? WHERE path=?",
            (error_code, error_msg[:500], now, path),
        )

    async def _ingest_file(self, path: str, watch_id: int | None = None, *, allow_images: bool = False) -> FileRow | None:
        """计算哈希并复用文档，提取元数据和索引，再按规则创建初始解析。"""
        ext = Path(path).suffix.lower().lstrip(".")
        if ext not in INGESTIBLE_EXTENSIONS or (ext in IMAGE_EXTENSIONS and not allow_images) or is_office_temp_lock_file(path):
            return None

        # 后台任务与发现文件之间有时间间隔，读取前再核实同名文件仍是演示文稿。
        if ext == "key":
            await asyncio.to_thread(validate_keynote_file, path)
        stat = await get_file_stat(path)
        sha256 = await compute_sha256(path)
        filename = Path(path).name
        now = _now_ms()

        existing_path = cast(
            FileRow | None,
            await self.db.fetchone("SELECT * FROM files WHERE path=? AND status=?", (path, FILE_STATUS_ACTIVE)),
        )
        if (
            existing_path
            and existing_path["sha256"] == sha256
            and existing_path["mtime_ms"] == stat.mtime_ms
            and existing_path["locked_at"] is None
            and existing_path["error_code"] is None
            and existing_path["error_msg"] is None
            and (watch_id is None or watch_id == existing_path["watch_id"])
        ):
            return existing_path

        # 已跟踪的同内容副本只绑定路径，不把目标目录的自动解析授权扩展到其他路径。
        existing_sha = await self.db.fetchone("SELECT * FROM files WHERE sha256=?", (sha256,))
        if existing_sha:
            file_row = cast(
                FileRow | None,
                await self.db.fetchone_write(
                    "INSERT INTO files (path, filename, ext, size_bytes, mtime_ms, sha256, "
                    "watch_id, first_seen_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(path) DO UPDATE SET "
                    "filename=excluded.filename, ext=excluded.ext, size_bytes=excluded.size_bytes, mtime_ms=excluded.mtime_ms, "
                    "sha256=excluded.sha256, watch_id=COALESCE(excluded.watch_id, files.watch_id), "
                    "locked_at=NULL, error_code=NULL, error_msg=NULL, updated_at=excluded.updated_at RETURNING *",
                    (path, filename, ext, stat.size_bytes, stat.mtime_ms, sha256, watch_id, now, now),
                ),
            )
            if file_row:
                await self.fts.upsert_filename(file_row["id"], Path(path).stem, ext)
            await self._mark_moved_duplicate_files_deleted(sha256, path)
            return file_row

        try:
            metadata = await extract_metadata(path)
        except Exception as exc:
            metadata = metadata_to_doclib(None)
            metadata["error_code"] = exc.code if isinstance(exc, MetadataExtractionError) else "open_failed"
            metadata["error_msg"] = str(exc)[:500] or "Failed to extract document metadata"

        # 无固有分页或元数据暂不可读的结构化格式默认按一页处理。
        page_count = metadata["page_count"]
        if page_count is None:
            if ext in ("doc", "docx", "rtf"):
                page_count = 1  # reflow docs
            elif ext in ("ppt", "pptx", "xls", "xlsx") or ext in WPS_EXTENSIONS:
                page_count = 1  # will be updated by metadata extraction
            elif ext in CSV_EXTENSIONS:
                page_count = 1

        await self.db.execute(
            "INSERT OR IGNORE INTO files (path, filename, ext, size_bytes, mtime_ms, "
            "watch_id, first_seen_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                path,
                filename,
                ext,
                stat.size_bytes,
                stat.mtime_ms,
                watch_id,
                now,
                now,
            ),
        )

        await ensure_doc_record(
            self.db,
            sha256=sha256,
            size_bytes=stat.size_bytes,
            file_type=file_type_for_extension(ext),
            page_count=page_count,
            title=metadata["title"],
            author=metadata["author"],
            subject=metadata["subject"],
            keywords=metadata["keywords"],
            is_image_based=int(metadata.get("is_image_based") or 0),
            language=metadata.get("language"),
            error_code=metadata.get("error_code"),
            error_msg=metadata.get("error_msg"),
            first_seen_at=now,
            updated_at=now,
        )

        # FTS filename index
        file_row = await self.db.fetchone("SELECT id FROM files WHERE path=?", (path,))
        if file_row:
            await self.fts.upsert_filename(
                file_row["id"],
                Path(path).stem,
                ext,
            )

        if ext in TEXT_EXTENSIONS:
            await self.db.execute(
                "UPDATE files SET sha256=?, watch_id=COALESCE(?, watch_id), locked_at=NULL, "
                "error_code=NULL, error_msg=NULL, updated_at=? WHERE path=?",
                (sha256, watch_id, now, path),
            )
            text = await read_text_file(path)
            await self.fts.replace(
                sha256=sha256,
                tier=None,
                text=truncate_head_tail(text),
                title=metadata["title"] or "",
                author=metadata["author"] or "",
            )
            return cast(FileRow | None, await self.db.fetchone("SELECT * FROM files WHERE path=?", (path,)))

        tier: Tier = "flash"
        privacy = "local"
        rule_page_range = None

        matched = await self.config_svc.match_rules(path, RULE_TYPE_PARSING_RULE)
        if matched:
            rule = matched[0]
            rule_tier = cast(Tier | None, rule.get("tier"))
            rule_remote = bool(rule.get("remote", False))
            if ext in TIERED_PARSE_EXTENSIONS:
                tier = rule_tier or parse_policy.resolve_parsing_rule_default_tier(health=self.health, remote=rule_remote)
                privacy = "remote" if rule_remote and tier != "flash" else "local"
            if ext in PAGE_RANGE_PARSE_EXTENSIONS:
                rule_page_range = rule.get("page_range")

        created = False

        async def bind_and_enqueue(conn: aiosqlite.Connection) -> None:
            """只有首次绑定哈希的调用负责入队；入队失败时一并回滚绑定，允许后续重试。"""
            nonlocal created
            bound = await conn.execute(
                "UPDATE files SET sha256=?, watch_id=COALESCE(?, watch_id), locked_at=NULL, "
                "error_code=NULL, error_msg=NULL, updated_at=? WHERE path=? AND sha256 IS NOT ?",
                (sha256, watch_id, now, path, sha256),
            )
            if bound.rowcount <= 0:
                return

            # 冻结分页可能改变页数，只在绑定事务中按当前文档坐标展开规则。
            async with conn.execute("SELECT page_count FROM docs WHERE sha256=?", (sha256,)) as cursor:
                doc_row = await cursor.fetchone()
            doc_page_count = doc_row["page_count"] if doc_row and doc_row["page_count"] is not None else page_count
            if rule_page_range:
                try:
                    enqueue_page_range = expand_page_range(rule_page_range, doc_page_count or 1)
                except InvalidRequestError:
                    # 自动规则越界不影响哈希绑定，显式解析仍可独立指定有效页。
                    return
            elif ext in PAGE_RANGE_PARSE_EXTENSIONS:
                enqueue_page_range = parse_policy.default_parse_range(doc_page_count)
            else:
                enqueue_page_range = expand_page_range(None, doc_page_count or 1)

            rows = await conn.execute_fetchall(
                "SELECT page_range, done_at, pagination_plan_sha256, status FROM parses "
                "WHERE sha256=? AND tier=? AND status IN (?, ?, ?)",
                (sha256, tier, PARSE_STATUS_PENDING, PARSE_STATUS_PARSING, PARSE_STATUS_DONE),
            )
            needed = parse_page_range_set(enqueue_page_range) if rows and ext in PAGE_RANGE_PARSE_EXTENSIONS else None
            for row in rows:
                if (
                    row["status"] == PARSE_STATUS_DONE
                    and self.data_dir is not None
                    and not await asyncio.to_thread(
                        parse_batch_is_readable, self.data_dir, sha256, tier, cast(ParseBatchRow, dict(row))
                    )
                ):
                    continue
                if needed is None:
                    return
                try:
                    needed.difference_update(parse_page_range_set(row["page_range"]))
                except InvalidRequestError:
                    # 无法还原的历史范围不计入覆盖，避免漏排有效页。
                    continue
                if not needed:
                    return
            if needed is not None:
                enqueue_page_range = format_page_range(needed)

            await conn.execute(
                "INSERT INTO parses (sha256, tier, page_range, status, privacy, priority, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 0, ?, ?)",
                (sha256, tier, enqueue_page_range, PARSE_STATUS_PENDING, privacy, now, now),
            )
            created = True

        await self.db.execute_atomic([], before=bind_and_enqueue)
        if created:
            await self._record_count("parse_task.created.count", dimensions={"tier": tier})

        return cast(FileRow | None, await self.db.fetchone("SELECT * FROM files WHERE path=?", (path,)))

    async def _mark_moved_duplicate_files_deleted(self, sha256: str, keep_path: str) -> None:
        """同哈希的新路径入库后，将已不存在的旧路径标为删除。"""
        rows = cast(
            list[FileRow],
            await self.db.fetchall(
                "SELECT * FROM files WHERE sha256=? AND status=? AND path<>?",
                (sha256, FILE_STATUS_ACTIVE, keep_path),
            ),
        )
        for row in rows:
            if await asyncio.to_thread(_is_path_missing, row["path"]):
                await self._refresh_missing_file(row["path"], row)

    async def _record_count(self, metric_name: str, *, value: int = 1, dimensions: dict[str, str] | None = None) -> None:
        """通过显式指标接口记录入库和初始解析计数。"""
        if self.telemetry_svc is not None:
            await self.telemetry_svc.record_count(metric_name, value=value, dimensions=dimensions)

    async def _record_duration(self, metric_name: str, start_ms: int, *, dimensions: dict[str, str] | None = None) -> None:
        """使用原有非负耗时和维度记录入库耗时桶。"""
        if self.telemetry_svc is not None:
            await self.telemetry_svc.record_duration_bucket(
                metric_name, duration_ms=max(0, _now_ms() - start_ms), dimensions=dimensions
            )


def _file_info(row: FileRow | None) -> FileInfo | None:
    """将文件数据库行转换为对外文件信息。"""
    return FileInfo.model_validate(row) if row is not None else None


__all__ = ["FileRefreshResult", "FileRefreshStatus", "IngestService", "ensure_doc_record", "raise_refresh_error"]
