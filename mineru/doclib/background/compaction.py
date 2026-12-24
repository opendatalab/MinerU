"""Compaction — merges overlapping / adjacent done parse batches to keep the parses table lean."""

from __future__ import annotations
from ...parser.base import ParseResult

import asyncio
import json
import logging
import os
import time
from collections.abc import Sequence
from typing import Any, cast

import aiosqlite

from ...integrations.source_geometry import SOURCE_TRANSFORMS
from ...parser.page_range import format_page_range, parse_page_range_set
from ...types import Tier
from ..core.db import DatabaseManager
from ..core.middle_json import read_cached_middle_json
from ..rows import ParseBatchRow, ParseGroupRow, ParseRow
from ..core.parse_artifacts import (
    find_current_batch_plan,
    parse_batch_json_path,
    parse_batch_derived_pdf_path,
    parse_batch_plan_path,
    remove_parse_batch,
    reserve_parse_batch,
    write_parse_payload,
)
from ..types import PARSE_STATUS_DONE, PARSE_STATUS_SUPERSEDED

logger = logging.getLogger("mineru.compaction")


class _ChangedBatch(Exception):
    """指示快照已经失效，应回滚本次合并。"""


class Compaction:
    def __init__(self, db: DatabaseManager, interval_sec: int, data_dir: str) -> None:
        self.db = db
        self.interval_sec = interval_sec
        self.data_dir = os.path.expanduser(data_dir)
        self.running = False

    async def run(self) -> None:
        self.running = True
        while self.running:
            await asyncio.sleep(self.interval_sec)
            if not self.running:
                break
            try:
                merged = await self._compact()
                if merged > 0:
                    logger.info(f"Compaction merged {merged} parse batches")
            except Exception as exc:
                logger.error(f"Compaction error: {exc}")

    async def stop(self) -> None:
        self.running = False

    async def _compact(self) -> int:
        """Scan all (sha256, tier) pairs with multiple done batches and merge them."""
        rows = cast(
            list[ParseGroupRow],
            await self.db.fetchall(
                "SELECT sha256, tier FROM parses WHERE status IN (?, ?) GROUP BY sha256, tier "
                "HAVING COUNT(*) > 1 OR SUM(status=?)>0",
                (PARSE_STATUS_DONE, PARSE_STATUS_SUPERSEDED, PARSE_STATUS_SUPERSEDED),
            ),
        )
        total_merged = 0
        for r in rows:
            merged = await self._compact_doc_tier(r["sha256"], r["tier"])
            total_merged += merged
        return total_merged

    async def _compact_doc_tier(self, sha256: str, tier: Tier) -> int:
        await self._reclaim_superseded(sha256, tier)
        rows = cast(
            list[ParseRow],
            await self.db.fetchall(
                "SELECT * FROM parses WHERE sha256=? AND tier=? AND status=? ORDER BY done_at DESC, id DESC",
                (sha256, tier, PARSE_STATUS_DONE),
            ),
        )
        if len(rows) <= 1:
            return 0

        loaded = self._load_batch_payloads(sha256, tier, rows)
        if loaded is None:
            return 0
        pages_by_page_idx, envelope = loaded

        # collect all done page numbers
        all_page_numbers = {page_idx + 1 for page_idx in pages_by_page_idx}
        max_done_at = 0
        for r in rows:
            all_page_numbers |= parse_page_range_set(r["page_range"])
            if r["done_at"] and r["done_at"] > max_done_at:
                max_done_at = r["done_at"]

        # 使用统一格式化逻辑生成每段连续页的缓存范围。
        merged_ranges = format_page_range(all_page_numbers).split(",")

        # check if merge actually reduced row count
        if len(merged_ranges) >= len(rows):
            return 0  # no benefit

        compacted_paths = self._write_compacted_json_files(
            sha256,
            tier,
            merged_ranges,
            max_done_at,
            pages_by_page_idx,
            envelope,
        )
        if compacted_paths is None:
            return 0

        async def remove_snapshot(conn: aiosqlite.Connection) -> None:
            """逐行核对快照，任一行失效就回滚已执行的删除。"""
            for row in rows:
                cursor = await conn.execute(
                    "DELETE FROM parses WHERE id=? AND status=? AND done_at IS ? AND page_range=?",
                    (row["id"], PARSE_STATUS_DONE, row["done_at"], row["page_range"]),
                )
                if cursor.rowcount != 1:
                    raise _ChangedBatch

        now = int(time.time() * 1000)
        statements = [
            (
                "INSERT INTO parses (sha256, tier, page_range, status, done_at, priority, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 0, ?, ?)",
                (sha256, tier, page_range, PARSE_STATUS_DONE, timestamp, now, now),
            )
            for page_range, (_, timestamp) in compacted_paths.items()
        ]
        statements.append(
            (
                "UPDATE docs SET page_count=?, updated_at=? WHERE sha256=? AND (file_type IS NULL OR file_type<>?)",
                (max(pages_by_page_idx) + 1, now, sha256, "pdf"),
            )
        )
        try:
            await self.db.execute_atomic(statements, before=remove_snapshot)
        except asyncio.CancelledError:
            # 取消可能与 SQLite 提交同时发生；已发布的目标文件仍属于数据库。
            committed = False
            for page_range, (path, timestamp) in compacted_paths.items():
                published = await self.db.fetchone(
                    "SELECT id FROM parses WHERE sha256=? AND tier=? AND page_range=? AND done_at=?",
                    (sha256, tier, page_range, timestamp),
                )
                if published:
                    committed = True
                else:
                    remove_parse_batch(path)
            if committed:
                self._delete_obsolete_json_files(sha256, tier, rows)
            raise
        except Exception as exc:
            for path, _ in compacted_paths.values():
                remove_parse_batch(path)
            if isinstance(exc, _ChangedBatch):
                return 0
            raise
        self._delete_obsolete_json_files(sha256, tier, rows)

        return len(rows) - len(merged_ranges)

    async def _reclaim_superseded(self, sha256: str, tier: Tier) -> None:
        """按状态认领已淘汰批次，单独清理其正文和冻结附件。"""
        rows = await self.db.fetchall(
            "SELECT id, page_range, done_at FROM parses WHERE sha256=? AND tier=? AND status=?",
            (sha256, tier, PARSE_STATUS_SUPERSEDED),
        )
        if not rows:
            return
        # 失效后的首次重试仍需最后一份全本坐标；新的冻结批次发布后旧副本即可回收。
        binding = await find_current_batch_plan(self.db, self.data_dir, sha256)
        frozen_owner = binding[0] if binding else None
        for row in rows:
            if row["id"] == frozen_owner:
                continue
            removed = await self.db.execute(
                "DELETE FROM parses WHERE id=? AND status=? AND page_range=? AND done_at IS ?",
                (row["id"], PARSE_STATUS_SUPERSEDED, row["page_range"], row["done_at"]),
            )
            if removed.rowcount and not await self.db.fetchone(
                "SELECT id FROM parses WHERE sha256=? AND tier=? AND page_range=? AND done_at IS ? LIMIT 1",
                (sha256, tier, row["page_range"], row["done_at"]),
            ):
                self._delete_obsolete_json_files(sha256, tier, [row])

    def _load_batch_payloads(
        self,
        sha256: str,
        tier: Tier,
        done_rows: Sequence[ParseBatchRow],
    ) -> tuple[dict[int, dict[str, Any]], dict[str, Any]] | None:
        """完整读取 done batch；任一源文件损坏时放弃本轮压缩。"""
        pages_by_page_idx: dict[int, dict[str, Any]] = {}
        transforms: dict[str, Any] = {}
        envelope: dict[str, Any] = {}
        for row in reversed(done_rows):
            fpath = parse_batch_json_path(self.data_dir, sha256, tier, row["page_range"], row["done_at"])
            # 每个冻结批次拥有独立页坐标，合并正文会丢失截图来源。
            if (
                row.get("pagination_plan_sha256") is not None
                or not os.path.isfile(fpath)
                or parse_batch_derived_pdf_path(fpath).is_file()
                or parse_batch_plan_path(fpath).is_file()
            ):
                return None
            try:
                middle_json = read_cached_middle_json(fpath)
                batch_pages = [page.to_dict() for page in middle_json.pages]
            except Exception:
                return None
            if not batch_pages:
                return None
            current_envelope = {key: value for key, value in middle_json.to_dict().items() if key != "pages"}
            # 逆矩阵属于单页，不能参与文档级扩展的相等性比较。
            batch_transforms = current_envelope["extensions"].pop(SOURCE_TRANSFORMS, {})
            if not isinstance(batch_transforms, dict):
                return None
            for page in batch_pages:
                page_idx = page.get("page_idx")
                if type(page_idx) is not int or page_idx < 0:
                    return None
                pages_by_page_idx[page_idx] = page
                key = str(page_idx)
                if key in batch_transforms:
                    transforms[key] = batch_transforms[key]
                else:
                    transforms.pop(key, None)
            if not envelope:
                envelope = current_envelope
            else:
                from docvortex.document.pdf.layout import merge_layout_extensions

                # 页面几何随批次变化；其他外层协议和产品信息仍须严格相同。
                previous_fields = {key: value for key, value in envelope.items() if key != "extensions"}
                current_fields = {key: value for key, value in current_envelope.items() if key != "extensions"}
                if json.dumps(previous_fields, sort_keys=True) != json.dumps(current_fields, sort_keys=True):
                    return None
                try:
                    envelope["extensions"] = merge_layout_extensions(
                        envelope["extensions"], current_envelope["extensions"], [page["page_idx"] for page in batch_pages]
                    )
                except (KeyError, TypeError, ValueError):
                    return None
        if transforms:
            envelope["extensions"][SOURCE_TRANSFORMS] = transforms
        return (pages_by_page_idx, envelope) if pages_by_page_idx else None

    def _write_compacted_json_files(
        self,
        sha256: str,
        tier: Tier,
        merged_ranges: Sequence[str],
        max_done_at: int,
        pages_by_page_idx: dict[int, dict[str, Any]],
        envelope: dict[str, Any],
    ) -> dict[str, tuple[str, int]] | None:
        """先完整写入临时 JSON，再原子提升所有目标文件。"""
        prepared: dict[str, tuple[str, int]] = {}
        try:
            for page_range in merged_ranges:
                page_numbers = parse_page_range_set(page_range)
                json_pages = [
                    pages_by_page_idx[page_no - 1] for page_no in sorted(page_numbers) if page_no - 1 in pages_by_page_idx
                ]
                if not json_pages:
                    raise ValueError(f"Compacted page range has no source pages: {page_range}")
                payload = ParseResult.from_dict({**envelope, "pages": json_pages}).to_dict()
                transforms = payload["extensions"].pop(SOURCE_TRANSFORMS, {})
                page_keys = (str(page["page_idx"]) for page in json_pages)
                selected = {key: transforms[key] for key in page_keys if key in transforms}
                if selected:
                    payload["extensions"][SOURCE_TRANSFORMS] = selected
                with reserve_parse_batch(self.data_dir, sha256, tier, page_range, max_done_at) as (path, timestamp):
                    write_parse_payload(path, payload)
                    prepared[page_range] = (str(path), timestamp)
            return prepared
        except Exception:
            for path, _ in prepared.values():
                remove_parse_batch(path)
            return None

    def _delete_obsolete_json_files(self, sha256: str, tier: Tier, rows: Sequence[ParseBatchRow]) -> None:
        """只回收本轮已替代的批次及附件，不扫描仍可能有并发写入的目录。"""
        for row in rows:
            path = parse_batch_json_path(self.data_dir, sha256, tier, row["page_range"], row["done_at"])
            try:
                remove_parse_batch(path)
            except OSError:
                logger.warning("Failed to remove obsolete batch %s", path, exc_info=True)

    async def _compact_json(
        self,
        sha256: str,
        tier: Tier,
        merged_ranges: list[str],
        done_rows: Sequence[ParseBatchRow],
        max_done_at: int,
    ) -> None:
        """Merge per-batch JSON files to match compacted parses rows.
        Only reads files belonging to *done_rows* — ignores superseded files."""
        loaded = self._load_batch_payloads(sha256, tier, done_rows)
        if loaded is None:
            return
        pages_by_page_idx, envelope = loaded
        compacted_paths = self._write_compacted_json_files(
            sha256,
            tier,
            merged_ranges,
            max_done_at,
            pages_by_page_idx,
            envelope,
        )
        if compacted_paths is None:
            return
        self._delete_obsolete_json_files(sha256, tier, done_rows)
