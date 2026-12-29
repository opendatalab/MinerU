"""Doclib 持久化解析产物：路径、协议读取、页选择和覆盖计算。"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ...errors import MineruError
from ...integrations.source_geometry import source_page
from ...parser.page_range import format_page_range as _page_numbers_to_range_str, parse_page_range_set
from ...parser.pagination import SINGLE_PAGE_IMAGE_PLAN, PaginationPlan
from ...types import MiddleJson, PageInfo, Tier
from ...utils.atomic_file import atomic_output_path
from ..rows import FileRow, ParseBatchRow, ParseRow
from ..types import (
    FILE_STATUS_ACTIVE,
    PARSE_STATUS_DONE,
    PARSE_STATUS_PENDING,
    PARSE_STATUS_PARSING,
    PARSE_STATUS_SUPERSEDED,
    ParseCoverage,
)
from .db import DatabaseManager
from .middle_json import read_cached_middle_json

if TYPE_CHECKING:
    from docvortex.document.image_pagination import ImagePaginationPlan


def parse_artifact_directory(data_dir: str, sha256: str, tier: Tier) -> str:
    """统一解析批次目录，供任务写出、内容读取和后台压缩使用。"""
    return os.path.join(os.path.expanduser(data_dir), "parsed", sha256[:2], sha256, tier)


def parse_batch_json_path(data_dir: str, sha256: str, tier: Tier, page_range: str, done_at: int | None = 0) -> str:
    """生成持久化批次路径，保持现有页范围与完成时间文件名约定。"""
    filename = f"{page_range}_{done_at}.json" if done_at else page_range
    return os.path.join(parse_artifact_directory(data_dir, sha256, tier), filename)


@contextmanager
def reserve_parse_batch(data_dir: str, sha256: str, tier: Tier, page_range: str, done_at: int) -> Iterator[tuple[Path, int]]:
    """独占批次时间戳直至 JSON 发布；跨进程的同毫秒写入也不会覆盖旧截图。"""
    directory = Path(parse_artifact_directory(data_dir, sha256, tier))
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        path = Path(parse_batch_json_path(data_dir, sha256, tier, page_range, done_at))
        reservation = path.with_suffix(".pending")
        try:
            reservation.touch(exist_ok=False)
        except FileExistsError:
            done_at += 1
            continue
        try:
            if not any(p.exists() for p in (path, parse_batch_plan_path(path), parse_batch_derived_pdf_path(path))):
                try:
                    yield path, done_at
                except BaseException:
                    remove_parse_batch(path)
                    raise
                return
        finally:
            reservation.unlink()
        done_at += 1


def parse_batch_derived_pdf_path(json_path: str | Path) -> Path:
    """返回批次实际使用的冻结 PDF，沿用同一页范围与时间身份。"""
    return Path(json_path).with_suffix(".source.pdf")


def parse_batch_plan_path(json_path: str | Path) -> Path:
    """返回冻结分页计划的批次路径。"""
    return Path(json_path).with_suffix(".pagination.json")


def read_batch_plan(path: str | Path, sha256: str, expected_digest: str | None = None) -> tuple[str, PaginationPlan] | None:
    """读取完整且属于原件的全本冻结计划，损坏或缺一附件均视为过期缓存。"""
    plan_path = parse_batch_plan_path(path)
    frozen = parse_batch_derived_pdf_path(path)
    if expected_digest is None and not plan_path.is_file() and not frozen.is_file():
        return None
    if not (plan_path.is_file() and frozen.is_file()):
        raise ValueError("Incomplete frozen pagination attachments")
    plan_bytes = plan_path.read_bytes()
    if expected_digest is not None and hashlib.sha256(plan_bytes).hexdigest() != expected_digest:
        raise ValueError("Frozen pagination plan does not match the cached batch")
    raw = plan_bytes.decode("utf-8")
    plan = PaginationPlan.from_json(raw)
    # 早期本地全本计划没有 scope；原件摘要匹配且逐页覆盖完整时可恢复。
    if plan.scope == "unknown" and len(set(plan.source_pages)) == plan.source_count:
        plan = replace(plan, scope="document")
        raw = json.dumps({**json.loads(raw), "scope": "document"}, sort_keys=True, separators=(",", ":"))
    if plan.scope != "document" or plan.source_sha256 != sha256:
        raise ValueError("Frozen pagination plan does not identify the document")
    return raw, plan


async def find_current_batch_plan(db: DatabaseManager, data_dir: str, sha256: str) -> tuple[int, PaginationPlan] | None:
    """按文档当前页数跨档位查找冻结计划，优先使用有效批次，必要时复用待回收的最后一份。"""
    candidates = await db.fetchall(
        "SELECT p.id, p.tier, p.page_range, p.done_at, p.pagination_plan_sha256, d.page_count "
        "FROM parses p JOIN docs d ON d.sha256=p.sha256 "
        "WHERE p.sha256=? AND p.status IN (?, ?) AND (p.pagination_plan_sha256 IS NOT NULL OR d.file_type IN ('pdf', 'image')) "
        "ORDER BY (p.status=?) DESC, p.done_at DESC, p.id DESC",
        (sha256, PARSE_STATUS_DONE, PARSE_STATUS_SUPERSEDED, PARSE_STATUS_DONE),
    )
    for row in candidates:
        path = parse_batch_json_path(data_dir, sha256, row["tier"], row["page_range"], row["done_at"])
        try:
            saved = read_batch_plan(path, sha256, row["pagination_plan_sha256"])
        except (OSError, ValueError, RecursionError):
            continue
        if saved and saved[1].output_count == row["page_count"]:
            return row["id"], saved[1]
    return None


def _batch_image_source(path: str, sha256: str, middle: MiddleJson, frozen: bool) -> Path | ImagePaginationPlan | None:
    """多页截图使用本批次的冻结 PDF，单页图片用解析时的编码计划重放。"""
    if frozen:
        return parse_batch_derived_pdf_path(path)
    if SINGLE_PAGE_IMAGE_PLAN not in middle.extensions:
        return None
    from docvortex.document.image_pagination import ImagePaginationPlan

    plan = ImagePaginationPlan.from_dict(middle.extensions[SINGLE_PAGE_IMAGE_PLAN])
    if plan.page_count != 1 or plan.source_sha256 != sha256:
        raise ValueError("Single-page image plan does not match the cached document")
    return plan


def remove_parse_batch(json_path: str | Path) -> None:
    """保留正文占用该批次路径，直至绑定的 PDF 和计划回收完毕。"""
    parse_batch_derived_pdf_path(json_path).unlink(missing_ok=True)
    parse_batch_plan_path(json_path).unlink(missing_ok=True)
    Path(json_path).unlink(missing_ok=True)


def write_parse_payload(path: str | Path, payload: dict[str, Any]) -> None:
    """完整写入临时 JSON 后原子替换，保留现有编码。"""
    # 按内容哈希共享的缓存不绑定某个文件名，也不修改调用方的解析结果。
    extensions = payload.get("extensions")
    if isinstance(extensions, dict) and "source_file_suffix" in extensions:
        payload = {**payload, "extensions": {k: v for k, v in extensions.items() if k != "source_file_suffix"}}
    with atomic_output_path(Path(path)) as temporary, temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)


async def accessible_file_for_sha256(db: DatabaseManager, sha256: str) -> FileRow | None:
    """按更新时间寻找仍可访问的同内容源文件，跳过尚未刷新的失效路径。"""
    rows = cast(
        list[FileRow],
        await db.fetchall(
            "SELECT * FROM files WHERE sha256=? AND status=? ORDER BY updated_at DESC",
            (sha256, FILE_STATUS_ACTIVE),
        ),
    )
    for row in rows:
        if os.path.exists(row["path"]):
            return row
    return None


def filter_pages_by_user_range(pages: list[PageInfo], page_range: str) -> list[PageInfo]:
    """按用户的一基页码筛选缓存中的零基页面。"""
    requested_page_numbers = parse_page_range_set(page_range)
    return [page for page in pages if page.page_idx + 1 in requested_page_numbers]


def parse_batch_is_readable(data_dir: str, sha256: str, tier: Tier, batch: ParseRow) -> bool:
    """将可转换为当前协议且覆盖记录页范围的持久化批次视为有效缓存。"""
    json_path = parse_batch_json_path(data_dir, sha256, tier, batch["page_range"], batch["done_at"])
    try:
        read_batch_plan(json_path, sha256, batch.get("pagination_plan_sha256"))
        result = read_cached_middle_json(json_path)
        available = {page.page_idx + 1 for page in result.pages}
        return bool(available) and parse_page_range_set(batch["page_range"]) <= available
    except (OSError, ValueError, TypeError, RecursionError):
        return False


def load_pages_from_done_batches(
    data_dir: str,
    sha256: str,
    tier: Tier,
    done_rows: Sequence[ParseBatchRow],
    *,
    requested_page_numbers: set[int] | None = None,
    image_sources_by_page: dict[int, Path | ImagePaginationPlan | None] | None = None,
) -> list[PageInfo]:
    """读取当前或受支持的历史批次，保留最新重复页；损坏或未知缓存须重新解析。"""
    pages_by_page_idx: dict[int, PageInfo] = {}
    stale_page_numbers: set[int] = set()
    for row in reversed(done_rows):
        fpath = parse_batch_json_path(data_dir, sha256, tier, row["page_range"], row["done_at"])
        if not os.path.isfile(fpath):
            continue
        try:
            saved = read_batch_plan(fpath, sha256, row.get("pagination_plan_sha256"))
            parse_result = read_cached_middle_json(fpath)
            source = None
            if image_sources_by_page is not None:
                source = _batch_image_source(fpath, sha256, parse_result, saved is not None)
            for page in parse_result.pages:
                if image_sources_by_page is not None:
                    # 仅原文截图需要源坐标，正文和素材仍保留解析空间。
                    if requested_page_numbers is None or page.page_idx + 1 in requested_page_numbers:
                        page = source_page(page, parse_result.extensions)
                    image_sources_by_page[page.page_idx] = source
                pages_by_page_idx[page.page_idx] = page
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            stale_page_numbers.update(parse_page_range_set(row["page_range"]))
    uncovered_stale = stale_page_numbers - {index + 1 for index in pages_by_page_idx}
    if requested_page_numbers is not None:
        uncovered_stale &= requested_page_numbers
    if uncovered_stale:
        raise MineruError(
            "stale_cache", "Cached document protocol is outdated or invalid; reparse the source document.", "page_range"
        )
    return [pages_by_page_idx[page_idx] for page_idx in sorted(pages_by_page_idx)]


def parse_coverage(request_page_range: str, rows: list[ParseRow]) -> ParseCoverage:
    """统一计算请求页范围内的已完成、处理中和缺失覆盖。"""
    requested_page_numbers = parse_page_range_set(request_page_range)
    done_page_numbers: set[int] = set()
    active_page_numbers: set[int] = set()
    for row in rows:
        row_page_numbers = parse_page_range_set(row["page_range"]) & requested_page_numbers
        if row["status"] == PARSE_STATUS_DONE:
            done_page_numbers |= row_page_numbers
        elif row["status"] in {PARSE_STATUS_PENDING, PARSE_STATUS_PARSING}:
            active_page_numbers |= row_page_numbers
    active_page_numbers -= done_page_numbers
    missing_page_numbers = requested_page_numbers - done_page_numbers - active_page_numbers
    return ParseCoverage(
        done_page_range=_page_numbers_to_range_str(done_page_numbers),
        active_page_range=_page_numbers_to_range_str(active_page_numbers),
        missing_page_range=_page_numbers_to_range_str(missing_page_numbers),
    )


__all__ = [
    "accessible_file_for_sha256",
    "find_current_batch_plan",
    "filter_pages_by_user_range",
    "load_pages_from_done_batches",
    "parse_artifact_directory",
    "parse_batch_derived_pdf_path",
    "parse_batch_plan_path",
    "read_batch_plan",
    "remove_parse_batch",
    "reserve_parse_batch",
    "parse_batch_is_readable",
    "parse_batch_json_path",
    "parse_coverage",
    "write_parse_payload",
]
