"""Doclib 已抢占解析批次的执行、产物和索引更新。"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from contextlib import ExitStack
from typing import TYPE_CHECKING, cast
from urllib.parse import urlparse

import aiosqlite

from docvortex.options import LatexDelimitersConfig
from docvortex.schema import DocumentProperties

from ...filetypes import (
    IMAGE_EXTENSIONS,
    OFD_EXTENSIONS,
    OFFICE_EXTENSIONS,
    PAGE_RANGE_PARSE_EXTENSIONS,
    is_office_temp_lock_file,
)
from ...parser.api_client import _APITransportError, _V1APIError
from ...integrations.docvortex import read_source_properties
from ...parser.base import ParseResult
from ...parser.file_type import guess_suffix_by_path
from ...parser.pagination import PaginationPlan, get_pagination_options, prepare_pdf_for_mineru
from ...utils.atomic_file import atomic_output_path
from ...parser.page_range import (
    format_page_range as _page_numbers_to_range_str,
)
from ...parser.page_range import (
    parse_page_range_set,
)
from ...types import TIER_ORDER, Tier
from ..core.db import DatabaseManager
from ..parse_server_state import ParseServerHealth
from ..core.file_io import (
    metadata_to_doclib,
)
from ..core.fts import FTSManager
from ..core.fts_content import render_fts_text
from ..core.parse_artifacts import (
    accessible_file_for_sha256,
    parse_batch_json_path,
    parse_batch_derived_pdf_path,
    parse_batch_plan_path,
    read_batch_plan,
    remove_parse_batch,
    reserve_parse_batch,
    write_parse_payload,
)
from ..remote_api import resolve_remote_api_key
from ..rows import FileRow, ParseRow
from ..types import (
    PARSE_STATUS_DONE,
    PARSE_STATUS_FAILED,
    PARSE_STATUS_PARSING,
    PARSE_STATUS_PENDING,
    PARSE_STATUS_SUPERSEDED,
)
from . import parse_policy
from .config_svc import ConfigService
from .parse_errors import ParseFailure

logger = logging.getLogger("mineru.parse")


if TYPE_CHECKING:
    from ..telemetry import TelemetryService


def _now_ms() -> int:
    """返回当前毫秒时间，保持数据库状态与锁超时的原有单位。"""
    return int(time.time() * 1000)


class ParseExecutionService:
    """执行已抢占的解析批次，拥有传输、产物写出和索引更新。"""

    def __init__(
        self,
        db: DatabaseManager,
        fts: FTSManager,
        config_svc: ConfigService,
        data_dir: str,
        *,
        health: ParseServerHealth,
        latex_delimiters: LatexDelimitersConfig,
        telemetry_svc: TelemetryService | None = None,
    ) -> None:
        """保存此服务所需的显式依赖，不隐式组装另一侧服务。"""
        self.health = health
        self.latex_delimiters = latex_delimiters.model_copy(deep=True)
        self.db = db
        self.fts = fts
        self.config_svc = config_svc
        self.data_dir = os.path.expanduser(data_dir)
        self.telemetry_svc = telemetry_svc

    async def process_doc(self, task: ParseRow) -> bool:
        """执行已抢占的批次并写出产物，按原有边界更新元数据、索引和终态。"""
        task_start_ms = _now_ms()
        sha256 = task["sha256"]
        tier = task["tier"]
        page_range = task["page_range"]
        privacy = task.get("privacy", "local")

        # guard
        current = await self.db.fetchone("SELECT status FROM parses WHERE id=?", (task["id"],))
        if current is None or current["status"] != PARSE_STATUS_PARSING:
            return False

        # find the file
        file_row = await accessible_file_for_sha256(self.db, sha256)
        if file_row is None:
            await self._fail_task(task["id"], "no_accessible_file", "No active file found for this document")
            await self._record_parse_task_finished(
                task_start_ms,
                tier=tier,
                status="failed",
                error_code="no_accessible_file",
            )
            return False
        if is_office_temp_lock_file(file_row["path"]):
            await self._fail_task(task["id"], "file_type_unsupported", "Office temporary lock files are not supported")
            await self._record_parse_task_finished(
                task_start_ms,
                tier=tier,
                status="failed",
                error_code="file_type_unsupported",
            )
            return False
        # route parse based on tier
        via = "local"
        execute_start_ms = _now_ms()
        server_dim = "local(flash)" if tier == "flash" else "unknown"
        try:
            file_ext = await asyncio.to_thread(guess_suffix_by_path, file_row["path"])
            # 非 PDF 后缀按整本入队，首次入库可能还没有探明真实 PDF 页数。
            renamed_pdf = file_ext == "pdf" and Path(file_row["path"]).suffix.lower() != ".pdf"
            uncounted_pdf = renamed_pdf and task.get("coordinate_page_count") is None
            requested_range = "" if uncounted_pdf else page_range
            if renamed_pdf:
                file_row = cast(FileRow, {**file_row, "ext": "pdf"})
            with ExitStack() as stack:
                parse_file, parse_range, binding = await self._batch_pdf_input(
                    file_row, requested_range, stack, task.get("coordinate_page_count"), source_ext=file_ext
                )
                if tier == "flash":
                    logger.debug(
                        "Local flash parse started task_id=%s path=%s page_range=%s", task["id"], file_row["path"], parse_range
                    )
                    result = await self._parse_via_local(parse_file, tier, parse_range)
                    logger.debug(
                        "Local flash parse completed task_id=%s elapsed_ms=%d", task["id"], _now_ms() - execute_start_ms
                    )
                else:
                    result, via = await self._parse_via_api(parse_file, tier, parse_range, privacy)
                    server_dim = await self._telemetry_server_dim(via=via, tier=tier)
                if binding is not None:
                    if result.derived_pdf_bytes is not None:
                        raise ParseFailure("invalid_pagination_sidecar", "Parser split an already frozen PDF")
                    # 部分批次的页码已是全本派生坐标，截图也必须绑定同一份全本。
                    result.derived_pdf_bytes = Path(parse_file["path"]).read_bytes()
                    result.pagination_plan_json = binding
                    result.pagination_plan_sha256 = hashlib.sha256(binding.encode()).hexdigest()
                    result.middle_json.metadata.document = (
                        DocumentProperties()
                        if file_ext in IMAGE_EXTENSIONS
                        else read_source_properties(Path(file_row["path"]).read_bytes(), "pdf")
                    )
                plan = _validate_batch_result(
                    result,
                    file_ext=file_ext,
                    source_path=Path(file_row["path"]),
                    sha256=sha256,
                    page_range=requested_range,
                    parse_range=parse_range,
                    bound=binding is not None,
                )
        except ParseFailure as exc:
            await self._record_execute(
                execute_start_ms,
                tier=tier,
                server=server_dim,
                status="failed",
                error_code=exc.code,
            )
            await self._fail_task(task["id"], exc.code, exc.message)
            await self._record_parse_task_finished(task_start_ms, tier=tier, status="failed", error_code=exc.code)
            return False
        except _V1APIError as exc:
            await self._record_execute(
                execute_start_ms,
                tier=tier,
                server=server_dim,
                status="failed",
                error_code=exc.code,
            )
            await self._fail_task(task["id"], exc.code, exc.message[:500])
            await self._record_parse_task_finished(task_start_ms, tier=tier, status="failed", error_code=exc.code)
            return False
        except Exception as exc:
            logger.error(
                "Parse execution failed for task_id=%s path=%s tier=%s page_range=%s: %s",
                task["id"],
                file_row["path"],
                tier,
                page_range,
                exc,
                exc_info=(type(exc), exc, exc.__traceback__),
            )
            await self._record_execute(
                execute_start_ms,
                tier=tier,
                server=server_dim,
                status="failed",
                error_code="parse_failed",
            )
            await self._fail_task(task["id"], "parse_failed", str(exc)[:500])
            await self._record_parse_task_finished(task_start_ms, tier=tier, status="failed", error_code="parse_failed")
            return False
        await self._record_execute(execute_start_ms, tier=tier, server=server_dim, status="succeeded")

        export_payload = result.to_dict(skip_defaults=True)
        new_pages = export_payload["pages"]
        if not new_pages:
            await self._fail_task(task["id"], "parse_empty", "Parse completed but returned no pages")
            await self._record_parse_task_finished(task_start_ms, tier=tier, status="failed", error_code="parse_failed")
            return False

        persisted_page_range = page_range
        full_document_page_count: int | None = None
        if uncounted_pdf or file_ext not in PAGE_RANGE_PARSE_EXTENSIONS or result.derived_pdf_bytes is not None:
            actual_page_numbers = {page.page_idx + 1 for page in result.pages}
            persisted_page_range = _page_numbers_to_range_str(actual_page_numbers)
            full_document_page_count = plan.output_count if plan else max(actual_page_numbers)

        # save per-batch JSON (markdown is generated on read from /docs/{doc_ref}/content)
        write_start_ms = _now_ms()
        published_path = None
        try:
            with reserve_parse_batch(self.data_dir, sha256, tier, persisted_page_range, write_start_ms) as (
                json_path,
                done_at_ms,
            ):
                plan_digest = None
                if result.derived_pdf_bytes is not None:
                    with atomic_output_path(parse_batch_derived_pdf_path(json_path)) as temporary:
                        temporary.write_bytes(result.derived_pdf_bytes)
                    if result.pagination_plan_json is not None:
                        plan_bytes = result.pagination_plan_json.encode("utf-8")
                        with atomic_output_path(parse_batch_plan_path(json_path)) as temporary:
                            temporary.write_bytes(plan_bytes)
                        plan_digest = hashlib.sha256(plan_bytes).hexdigest()
                write_parse_payload(json_path, export_payload)
                published_path = json_path
            # 新解析与缓存重建使用相同的检索表示，在截断前排除图片载荷。
            md_text = render_fts_text(result.middle_json, latex_delimiters=self.latex_delimiters)

            # 原文件属性不受推理档位限制，先更新数据库和已有索引，再处理正文索引。
            await self._update_source_metadata(sha256, result, update_page_count=False)
            refreshed_doc = await self.db.fetchone("SELECT title, author FROM docs WHERE sha256=?", (sha256,))
            if refreshed_doc:
                file_row = cast(FileRow, {**file_row, **refreshed_doc})

            await self._maybe_update_docs_meta(sha256, tier)
            done_update = (
                "UPDATE parses SET status=?, page_range=?, done_at=?, locked_at=NULL, via=?, updated_at=?, "
                "pagination_plan_sha256=? WHERE id=?",
                (PARSE_STATUS_DONE, persisted_page_range, done_at_ms, via, done_at_ms, plan_digest, task["id"]),
            )
            statements = [
                done_update,
                *self.fts.replacement_statements(
                    sha256=sha256,
                    tier=tier,
                    text=md_text,
                    title=file_row.get("title") or "",
                    author=file_row.get("author") or "",
                    keep_higher_or_equal=True,
                ),
            ]
            if file_ext == "pdf" and plan is None:
                physical_count = metadata_to_doclib(result.middle_json.metadata)["page_count"]
                if physical_count is not None:
                    statements.insert(
                        0,
                        (
                            "UPDATE docs SET page_count=? WHERE sha256=? AND (page_count IS NULL OR page_count < ?)",
                            (physical_count, sha256, physical_count),
                        ),
                    )
            if full_document_page_count is not None:
                statements.insert(
                    0,
                    (
                        "UPDATE docs SET page_count=?, updated_at=? WHERE sha256=?",
                        (full_document_page_count, done_at_ms, sha256),
                    ),
                )

            if (
                plan is not None
                or file_ext in IMAGE_EXTENSIONS
                or uncounted_pdf
                or (file_ext == "pdf" and task.get("coordinate_page_count") is not None)
            ):
                validate = partial(
                    self._publish_coordinates,
                    task=task,
                    source_ext=file_ext,
                    uncounted_pdf=uncounted_pdf,
                    plan=plan,
                    plan_json=result.pagination_plan_json,
                    persisted_range=persisted_page_range,
                )
                await self.db.execute_atomic(statements, before=validate)
            else:
                await self.db.execute_atomic(statements)
        except (Exception, asyncio.CancelledError) as exc:
            if isinstance(exc, asyncio.CancelledError):
                status = await self.db.fetchone("SELECT status FROM parses WHERE id=?", (task["id"],))
                if status and status["status"] == PARSE_STATUS_DONE:
                    raise
            # 正文和冻结文件同时失效；取消继续传给 worker 的生命周期管理。
            if published_path is not None:
                remove_parse_batch(published_path)
            logger.exception("Failed to persist parse batch %s", task["id"])
            code = exc.code if isinstance(exc, ParseFailure) else "parse_json_write_failed"
            await self._fail_task(task["id"], code, str(exc)[:500])
            if isinstance(exc, asyncio.CancelledError):
                raise
            await self._record_write(
                write_start_ms,
                tier=tier,
                status="failed",
                error_code=code,
            )
            await self._record_parse_task_finished(
                task_start_ms,
                tier=tier,
                status="failed",
                error_code=code,
            )
            return False

        await self._record_write(write_start_ms, tier=tier, status="succeeded")
        await self._record_count("parse_task.files.count", dimensions={"tier": tier})
        await self._record_count("parse_task.pages.count", value=len(new_pages), dimensions={"tier": tier})
        await self._record_parse_task_finished(task_start_ms, tier=tier, status="succeeded")
        return True

    async def _publish_coordinates(
        self,
        conn: aiosqlite.Connection,
        *,
        task: ParseRow,
        source_ext: str,
        uncounted_pdf: bool,
        plan: PaginationPlan | None,
        plan_json: str | None,
        persisted_range: str,
    ) -> None:
        """在发布锁内核对坐标版本，并在首次切换全本坐标时翻译所有活动批次。"""
        sha = task["sha256"]
        cursor = await conn.execute(
            "SELECT p.status, p.page_range, d.page_count FROM parses p JOIN docs d ON p.sha256=d.sha256 WHERE p.id=?",
            (task["id"],),
        )
        current = await cursor.fetchone()
        if current is None or current["status"] != PARSE_STATUS_PARSING:
            raise ParseFailure("stale_cache", "Parse batch is no longer active")
        count = current["page_count"]
        claimed = task.get("coordinate_page_count")
        if plan is None:
            # 单页图片可能在另一个档位发布多页计划前已经开始解析。
            if (source_ext in IMAGE_EXTENSIONS and (count or 1) > 1) or (
                (uncounted_pdf or claimed is not None) and claimed != count
            ):
                raise ParseFailure("stale_cache", "Document pagination changed during parsing")
            return
        # 整图和未取得页数的整本输入都可能用一页占位，首次发布时以实际全本范围替换。
        whole_document = (uncounted_pdf and count is None) or (plan.kind == "image" and count in (None, 1))
        if plan.output_count > plan.source_count and (whole_document or count == plan.source_count):
            cursor = await conn.execute(
                "SELECT id, page_range, status, tier FROM parses WHERE sha256=? AND status IN (?, ?, ?) AND id<>?",
                (sha, PARSE_STATUS_PENDING, PARSE_STATUS_PARSING, PARSE_STATUS_DONE, task["id"]),
            )
            for row in await cursor.fetchall():
                translated = persisted_range if whole_document else plan.translate(row["page_range"])
                if not whole_document and translated == row["page_range"]:
                    continue
                if row["status"] == PARSE_STATUS_DONE:
                    # 旧正文中的页号已失效，后续请求须在冻结本上补齐这些页。
                    await conn.execute("UPDATE parses SET status=? WHERE id=?", (PARSE_STATUS_SUPERSEDED, row["id"]))
                    await conn.execute("DELETE FROM fts_contents WHERE sha256=? AND tier=?", (sha, row["tier"]))
                else:
                    await conn.execute("UPDATE parses SET page_range=? WHERE id=?", (translated, row["id"]))
            return
        if whole_document:
            return
        if count != plan.output_count or (plan.kind == "pdf" and current["page_range"] != persisted_range):
            raise ParseFailure("stale_cache", "Batch page coordinates changed during parsing")
        if claimed == count:
            return
        # 两个任务可能都从原件独立生成了冻结计划，页数相同仍须核对切点。
        cursor = await conn.execute(
            "SELECT tier, page_range, done_at, pagination_plan_sha256 FROM parses WHERE sha256=? AND status IN (?, ?) "
            "ORDER BY done_at DESC, id DESC",
            (sha, PARSE_STATUS_DONE, PARSE_STATUS_SUPERSEDED),
        )
        for row in await cursor.fetchall():
            path = parse_batch_json_path(self.data_dir, sha, row["tier"], row["page_range"], row["done_at"])
            try:
                saved = read_batch_plan(path, sha, row["pagination_plan_sha256"])
            except (OSError, ValueError, RecursionError) as exc:
                raise ParseFailure("stale_cache", "Invalid frozen pagination plan") from exc
            if saved and saved[1].output_count == count:
                if saved[0] != plan_json:
                    raise ParseFailure("stale_cache", "Concurrent parse used different pagination cuts")
                return
        raise ParseFailure("stale_cache", "Document pagination binding is no longer available")

    async def _batch_pdf_input(
        self, file_row: FileRow, page_range: str, stack: ExitStack, coordinate_count: int | None, *, source_ext: str
    ) -> tuple[FileRow, str, str | None]:
        """复用图片和 PDF 的已发布全本坐标，首次局部 PDF 解析按原件选页。"""
        path = Path(file_row["path"])
        is_image = source_ext in IMAGE_EXTENSIONS
        if not is_image and source_ext != "pdf":
            return file_row, page_range, None
        sha256 = file_row["sha256"]
        doc = await self.db.fetchone("SELECT page_count FROM docs WHERE sha256=?", (sha256,))
        if not doc or not (count := doc.get("page_count")):
            return file_row, page_range, None
        if is_image and count == 1:
            return file_row, page_range, None

        # 页数已切换到派生坐标后，后续按页重试或提升档位直接使用已有全本。
        rows = await self.db.fetchall(
            "SELECT tier, page_range, done_at, pagination_plan_sha256 FROM parses WHERE sha256=? AND status IN (?, ?) "
            "ORDER BY done_at DESC, id DESC",
            (sha256, PARSE_STATUS_DONE, PARSE_STATUS_SUPERSEDED),
        )
        stale_error = None
        for row in rows:
            batch = parse_batch_json_path(self.data_dir, sha256, row["tier"], row["page_range"], row["done_at"])
            frozen = parse_batch_derived_pdf_path(batch)
            try:
                saved = read_batch_plan(batch, sha256, row["pagination_plan_sha256"])
                if saved is None:
                    continue
                raw, plan = saved
                if (plan.kind == "image") != is_image:
                    raise ValueError("Frozen pagination plan has a different source type")
                if plan.output_count != count:
                    continue
                frozen_bytes = frozen.read_bytes()
                plan.validate_pdf(frozen_bytes)
            except (ValueError, OSError, RecursionError) as exc:
                stale_error = exc
                continue
            resolved = page_range
            if is_image:
                # 图片只支持整本，入队时的估计范围不能截断已有切片。
                resolved = ""
            elif page_range in {"", "all"}:
                resolved = f"1-{plan.output_count}"
            elif coordinate_count == plan.source_count:
                resolved = plan.translate(page_range)
            return _temporary_pdf_input(file_row, frozen_bytes, stack), resolved, raw

        if stale_error is not None:
            raise ParseFailure("stale_cache", "Cached pagination attachments are invalid") from stale_error
        if is_image:
            raise ParseFailure("stale_cache", "Multi-page image requires the missing frozen PDF")
        if rows:
            # 两个附件同时丢失时，源 PDF 页数仍可证明派生坐标不能用于原件。
            from docvortex.document.pdf import PDFDocument

            with PDFDocument(str(path)) as original:
                if original.page_count < count:
                    raise ParseFailure("stale_cache", "Derived page range requires the missing frozen PDF")
        if page_range in {"", "all"}:
            page_range = f"1-{count}"
        selected = parse_page_range_set(page_range)
        if len(selected) == count and min(selected) == 1 and max(selected) == count:
            return file_row, page_range, None
        # 首次局部解析按原件选页，再用映射提交对应切片；普通 PDF 沿用原路径。
        options = get_pagination_options()
        if options is None:
            return file_row, page_range, None
        source_bytes = await asyncio.to_thread(path.read_bytes)
        prepared = await asyncio.to_thread(prepare_pdf_for_mineru, source_bytes, options=options)
        if not prepared.paginated or prepared.plan_json is None:
            return file_row, page_range, None
        derived_range = PaginationPlan.from_json(prepared.plan_json).translate(page_range)
        if not derived_range:
            raise ParseFailure("page_range_invalid", f"No source pages matched {page_range}")
        return _temporary_pdf_input(file_row, prepared.pdf_bytes, stack), derived_range, prepared.plan_json

    async def _parse_via_local(
        self,
        file_row: FileRow,
        tier: Tier,
        page_range: str,
    ) -> ParseResult:
        """调用本地解析器，整本格式不传递内部缓存页范围。"""
        from ...parser import parse

        file_ext = file_row.get("ext") or Path(file_row["path"]).suffix.lower().lstrip(".")
        parser_page_range = page_range if file_ext in PAGE_RANGE_PARSE_EXTENSIONS else ""
        result = await asyncio.to_thread(
            parse,
            file_row["path"],
            tier=tier,
            page_range=parser_page_range,
        )
        return result

    async def _parse_via_api(
        self,
        file_row: FileRow,
        tier: Tier,
        page_range: str,
        privacy: str,
    ) -> tuple[ParseResult, str]:
        """调用已选择的本地或远端 API，保留传输错误及源页号映射语义。"""
        from ...parser.api_client import MinerUApiParser

        base_url, api_key, via = await self._resolve_api_target(privacy, tier)

        # resolve and validate tier against server capabilities
        resolved_tier = self._resolve_tier(tier, via)

        parser = MinerUApiParser(
            api_url=base_url,
            api_key=api_key,
            tier=resolved_tier,
            include_images=Path(file_row["path"]).suffix.lower().lstrip(".") in (OFFICE_EXTENSIONS | OFD_EXTENSIONS),
        )
        try:
            file_ext = file_row.get("ext") or Path(file_row["path"]).suffix.lower().lstrip(".")
            parser_page_range = ""
            if file_ext in PAGE_RANGE_PARSE_EXTENSIONS:
                sha256 = file_row.get("sha256")
                doc = await self.db.fetchone("SELECT page_count FROM docs WHERE sha256=?", (sha256,)) if sha256 else None
                parser_page_range = _api_page_range(page_range, doc.get("page_count") if doc else None)
            result = await parser.parse_async(file_row["path"], page_range=parser_page_range)
        except _APITransportError as exc:
            if via == "remote":
                code = "remote_timeout" if exc.timed_out else "remote_unreachable"
                target = "Remote API"
            else:
                code = "parse_server_unavailable"
                target = "Local parse-server"
            raise ParseFailure(
                code,
                f"{target} transport failed during {exc.stage} after {exc.attempts} attempt(s) ({type(exc.cause).__name__}).",
            ) from exc
        if file_ext in PAGE_RANGE_PARSE_EXTENSIONS and result.derived_pdf_bytes is None and page_range not in {"", "all"}:
            _remap_api_result_pages_to_page_range(result, page_range)
        return result, via

    def _resolve_tier(self, tier: Tier, via: str) -> Tier:
        """校验目标服务已公布的档位能力，不静默切换用户请求。"""
        health = self.health
        if via == "remote":
            supported = health.remote.probe.tiers
        else:
            supported = health.local.probe.tiers

        if not supported:
            raise ParseFailure("engine_unavailable", "Parse-server health status unknown, cannot validate tier")

        if tier not in supported:
            raise ParseFailure("tier_mismatch", f"Tier '{tier}' not supported by parse-server. Available: {supported}")
        return tier

    async def _resolve_api_target(self, privacy: str, tier: Tier) -> tuple[str, str | None, str]:
        """根据显式隐私设置和健康状态选择目标，保持远端转本地的既有回退。"""
        health = self.health

        if privacy == "remote":
            url = cast(str, await self.config_svc.get("parse_server.remote.url"))
            api_key = (await resolve_remote_api_key(self.config_svc)).value
            if not health.remote.probe.healthy:
                if health.remote.probe.error_code == "invalid_api_key":
                    raise ParseFailure(
                        "invalid_api_key",
                        parse_policy.probe_error_message(
                            "Remote parse-server authentication failed", health.remote.probe.error_msg
                        ),
                        "parse_server.remote.api_key",
                    )
                # try fallback to local
                local_mode = (await self.config_svc.get("parse_server.local.mode")) or "disabled"
                if local_mode != "disabled" and health.local.probe.healthy:
                    local_url = _local_parse_server_url(local_mode, health)
                    if local_url:
                        return local_url, await _local_parse_server_api_key(self.config_svc), "local"
                raise ParseFailure("parse_server_unavailable", "Remote parse-server unavailable and no local fallback")
            return url, api_key, "remote"

        # privacy == local
        local_mode = (await self.config_svc.get("parse_server.local.mode")) or "disabled"
        if local_mode == "disabled":
            raise ParseFailure("no_engine", "Local parse-server is disabled. Use --tier flash or --remote.")

        local_url = _local_parse_server_url(local_mode, health)
        if local_url is None:
            raise ParseFailure("engine_unavailable", "Local parse-server URL not configured.")

        if not health.local.probe.healthy:
            if local_mode == "self_hosted" and health.local.probe.error_code == "invalid_api_key":
                raise ParseFailure(
                    "invalid_api_key",
                    parse_policy.probe_error_message(
                        "Local self-hosted parse-server authentication failed", health.local.probe.error_msg
                    ),
                    "parse_server.local.self_hosted_api_key",
                )
            raise ParseFailure("engine_unavailable", "Local parse-server is not ready. Please wait or check server status.")

        api_key = await _local_parse_server_api_key(self.config_svc)
        return local_url, api_key, "local"

    async def _fail_task(self, task_id: int, code: str, message: str) -> None:
        """记录执行失败并解除批次锁，保持原有错误码与消息。"""
        now = _now_ms()
        await self.db.execute(
            "UPDATE parses SET status=?, error_code=?, error_msg=?, locked_at=NULL, updated_at=? WHERE id=?",
            (PARSE_STATUS_FAILED, code, message, now, task_id),
        )

    async def _telemetry_server_dim(self, *, via: str, tier: Tier) -> str:
        """根据实际执行目标和档位生成既有服务维度。"""
        if tier == "flash":
            return "local(flash)"
        if via == "local":
            local_mode = (await self.config_svc.get("parse_server.local.mode")) or "disabled"
            if local_mode == "managed":
                return "local(managed)"
            if local_mode == "self_hosted":
                return "local(self-hosted)"
            return "unknown"
        if via == "remote":
            url = cast(str | None, await self.config_svc.get("parse_server.remote.url"))
            return "remote(official)" if _is_official_remote_url(url or "") else "remote(custom)"
        return "unknown"

    async def _record_parse_task_finished(
        self,
        start_ms: int,
        *,
        tier: str,
        status: str,
        error_code: str | None = None,
    ) -> None:
        """记录批次结束计数、耗时与错误维度。"""
        dimensions = {"status": status, "tier": tier}
        if error_code:
            dimensions["error_code"] = error_code
        await self._record_count("parse_task.finished.count", dimensions=dimensions)
        await self._record_duration("parse_task.duration_bucket.count", start_ms, dimensions=dimensions)

    async def _record_execute(
        self,
        start_ms: int,
        *,
        tier: str,
        server: str,
        status: str,
        error_code: str | None = None,
    ) -> None:
        """记录解析执行阶段的计数和耗时。"""
        dimensions = {"status": status, "tier": tier, "server": server}
        if error_code:
            dimensions["error_code"] = error_code
        await self._record_count("parse_task.execute.count", dimensions=dimensions)
        await self._record_duration("parse_task.execute_duration_bucket.count", start_ms, dimensions=dimensions)

    async def _record_write(
        self,
        start_ms: int,
        *,
        tier: str,
        status: str,
        error_code: str | None = None,
    ) -> None:
        """记录产物写出阶段的计数和耗时。"""
        dimensions = {"status": status, "tier": tier}
        if error_code:
            dimensions["error_code"] = error_code
        await self._record_count("parse_task.write.count", dimensions=dimensions)
        await self._record_duration("parse_task.write_duration_bucket.count", start_ms, dimensions=dimensions)

    async def _update_source_metadata(self, sha256: str, result: ParseResult, *, update_page_count: bool = True) -> None:
        """使用原文档属性补齐数据库与已有索引，空字段不清除旧值。"""
        values = metadata_to_doclib(result.middle_json.metadata)
        await self.db.execute(
            "UPDATE docs SET title=COALESCE(?,title), author=COALESCE(?,author), "
            "subject=COALESCE(?,subject), keywords=COALESCE(?,keywords), language=COALESCE(?,language), "
            "updated_at=? WHERE sha256=?",
            (values["title"], values["author"], values["subject"], values["keywords"], values["language"], _now_ms(), sha256),
        )
        await self.db.execute(
            "UPDATE fts_contents SET title=COALESCE((SELECT title FROM docs WHERE sha256=?),''), "
            "author=COALESCE((SELECT author FROM docs WHERE sha256=?),'') WHERE sha256=?",
            (sha256, sha256, sha256),
        )
        if (
            update_page_count
            and result.derived_pdf_bytes is None
            and result.middle_json.metadata.file_suffix == "pdf"
            and values["page_count"] is not None
        ):
            await self.db.execute(
                "UPDATE docs SET page_count=? WHERE sha256=? AND (page_count IS NULL OR page_count < ?)",
                (values["page_count"], sha256, values["page_count"]),
            )

    async def _maybe_update_docs_meta(self, sha256: str, tier: Tier) -> None:
        """按档位更新文档元数据标记并清理已恢复的错误。"""
        doc = await self.db.fetchone("SELECT meta_tier FROM docs WHERE sha256=?", (sha256,))
        if doc is None:
            return
        existing_tier = doc.get("meta_tier")
        now = _now_ms()
        if existing_tier and TIER_ORDER.get(existing_tier, -1) >= TIER_ORDER.get(tier, -1):
            await self.db.execute(
                "UPDATE docs SET error_code=NULL, error_msg=NULL, updated_at=? WHERE sha256=?",
                (now, sha256),
            )
            return

        # for now just update meta_tier; full metadata update comes when
        # engine provides richer output
        await self.db.execute(
            "UPDATE docs SET meta_tier=?, error_code=NULL, error_msg=NULL, updated_at=? WHERE sha256=?",
            (tier, now, sha256),
        )

    async def _record_count(self, metric_name: str, *, value: int = 1, dimensions: dict[str, str] | None = None) -> None:
        """通过显式指标接口记录计数，未配置时跳过。"""
        if self.telemetry_svc is not None:
            await self.telemetry_svc.record_count(metric_name, value=value, dimensions=dimensions)

    async def _record_duration(self, metric_name: str, start_ms: int, *, dimensions: dict[str, str] | None = None) -> None:
        """通过显式指标接口记录非负毫秒耗时。"""
        if self.telemetry_svc is not None:
            await self.telemetry_svc.record_duration_bucket(
                metric_name, duration_ms=max(0, _now_ms() - start_ms), dimensions=dimensions
            )


def _api_page_range(page_range: str, page_count: int | None) -> str:
    """全文请求省略范围，避免托管端拒绝覆盖全文的显式区间。"""
    if page_count is not None and parse_page_range_set(page_range) == set(range(1, page_count + 1)):
        return ""
    return page_range


def _temporary_pdf_input(file_row: FileRow, pdf_bytes: bytes, stack: ExitStack) -> FileRow:
    """任务独占已校验的全本 PDF，直至推理结束并取回附件；旧批次可独立回收。"""
    path = Path(stack.enter_context(TemporaryDirectory())) / Path(file_row["path"]).with_suffix(".pdf").name
    path.write_bytes(pdf_bytes)
    return cast(FileRow, {**file_row, "path": str(path), "ext": "pdf", "filename": path.name})


def _validate_batch_result(
    result: ParseResult,
    *,
    file_ext: str,
    source_path: Path,
    sha256: str,
    page_range: str,
    parse_range: str,
    bound: bool,
) -> PaginationPlan | None:
    """核对实际覆盖、原件身份及全本范围后，才允许写入全局缓存。"""
    plan = None
    actual = [page.page_idx + 1 for page in result.pages]
    if result.derived_pdf_bytes is not None or result.pagination_plan_json is not None:
        try:
            if result.pagination_plan_json is None or result.derived_pdf_bytes is None:
                raise ValueError("Incomplete pagination attachments")
            plan = PaginationPlan.from_json(result.pagination_plan_json)
            plan.validate_pdf(result.derived_pdf_bytes)
            if (
                plan.scope != "document"
                or plan.source_sha256 != sha256
                or (plan.kind == "image" and file_ext not in IMAGE_EXTENSIONS)
                or (plan.kind == "pdf" and file_ext != "pdf")
            ):
                raise ValueError("Pagination plan is not bound to the complete source document")
            if not bound and file_ext == "pdf":
                if page_range not in ("", "all") and parse_page_range_set(page_range) != set(range(1, plan.source_count + 1)):
                    raise ValueError("Selection-local pagination cannot establish document coordinates")
                from docvortex.document.pdf import PDFDocument

                with PDFDocument(source_path.read_bytes()) as source:
                    if source.page_count != plan.source_count:
                        raise ValueError("Pagination source page count differs from original")
        except (ValueError, RecursionError) as exc:
            raise ParseFailure("invalid_pagination_sidecar", str(exc)) from exc
    expected = None
    if plan and (not bound or plan.kind == "image"):
        expected = range(1, plan.output_count + 1)
    elif file_ext in PAGE_RANGE_PARSE_EXTENSIONS and parse_range not in ("", "all"):
        expected = sorted(parse_page_range_set(parse_range))
    if actual and expected is not None and actual != list(expected):
        raise ParseFailure("parse_page_remap_failed", f"Returned pages do not cover the requested range {parse_range}")
    return plan


def _remap_api_result_pages_to_page_range(result: ParseResult, page_range: str) -> None:
    """先校验全部映射，再同时更新正文与布局几何的源页号。"""
    if not result.pages:
        return
    requested_page_numbers = sorted(parse_page_range_set(page_range))
    actual_page_numbers = [page.page_idx + 1 for page in result.pages]
    if actual_page_numbers == requested_page_numbers:
        return
    if result.middle_json.is_full_document:
        from docvortex.document.pdf.layout import LAYOUT_EXTENSION, remap_layout_geometry

        requested_page_number_set = set(requested_page_numbers)
        if len(set(actual_page_numbers)) != len(actual_page_numbers) or not requested_page_number_set <= set(
            actual_page_numbers
        ):
            raise ParseFailure(
                "parse_page_remap_failed",
                (
                    "Full parse result does not cover requested page_range: "
                    f"requested={page_range}, returned={actual_page_numbers}"
                ),
            )
        extensions = result.middle_json.extensions
        geometry = None
        if LAYOUT_EXTENSION in extensions:
            try:
                geometry = remap_layout_geometry(extensions[LAYOUT_EXTENSION], list(range(len(result.pages))))
                geometry_by_page_idx = {page["page_idx"]: page for page in geometry["pages"]}
                geometry["pages"] = [geometry_by_page_idx[page_no - 1] for page_no in requested_page_numbers]
            except (ValueError, TypeError, KeyError) as exc:
                raise ParseFailure(
                    "parse_page_remap_failed",
                    f"Cannot crop PDF layout geometry for page_range={page_range}: {exc}",
                ) from exc

        pages_by_page_number = {page.page_idx + 1: page for page in result.pages}
        selected_pages = [pages_by_page_number[page_no] for page_no in requested_page_numbers]
        result.middle_json.pages[:] = selected_pages
        result.middle_json.is_full_document = False
        if geometry is not None:
            extensions[LAYOUT_EXTENSION] = geometry
        return
    if len(requested_page_numbers) != len(result.pages):
        raise ParseFailure(
            "parse_page_remap_failed",
            (
                "Parse result page count does not match requested page_range: "
                f"requested={page_range}, returned={actual_page_numbers}"
            ),
        )
    from docvortex.document.pdf.layout import LAYOUT_EXTENSION, remap_layout_geometry

    page_index_map = [page_no - 1 for page_no in requested_page_numbers]
    extensions = result.middle_json.extensions
    geometry = None
    if LAYOUT_EXTENSION in extensions:
        try:
            geometry = remap_layout_geometry(extensions[LAYOUT_EXTENSION], page_index_map)
        except (ValueError, TypeError, KeyError) as exc:
            raise ParseFailure(
                "parse_page_remap_failed",
                f"Cannot remap PDF layout geometry for page_range={page_range}: {exc}",
            ) from exc

    # 所有可能失败的映射先完成，避免异常时正文与几何只更新一部分。
    for page, page_idx in zip(result.pages, page_index_map, strict=True):
        page.page_idx = page_idx
    if geometry is not None:
        extensions[LAYOUT_EXTENSION] = geometry


def _local_parse_server_url(mode: str, health: object) -> str | None:
    """按本地运行模式选取既有服务地址。"""
    if mode == "managed":
        return getattr(health, "managed_url", None)
    if mode == "self_hosted":
        return getattr(health, "self_hosted_url", None)
    return None


async def _local_parse_server_api_key(config_svc: ConfigService) -> str | None:
    """读取本地自托管认证配置，托管服务沿用空认证。"""
    return (await config_svc.get("parse_server.local.self_hosted_api_key")) or None


def _is_official_remote_url(url: str) -> bool:
    """仅按官方主机及子域判断遥测目标分类。"""
    host = urlparse(url).hostname or ""
    host = host.lower().rstrip(".")
    return host in {"mineru.net", "mineru.org.cn"} or host.endswith(".mineru.net") or host.endswith(".mineru.org.cn")


__all__ = ["ParseExecutionService"]
