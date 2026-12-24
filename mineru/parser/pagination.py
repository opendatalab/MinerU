"""统一准备 MinerU 解析、预览及截图所用的分页 PDF。"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from io import BytesIO
from dataclasses import asdict, dataclass
from types import EllipsisType
from typing import TYPE_CHECKING, Literal

from loguru import logger

if TYPE_CHECKING:
    from docvortex.document.image_pagination import ImagePaginationOptions

from ..integrations.docvortex import translate_document_errors


SINGLE_PAGE_IMAGE_PLAN = "mineru_single_page_image_plan"
_PDF_PAGINATION_DISABLED = ContextVar[bool]("_PDF_PAGINATION_DISABLED", default=False)


@contextmanager
def disable_pdf_pagination() -> Iterator[None]:
    """在当前解析上下文内沿用整本 PDF 不分页的决定。"""
    token = _PDF_PAGINATION_DISABLED.set(True)
    try:
        yield
    finally:
        _PDF_PAGINATION_DISABLED.reset(token)


@dataclass(frozen=True)
class PreparedPaginatedPdf:
    """保存独立 PDF 字节和可选冻结计划，页数为零表示未探测。"""

    pdf_bytes: bytes
    paginated: bool
    source_kind: Literal["image", "pdf"]
    strategy: str | None = None
    plan_json: str | None = None
    plan_sha256: str | None = None
    source_page_count: int = 1
    output_page_count: int = 1


@dataclass(frozen=True)
class PaginationPlan:
    """校验附件身份和页映射，供远程结果及持久化缓存共用。"""

    source_sha256: str
    source_count: int
    output_count: int
    source_pages: tuple[int, ...]
    scope: str
    kind: Literal["image", "pdf"]

    @classmethod
    def from_json(cls, raw: str) -> PaginationPlan:
        """从 PDF 映射或图片切点恢复有序源页号，不执行分页算法。"""
        plan = json.loads(raw)
        if not isinstance(plan, dict):
            raise ValueError("Pagination plan must be an object")
        image = "cuts" in plan
        identity = plan.get("source_sha256" if image else "source_pdf_sha256")
        if not isinstance(identity, str) or not re.fullmatch(r"[0-9a-f]{64}", identity):
            raise ValueError("Invalid pagination source identity")
        if image:
            cuts = plan["cuts"]
            version, axis = plan.get("schema_version", 1), plan.get("axis", "y")
            if type(version) is not int or (version, axis) not in ((1, "y"), (2, "x")):
                raise ValueError("Invalid image pagination axis or schema")
            extent = plan.get("width_px" if axis == "x" else "height_px")
            if (
                not isinstance(cuts, list)
                or len(cuts) < 2
                or type(extent) is not int
                or any(type(n) is not int for n in cuts)
                or cuts[0] != 0
                or cuts[-1] != extent
                or any(a >= b for a, b in zip(cuts, cuts[1:]))
            ):
                raise ValueError("Invalid image pagination cuts")
            return cls(identity, 1, len(cuts) - 1, (1,) * (len(cuts) - 1), "document", "image")
        source, output = plan.get("source_page_count"), plan.get("output_page_count")
        if type(source) is not int or type(output) is not int or min(source, output) < 1:
            raise ValueError("Invalid PDF pagination page counts")
        mappings = plan.get("page_mappings")
        if not isinstance(mappings, list) or len(mappings) != output:
            raise ValueError("Incomplete PDF pagination mappings")
        pages = []
        for index, item in enumerate(mappings):
            if (
                not isinstance(item, dict)
                or type(item.get("output_page_index")) is not int
                or item["output_page_index"] != index
                or type(item.get("source_page_index")) is not int
                or not 0 <= item["source_page_index"] < source
            ):
                raise ValueError("Invalid PDF pagination mapping")
            pages.append(item["source_page_index"] + 1)
        scope = plan.get("scope", "unknown")
        if scope not in ("selection", "document", "unknown") or pages != sorted(pages):
            raise ValueError("Invalid PDF pagination scope or page order")
        if scope == "document" and len(set(pages)) != source:
            raise ValueError("Document pagination must cover every source page")
        return cls(identity, source, output, tuple(pages), scope, "pdf")

    def translate(self, page_range: str) -> str:
        """按冻结映射把一基源页范围换算为一基派生页范围。"""
        from .page_range import format_page_range, parse_page_range_set

        selected = parse_page_range_set(page_range)
        return format_page_range(index for index, source in enumerate(self.source_pages, 1) if source in selected)

    def validate_pdf(self, data: bytes) -> None:
        """验证冻结 PDF 魔数和实际可打开的页数，统一损坏附件错误。"""
        from docvortex.document.pdf import PDFDocument
        from pypdfium2 import PdfiumError

        if not data.startswith(b"%PDF-"):
            raise ValueError("Invalid pagination PDF header")
        try:
            with PDFDocument(data) as document:
                if document.page_count != self.output_count:
                    raise ValueError("Pagination PDF page count differs from plan")
        except PdfiumError as exc:
            raise ValueError("Invalid pagination PDF") from exc


def get_pagination_options() -> ImagePaginationOptions | None:
    """按次读取分页开关和高度上限，关闭时不探测 PDF。"""
    mode = os.environ.get("MINERU_LONG_PAGE_PAGINATION", "auto").strip().lower()
    if mode in {"none", "off", "0", "false"}:
        return None
    if mode not in {"auto", "on", "1", "true", "yes"}:
        raise ValueError(f"Invalid MINERU_LONG_PAGE_PAGINATION: {mode!r}")
    from docvortex.document.image_pagination import ImagePaginationOptions

    height = os.environ.get("MINERU_LONG_PAGE_MAX_HEIGHT_PX")
    if height is None:
        return ImagePaginationOptions()
    try:
        return ImagePaginationOptions(max_page_height_px=int(height))
    except ValueError as exc:
        raise ValueError("MINERU_LONG_PAGE_MAX_HEIGHT_PX must be an integer >= 64") from exc


def prepare_image_for_mineru(
    image_bytes: bytes, *, options: ImagePaginationOptions | None | EllipsisType = ...
) -> PreparedPaginatedPdf:
    """转换图片；省略选项时使用宿主配置，显式 None 保留旧单页编码。"""
    if options is ...:
        options = get_pagination_options()
    strategy = "legacy"
    if options is not None:
        from docvortex.document.image_pagination import prepare_image_pdf

        try:
            with translate_document_errors():
                prepared = prepare_image_pdf(image_bytes, pagination=options)
        except ValueError as exc:
            # 共用解码器已检查像素预算；只对多帧输入恢复旧的首帧转换。
            if str(exc) != "Image pagination supports single-frame sources only":
                raise
            strategy = "legacy_multiframe"
        else:
            plan = prepared.plan
            return PreparedPaginatedPdf(
                prepared.pdf_bytes,
                plan.page_count > 1,
                "image",
                plan.status,
                plan.to_json(),
                plan.sha256,
                output_page_count=plan.page_count,
            )
    from docvortex.document.pdf import PDFDocument

    with PDFDocument.from_image(image_bytes) as document:
        return PreparedPaginatedPdf(document.bytes, False, "image", strategy=strategy)


def _log_unreadable_pdf_structure(reason: str | None, source_page_count: int | None, source_sha256: str) -> None:
    """仅在结构不可读时记录触发回退的 PDF 页数和短指纹。"""
    if reason == "unreadable_pdf_structure":
        logger.warning(
            "PDF pagination skipped: reason={reason} source_page_count={source_page_count} "
            "source_sha256_prefix={source_sha256_prefix}",
            reason=reason,
            source_page_count=source_page_count or 0,
            source_sha256_prefix=source_sha256[:12],
        )


def prepare_pdf_for_mineru(
    pdf_bytes: bytes,
    *,
    options: ImagePaginationOptions | None | EllipsisType = ...,
    original_pdf: bytes | None = None,
    source_indices: list[int] | None = None,
    broken_indices: list[int] | None = None,
) -> PreparedPaginatedPdf:
    """切分保留的 PDF 页面，将源身份和逐页坐标映射编码为稳定 JSON。"""
    if source_indices is not None and original_pdf is None:
        raise ValueError("Selected PDF pages require the original document")
    if options is ...:
        options = None if _PDF_PAGINATION_DISABLED.get() else get_pagination_options()
    if options is None:
        return PreparedPaginatedPdf(pdf_bytes, False, "pdf", source_page_count=0, output_page_count=0)
    import docvortex.document.pdf_pagination as pdf_pagination

    with translate_document_errors():
        if source_indices is not None:
            # DocVortex 0.8.3 尚无独立预检入口；仅当选区有长页时才检查原件。
            preflight = getattr(pdf_pagination, "preflight_long_page_pdf", None)
            if preflight is not None:
                subset_excluded = preflight(pdf_bytes, pagination=options)
                if subset_excluded is not None:
                    _log_unreadable_pdf_structure(
                        subset_excluded.reason, subset_excluded.source_page_count, subset_excluded.source_pdf_sha256
                    )
                    return PreparedPaginatedPdf(
                        pdf_bytes, False, "pdf", subset_excluded.reason,
                        source_page_count=subset_excluded.source_page_count or 0,
                        output_page_count=subset_excluded.output_page_count or 0,
                    )
                from docvortex.document.image_pagination import ImagePaginationLimitError

                try:
                    original_excluded = preflight(original_pdf, pagination=options)
                except ImagePaginationLimitError:
                    raise
                except ValueError:
                    # 选区已提取并通过预检，原件中的其他坏页只阻止分页。
                    reason = "unreadable_pdf_structure"
                    _log_unreadable_pdf_structure(reason, 0, hashlib.sha256(original_pdf).hexdigest())
                    return PreparedPaginatedPdf(
                        pdf_bytes, False, "pdf", reason, source_page_count=0, output_page_count=len(source_indices)
                    )
                if original_excluded is not None:
                    _log_unreadable_pdf_structure(
                        original_excluded.reason, original_excluded.source_page_count, original_excluded.source_pdf_sha256
                    )
                    return PreparedPaginatedPdf(
                        pdf_bytes, False, "pdf", original_excluded.reason,
                        source_page_count=original_excluded.source_page_count or 0,
                        output_page_count=len(source_indices),
                    )
        result = pdf_pagination.prepare_long_page_pdf(pdf_bytes, pagination=options)
    if result.status == "not_applicable":
        _log_unreadable_pdf_structure(result.reason, result.source_page_count, result.source_pdf_sha256)
        return PreparedPaginatedPdf(
            pdf_bytes,
            False,
            "pdf",
            result.reason,
            source_page_count=result.source_page_count or 0,
            output_page_count=result.output_page_count or 0,
        )
    output = result.pdf_bytes
    mappings = [asdict(mapping) for mapping in result.page_mappings]
    source_count = result.source_page_count
    source_hash = result.source_pdf_sha256
    if source_indices is not None:
        from docvortex.document.pdf import PDFDocument

        with PDFDocument(original_pdf) as original:
            source_count = original.page_count
        source_hash = hashlib.sha256(original_pdf).hexdigest()
        for item in mappings:
            item["source_page_index"] = source_indices[item["source_page_index"]]
        if broken_indices:
            # 给坏页保留实际空白 PDF 页，截图、正文和映射共用一个连续下标。
            from pypdf import PdfReader, PdfWriter

            reader = PdfReader(BytesIO(output))
            writer = PdfWriter()
            by_source = {}
            for item in mappings:
                by_source.setdefault(item["source_page_index"], []).append(item)
            mappings = []
            for source_index in sorted(set(source_indices) | set(broken_indices)):
                if source_index in by_source:
                    for item in by_source[source_index]:
                        writer.add_page(reader.pages[item["output_page_index"]])
                        mappings.append({**item, "output_page_index": len(mappings)})
                else:
                    box = reader.pages[0].mediabox
                    writer.add_blank_page(width=box.width, height=box.height)
                    mappings.append(
                        {"output_page_index": len(mappings), "source_page_index": source_index, "strategy": "broken"}
                    )
            buffer = BytesIO()
            writer.write(buffer)
            output = buffer.getvalue()
    payload = {
        "schema_version": 1,
        "scope": "selection" if source_indices is not None else "document",
        "source_pdf_sha256": source_hash,
        "strategy": result.strategy,
        "source_page_count": source_count,
        "output_page_count": len(mappings),
        "page_mappings": mappings,
    }
    if result.plan is not None:
        payload["plan"] = result.plan.to_dict()
    plan_json = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return PreparedPaginatedPdf(
        output,
        True,
        "pdf",
        result.strategy,
        plan_json,
        hashlib.sha256(plan_json.encode()).hexdigest(),
        source_count or 1,
        len(mappings),
    )


__all__ = [
    "SINGLE_PAGE_IMAGE_PLAN",
    "PaginationPlan",
    "PreparedPaginatedPdf",
    "disable_pdf_pagination",
    "get_pagination_options",
    "prepare_image_for_mineru",
    "prepare_pdf_for_mineru",
]
