# Copyright (c) Opendatalab. All rights reserved.
"""统一文档解析器，委托 backend.analyze 处理 PDF、EPUB、HTML、OFD、图片、CSV 与 Office/RTF/ODF。"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from docvortex.document.contracts import HtmlSourceContext
from docvortex.schema import DocumentProperties

from ..backend.analyze import aio_doc_analyze, doc_analyze
from ..config import VlmConfig, get_config
from ..errors import InvalidRequestError
from ..filetypes import IMAGE_EXTENSIONS, PAGE_RANGE_PARSE_EXTENSIONS
from ..integrations.docvortex import read_source_properties, translate_document_errors
from ..utils.async_utils import run_sync
from ..utils.logger import configure_global_log_level
from ..types import FILE_SUFFIXES, FileSuffix, MiddleJson, ModelJson, PageInfo, Tier
from .base import DocumentParser, ParseResult
from .pagination import SINGLE_PAGE_IMAGE_PLAN, prepare_image_for_mineru, prepare_pdf_for_mineru
from .tier import effort_for_tier

logger = logging.getLogger(__name__)

_Effort = Literal["flash", "medium", "high", "xhigh"]
_ParseMode = Literal["auto", "txt", "ocr", "page_auto"]


@dataclass
class _PreparedInput:
    """记录文档输入准备结果，避免跨文档复用 parser 实例状态。"""

    file_name: str
    file_bytes: bytes
    file_suffix: FileSuffix
    source_context: HtmlSourceContext | None = None
    retained_page_indices: list[int] | None = None
    broken_page_indices: list[int] | None = None
    source_properties: DocumentProperties | None = None
    derived_pdf_bytes: bytes | None = None
    pagination_plan_json: str | None = None
    pagination_plan_sha256: str | None = None
    single_image_plan_json: str | None = None

    def result(self, middle_json: MiddleJson) -> ParseResult:
        """单页图片记录实际编码计划，供本地或远程结果按原像素重放。"""
        if self.single_image_plan_json is not None:
            middle_json.extensions[SINGLE_PAGE_IMAGE_PLAN] = json.loads(self.single_image_plan_json)
        return ParseResult(
            middle_json=middle_json,
            derived_pdf_bytes=self.derived_pdf_bytes,
            pagination_plan_json=self.pagination_plan_json,
            pagination_plan_sha256=self.pagination_plan_sha256,
        )


class MinerUParser(DocumentParser):
    """统一文档解析器，支持 PDF、EPUB、HTML、OFD、图片、CSV 与 Office/RTF/ODF 文档。

    通过 file_suffix 路由到 backend.analyze 的统一 doc_analyze 入口，
    保留 PDF 输入的图片转 PDF、页范围重写和坏页补齐；其他格式仅支持整本解析。
    """

    def __init__(
        self,
        *,
        tier: Tier = "standard",
        parse_mode: _ParseMode = "auto",
        image_analysis: bool = True,
        vlm_config: VlmConfig | None = None,
    ) -> None:
        """保存当前解析器的 VLM 配置副本，避免其他应用或调用修改连接设置。"""
        if parse_mode == "page_auto" and tier not in {"flash", "standard"}:
            raise InvalidRequestError(
                "invalid_request",
                f"ocr_mode 'page_auto' is only supported for 'flash' and 'standard' tiers, got '{tier}'",
                "ocr_mode",
            )
        self.tier: Tier = tier
        self.effort: _Effort = effort_for_tier(tier)  # type: ignore[assignment]
        self.parse_mode: _ParseMode = parse_mode
        self.image_analysis: bool = image_analysis
        self.vlm_config = (vlm_config if vlm_config is not None else get_config().model.vlm).model_copy(deep=True)

    def parse(
        self,
        path: str | Path,
        *,
        page_range: str = "",
        source_context: HtmlSourceContext | None = None,
    ) -> ParseResult:
        """解析本地路径，并允许内部调用方覆盖 HTML 原始来源上下文。"""
        configure_global_log_level()
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)

        with translate_document_errors(native_input=True):
            prepared = self._prepare_input(path, page_range, source_context)
        with translate_document_errors(native_input=prepared.file_suffix != "pdf"):
            middle_json, _ = self._run_analysis(prepared)
        if prepared.file_suffix == "pdf":
            self._insert_broken_pages(
                middle_json.pages,
                prepared.retained_page_indices,
                prepared.broken_page_indices,
            )
        return prepared.result(middle_json)

    async def parse_async(
        self,
        path: str | Path,
        *,
        page_range: str = "",
        source_context: HtmlSourceContext | None = None,
    ) -> ParseResult:
        """异步解析本地路径，并保留 HTML 下载来源或本地资源根。"""
        configure_global_log_level()
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)

        with translate_document_errors(native_input=True):
            prepared = await run_sync(self._prepare_input, path, page_range, source_context)
        with translate_document_errors(native_input=prepared.file_suffix != "pdf"):
            middle_json, _ = await self._arun_analysis(prepared)
        if prepared.file_suffix == "pdf":
            self._insert_broken_pages(
                middle_json.pages,
                prepared.retained_page_indices,
                prepared.broken_page_indices,
            )
        return prepared.result(middle_json)

    def _run_analysis(self, prepared: _PreparedInput) -> tuple[MiddleJson, ModelJson]:
        """将准备后的输入和实例连接配置传入同步分析入口。"""
        return doc_analyze(
            prepared.file_bytes,
            effort=self.effort,
            parse_mode=self.parse_mode,
            image_analysis=self.image_analysis,
            page_index_map=prepared.retained_page_indices,
            file_suffix=prepared.file_suffix,
            source_context=prepared.source_context,
            vlm_config=self.vlm_config,
            source_properties=prepared.source_properties,
        )

    async def _arun_analysis(self, prepared: _PreparedInput) -> tuple[MiddleJson, ModelJson]:
        """将准备后的输入和实例连接配置传入异步分析入口。"""
        return await aio_doc_analyze(
            prepared.file_bytes,
            effort=self.effort,
            parse_mode=self.parse_mode,
            image_analysis=self.image_analysis,
            page_index_map=prepared.retained_page_indices,
            file_suffix=prepared.file_suffix,
            source_context=prepared.source_context,
            vlm_config=self.vlm_config,
            source_properties=prepared.source_properties,
        )

    def _prepare_input(
        self,
        path: Path,
        page_range: str = "",
        source_context: HtmlSourceContext | None = None,
    ) -> _PreparedInput:
        """读取路径、检测类型并补齐 HTML 来源或 PDF 页范围状态。"""
        from .file_type import guess_suffix_by_path
        from .page_range import normalize_page_range_input

        page_range = normalize_page_range_input(page_range)

        file_name = path.stem
        try:
            file_bytes = path.read_bytes()
            suffix = guess_suffix_by_path(path)
        except FileNotFoundError as exc:
            raise InvalidRequestError("file_not_found", str(exc), "input") from exc
        except PermissionError as exc:
            raise InvalidRequestError("file_permission_denied", str(exc), "input") from exc
        source_suffix = suffix

        pagination = None
        if suffix in IMAGE_EXTENSIONS:
            conversion_started_at = time.perf_counter()
            input_size = len(file_bytes)
            logger.debug(
                "Image input conversion started filename=%s suffix=%s input_bytes=%d",
                path.name,
                suffix,
                input_size,
            )
            pagination = prepare_image_for_mineru(file_bytes)
            file_bytes = pagination.pdf_bytes
            logger.debug(
                "Image input conversion completed filename=%s suffix=%s input_bytes=%d pdf_bytes=%d elapsed_ms=%d",
                path.name,
                suffix,
                input_size,
                len(file_bytes),
                round((time.perf_counter() - conversion_started_at) * 1000),
            )
            suffix = "pdf"

        if suffix not in FILE_SUFFIXES:
            raise InvalidRequestError(
                "file_type_unsupported", f"Unsupported file type: {suffix or path.suffix or 'unknown'}", "input"
            )
        if source_suffix not in PAGE_RANGE_PARSE_EXTENSIONS and page_range.strip():
            raise InvalidRequestError(
                "page_range_invalid",
                f"Page range is only supported for PDF files; '{source_suffix}' uses full-document parsing.",
                "page_range",
            )
        if self.parse_mode == "page_auto" and source_suffix != "pdf":
            raise InvalidRequestError(
                "invalid_request",
                f"ocr_mode 'page_auto' is only supported for PDF files, got '{source_suffix}'.",
                "ocr_mode",
            )
        resolved_source_context = source_context
        if suffix == "html" and resolved_source_context is None:
            from docvortex.document.contracts import HtmlSourceContext

            resolved_path = path.resolve()
            resolved_source_context = HtmlSourceContext(
                source_uri=resolved_path.as_uri(),
                local_resource_root=resolved_path.parent,
            )
        source_properties = (
            DocumentProperties()
            if source_suffix in IMAGE_EXTENSIONS
            else read_source_properties(file_bytes, cast(FileSuffix, suffix), resolved_source_context)
        )
        original_bytes = file_bytes
        file_bytes, retained_page_indices, broken_page_indices = self._maybe_adjust_pdf_bytes(
            file_bytes,
            suffix,
            page_range,
        )
        if source_suffix == "pdf":
            pagination = prepare_pdf_for_mineru(
                file_bytes,
                original_pdf=original_bytes,
                source_indices=retained_page_indices,
                broken_indices=broken_page_indices,
            )
            if pagination.paginated:
                file_bytes = pagination.pdf_bytes
                if retained_page_indices is not None:
                    retained_page_indices = list(range(pagination.output_page_count))
                    if broken_page_indices:
                        broken_page_indices = [
                            item["output_page_index"]
                            for item in json.loads(pagination.plan_json)["page_mappings"]
                            if item["strategy"] == "broken"
                        ]
        frozen = pagination if pagination and pagination.paginated else None
        return _PreparedInput(
            file_name=file_name,
            file_bytes=file_bytes,
            file_suffix=cast(FileSuffix, suffix),
            source_context=resolved_source_context,
            retained_page_indices=retained_page_indices,
            broken_page_indices=broken_page_indices,
            source_properties=source_properties,
            derived_pdf_bytes=frozen.pdf_bytes if frozen else None,
            pagination_plan_json=frozen.plan_json if frozen else None,
            pagination_plan_sha256=frozen.plan_sha256 if frozen else None,
            single_image_plan_json=(
                pagination.plan_json if pagination and pagination.source_kind == "image" and not pagination.paginated else None
            ),
        )

    def _maybe_adjust_pdf_bytes(
        self,
        file_bytes: bytes,
        suffix: str,
        page_range: str = "",
    ) -> tuple[bytes, list[int] | None, list[int] | None]:
        """仅 PDF 走页范围重写；其他格式直接返回原字节。"""
        if suffix != "pdf":
            return file_bytes, None, None

        from docvortex.document.pdf import PDFDocument
        from pypdfium2 import PdfiumError
        from pypdfium2 import raw as pdfium_raw

        from .page_range import parse_page_range

        try:
            with PDFDocument(file_bytes) as doc:
                page_count = doc.page_count
        except PdfiumError as exc:
            # 只在打开输入文档的边界解释 PDFium 错误码，不掩盖后续算法或引擎错误。
            if exc.err_code == pdfium_raw.FPDF_ERR_PASSWORD:
                raise InvalidRequestError("file_encrypted", str(exc), "input") from exc
            if exc.err_code == pdfium_raw.FPDF_ERR_FORMAT:
                raise InvalidRequestError("file_corrupted", str(exc), "input") from exc
            raise
        page_indices = parse_page_range(page_range, page_count)

        if page_indices == list(range(page_count)):
            return file_bytes, None, None

        from docvortex.document.pdf.pdfium import safe_rewrite_pdf_bytes_with_pdfium_result

        rewrite_result = safe_rewrite_pdf_bytes_with_pdfium_result(file_bytes, page_indices=page_indices)
        if rewrite_result.used_original:
            raise InvalidRequestError("file_corrupted", "Unable to extract the requested PDF pages", "page_range")
        return (
            rewrite_result.pdf_bytes or file_bytes,
            rewrite_result.retained_page_indices,
            rewrite_result.broken_page_indices,
        )

    def _insert_broken_pages(
        self,
        pages: list[PageInfo],
        retained_page_indices: list[int] | None = None,
        broken_page_indices: list[int] | None = None,
    ) -> None:
        """按 PDF 重写结果补齐坏页空占位，不再修改 backend 已生成的页号。"""
        if retained_page_indices is None or not broken_page_indices:
            return

        pages_by_index = {page.page_idx: page for page in pages}
        ordered_page_indices = sorted(set(pages_by_index) | set(broken_page_indices))
        pages[:] = [pages_by_index.get(page_idx, PageInfo(page_idx=page_idx)) for page_idx in ordered_page_indices]


__all__ = ["MinerUParser"]
