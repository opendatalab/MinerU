"""File I/O utilities: SHA-256, stat, metadata extraction."""

from __future__ import annotations

import asyncio
import codecs
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

from typing import TypedDict

from docvortex.schema import DocumentMetadata
from ftfy.badness import badness

from ...filetypes import TEXT_EXTENSIONS, IMAGE_EXTENSIONS

# Metadata truncation limits
TRUNC_TITLE = 500
TRUNC_AUTHOR = 200
TRUNC_SUBJECT = 1000
TRUNC_KEYWORDS = 1000
_DISALLOWED_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]")


class MetadataExtractionError(Exception):
    def __init__(self, code: str, message: str) -> None:
        """保留 Doclib 的公开错误码和消息。"""
        super().__init__(message)
        self.code = code


# ── SHA-256 ────────────────────────────────────────────────────────


def _sha256_sync(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


async def compute_sha256(filepath: str) -> str:
    return await asyncio.to_thread(_sha256_sync, filepath)


def _read_text_sync(filepath: str) -> str:
    """优先按 BOM 和 UTF-8 解码，失败后按乱码、控制字符和替换字符数量择优。"""
    data = Path(filepath).read_bytes()
    # UTF-32 LE 与 UTF-16 LE 的前两个字节相同，先识别较长的签名。
    for signatures, encoding in (
        ((codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE), "utf-32"),
        ((codecs.BOM_UTF8,), "utf-8-sig"),
        ((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE), "utf-16"),
    ):
        if data.startswith(signatures):
            try:
                return data.decode(encoding)
            except UnicodeDecodeError:
                return data.decode(encoding, errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        # 仅当末尾截断半个多字节字符且前文已有有效多字节 UTF-8 时保留原 UTF-8，避免被旧编码误解为乱码。
        if exc.end == len(data) and exc.reason == "unexpected end of data":
            prefix = data[: exc.start].decode("utf-8")
            if not prefix.isascii():
                return data.decode("utf-8", errors="replace")

    candidates: list[tuple[int, int, str]] = []
    for priority, encoding in enumerate(("cp1252", "gb18030", "utf-8")):
        try:
            text = data.decode(encoding, errors="replace" if encoding == "utf-8" else "strict")
        except UnicodeDecodeError:
            continue
        score = badness(text) + len(_DISALLOWED_CONTROL_RE.findall(text)) * 10 + text.count("\ufffd") * 5
        candidates.append((score, priority, text))
    return min(candidates)[2]


async def read_text_file(filepath: str) -> str:
    """在线程中读取并解码待建立全文索引的纯文本文件。"""
    return await asyncio.to_thread(_read_text_sync, filepath)


# ── file stat ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class FileStat:
    size_bytes: int
    mtime_ms: int


async def get_file_stat(filepath: str) -> FileStat:
    def _stat() -> FileStat:
        st = os.stat(filepath)
        return FileStat(size_bytes=st.st_size, mtime_ms=int(st.st_mtime * 1000))

    return await asyncio.to_thread(_stat)


# ── metadata extraction ────────────────────────────────────────────


class DoclibMetadata(TypedDict):
    """映射现有数据库列及入库阶段的属性诊断。"""

    page_count: int | None
    title: str | None
    author: str | None
    subject: str | None
    keywords: str | None
    language: str | None
    is_image_based: int
    error_code: str | None
    error_msg: str | None


def metadata_to_doclib(metadata: DocumentMetadata | None) -> DoclibMetadata:
    """将共享源属性投影为产品字段，截断仅发生在数据库边界。"""
    result: DoclibMetadata = {
        "page_count": None,
        "title": None,
        "author": None,
        "subject": None,
        "keywords": None,
        "language": None,
        "is_image_based": 0,
        "error_code": None,
        "error_msg": None,
    }
    if metadata is None or metadata.document is None:
        return result
    properties = metadata.document
    result.update(
        title=properties.title,
        author="; ".join(properties.authors) or None,
        subject=properties.subject,
        keywords=", ".join(properties.keywords) or None,
        language=properties.languages[0] if properties.languages else None,
        page_count=properties.page_count,
    )
    if metadata.file_suffix in {"doc", "docx", "rtf"}:
        # 源文件声明的布局页数不改变重排版文档的既有调度口径。
        result["page_count"] = 1
    elif metadata.file_suffix in {"odt", "ods", "odp"}:
        result["page_count"] = result["page_count"] or 1
    for field, limit in (
        ("title", TRUNC_TITLE),
        ("author", TRUNC_AUTHOR),
        ("subject", TRUNC_SUBJECT),
        ("keywords", TRUNC_KEYWORDS),
    ):
        value = result[field]
        if isinstance(value, str):
            result[field] = value[:limit]
    return result


async def extract_metadata(filepath: str) -> DoclibMetadata:
    """在线程中调用 DocVortex 公共接口；纯文本与图片维持原有入库行为。"""
    from docvortex import extract_metadata as extract
    from docvortex.errors import DocumentError

    if Path(filepath).suffix.lower().lstrip(".") in TEXT_EXTENSIONS | IMAGE_EXTENSIONS:
        return metadata_to_doclib(None)
    try:
        extracted = await asyncio.to_thread(extract, filepath)
    except DocumentError as exc:
        raise MetadataExtractionError(exc.code, str(exc)) from exc
    result = metadata_to_doclib(extracted.metadata)
    if extracted.diagnostics:
        result["error_code"] = "read_metadata_failed"
        result["error_msg"] = "; ".join(item.message for item in extracted.diagnostics)[:500]
    return result


__all__ = [
    "DoclibMetadata",
    "MetadataExtractionError",
    "FileStat",
    "compute_sha256",
    "read_text_file",
    "get_file_stat",
    "extract_metadata",
    "metadata_to_doclib",
]
