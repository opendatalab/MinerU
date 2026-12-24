"""将网页归档的主页面与已保存资源装配为隔离的原文预览。"""

from __future__ import annotations

import base64
import codecs
import html
import json
from urllib.parse import urljoin, urlsplit

import tinycss2
from bs4 import BeautifulSoup
from docvortex.document.mhtml import ArchivePart, MhtmlArchive, MhtmlParseError

from .source_preview import _CSP_META, _decode_html, _prepare_source_html_preview

MAX_PREVIEW_BYTES = 64 * 1024 * 1024
MAX_CSS_IMPORT_DEPTH = 32
_CSS_DATA_URI_PREFIX = "data:text/css;charset=utf-8;base64,"
_MHTML_CSP_META = _CSP_META.replace("style-src 'unsafe-inline' https:", "style-src 'unsafe-inline' data: https:")


def _utf8_len(text: str) -> int:
    """按 UTF-8 字节计量，避免为纯 ASCII 数据地址复制整份字节串。"""
    return len(text) if text.isascii() else len(text.encode("utf-8"))


def _encoded_data_uri_len(prefix_len: int, raw_bytes: int) -> int:
    """在编码前计算含前缀和 Base64 填充的完整地址长度。"""
    return prefix_len + ((raw_bytes + 2) // 3) * 4


def _max_base64_raw_bytes(budget: int, prefix_len: int) -> int:
    """从地址预算反推可容纳的原文字节数。"""
    return 0 if budget < prefix_len else ((budget - prefix_len) // 4) * 3


class _BoundedWriter:
    """逐段限制 CSS 展开大小，避免拼接超出预算的中间结果。"""

    def __init__(self, limit: int) -> None:
        """为当前样式内容分配独立的字节预算。"""
        self.limit = limit
        self.size = 0
        self._pieces: list[str] = []

    @property
    def remaining(self) -> int:
        """返回下一个资源或嵌套样式表可用的字节数。"""
        return min(self.limit, MAX_PREVIEW_BYTES) - self.size

    def append(self, text: str) -> None:
        """先检查累计字节数，再保留当前片段。"""
        self.size += _utf8_len(text)
        if self.remaining < 0:
            raise ValueError("MHTML preview exceeds 64 MiB")
        self._pieces.append(text)

    def text(self) -> str:
        """仅合并已通过预算检查的片段。"""
        return "".join(self._pieces)


def _decode_root(archive: MhtmlArchive) -> str:
    """优先使用主 MIME 部件的字符集，再沿用 HTML 声明及 BOM 解码。"""
    encoding = archive.source_context.transport_encoding
    if encoding:
        try:
            codecs.lookup(encoding)
            return archive.html.decode(encoding, errors="replace")
        except LookupError:
            pass
    return _decode_html(archive.html)


class _PreviewResources:
    """共享 MIME 索引和预览预算，按资源原地址处理 CSS 嵌套引用。"""

    def __init__(self, archive: MhtmlArchive) -> None:
        """绑定单份归档，并为重复资源建立内嵌地址缓存。"""
        self.archive = archive
        self.added_bytes = 0
        self.embedded: dict[ArchivePart, str] = {}
        self.stylesheets: dict[ArchivePart, str] = {}

    def _remaining_bytes(self) -> int:
        """计算文档中尚可写入的资源字节数。"""
        remaining = MAX_PREVIEW_BYTES - self.added_bytes
        if remaining < 0:
            raise ValueError("MHTML preview exceeds 64 MiB")
        return remaining

    def _charge(self, value: str) -> str:
        """只对最终写入文档的内容计费，嵌套资源已包含在父级输出中。"""
        size = _utf8_len(value)
        if size > self._remaining_bytes():
            raise ValueError("MHTML preview exceeds 64 MiB")
        self.added_bytes += size
        return value

    def _fallback(self, reference: str, base_uri: str) -> str:
        """仅保留网络地址或原有 data URL，其他未归档地址不可进入预览。"""
        try:
            if urlsplit(reference).scheme == "data":
                return reference
            resolved = urljoin(base_uri, reference)
            return resolved if urlsplit(resolved).scheme.lower() in {"http", "https"} else ""
        except ValueError:
            return ""

    def _part(self, reference: str, base_uri: str) -> ArchivePart | None:
        """使用 DocVortex 公开索引解析 CID、绝对或相对资源地址。"""
        return self.archive.find(reference, base_href=base_uri)

    def _data_uri(self, part: ArchivePart, *, charge: bool, max_bytes: int | None = None) -> str:
        """编码前检查地址大小，复用缓存时也要满足当前写入位置的预算。"""
        limit = self._remaining_bytes() if charge else MAX_PREVIEW_BYTES
        if not charge and max_bytes is not None:
            limit = min(limit, max_bytes)
        if part in self.embedded:
            target = self.embedded[part]
            if _utf8_len(target) > limit:
                raise ValueError("MHTML preview exceeds 64 MiB")
        else:
            payload = self.archive.decode(part)
            prefix = f"data:{part.media_type};base64,"
            if _encoded_data_uri_len(_utf8_len(prefix), len(payload)) > limit:
                raise ValueError("MHTML preview exceeds 64 MiB")
            target = f"{prefix}{base64.b64encode(payload).decode('ascii')}"
            self.embedded[part] = target
        return self._charge(target) if charge else target

    def resource_url(self, reference: str, base_uri: str, *, charge: bool = True, max_bytes: int | None = None) -> str:
        """有归档资源时嵌入，缺失时交由浏览器请求正确的远端地址。"""
        part = self._part(reference, base_uri)
        if part is not None:
            try:
                if part.media_type.startswith(("image/", "font/")) or part.media_type in {
                    "application/font-woff",
                    "application/x-font-woff",
                    "application/vnd.ms-fontobject",
                    "application/octet-stream",
                }:
                    return self._data_uri(part, charge=charge, max_bytes=max_bytes)
            except MhtmlParseError:
                pass
        return self._fallback(reference, base_uri)

    def rewrite_srcset(self, value: str, base_uri: str) -> str:
        """按候选地址和描述符分词，保留 data URL 内部的逗号。"""
        candidates: list[str] = []
        index = 0
        while index < len(value):
            while index < len(value) and (value[index].isspace() or value[index] == ","):
                index += 1
            start = index
            while index < len(value) and not value[index].isspace():
                index += 1
            reference = value[start:index]
            if not reference:
                continue
            descriptors: list[str] = []
            if reference.endswith(","):
                reference = reference.rstrip(",")
            else:
                while index < len(value) and value[index] != ",":
                    if value[index].isspace():
                        index += 1
                        continue
                    start = index
                    while index < len(value) and not value[index].isspace() and value[index] != ",":
                        index += 1
                    descriptors.append(value[start:index])
                if index < len(value):
                    index += 1
            target = self.resource_url(reference, base_uri) if reference else ""
            if target:
                candidates.append(" ".join([target, *descriptors]))
        return ", ".join(candidates)

    def stylesheet_data_uri(self, part: ArchivePart, *, active: frozenset[ArchivePart], limit: int) -> str:
        """按父级剩余预算展开样式表，缓存编码后的地址并截断循环导入。"""
        if part in active or len(active) >= MAX_CSS_IMPORT_DEPTH:
            return ""
        limit = min(limit, MAX_PREVIEW_BYTES)
        if part in self.stylesheets:
            cached = self.stylesheets[part]
            if cached and len(cached) > limit:
                raise ValueError("MHTML preview exceeds 64 MiB")
            return cached
        if part.media_type != "text/css":
            return ""
        try:
            payload = self.archive.decode(part)
        except MhtmlParseError:
            return ""
        encoding = part.charset or "utf-8-sig"
        try:
            css = payload.decode(encoding, errors="replace")
        except LookupError:
            css = payload.decode("utf-8-sig", errors="replace")
        raw_limit = _max_base64_raw_bytes(limit, len(_CSS_DATA_URI_PREFIX))
        rewritten = self.rewrite_css(css, part.source_uri, active | {part}, limit=raw_limit)
        if not rewritten:
            self.stylesheets[part] = ""
            return ""
        rewritten_bytes = rewritten.encode("utf-8")
        data_uri = f"{_CSS_DATA_URI_PREFIX}{base64.b64encode(rewritten_bytes).decode('ascii')}"
        self.stylesheets[part] = data_uri
        return data_uri

    def _css_reference(self, token: object) -> str | None:
        """从 CSS 词法 token 中读取 URL 或引号字符串。"""
        kind = getattr(token, "type", "")
        if kind in {"url", "string"}:
            return str(token.value)
        if kind == "function" and getattr(token, "lower_name", "") == "url":
            values = [item for item in token.arguments if item.type not in {"whitespace", "comment"}]
            if len(values) == 1 and values[0].type == "string":
                return str(values[0].value)
        return None

    def _css_url(self, value: str) -> str:
        """以 CSS 可解析的引号 URL 序列化内嵌或远端资源地址。"""
        return f"url({json.dumps(value, ensure_ascii=False)})"

    def _write_tokens(
        self, tokens: list[object], base_uri: str, active: frozenset[ArchivePart], writer: _BoundedWriter
    ) -> None:
        """声明、函数和嵌套块共用同一写入预算，逐个替换 url()。"""
        for token in tokens:
            reference = self._css_reference(token)
            if reference is not None and getattr(token, "type", "") != "string":
                # 片段地址引用当前 srcdoc 的 SVG 定义，不能按归档来源地址重写。
                if reference.startswith("#"):
                    writer.append(token.serialize())
                else:
                    target = self.resource_url(reference, base_uri, charge=False, max_bytes=writer.remaining)
                    writer.append(self._css_url(target))
            elif getattr(token, "type", "") == "function":
                writer.append(f"{token.name}(")
                self._write_tokens(token.arguments, base_uri, active, writer)
                writer.append(")")
            elif getattr(token, "type", "") in {"() block", "[] block", "{} block"}:
                opening, closing = {"() block": ("(", ")"), "[] block": ("[", "]"), "{} block": ("{", "}")}[token.type]
                writer.append(opening)
                self._write_tokens(token.content, base_uri, active, writer)
                writer.append(closing)
            else:
                writer.append(token.serialize())

    def rewrite_style(self, value: str, base_uri: str, *, limit: int | None = None) -> str:
        """按剩余预算重写元素内联样式属性。"""
        writer = _BoundedWriter(self._remaining_bytes() if limit is None else limit)
        self._write_tokens(tinycss2.parse_component_value_list(value), base_uri, frozenset(), writer)
        return writer.text()

    def rewrite_css(
        self, css: str, base_uri: str, active: frozenset[ArchivePart] = frozenset(), *, limit: int | None = None
    ) -> str:
        """保留层叠和媒体条件，把归档中的 @import 改为内嵌样式表。"""
        writer = _BoundedWriter(self._remaining_bytes() if limit is None else limit)
        for rule in tinycss2.parse_stylesheet(css):
            kind = rule.type
            if kind not in {"qualified-rule", "at-rule"}:
                writer.append(rule.serialize())
                continue
            prelude = rule.prelude
            if kind == "at-rule" and rule.lower_at_keyword == "import":
                index = next((i for i, token in enumerate(prelude) if token.type not in {"whitespace", "comment"}), None)
                reference = self._css_reference(prelude[index]) if index is not None else None
                if reference is not None:
                    part = self._part(reference, base_uri)
                    if part is not None and part.media_type == "text/css":
                        target = self.stylesheet_data_uri(part, active=active, limit=writer.remaining)
                    else:
                        target = self._fallback(reference, base_uri)
                    if not target:
                        continue
                    writer.append(f"@{rule.at_keyword}")
                    self._write_tokens(prelude[:index], base_uri, active, writer)
                    writer.append(self._css_url(target))
                    self._write_tokens(prelude[index + 1 :], base_uri, active, writer)
                    writer.append(";")
                    continue
            if kind == "at-rule":
                writer.append(f"@{rule.at_keyword}")
            self._write_tokens(prelude, base_uri, active, writer)
            if rule.content is None:
                writer.append(";")
            else:
                writer.append("{")
                self._write_tokens(rule.content, base_uri, active, writer)
                writer.append("}")
        return writer.text()


def build_mhtml_preview(payload: bytes) -> str:
    """还原主 HTML 及归档资源，并复用现有沙箱、缩放与导航保护。"""
    archive = MhtmlArchive(payload)
    if len(archive.html) > MAX_PREVIEW_BYTES:
        raise ValueError("MHTML preview exceeds 64 MiB")
    document = BeautifulSoup(_decode_root(archive), "html.parser")
    resources = _PreviewResources(archive)
    source_uri = archive.source_context.source_uri or ""
    base = document.find("base", href=True)
    base_uri = urljoin(source_uri, str(base["href"])) if base is not None else source_uri
    # 归档中的子页面常指向 CID 广告资源；预览只展示主文档，避免浏览器尝试装载子框架。
    for tag in document.find_all(["iframe", "frame", "frameset"]):
        if tag.parent is not None:
            tag.decompose()

    for link in document.find_all("link", href=True):
        rel = {str(value).lower() for value in link.get("rel", [])}
        if "stylesheet" not in rel:
            continue
        part = archive.find(str(link["href"]), base_href=base_uri)
        if part is None or part.media_type != "text/css":
            link["href"] = resources._fallback(str(link["href"]), base_uri)
            continue
        # 保留 link 的 title、alternate、disabled 与 media 语义，只替换归档样式的地址。
        target = resources.stylesheet_data_uri(part, active=frozenset(), limit=resources._remaining_bytes())
        link["href"] = resources._charge(target or _CSS_DATA_URI_PREFIX)

    for style in document.find_all("style"):
        if style.string:
            rewritten = resources.rewrite_css(str(style.string), base_uri, limit=resources._remaining_bytes())
            style.string = resources._charge(rewritten.replace("</style", "<\\/style"))
    for tag in document.find_all(style=True):
        rewritten = resources.rewrite_style(str(tag["style"]), base_uri, limit=resources._remaining_bytes())
        tag["style"] = resources._charge(rewritten)
    for tag in document.find_all(["img", "source"]):
        if tag.get("src"):
            tag["src"] = resources.resource_url(str(tag["src"]), base_uri)
        if tag.get("srcset"):
            tag["srcset"] = resources.rewrite_srcset(str(tag["srcset"]), base_uri)

    prepared, width_hint = _prepare_source_html_preview(str(document), source_base_url=base_uri, csp_meta=_MHTML_CSP_META)
    if _utf8_len(prepared) > MAX_PREVIEW_BYTES:
        raise ValueError("MHTML preview exceeds 64 MiB")
    width_attribute = f' data-mineru-source-content-width="{width_hint}"' if width_hint else ""
    frame = (
        f'<iframe class="mineru-source-frame"{width_attribute} title="MHTML preview" '
        'sandbox="allow-scripts allow-popups" referrerpolicy="no-referrer" '
        f'srcdoc="{html.escape(prepared, quote=True)}"></iframe>'
    )
    if _utf8_len(frame) > MAX_PREVIEW_BYTES:
        raise ValueError("MHTML preview exceeds 64 MiB")
    return f'<div class="mineru-source-viewport"><div class="mineru-source-stage">{frame}</div></div>'


__all__ = ["build_mhtml_preview"]
