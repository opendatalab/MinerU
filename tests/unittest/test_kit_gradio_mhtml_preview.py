"""MHTML 归档资源、预览回执与原生解析的交叉回归。"""

from __future__ import annotations

import asyncio
import base64
import json
import re
from email import policy
from email.message import EmailMessage
from pathlib import Path
from unittest.mock import patch

import pytest
from bs4 import BeautifulSoup

from mineru_webui import mhtml_preview
from mineru_webui.source_preview import build_mhtml_preview, prepare_source_preview
from mineru.parser import parse


def _part(payload: str | bytes, media_type: str, location: str) -> EmailMessage:
    """构造带来源地址的 MIME 部件，覆盖文本与二进制编码。"""
    part = EmailMessage(policy=policy.SMTP)
    major, minor = media_type.split("/", 1)
    if isinstance(payload, str):
        part.set_content(payload, subtype=minor, charset="utf-8", cte="quoted-printable")
    else:
        part.set_content(payload, maintype=major, subtype=minor, cte="base64")
    part["Content-Location"] = location
    return part


def _archive(*, cycle: bool = False, root_html: str | None = None, extra_parts: tuple[EmailMessage, ...] = ()) -> bytes:
    """生成含 CSS 导入、相对资源、CID 和缺失资源的网页归档。"""
    root = _part(
        root_html
        or (
            '<html><head><title>中文预览</title><link rel="stylesheet" href="style.css" media="screen">'
            '<style>.inline{background:url("pic.png")}</style></head>'
            '<body><iframe src="cid:ad-page"></iframe><img src="pic.png" srcset="pic.png 1x, missing.png 2x">'
            '<picture><source srcset="data:image/png;base64,eA== 1x, pic.png 2x"></picture>'
            '<p style="background:url(pic.png)">正文</p></body></html>'
        ),
        "text/html",
        "https://site.test/article",
    )
    css = _part('@import "nested.css" screen; .main{background:url(pic.png)}', "text/css", "https://site.test/style.css")
    nested_text = '@import "style.css"; ' if cycle else ""
    nested = _part(nested_text + '@font-face{src:url("font.woff2")}', "text/css", "https://site.test/nested.css")
    picture = _part(b"saved-image", "image/png", "https://site.test/pic.png")
    font = _part(b"saved-font", "font/woff2", "https://site.test/font.woff2")
    message = EmailMessage(policy=policy.SMTP)
    message.make_related()
    for part in (root, css, nested, picture, font, *extra_parts):
        message.attach(part)
    return message.as_bytes()


def _document(payload: bytes) -> BeautifulSoup:
    """读取 iframe 的 srcdoc，确认归档资源实际交给浏览器的内容。"""
    frame = BeautifulSoup(build_mhtml_preview(payload), "html.parser").iframe
    assert frame is not None and set(frame.get("sandbox")) == {"allow-scripts", "allow-popups"}
    return BeautifulSoup(frame["srcdoc"], "html.parser")


@pytest.mark.parametrize("cycle", [False, True])
def test_mhtml_preview_reuses_archived_assets_and_preserves_media(cycle: bool) -> None:
    """图片、字体与嵌套 CSS 从归档加载，循环导入有界终止。"""
    document = _document(_archive(cycle=cycle))
    assert document.title.get_text() == "中文预览"
    assert document.iframe is None
    assert document.img["src"].startswith("data:image/png;base64,")
    assert "https://site.test/missing.png 2x" in document.img["srcset"]
    assert document.source["srcset"].startswith("data:image/png;base64,eA== 1x, data:image/png;base64,")
    assert document.p["style"].count("data:image/png;base64,") == 1
    stylesheet = document.find("link", media="screen")
    assert stylesheet is not None and stylesheet["href"].startswith("data:text/css;charset=utf-8;base64,")
    css = base64.b64decode(stylesheet["href"].split(",", 1)[1]).decode("utf-8")
    encoded = re.search(r"data:text/css;charset=utf-8;base64,([A-Za-z0-9+/=]+)", css)
    assert encoded is not None
    nested = base64.b64decode(encoded.group(1)).decode("utf-8")
    assert "data:font/woff2;base64," in nested
    if cycle:
        assert "@import" not in nested


def test_mhtml_preview_preserves_fragment_only_css_urls() -> None:
    """归档、内联和属性 CSS 的 SVG 局部引用仍指向预览文档中的定义。"""
    document = _document(
        _archive(
            root_html='<html><head><link rel="stylesheet" href="effects.css">'
            "<style>.inline{filter:url(#blur)}</style></head>"
            '<body><svg><defs><filter id="blur"></filter><clipPath id="mask"></clipPath></defs></svg>'
            '<p class="inline external" style=\'clip-path:url("#mask")\'>正文</p></body></html>',
            extra_parts=(_part(".external{filter:url(#blur)}", "text/css", "https://site.test/effects.css"),),
        )
    )
    stylesheet = document.find("link", rel="stylesheet")
    css = base64.b64decode(stylesheet["href"].split(",", 1)[1]).decode("utf-8")
    assert "filter:url(#blur)" in css
    assert "filter:url(#blur)" in document.style.get_text()
    assert 'clip-path:url("#mask")' in document.p["style"]


def test_mhtml_preview_preserves_inactive_stylesheet_state() -> None:
    """归档样式内嵌后仍保留备用和禁用标记，不让它们覆盖当前页面样式。"""
    document = _document(
        _archive(
            root_html="<html><head><style>p{color:red}</style>"
            '<link rel="alternate stylesheet" title="Blue" href="alt.css">'
            '<link rel="stylesheet" disabled href="disabled.css"></head>'
            "<body><p>正文</p></body></html>",
            extra_parts=(
                _part("p{color:blue}", "text/css", "https://site.test/alt.css"),
                _part("p{color:green}", "text/css", "https://site.test/disabled.css"),
            ),
        )
    )
    links = document.find_all("link", rel=lambda rel: rel and "stylesheet" in rel)
    assert len(links) == 2
    assert links[0]["rel"] == ["alternate", "stylesheet"] and links[0]["title"] == "Blue"
    assert "disabled" in links[1].attrs
    assert all(link["href"].startswith("data:text/css;charset=utf-8;base64,") for link in links)
    assert document.style.get_text() == "p{color:red}"


def test_mhtml_preview_preserves_declared_absolute_base() -> None:
    """归档源地址不能插到已有绝对 base 前，以免未重写的相对脚本指向错误目录。"""
    document = _document(
        _archive(
            root_html='<html><head><base href="https://cdn.site.test/assets/">'
            '<script src="runtime.js"></script></head><body><p>正文</p></body></html>'
        )
    )
    assert [base["href"] for base in document.find_all("base")] == ["https://cdn.site.test/assets/"]
    assert document.find("script", src=True)["src"] == "runtime.js"


def test_mhtml_preview_resolves_declared_relative_base() -> None:
    """相对 base 与归档资源使用同一目录，未归档脚本和链接也能按该目录加载。"""
    document = _document(
        _archive(
            root_html='<html><head><base href="assets/">'
            '<link rel="canonical" href="https://site.test/other/page">'
            '<script src="runtime.js"></script>'
            '<link rel="stylesheet" href="missing.css"></head>'
            '<body><a href="next.html">next</a></body></html>'
        )
    )
    assert [base["href"] for base in document.find_all("base")] == ["https://site.test/assets/"]
    assert document.find("script", src=True)["src"] == "runtime.js"
    assert document.find("link", rel="stylesheet")["href"] == "https://site.test/assets/missing.css"
    assert document.a["href"] == "https://site.test/assets/next.html"
    assert document.a["target"] == "_blank"


@pytest.mark.parametrize("nested", [False, True])
def test_mhtml_preview_counts_emitted_stylesheet_once(monkeypatch: pytest.MonkeyPatch, nested: bool) -> None:
    """较大的归档 CSS 及嵌套导入只按最终数据地址计入预览预算。"""
    stylesheet = "parent.css" if nested else "large.css"
    extra_parts = (_part("a{color:red}" * 2000, "text/css", "https://site.test/large.css"),)
    if nested:
        extra_parts += (_part('@import "large.css";', "text/css", "https://site.test/parent.css"),)
    payload = _archive(
        root_html=f'<html><head><link rel="stylesheet" href="{stylesheet}"></head><body>ok</body></html>',
        extra_parts=extra_parts,
    )
    preview = build_mhtml_preview(payload)
    monkeypatch.setattr(mhtml_preview, "MAX_PREVIEW_BYTES", len(preview.encode("utf-8")))
    assert build_mhtml_preview(payload) == preview


@pytest.mark.parametrize("budget", [None, 8192])
def test_mhtml_preview_bounds_import_expansion(monkeypatch: pytest.MonkeyPatch, budget: int | None) -> None:
    """每层重复导入四次，默认和缩小的预算都应在深层就截断展开。"""
    parts = tuple(_part(f'@import "{level + 1}.css";' * 4, "text/css", f"https://site.test/{level}.css") for level in range(24))
    payload = _archive(
        root_html='<link rel="stylesheet" href="0.css">',
        extra_parts=(*parts, _part("p{color:red}", "text/css", "https://site.test/24.css")),
    )
    if budget is not None:
        monkeypatch.setattr(mhtml_preview, "MAX_PREVIEW_BYTES", budget)
    encode = base64.b64encode

    def bounded_encode(data: bytes) -> bytes:
        """限制测试自身的内存开销，避免回归时真的构造指数级数据。"""
        assert len(data) < 1024 * 1024
        return encode(data)

    monkeypatch.setattr(base64, "b64encode", bounded_encode)
    with pytest.raises(ValueError, match="^MHTML preview exceeds 64 MiB$"):
        build_mhtml_preview(payload)


@pytest.mark.parametrize("source", ["link", "style", "attribute"])
def test_mhtml_preview_stops_repeated_css_urls(monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    """嵌套函数中的缓存图片耗尽预算后，不应再处理末尾的另一张图片。"""
    declaration = "background:image-set(" + "url(tile.png)," * 40 + "url(pic.png))"
    css = f"p{{{declaration}}}"
    root_html = {
        "link": '<link rel="stylesheet" href="tiles.css">',
        "style": f"<style>{css}</style>",
        "attribute": f'<p style="{declaration}">ok</p>',
    }[source]
    tile = b"x" * 768
    payload = _archive(
        root_html=root_html,
        extra_parts=(
            _part(css, "text/css", "https://site.test/tiles.css"),
            _part(tile, "image/png", "https://site.test/tile.png"),
        ),
    )
    monkeypatch.setattr(mhtml_preview, "MAX_PREVIEW_BYTES", 4096)
    with patch.object(base64, "b64encode", wraps=base64.b64encode) as encode:
        with pytest.raises(ValueError, match="^MHTML preview exceeds 64 MiB$"):
            build_mhtml_preview(payload)
        encode.assert_called_once_with(tile)


@pytest.mark.parametrize("source", ["link", "import"])
def test_mhtml_preview_rechecks_cached_stylesheet(monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    """同一地址只编码一次，重复写入仍受文档或父样式表的剩余预算限制。"""
    link = '<link rel="stylesheet" href="shared.css">'
    root_html = link * 2 if source == "link" else '<style>@import "shared.css";@import "shared.css";</style>'
    payload = _archive(
        root_html=root_html,
        extra_parts=(_part("p{color:red}" * 50, "text/css", "https://site.test/shared.css"),),
    )
    monkeypatch.setattr(mhtml_preview, "MAX_PREVIEW_BYTES", 1200)
    with (
        patch.object(base64, "b64encode", wraps=base64.b64encode) as encode,
        patch.object(mhtml_preview, "_prepare_source_html_preview") as prepare,
    ):
        with pytest.raises(ValueError, match="^MHTML preview exceeds 64 MiB$"):
            build_mhtml_preview(payload)
        encode.assert_called_once()
        prepare.assert_not_called()


@pytest.mark.parametrize("root_html", ['<img src="big.png">', "<style>p{background:url(big.png)}</style>"])
def test_mhtml_preview_checks_size_before_base64(monkeypatch: pytest.MonkeyPatch, root_html: str) -> None:
    """图片原文能放下，但含前缀和填充的地址超出预算时不得调用编码器。"""
    payload = _archive(
        root_html=root_html,
        extra_parts=(_part(b"x" * 751, "image/png", "https://site.test/big.png"),),
    )
    monkeypatch.setattr(mhtml_preview, "MAX_PREVIEW_BYTES", 1025)
    with patch.object(base64, "b64encode") as encode:
        with pytest.raises(ValueError, match="^MHTML preview exceeds 64 MiB$"):
            build_mhtml_preview(payload)
        encode.assert_not_called()


def test_mhtml_preview_bounds_utf8_stylesheet_before_base64(monkeypatch: pytest.MonkeyPatch) -> None:
    """按 UTF-8 字节和 Base64 填充反推上限，地址只超出一字节也应在编码前拒绝。"""
    css = ('p{content:"' + "中文" * 20 + '"}').encode("utf-8")
    payload = _archive(
        root_html='<link rel="stylesheet" href="utf8.css">',
        extra_parts=(_part(css, "text/css", "https://site.test/utf8.css"),),
    )
    uri_size = len("data:text/css;charset=utf-8;base64,") + len(base64.b64encode(css))
    monkeypatch.setattr(mhtml_preview, "MAX_PREVIEW_BYTES", uri_size - 1)
    with patch.object(base64, "b64encode") as encode:
        with pytest.raises(ValueError, match="^MHTML preview exceeds 64 MiB$"):
            build_mhtml_preview(payload)
        encode.assert_not_called()


def test_mhtml_preview_preserves_empty_stylesheet_link_and_skips_import() -> None:
    """空样式表保留 link 地址，重复导入同一空部件不产生规则。"""
    document = _document(
        _archive(
            root_html='<link rel="stylesheet" href="empty.css"><style>@import "empty.css";p{color:red}</style>',
            extra_parts=(_part(b"", "text/css", "https://site.test/empty.css"),),
        )
    )
    assert document.find("link", rel="stylesheet")["href"] == "data:text/css;charset=utf-8;base64,"
    assert document.style.get_text() == "p{color:red}"


@pytest.mark.parametrize("name", ["page.mhtml", "page.MHT"])
def test_mhtml_preview_receipt_and_flash_parse(tmp_path: Path, name: str) -> None:
    """两个后缀共用预览和 Flash 解析，回执仍带请求标识。"""
    source = tmp_path / name
    source.write_bytes(_archive())
    ticket = json.dumps({"id": 7, "path": str(source)})
    receipt = json.loads(asyncio.run(prepare_source_preview(str(source), ticket)))
    assert receipt["id"] == 7 and "中文预览" in receipt["html"]
    result = parse(source, tier="flash")
    assert result.middle_json.metadata.file_suffix == "mhtml"
    assert result.middle_json.extensions["mineru"] == {"tier": "flash", "parse_mode": "txt"}
    assert len(result.middle_json.pages) == 1


def test_mhtml_preview_rejects_invalid_and_oversized_archive(monkeypatch: pytest.MonkeyPatch) -> None:
    """错误归档与预览体积限制返回明确失败，避免构造过大的 srcdoc。"""
    with pytest.raises(Exception):
        build_mhtml_preview(b"not a MIME archive")
    monkeypatch.setattr(mhtml_preview, "MAX_PREVIEW_BYTES", 100)
    with pytest.raises(ValueError, match="64 MiB"):
        build_mhtml_preview(_archive())
