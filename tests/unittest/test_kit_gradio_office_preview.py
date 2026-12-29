"""Office 本地预览、同源资源和转换期间保留 iframe 的回归。"""

from __future__ import annotations

import asyncio
import html
import re
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, quote, urlsplit

import pytest

from mineru.filetypes import OFFICE_EXTENSIONS
from mineru_webui import app as app_module
from mineru_webui import document_io
from mineru_webui.client import V1ServerCapabilities
from mineru.parser.base import ParseResult
from test_kit_gradio import _middle_json


@pytest.mark.parametrize("suffix", sorted(OFFICE_EXTENSIONS | {ext.upper() for ext in OFFICE_EXTENSIONS}))
def test_office_upload_builds_preview_without_parsing(tmp_path: Path, suffix: str) -> None:
    """所有现有 Office 格式上传后即可预览，请求上下文不增加事件公开输入。"""
    client = SimpleNamespace(parse_file=AsyncMock())
    demo = app_module.build_gradio_app(
        client,
        V1ServerCapabilities("http://localhost:1", ("flash",), ("zip",), ("file_id",)),
        output_root=tmp_path,
        enable_example=False,
    )
    callback = next(fn for fn in demo.fns.values() if fn.name == "update_file_preview")
    assert len(callback.inputs) == 2
    request = SimpleNamespace(headers={"host": "example.test:7860"})
    updates = callback.fn(str(tmp_path / f"document.{suffix}"), request)
    assert updates[0]["visible"] is False and updates[1]["visible"] is False
    assert updates[2]["visible"] is True and updates[3]["visible"] is False
    markup = updates[2]["value"]
    assert 'class="office-preview-frame"' in markup
    assert "/office_preview/viewer.html?file=" in markup
    assert "officeapps.live.com" not in markup
    assert 'sandbox="allow-scripts allow-same-origin"' in markup
    assert callback.trigger_mode == "always_last"
    client.parse_file.assert_not_called()


@pytest.mark.parametrize("root", ["", "/mineru", "https://example.test/webui/"])
@pytest.mark.parametrize("name", ["short.docx", "中文 #1 + %?.xlsx", "a<>&\"'.pptx"])
def test_office_preview_uses_local_gradio_urls(root: str, name: str) -> None:
    """反代挂载前缀同时用于阅读器和源文件，特殊字符不会截断文件地址或注入 HTML。"""
    source = Path("/uploaded/private") / name
    viewer = Path("/静态 文件/office_preview/viewer.html")
    request = SimpleNamespace(headers={"host": "internal:7860"}, request=SimpleNamespace(scope={"root_path": root}))
    markup = app_module._build_office_preview_html(source, viewer, request)
    iframe_url = urlsplit(html.unescape(re.search(r'<iframe[^>]+src="([^"]+)"', markup)[1]))
    prefix = urlsplit(root).path.rstrip("/") + "/gradio_api/file="
    assert not iframe_url.scheme and not iframe_url.netloc
    assert iframe_url.path == prefix + quote(viewer.as_posix(), safe="/:")
    assert parse_qs(iframe_url.query)["file"] == [prefix + quote(source.as_posix(), safe="/:")]
    assert markup.count("<iframe") == 1 and "<>&" not in markup


def test_office_windows_file_url_uses_forward_slashes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows 阅读器和上传文件地址均保留盘符，反斜杠统一成 URL 路径分隔符。"""
    source = PureWindowsPath("C:/Users/测试用户/上传 文件/报告.docx")
    viewer = PureWindowsPath("D:/mineru/office_preview/viewer.html")
    monkeypatch.setattr(app_module, "Path", PureWindowsPath)
    markup = app_module._build_office_preview_html(str(source), viewer)
    iframe_url = urlsplit(html.unescape(re.search(r'<iframe[^>]+src="([^"]+)"', markup)[1]))
    assert iframe_url.path == "/gradio_api/file=D:/mineru/office_preview/viewer.html"
    assert parse_qs(iframe_url.query)["file"] == ["/gradio_api/file=" + quote(source.as_posix(), safe="/:")]


def test_office_preview_includes_local_engine() -> None:
    """核对只读预览所需的离线发行包、语言文件和许可证，防止混入其他预览引擎。"""
    root = Path(app_module.__file__).resolve().parent / "resources" / "office_preview"
    document = (root / "viewer.html").read_text(encoding="utf-8")
    scripts = re.findall(r'src="\./(assets/[^"]+\.js)"', document)
    assert len(scripts) == 1 and (root / scripts[0]).is_file()
    assert "https://" not in document
    assert "connect-src 'self' blob:" in document
    assert (root / "licenses/@exav/viewer/LICENSE").is_file()
    assert (root / "licenses/@silurus/ooxml/THIRD_PARTY_NOTICES.md").is_file()
    assert list((root / "assets").glob("docx_parser_bg-*.wasm"))
    # 每种转换模块只分发修复版，避免重新打包时回退或残留旧文件。
    vendor = Path(__file__).resolve().parents[2] / "webui/frontend/vendor/exav-0.0.4"
    for kind in ("docs", "sheets", "slides"):
        name = f"exav_viewer_{kind}_bg"
        (module,) = (root / "assets").glob(f"{name}-*.wasm")
        assert module.read_bytes() == (vendor / f"{name}.wasm").read_bytes()
    # 入口传入配置且 Exav 渲染器读取它，才会同时跳过隐藏表和隐藏标签。
    (renderer,) = (root / "assets").glob("renderer-*.js")
    assert 'hiddenSheetMode:"skip"' in (root / scripts[0]).read_text(encoding="utf-8")
    assert ".options.hiddenSheetMode" in renderer.read_text(encoding="utf-8")
    assert not list((root / "assets").glob("mathjax-stix2*.js"))


@pytest.mark.parametrize("outcome", ["success", "parse_failure", "output_failure"])
def test_office_conversion_never_replaces_uploaded_preview(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    """成功、解析失败及整理失败都不替换 iframe，避免丢失浏览位置。"""
    source = tmp_path / "document.docx"
    source.write_bytes(b"Office source fixture")
    result = ParseResult(middle_json=_middle_json(with_image=False, file_suffix="docx"))
    parse = AsyncMock(return_value=result)
    if outcome == "parse_failure":
        parse.side_effect = RuntimeError("office parse failed")

    def fail_output(*_args: object, **_kwargs: object) -> None:
        """模拟解析完成后的产物整理失败。"""
        raise OSError("output unavailable")

    if outcome == "output_failure":
        monkeypatch.setattr(document_io.artifacts, "persist_parse_result", fail_output)
    demo = app_module.build_gradio_app(
        SimpleNamespace(parse_file=parse),
        V1ServerCapabilities("http://localhost:1", ("flash",), ("zip",), ("file_id",)),
        output_root=tmp_path / "output",
        enable_example=False,
    )
    handler = next(fn.fn for fn in demo.fns.values() if fn.name == "convert_handler")

    async def collect() -> list[tuple[object, ...]]:
        """消费完整生成器并检查每一次前端预览更新。"""
        return [await handler(str(source), 0, "")]

    updates = asyncio.run(collect())
    assert updates and all(update[2:6] == ({"__type__": "update"},) * 4 for update in updates)
    assert bool(updates[-1][6]) is (outcome == "success")
    assert all(item["interactive"] is (outcome == "success") for item in updates[-1][8:15])
    if outcome == "success":
        assert "hello-0" in updates[-1][1]
    else:
        assert "Failed:" in updates[-1][0]
    preview = next(fn.fn for fn in demo.fns.values() if fn.name == "update_file_preview")
    assert "next.pptx" in preview("next.pptx")[2]["value"]
    assert preview("next.pdf")[2]["visible"] is False
    assert preview("next.png")[1]["value"] is None
    assert preview("next.epub")[2]["visible"] is False
    assert preview(None)[2]["value"] == ""
