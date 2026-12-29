"""Pages 和 Keynote 的 Quick Look 附件合并、上传租期与失败回退。"""

import asyncio
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pypdf import PdfReader, PdfWriter

from mineru_webui import quicklook_preview
from mineru_webui.sources import prepare_source
from test_kit_gradio import _pdf_bytes
from test_kit_gradio_conversion import _application, _callback

_FIXTURES = Path(__file__).parents[1] / "fixtures/native_documents"


@pytest.fixture
def quicklook(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """让非 Mac 测试机也能复用真实文档和 PDF，只替换操作系统的调用。"""
    monkeypatch.setattr(quicklook_preview, "sys", SimpleNamespace(platform="darwin"))
    run = Mock()
    monkeypatch.setattr(quicklook_preview, "subprocess", SimpleNamespace(run=run, DEVNULL=subprocess.DEVNULL))
    return run


@pytest.mark.parametrize("suffix", ["pages", "key"])
def test_quicklook_receipt_and_retirement(tmp_path: Path, quicklook: Mock, suffix: str) -> None:
    """无首页图时仍能生成全文，阅读顺序由索引决定，卸载回收派生文件。"""
    source = tmp_path / f"中文 #1.{suffix.upper()}"
    source.write_bytes((_FIXTURES / f"sample.{suffix}").read_bytes())
    app = _application(tmp_path, Mock())
    request = SimpleNamespace(session_hash=suffix, headers={"host": "local.test"})
    ticket = json.dumps({"id": "a" * 32, "revision": 1, "path": str(source)})

    def generate(args: list[str], **_kwargs: object) -> None:
        """模拟系统按随机编号写出两张不同宽度的单页附件。"""
        directory = Path(args[3]) / f"{source.name}.qlpreview"
        directory.mkdir()
        (directory / "Preview.html").write_text('<img src="Attachment3.pdf"><img src="Attachment1.pdf">')
        for number in (1, 3):
            writer = PdfWriter()
            writer.add_blank_page(width=number * 100, height=400)
            writer.write(str(directory / f"Attachment{number}.pdf"))

    quicklook.side_effect = generate

    async def scenario() -> None:
        """经真实 Gradio 准备事件核对路径、页序和清理时机。"""
        prepare = _callback(app, "prepare_uploaded_source")
        receipt = json.loads(await prepare(str(source), ticket, request))
        assert receipt["error"] == "" and receipt["path"] == str(source)
        assert receipt["replace_preview"] is False
        args = quicklook.call_args.args[0]
        assert args[:3] == ["/usr/bin/qlmanage", "-p", "-o"]
        assert quicklook.call_args.kwargs["timeout"] > 0
        assert not Path(args[3]).exists()
        pdf = Path(receipt["pdf"]["path"])
        assert pdf.parent == tmp_path / "output/gradio/sources" / ("a" * 32)
        assert [page.mediabox.width for page in PdfReader(pdf).pages] == [300, 100]
        assert receipt["pdf"]["url"].endswith("%E4%B8%AD%E6%96%87%20%231.pdf")
        assert Path(args[-1]).read_bytes() == source.read_bytes()
        await _callback(app, "unload_session")(request)
        assert source.is_file() and not pdf.parent.exists()

    asyncio.run(scenario())


@pytest.mark.parametrize("suffix", ["pages", "key"])
@pytest.mark.parametrize("case", ["timeout", "missing", "symlink", "multipage", "over_limit"])
def test_quicklook_degrades_without_partial_pdf(
    tmp_path: Path, quicklook: Mock, monkeypatch: pytest.MonkeyPatch, case: str, suffix: str
) -> None:
    """不发布截断、越界或异常附件，转换路径始终指向原件。"""
    source = _FIXTURES / f"sample.{suffix}"

    def generate(args: list[str], **_kwargs: object) -> None:
        """生成一个可用附件和一个不可用附件，验证失败时不显示半本文档。"""
        if case == "timeout":
            raise subprocess.TimeoutExpired(args, 15)
        directory = Path(args[3]) / f"{source.name}.qlpreview"
        directory.mkdir()
        (directory / "Preview.html").write_text('<img src="Attachment1.pdf"><img src="Attachment2.pdf">')
        first = directory / "Attachment1.pdf"
        first.write_bytes(_pdf_bytes())
        second = directory / "Attachment2.pdf"
        if case == "symlink":
            second.symlink_to(first)
        elif case == "multipage":
            second.write_bytes(_pdf_bytes(2))
        elif case == "over_limit":
            second.write_bytes(_pdf_bytes())
            monkeypatch.setattr(quicklook_preview, "_MAX_PDF_BYTES", first.stat().st_size)

    quicklook.side_effect = generate
    prepared = prepare_source(source, source_id="b" * 32, output_root=tmp_path)
    quicklook.assert_called_once()
    assert prepared.preview_pdf_path is None
    assert prepared.parse_path == prepared.source_path
    assert list(prepared.root.iterdir()) == [prepared.source_path]
    assert not Path(quicklook.call_args.args[0][3]).exists()


def test_quicklook_requires_mac_and_matching_container(
    tmp_path: Path, quicklook: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Numbers、错配的容器和非 macOS 宿主都不启动系统进程。"""
    assert quicklook_preview.build_quicklook_preview(_FIXTURES / "sample.numbers") is None
    for suffix, other in (("pages", "key"), ("key", "pages")):
        mismatch = tmp_path / f"wrong.{suffix}"
        mismatch.write_bytes((_FIXTURES / f"sample.{other}").read_bytes())
        assert quicklook_preview.build_quicklook_preview(mismatch) is None
    monkeypatch.setattr(quicklook_preview, "sys", SimpleNamespace(platform="linux"))
    for suffix in ("pages", "key"):
        assert quicklook_preview.build_quicklook_preview(_FIXTURES / f"sample.{suffix}") is None
    quicklook.assert_not_called()
