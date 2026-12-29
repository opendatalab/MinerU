"""接入 DocVortex 的原生文档格式、源属性与 Word 批注回归。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from zipfile import ZipFile

import docvortex
import pytest
from PIL import Image

from mineru.backend.analysis.contracts import AnalysisResult
from mineru.backend.analyze import doc_analyze
from mineru.errors import InvalidRequestError
from mineru.filetypes import (
    DISCOVERABLE_EXTENSIONS,
    FLASH_ONLY_PARSE_EXTENSIONS,
    IMAGE_EXTENSIONS,
    OFFICE_EXTENSIONS,
    TEXT_EXTENSIONS,
    TEXT_FILE_TYPES,
    batch_effective_parse_tier,
    file_type_for_extension,
    is_office_temp_lock_file,
    mime_type_for_extension,
)
from mineru.kit.batch_parse import validate_parse_input
from mineru.kit.common import expand_input_paths
from mineru.parser import MinerUApiParser, ParseResult, parse, parse_async
from mineru.render import render_content_list, render_content_list_v2, render_latex

_SAMPLES = Path(__file__).parents[1] / "fixtures/native_documents"


@pytest.mark.parametrize("ext", sorted(IMAGE_EXTENSIONS))
def test_image_source_file_suffix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ext: str) -> None:
    """图片走真实的 PDF 预处理，保留 JPG/JPEG、TIF/TIFF 等原始拼写，仅替换模型推理。"""
    source = tmp_path / f"图.v1.{ext.upper()}"
    Image.new("RGB", (48, 32), "white").save(source)

    def analyze_image(data: bytes, **kwargs: object) -> AnalysisResult:
        """确认实际交给推理的内容已经是 PDF。"""
        assert data.startswith(b"%PDF-")
        return AnalysisResult(model_list=[[]], effort="flash", parse_mode="ocr", elapsed=0)

    monkeypatch.setattr("mineru.backend.analysis.pdf.pipeline.analyze_pdf", analyze_image)
    result = parse(source, tier="flash")
    assert result.middle_json.metadata.file_suffix == "pdf"
    assert result.to_dict()["extensions"]["source_file_suffix"] == ext


@pytest.mark.parametrize("ext,suffix", [("wps", "doc"), ("et", "xlsx"), ("dps", "pptx")])
def test_wps_office_flash_input(tmp_path: Path, ext: str, suffix: str) -> None:
    """目录发现、上传校验和 Flash 解析接受 WPS 原名，结果保留实际的 Office 格式。"""
    source = tmp_path / f"报告.{ext.upper()}"
    if ext == "et":
        from openpyxl import Workbook

        workbook = Workbook()
        workbook.active.append(["季度", "收入"])
        workbook.active.append(["一季度", 120])
        workbook.save(source)
    elif ext == "wps":
        source.write_bytes((_SAMPLES / "review.doc").read_bytes())
    else:
        source.write_bytes((_SAMPLES.parent / "pr5389/table-links.pptx").read_bytes())

    assert ext in OFFICE_EXTENSIONS & FLASH_ONLY_PARSE_EXTENSIONS & DISCOVERABLE_EXTENSIONS
    assert file_type_for_extension(source) == ext
    assert mime_type_for_extension(source) == f"application/wps-office.{ext}"
    assert batch_effective_parse_tier("standard", source) == "flash"
    assert is_office_temp_lock_file(f"~$报告.{ext}")
    assert expand_input_paths([str(tmp_path)]) == [source]
    validate_parse_input(source)
    result = parse(source, tier="flash")
    assert result.middle_json.metadata.file_suffix == suffix
    assert result.middle_json.extensions["source_file_suffix"] == ext
    assert result.structured_content()["extensions"]["source_file_suffix"] == ext
    assert result.middle_json.extensions["mineru"]["tier"] == "flash"
    assert result.markdown().strip()
    with pytest.raises(InvalidRequestError) as exc:
        parse(source, page_range="1")
    assert exc.value.code == "page_range_invalid"


@pytest.mark.parametrize(
    "ext,kind,mime",
    [
        ("pages", "pages", "application/vnd.apple.pages"),
        ("numbers", "numbers", "application/vnd.apple.numbers"),
        ("key", "key", "application/vnd.apple.keynote"),
        ("tex", "tex", "text/x-tex"),
        ("latex", "tex", "application/x-latex"),
    ],
)
def test_native_file_contract(ext: str, kind: str, mime: str) -> None:
    """上传与入库共享同一规范类型，源文件预览不误入 Office 阅读器。"""
    assert ext in FLASH_ONLY_PARSE_EXTENSIONS & DISCOVERABLE_EXTENSIONS
    assert ext not in TEXT_EXTENSIONS | OFFICE_EXTENSIONS
    assert kind not in TEXT_FILE_TYPES
    assert file_type_for_extension(f"sample.{ext.upper()}") == kind
    assert mime_type_for_extension(ext) == mime


@pytest.mark.parametrize(
    "ext,needle,page_count",
    [
        ("pages", "中文与 emoji 🐱", 1),
        ("numbers", "Zürich", 1),
        ("key", "演讲者备注", 2),
        ("tex", "Methods", 1),
        ("latex", "Methods", 1),
    ],
)
def test_native_analysis(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ext: str, needle: str, page_count: int) -> None:
    """路径、字节和异步入口共用真实分析，保留元数据和语义树，不重复读取属性。"""
    source = tmp_path / f"paper.{ext.upper()}"
    if ext in {"tex", "latex"}:
        (tmp_path / "secret.tex").write_text("secret-material")
        source.write_bytes(
            rb"\documentclass{article}\title{Report}\author{Alice}\begin{document}\maketitle"
            rb"\section{Methods}Test $x^2$.\input{secret}\end{document}"
        )
    else:
        source.write_bytes((_SAMPLES / f"sample.{ext}").read_bytes())
    expected = docvortex.analyze(source).model_json

    def unexpected_metadata(*args: object, **kwargs: object) -> None:
        """新格式的正文分析已经包含属性，不再发起第二次独立读取。"""
        pytest.fail("unexpected extract_metadata")

    monkeypatch.setattr(docvortex, "extract_metadata", unexpected_metadata)
    result = parse(source, tier="flash")
    assert result == asyncio.run(parse_async(source, tier="flash"))
    middle, model = doc_analyze(source.read_bytes(), file_suffix=expected.metadata.file_suffix)
    assert result.middle_json == ParseResult.from_json(result.to_json()).middle_json
    assert "source_file_suffix" not in model.extensions and "source_file_suffix" not in middle.extensions
    assert result.middle_json.extensions["source_file_suffix"] == ext
    assert result.middle_json == middle.model_copy(update={"extensions": {**middle.extensions, "source_file_suffix": ext}})
    assert model.pages == expected.pages
    assert model.metadata == middle.metadata
    assert model.metadata.document == expected.metadata.document
    assert model.metadata.producer.name == "mineru"
    assert model.extensions["mineru"] == middle.extensions["mineru"] == {"tier": "flash", "parse_mode": "txt"}
    assert middle.is_full_document and len(middle.pages) == page_count
    assert needle in result.markdown()
    if ext in {"tex", "latex"}:
        assert middle.metadata.file_suffix == "tex" and middle.metadata.document.title == "Report"
        assert "x^2" in result.markdown() and "secret-material" not in result.to_json()
    if ext == "key":
        assert "隐藏内容" not in result.markdown() and "320" in result.markdown()
    with pytest.raises(InvalidRequestError) as exc:
        parse(source, page_range="1")
    assert exc.value.code == "page_range_invalid"


def test_tex_exports_use_converted_formulas(tmp_path: Path) -> None:
    """Flash 解析后只存转换结果，旧 JSON 中的原式记录也不能覆盖导出内容。"""
    source = tmp_path / "paper.tex"
    display = r"\begin{multline}a+b\\+c=d\label{eq:sum}\end{multline}"
    source.write_text(r"\newcommand{\vx}{\mathbf{x}}$\vx$" + display, encoding="utf-8")
    result = parse(source, tier="flash")
    portable = r"\begin{equation}\begin{gathered}a+b\\+c=d \end{gathered}\end{equation}"
    assert "docvortex_tex" not in result.to_dict()["extensions"]
    assert "docvortex_tex" not in result.structured_content()["extensions"]
    assert result.pages[0].blocks[0].content[0].content == r"\mathbf{x}"
    assert result.pages[0].blocks[1].content == portable
    assert portable in result.markdown()
    middle = ParseResult.from_json(result.to_json()).middle_json
    middle.extensions["docvortex_tex"] = {
        "originals": [{"page_idx": 0, "block_index": 1, "formula_index": 0, "latex": display}]
    }
    exported = render_latex(middle)
    assert r"\mathbf{x}" in exported and portable in exported and r"\label{eq:sum}" not in exported


@pytest.mark.parametrize("ext", ["doc", "docx"])
def test_word_comments_survive_host_outputs(ext: str) -> None:
    """真实 Word 路由中保留正文上标、批注回复和回链，普通脚注编号独立。"""
    result = parse(_SAMPLES / f"review.{ext}", tier="flash")
    middle = result.middle_json
    body, *_, note = render_content_list(middle)
    assert note["type"] == "page_footnote" and note["anchor"] == "word-comment-1"
    assert "#word-comment-1" in body["text"] and f"#{body['anchor']}" in note["text"]
    assert all(text in note["text"] for text in ("张三", "李四", "请确认", "已确认"))
    paragraph, *_, last = render_content_list_v2(middle)[0]
    marker = next(s for s in paragraph["content"]["paragraph_content"] if s.get("content") == "[C1]")
    assert marker["style"] == ["superscript"] and marker["url"] == "#" + last["anchor"]
    assert last["content"]["page_footnote_content"][0]["url"] == "#" + paragraph["anchor"]
    assert result.structured_content()["pages"][0]["blocks"][-1]["anchor"] == note["anchor"]
    assert ("[1] 原脚注" if ext == "doc" else "补充回复") in result.markdown()
    assert "旧文" not in result.to_json()


def test_reject_key_and_directory_before_upload(tmp_path: Path) -> None:
    """密钥不能创建远程任务，目录包不能作为批量目录展开。"""
    key = tmp_path / "server.KEY"
    key.write_bytes(b"-----BEGIN PRIVATE KEY-----\n")
    with pytest.raises(InvalidRequestError) as exc:
        MinerUApiParser(api_url="https://example.invalid").parse(key)
    assert exc.value.code == "file_type_unsupported"
    package = tmp_path / "book.pages"
    package.mkdir()
    (package / "embedded.csv").write_text("a,b")
    assert expand_input_paths([str(package)]) == [package]
    with pytest.raises(InvalidRequestError) as exc:
        parse(package)
    assert exc.value.code == "file_type_unsupported"


def test_native_input_errors(tmp_path: Path) -> None:
    """输入损坏、加密、超限进入现有错误模型，不应当作推理失败。"""
    source = tmp_path / "paper.tex"
    for data, code in [(b"\xff\xfe", "file_corrupted"), (b"x" * (8 * 1024**2 + 1), "resource_limit")]:
        source.write_bytes(data)
        with pytest.raises(InvalidRequestError) as exc:
            parse(source)
        assert exc.value.code == code
    source = tmp_path / "bad.pages"
    for encrypted, code in [(False, "file_corrupted"), (True, "file_encrypted")]:
        with ZipFile(source, "w") as package:
            package.writestr("Index/Document.iwa", b"bad")
            if encrypted:
                package.writestr(".iwpv2", b"")
        with pytest.raises(InvalidRequestError) as exc:
            parse(source)
        assert exc.value.code == code
