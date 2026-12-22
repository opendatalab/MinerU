"""验证长图及原生长 PDF 从准备、上传、解析到冻结批次截图的完整路径。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from test_cli_parse_full_document import doclib_harness as doclib_harness
from doclib_test_utils import ParseServices, create_content_read_service, create_parse_services
from docvortex.document import image_pagination as _image_pagination
from docvortex.document import pdf_pagination as _pdf_pagination
from docvortex.document.image_pagination import ImagePaginationOptions
from docvortex.document.pdf import PDFDocument
from loguru import logger
from PIL import Image, ImageDraw
from reportlab.pdfgen.canvas import Canvas

from mineru.doclib.background.compaction import Compaction
from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.core.fts import FTSManager
from mineru.doclib.core.parse_artifacts import parse_batch_derived_pdf_path, parse_batch_json_path, parse_batch_plan_path
from mineru.doclib.rows import FileRow
from mineru.doclib.services.cleanup_svc import CleanupService
from mineru.doclib.services.config_svc import ConfigService
from mineru.errors import InvalidRequestError, MineruError
from mineru.integrations.docvortex import MinerUMetadata, with_mineru_metadata
from mineru_webui.conversion import ConversionFailure, ConversionInput, ConversionRun, ConversionSuccess
from mineru_webui.conversion_service import ConversionService
from mineru_webui.sources import PreparedSource, prepare_source
from mineru.parser import MinerUParser, ParseResult
from mineru.parser.api_client import _V1APIError, _parse_result_from_zip_bytes
from mineru.parser.pagination import (
    PaginationPlan,
    disable_pdf_pagination,
    get_pagination_options,
    prepare_image_for_mineru,
    prepare_pdf_for_mineru,
)
from mineru.parser.task_outputs import build_task_output
from mineru.render import RenderMode
from mineru.types import Tier


requires_pdf_preflight = pytest.mark.skipif(
    not hasattr(_pdf_pagination, "preflight_long_page_pdf"), reason="requires docvortex preflight_long_page_pdf"
)
requires_wide_folds = pytest.mark.skipif(
    not hasattr(_image_pagination.ImagePaginationPlan, "axis"), reason="requires DocVortex horizontal image pagination"
)


def _image(height: int = 960) -> bytes:
    """生成带独立行号的可切长图，短图对照复用相同宽度和绘图规则。"""
    with Image.new("RGB", (180, height), "white") as image, BytesIO() as buffer:
        draw = ImageDraw.Draw(image)
        for y in range(14, height - 12, 22):
            draw.text((10, y), f"Text row {y}", fill="blue")
        image.save(buffer, format="PNG")
        return buffer.getvalue()


def _folded_image() -> bytes:
    """不同底色标识四个窄折面，拆分后的每一面都超过纵向分页比例。"""
    with Image.new("RGB", (1160, 640), "white") as image, BytesIO() as buffer:
        draw = ImageDraw.Draw(image)
        for i in range(4):
            x = i * 290
            draw.rectangle((x, 0, x + 289, 639), fill=(255, 255 - 8 * i, 255))
            if i:
                draw.line((x, 0, x, 639), fill="black", width=2)
            for y in range(14, 620, 20):
                draw.text((x + 20, y), f"Panel {i + 1} row {y}", fill="navy")
        image.save(buffer, format="PNG")
        return buffer.getvalue()


def test_fold_plan_validation() -> None:
    """远程横向计划按图宽校验，旧版计划始终按图高校验。"""
    plan = {
        "schema_version": 2,
        "axis": "x",
        "width_px": 1160,
        "height_px": 640,
        "cuts": [0, 290, 580, 870, 1160],
        "source_sha256": "a" * 64,
    }
    assert PaginationPlan.from_json(json.dumps(plan)).translate("1") == "1-4"
    for key, value in (("width_px", 640), ("axis", "y"), ("schema_version", 1)):
        with pytest.raises(ValueError):
            PaginationPlan.from_json(json.dumps({**plan, key: value}))


@requires_wide_folds
def test_folded_image_preview_range_and_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WebUI、SDK、API 压缩包使用相同横向计划，选页后不再次纵切。"""
    path = tmp_path / "panels.png"
    path.write_bytes(_folded_image())
    preview = prepare_source(path, source_id="d" * 32, output_root=tmp_path)
    assert preview.parse_path == preview.preview_pdf_path and preview.output_page_count == 4
    parser = MinerUParser(tier="flash", parse_mode="txt")
    result = parser.parse(path)
    assert result.derived_pdf_bytes == preview.parse_path.read_bytes()
    assert result.pagination_plan_json == (preview.root / "panels.pagination.json").read_text()
    plan = json.loads(result.pagination_plan_json)
    assert plan["axis"] == "x" and plan["cuts"][-1] == 1160
    assert PaginationPlan.from_json(result.pagination_plan_json).translate("1") == "1-4"
    selected = parser.parse(preview.parse_path, page_range="2-3")
    assert [page.page_idx for page in selected.pages] == [1, 2]
    assert selected.derived_pdf_bytes is None
    archive = build_task_output(result, ["default"], tmp_path / "task")
    received = _parse_result_from_zip_bytes(archive, include_images=False)
    assert received.pagination_plan_json == result.pagination_plan_json
    assert received.derived_pdf_bytes == result.derived_pdf_bytes
    monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
    assert prepare_image_for_mineru(path.read_bytes()).output_page_count == 1


def _pdf(*, mixed: bool = False, height: int = 960) -> bytes:
    """生成有文本层的长 PDF，混合样本首尾各有一页普通页面。"""
    with BytesIO() as buffer:
        painter = Canvas(buffer, pagesize=(180, height), invariant=1)
        painter.setTitle("Original long PDF")
        painter.setAuthor("Original author")
        if mixed:
            painter.setPageSize((180, 200))
            painter.drawString(10, 100, "First short page")
            painter.showPage()
        painter.setPageSize((180, height))
        for y in range(14, height - 12, 22):
            painter.drawString(10, height - y, f"Text row {y}")
        painter.showPage()
        if mixed:
            painter.setPageSize((180, 200))
            painter.drawString(10, 100, "Last short page")
        painter.save()
        return buffer.getvalue()


def _structure_pdf(case: str, height: int, *, second_height: int | None = None) -> bytes:
    """构造带交叉引用表的文本 PDF；双页样本的重复 Tabs 或 ProcSet 键仅放在末页。"""
    catalog = {
        "PageMode": "/PageMode /UseNone /PageMode /UseOutlines",
        "layout": "/PageLayout /SinglePage /PageLayout /SinglePage",
        "viewprefs": "/ViewerPreferences << /HideToolbar true >> /ViewerPreferences << /FitWindow true >>",
        "formRef": "/AcroForm 9 0 R",
        "emptyForm": "/AcroForm << /Fields [] >>",
    }.get(case, "")
    tabs = "/Tabs /R /Tabs /C" if case == "pageTabs" else ""
    resources = {
        "resource": "/ProcSet [/PDF /Text] /ProcSet [/PDF /Text]",
        "unusedXObject": "/XObject << /Unused 9 0 R >>",
    }.get(case, "")
    rows = "".join(f"BT /F1 10 Tf 12 {y} Td (Test row {y}) Tj ET\n" for y in range(30, height, 60))
    info = "/Title (First) /Title (Second)" if case == "info" else "/Title (Test)"
    objects = [
        f"<< /Type /Catalog /Pages 2 0 R {catalog} >>",
        (
            "<< /Type /Pages /Kids [3 0 R 8 0 R] /Count 2 >>"
            if second_height is not None
            else "<< /Type /Pages /Kids [3 0 R] /Count 1 >>"
        ),
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 180 {height}] /Resources 4 0 R /Contents 5 0 R "
        f"{tabs if second_height is None else ''} >>",
        f"<< /Font << /F1 6 0 R >> {resources if second_height is None else ''} >>",
        f"<< /Length {len(rows)} >>\nstream\n{rows}endstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< {info} >>",
    ]
    if second_height is not None and case != "danglingPage":
        resource_ref = 9 if resources else 4
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 180 {second_height}] /Resources {resource_ref} 0 R {tabs} >>"
        )
        if resources:
            objects.append(f"<< {resources} >>")
    pdf = bytearray(b"\n" if case == "prefix" else b"")
    pdf.extend(b"%PDF-1.4\n")
    offsets = []
    for number, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n{obj}\nendobj\n".encode("ascii"))
    startxref = len(pdf) + (1 if case == "xref" else 0)
    size = len(objects) + 1
    pdf.extend(f"xref\n0 {size}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(f"trailer\n<< /Size {size} /Root 1 0 R /Info 7 0 R >>\nstartxref\n{startxref}\n".encode("ascii"))
    if case != "eof":
        pdf.extend(b"%%EOF\n")
    return bytes(pdf)


@pytest.fixture(autouse=True)
def _pagination_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """每例从默认分页开关开始，禁用与测试无关的联网增强。"""
    monkeypatch.delenv("MINERU_LONG_PAGE_PAGINATION", raising=False)
    monkeypatch.delenv("MINERU_LONG_PAGE_MAX_HEIGHT_PX", raising=False)
    monkeypatch.setenv("DOCVORTEX_PDF_RENDER_BACKEND", "legacy")
    monkeypatch.setenv("MINERU_LLM_AIDED_FEATURES_TITLE_LEVELING", "false")
    monkeypatch.setenv("MINERU_LLM_AIDED_FEATURES_CROSS_PAGE_TABLE_CELL_MERGE", "false")


@pytest.mark.parametrize("height", [240, 960], ids=["regular", "long"])
@pytest.mark.parametrize(
    "case",
    ["PageMode", "layout", "viewprefs", "xref", "eof", "pageTabs", "resource", "unusedXObject", "info", "formRef", "prefix"],
)
def test_structure_sdk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str, height: int) -> None:
    """用关闭分页的 SDK 输出作基线，检查回退保留原文，切页保留每一行。"""
    path = tmp_path / "source.pdf"
    path.write_bytes(_structure_pdf(case, height))
    parser = MinerUParser(tier="flash", parse_mode="txt", image_analysis=False)
    if case == "formRef":
        prepared_input = parser._prepare_input(path)
        assert prepared_input.derived_pdf_bytes is None
        assert prepared_input.file_bytes == path.read_bytes()
    if case in {"prefix", "viewprefs"}:
        original = path.read_bytes()
        prepared = prepare_pdf_for_mineru(original)
        assert prepared.paginated is False
        assert prepared.strategy == "unreadable_pdf_structure"
        assert prepared.pdf_bytes == original
    result = parser.parse(path)
    monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
    baseline = parser.parse(path)
    assert len(baseline.pages) == 1
    if height == 960 and case == "info":
        assert len(result.pages) > 1
        assert json.loads(result.pagination_plan_json)["strategy"] == "vector_split"
        assert "Test row" in result.markdown()
        # 各切片顶端的相似行可能被标为页眉，完整渲染应保留这些行。
        rows = re.findall(r"Test row \d+", result.markdown(mode=RenderMode.FULL))
        assert rows == re.findall(r"Test row \d+", baseline.markdown(mode=RenderMode.FULL))
    else:
        assert len(result.pages) == 1
        assert hashlib.sha256(result.markdown().encode()).digest() == hashlib.sha256(baseline.markdown().encode()).digest()


def test_structure_empty_form(tmp_path: Path) -> None:
    """合法空表单的长页可正常解析，并保留为原始单页。"""
    path = tmp_path / "form.pdf"
    path.write_bytes(_structure_pdf("emptyForm", 960))
    result = MinerUParser(tier="flash", parse_mode="txt", image_analysis=False).parse(path)
    assert len(result.pages) == 1
    assert result.derived_pdf_bytes is None


@requires_pdf_preflight
@pytest.mark.parametrize("case", ["PageMode", "emptyForm", "formRef", "pageTabs", "prefix", "danglingPage", "clean"])
def test_sdk_partial_long_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    """对照关闭分页的选区正文，检查原件排除条件及正常长页的全部切片。"""
    path = tmp_path / "source.pdf"
    path.write_bytes(_structure_pdf(case, 960, second_height=240))
    parser = MinerUParser(tier="flash", parse_mode="txt", image_analysis=False)
    result = parser.parse(path, page_range="1")
    if case == "clean":
        assert len(result.pages) == 4
        assert json.loads(result.pagination_plan_json)["scope"] == "selection"
        rows = re.findall(r"Test row \d+", result.markdown(mode=RenderMode.FULL))
        assert rows == [f"Test row {y}" for y in reversed(range(30, 960, 60))]
    else:
        assert len(result.pages) == 1
        assert result.derived_pdf_bytes is None and result.pagination_plan_json is None
        monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
        assert "Test row" in result.markdown()
        assert result.markdown() == parser.parse(path, page_range="1").markdown()


def test_sdk_partial_long_page_without_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """旧版 DocVortex 缺少预检入口时仍能切分选区并记录选区范围。"""
    monkeypatch.delattr(_pdf_pagination, "preflight_long_page_pdf", raising=False)
    path = tmp_path / "source.pdf"
    path.write_bytes(_structure_pdf("clean", 960, second_height=240))
    result = MinerUParser(tier="flash", parse_mode="txt", image_analysis=False).parse(path, page_range="1")
    assert len(result.pages) == 4
    assert json.loads(result.pagination_plan_json)["scope"] == "selection"


@requires_pdf_preflight
def test_sdk_partial_short_page_skips_original_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """选中短页时只预检提取的单页，即使原件包含长页和重复目录键。"""
    path = tmp_path / "source.pdf"
    original = _structure_pdf("PageMode", 240, second_height=960)
    path.write_bytes(original)
    preflight = Mock(wraps=_pdf_pagination.preflight_long_page_pdf)
    monkeypatch.setattr(_pdf_pagination, "preflight_long_page_pdf", preflight)
    result = MinerUParser(tier="flash", parse_mode="txt", image_analysis=False).parse(path, page_range="1")
    assert len(result.pages) == 1
    assert result.derived_pdf_bytes is None and result.pagination_plan_json is None
    preflight.assert_called_once()
    assert preflight.call_args.args[0] != original


@pytest.mark.parametrize("data,code", [(b"%PDF-1.4\ntruncated", "file_corrupted"), (b"text", "file_type_unsupported")])
def test_structure_invalid_sdk_input(tmp_path: Path, data: bytes, code: str) -> None:
    """真实损坏和后缀伪装仍从 SDK 返回各自的输入错误码。"""
    path = tmp_path / "invalid.pdf"
    path.write_bytes(data)
    with pytest.raises(InvalidRequestError) as error:
        MinerUParser(tier="flash", parse_mode="txt", image_analysis=False).parse(path)
    assert error.value.code == code


def test_structure_warning() -> None:
    """结构回退记录页数和短指纹，正常短页跳过分页时保持安静。"""
    records = []
    sink_id = logger.add(records.append, level="WARNING")
    try:
        data = _structure_pdf("PageMode", 240)
        prepared = prepare_pdf_for_mineru(data)
        assert prepared.paginated is False and prepared.strategy == "unreadable_pdf_structure"
        assert prepared.source_page_count == prepared.output_page_count == 1
        [warning] = records
        assert "unreadable_pdf_structure" in warning
        assert warning.record["extra"]["source_page_count"] == 1
        assert warning.record["extra"]["source_sha256_prefix"] == hashlib.sha256(data).hexdigest()[:12]
        records.clear()
        assert prepare_pdf_for_mineru(_structure_pdf("clean", 240)).strategy == "not_long"
        assert not records
    finally:
        logger.remove(sink_id)


@pytest.mark.parametrize("case,height", [("PageMode", 240), ("PageMode", 960), ("unusedXObject", 240), ("info", 960)])
def test_structure_webui(tmp_path: Path, case: str, height: int) -> None:
    """WebUI 预览和解析复用原件，成功分页时两者使用已落盘的派生文件。"""
    path = tmp_path / "source.pdf"
    path.write_bytes(_structure_pdf(case, height))
    prepared = prepare_source(path, source_id="b" * 32, output_root=tmp_path)
    assert prepared.preview_pdf_path == prepared.parse_path
    if case == "info":
        assert prepared.output_page_count > 1
        assert prepared.parse_path == prepared.root / "source.paginated.pdf"
        assert prepared.parse_path.is_file() and (prepared.root / "source.pagination.json").is_file()
    else:
        assert prepared.output_page_count == 1
        assert prepared.parse_path == prepared.source_path


def test_structure_webui_truncated(tmp_path: Path) -> None:
    """WebUI 准备阶段仍拒绝无法打开的截断 PDF。"""
    path = tmp_path / "truncated.pdf"
    path.write_bytes(b"%PDF-1.4\ntruncated")
    with pytest.raises(ValueError):
        prepare_source(path, source_id="b" * 32, output_root=tmp_path)


def test_env_options_and_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """校验所有开关、显式禁用、配置高度及真实解码预算的产品错误。"""
    assert get_pagination_options() == ImagePaginationOptions()
    monkeypatch.setenv("MINERU_LONG_PAGE_MAX_HEIGHT_PX", "720")
    for value in ("auto", "1", "TRUE", "Yes", "on"):
        monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", value)
        assert get_pagination_options() == ImagePaginationOptions(max_page_height_px=720)
    for value in ("none", "OFF", "0", "False"):
        monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", value)
        assert get_pagination_options() is None
        assert prepare_pdf_for_mineru(b"unopened").source_page_count == 0
    monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "sometimes")
    with pytest.raises(ValueError, match="MINERU_LONG_PAGE_PAGINATION"):
        get_pagination_options()
    monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "auto")
    for height in ("63", "many"):
        monkeypatch.setenv("MINERU_LONG_PAGE_MAX_HEIGHT_PX", height)
        with pytest.raises(ValueError, match="MINERU_LONG_PAGE_MAX_HEIGHT_PX"):
            get_pagination_options()
    with pytest.raises(InvalidRequestError) as error:
        prepare_image_for_mineru(_image(), options=ImagePaginationOptions(max_source_pixels=128))
    assert (error.value.code, error.value.param) == ("resource_limit", "input")


@pytest.mark.parametrize("ext", ["png", "pdf"])
def test_parser_modes_and_idempotence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ext: str) -> None:
    """输入只分页一次，解析结果携带完整输入和稳定计划，旧模式仍保留单页。"""
    path = tmp_path / f"long.{ext}"
    path.write_bytes(_image() if ext == "png" else _pdf())
    parser = MinerUParser(tier="flash", parse_mode="txt", image_analysis=False)
    prepared = parser._prepare_input(path)
    assert prepared.file_bytes == prepared.derived_pdf_bytes
    assert hashlib.sha256(prepared.pagination_plan_json.encode()).hexdigest() == prepared.pagination_plan_sha256
    plan = json.loads(prepared.pagination_plan_json)
    if ext == "pdf":
        assert plan["strategy"] == "vector_split"
        assert plan["source_pdf_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        assert [m["output_page_index"] for m in plan["page_mappings"]] == list(range(4))
    else:
        assert plan["status"] == "partitioned"
        with pytest.raises(InvalidRequestError, match="full-document"):
            parser.parse(path, page_range="2")
    again = prepare_pdf_for_mineru(prepared.file_bytes)
    assert not again.paginated and again.pdf_bytes == prepared.file_bytes and again.output_page_count == 4
    monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "none")
    legacy = parser._prepare_input(path)
    assert legacy.derived_pdf_bytes is legacy.pagination_plan_json is legacy.pagination_plan_sha256 is None
    with PDFDocument(legacy.file_bytes) as document:
        assert document.page_count == 1
    if ext == "pdf":
        assert legacy.file_bytes == path.read_bytes()


def test_disable_pdf_pagination_in_worker() -> None:
    """验证线程继承当前 PDF 分页决定，显式选项、图片和上下文外的解析仍能分页。"""
    pdf = _pdf()

    async def scenario() -> None:
        """分别在作用域内外提交同一长页给工作线程。"""
        with disable_pdf_pagination():
            assert not (await asyncio.to_thread(prepare_pdf_for_mineru, pdf)).paginated
            assert prepare_pdf_for_mineru(pdf, options=ImagePaginationOptions()).paginated
            assert prepare_image_for_mineru(_image()).paginated
        assert (await asyncio.to_thread(prepare_pdf_for_mineru, pdf)).paginated

    asyncio.run(scenario())


def test_short_image_single_page() -> None:
    """普通图片在两种编码下均保持一页和同样的宽高比。"""
    for prepared in (prepare_image_for_mineru(_image(240)), prepare_image_for_mineru(_image(240), options=None)):
        assert not prepared.paginated and prepared.output_page_count == 1
        with PDFDocument(prepared.pdf_bytes) as doc:
            width, height = doc.page_size(0)
            assert width / height == pytest.approx(0.75)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_pdf_range_before_pagination_and_api_round_trip(tmp_path: Path, asynchronous: bool) -> None:
    """先选原件第二页，再切为四页；SDK 和默认 API 包使用同一冻结身份。"""
    path = tmp_path / "mixed.pdf"
    path.write_bytes(_pdf(mixed=True))
    parser = MinerUParser(tier="flash", parse_mode="txt", image_analysis=False)
    prepared = parser._prepare_input(path, "2")
    assert prepared.retained_page_indices == list(range(4))
    assert not prepared.broken_page_indices
    result = asyncio.run(parser.parse_async(path, page_range="2")) if asynchronous else parser.parse(path, page_range="2")
    assert [page.page_idx for page in result.pages] == list(range(4))
    assert result.derived_pdf_bytes and result.pagination_plan_sha256
    assert result.middle_json.metadata.document.page_count == 3
    assert not result.middle_json.is_full_document
    plan = json.loads(result.pagination_plan_json)
    assert (plan["scope"], plan["source_pdf_sha256"], plan["source_page_count"]) == (
        "selection",
        hashlib.sha256(path.read_bytes()).hexdigest(),
        3,
    )
    assert [m["source_page_index"] for m in plan["page_mappings"]] == [1] * 4
    assert "Text row" in result.markdown() and "short page" not in result.markdown()
    payload = result.to_dict()
    assert result == ParseResult(result.middle_json)
    assert ParseResult.from_dict(payload).derived_pdf_bytes is None
    assert not {"derived_pdf_bytes", "pagination_plan_json", "pagination_plan_sha256"} & payload.keys()
    archive = build_task_output(result, ["default"], tmp_path / "task")
    with zipfile.ZipFile(archive) as output:
        assert output.read("pagination/source.pdf") == result.derived_pdf_bytes
        assert json.loads(output.read("pagination/plan.json")) == plan
    received = _parse_result_from_zip_bytes(archive, include_images=False)
    assert received.derived_pdf_bytes == result.derived_pdf_bytes
    assert received.pagination_plan_json == result.pagination_plan_json
    assert received.pagination_plan_sha256 == hashlib.sha256(received.pagination_plan_json.encode()).hexdigest()


@pytest.mark.parametrize("ext", ["png", "pdf"])
def test_gradio_caps_the_previewed_document(tmp_path: Path, ext: str) -> None:
    """真实转换服务按共用的四页 PDF 拒绝超限整本，合法范围传给同一路径。"""
    path = tmp_path / f"long.{ext}"
    path.write_bytes(_image() if ext == "png" else _pdf())

    async def parse_received(path: Path, *, tier: str, page_range: str, **kwargs: object) -> ParseResult:
        """实际解析服务收到的派生路径及页范围，以便在落盘结果中核对源属性。"""
        return MinerUParser(tier=tier, parse_mode="txt").parse(path, page_range=page_range)

    client = SimpleNamespace(parse_file=AsyncMock(side_effect=parse_received))

    async def scenario() -> None:
        """校验限页、租约重用、摘要文件及准备状态的往返。"""
        service = ConversionService(client, tier_choices=("flash",), output_root=tmp_path, max_pages=2, slot=None)
        source = await service.sources.prepare("session", path, "a" * 32, 1)
        assert source.source_path.read_bytes() == path.read_bytes()
        assert source.parse_path == source.preview_pdf_path != source.source_path
        assert PreparedSource.from_state(source.as_state(), source_root=source.root.parent) == source
        assert (source.root / "long.pagination.json").is_file()
        request = ConversionInput(str(path), 0, "", False, "session", source.source_id)
        if ext == "pdf":
            # 模拟栅格化派生 PDF 没有原件 /Info 的情况，转换客户端仍实际解析收到的路径。
            from pypdf import PdfReader, PdfWriter

            writer = PdfWriter()
            writer.append_pages_from_reader(PdfReader(BytesIO(source.parse_path.read_bytes())))
            writer.metadata = None
            writer.write(source.parse_path)
        full_request = ConversionInput(str(path), 0, "all", False, "session", source.source_id)
        rejected = await service.execute(ConversionRun("a"), full_request, public_base_url="http://test.local")
        assert isinstance(rejected, ConversionFailure) and "page_range_invalid" in rejected.message
        client.parse_file.assert_not_awaited()
        service.max_pages = 5
        accepted = await service.execute(ConversionRun("b"), request, public_base_url="http://test.local")
        assert isinstance(accepted, ConversionSuccess)
        assert accepted.output.preview.pdf_path == client.parse_file.await_args.args[0] == source.parse_path
        if ext == "pdf":
            exported = ParseResult.from_json(accepted.output.artifacts.middle_json_path.read_text())
            assert (
                exported.middle_json.metadata.document.title,
                exported.middle_json.metadata.document.authors,
                exported.middle_json.metadata.document.page_count,
            ) == ("Original long PDF", ["Original author"], 1)
        service.max_pages = 2
        default = await service.execute(ConversionRun("default"), request, public_base_url="http://test.local")
        assert isinstance(default, ConversionSuccess)
        assert client.parse_file.await_args.kwargs["page_range"] == "1-2"
        selection = ConversionInput(str(path), 0, "3-4", False, "session", source.source_id)
        subset = await service.execute(ConversionRun("c"), selection, public_base_url="http://test.local")
        assert isinstance(subset, ConversionSuccess)
        assert client.parse_file.await_args.kwargs["page_range"] == "3-4"

    asyncio.run(scenario())


@pytest.mark.parametrize("selection", ["", "2"])
def test_gradio_preview_uses_server_pagination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selection: str) -> None:
    """WebUI 关闭分页、V1 开启分页时，整本和局部选区都预览服务端实际解析的切片。"""
    from mineru_webui.conversion_ui import build_conversion_receipt

    path = tmp_path / "server-split.pdf"
    path.write_bytes(_pdf(mixed=bool(selection)))
    monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
    bundle = tmp_path / "api" / "result.zip"

    async def parse_at_server(source: Path, *, tier: str, page_range: str, **kwargs: object) -> ParseResult:
        """用服务端分页设置解析实际上传文件，并经过默认 ZIP 的打包和客户端解包。"""
        assert page_range == selection
        with monkeypatch.context() as server:
            server.setenv("MINERU_LONG_PAGE_PAGINATION", "auto")
            result = MinerUParser(tier=tier, parse_mode="txt").parse(source, page_range=page_range)
        assert build_task_output(result, ["default"], bundle.parent) == bundle
        return _parse_result_from_zip_bytes(bundle, include_images=True)

    async def scenario() -> None:
        """从上传预览到浏览器回执核对路径、字节和解析页号，保留独立的上传选区。"""
        client = SimpleNamespace(parse_file=parse_at_server)
        service = ConversionService(client, tier_choices=("flash",), output_root=tmp_path, max_pages=None, slot=None)
        prepared = await service.sources.prepare("session", path, "a" * 32, 1)
        with PDFDocument(prepared.preview_pdf_path.read_bytes()) as before:
            assert before.page_count == (3 if selection else 1)
        request = ConversionInput(str(path), 0, selection, False, "session", prepared.source_id)
        outcome = await service.execute(ConversionRun("run"), request, public_base_url="http://test.local")
        assert isinstance(outcome, ConversionSuccess)
        with zipfile.ZipFile(bundle) as archive:
            expected = archive.read("pagination/source.pdf")
        output = outcome.output
        preview = output.preview.pdf_path
        assert preview.is_relative_to(output.artifacts.root)
        assert preview.read_bytes() == expected
        assert prepared.preview_pdf_path.read_bytes() == path.read_bytes()
        pages = ParseResult.from_json(output.artifacts.middle_json_path.read_text()).pages
        with PDFDocument(preview.read_bytes()) as document:
            assert [page.page_idx for page in pages] == list(range(document.page_count)) == list(range(4))
        receipt = json.loads(
            build_conversion_receipt(
                outcome,
                status_html="",
                run_id="run",
                sequence=1,
                output_root=tmp_path,
                public_base_url="http://test.local",
                download_formats=(),
            )
        )
        assert receipt["outputs"][2]["value"]["path"] == str(preview)

    asyncio.run(scenario())


@pytest.mark.parametrize("ext", ["png", "pdf"])
def test_gradio_atomic_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ext: str) -> None:
    """注入第二次原子替换失败，原件和已提升的 PDF 均随准备目录回收。"""
    path = tmp_path / f"long.{ext}"
    path.write_bytes(_image() if ext == "png" else _pdf())
    replace = os.replace

    def fail_plan(src: Path, dst: Path) -> None:
        """在计划已暂存、PDF 已发布的边界模拟磁盘故障。"""
        assert src.parent == dst.parent and src.is_file()
        if dst.name.endswith(".pagination.json"):
            raise OSError("plan write failed")
        replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_plan)
    with pytest.raises(OSError, match="plan write failed"):
        prepare_source(path, source_id="b" * 32, output_root=tmp_path)
    assert not list((tmp_path / "gradio/sources").iterdir())


@pytest.fixture
def native_doclib(monkeypatch: pytest.MonkeyPatch) -> None:
    """对 Doclib 指定离线 Flash 文本模式，解析和截图继续使用真实 PDFium。"""
    native_parse = MinerUParser(tier="flash", parse_mode="txt").parse

    def parse_native(source: str, *, tier: str, page_range: str) -> ParseResult:
        """强制使用可离线运行的原生文本路径。"""
        assert tier == "flash"
        return native_parse(source, page_range=page_range)

    monkeypatch.setattr("mineru.parser.parse", parse_native)


@pytest.mark.parametrize("ext", ["png", "pdf", pytest.param("fold.png", marks=requires_wide_folds)])
def test_doclib_screenshots_stay_bound_to_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ext: str, native_doclib: None
) -> None:
    """通过真实队列和 SQLite 写出整本；模拟切点变化后逐字节核对第 2 页与块裁图。"""
    path = tmp_path / f"long.{ext}"
    path.write_bytes(_folded_image() if ext == "fold.png" else _image() if ext == "png" else _pdf())

    async def scenario() -> None:
        """保留旧批次并移走源文件，逐页核验真实定位器和清理结果。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        try:
            services = create_parse_services(db, FTSManager(db), ConfigService(db), str(tmp_path), parse_lock_timeout_sec=60)
            await services.queue.request_parse(str(path), tier="flash")
            task = await services.queue.acquire_task()
            assert task and await services.execution.process_doc(task)
            row = await services.queue.get_parse_record(task["id"])
            assert row["status"] == "done" and row["page_range"] == "1-4"
            doc = await db.fetchone("SELECT short_id, page_count FROM docs WHERE sha256=?", (row["sha256"],))
            assert doc["page_count"] == 4
            batch = parse_batch_json_path(str(tmp_path), row["sha256"], row["tier"], row["page_range"], row["done_at"])
            frozen = parse_batch_derived_pdf_path(batch)
            assert frozen.is_file() and parse_batch_plan_path(batch).is_file()
            pages = ParseResult.from_json(Path(batch).read_text()).pages
            block = next(block for block in pages[1].blocks if block.index is not None and block.bbox)
            with PDFDocument(frozen.read_bytes()) as document:
                expected_page = document.render_image(1, image_format="png").data
                expected_crop = document.render_image(1, bbox=block.bbox, image_format="png").data
                assert expected_page != document.render_image(0, image_format="png").data
            path.unlink()
            forbidden = Mock(side_effect=AssertionError("old batch was repaginated"))
            monkeypatch.setattr("docvortex.document.image_pagination.prepare_image_pdf", forbidden)
            monkeypatch.setattr("mineru.parser.pagination.prepare_pdf_for_mineru", forbidden)
            reader = create_content_read_service(db, data_dir=str(tmp_path))
            locator = f"doc:{doc['short_id']}/tier:flash/page:2"
            for suffix, expected in (("", expected_page), (f"/block:{block.index + 1}", expected_crop)):
                response = await reader.read_locator(locator + suffix, format="image", image_format="png")
                assert Path(response.asset.path).read_bytes() == expected
            forbidden.assert_not_called()
            cleanup = CleanupService(db, str(tmp_path))
            await db.execute("DELETE FROM files WHERE sha256=?", (row["sha256"],))
            assert await cleanup.cleanup_orphans(dry_run=False) == 1
            assert not Path(batch).exists() and not frozen.exists() and not parse_batch_plan_path(batch).exists()
        finally:
            await db.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(("source_kind", "filename"), [("pdf", "scan.csv"), ("pdf", "scan.png"), ("image", "scan.csv")])
def test_doclib_freezes_pagination_for_renamed_files(
    tmp_path: Path, native_doclib: None, monkeypatch: pytest.MonkeyPatch, source_kind: str, filename: str
) -> None:
    """文件名与内容类型不同时，首次整本解析和失效后重试都要保留同一份分页。"""
    path = tmp_path / filename
    path.write_bytes(_pdf(mixed=True) if source_kind == "pdf" else _image())
    expected_pages = 6 if source_kind == "pdf" else 4

    async def scenario() -> None:
        """真实入库并发布后关闭分页、回收失效批次，逐字节核对重试保留的冻结本。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        try:
            services = create_parse_services(db, FTSManager(db), ConfigService(db), str(tmp_path), parse_lock_timeout_sec=60)

            async def parse_frozen_copy() -> bytes:
                """解析整本并读取与已发布批次绑定的 PDF。"""
                submitted = await services.queue.request_parse(str(path), tier="flash")
                task = await services.queue.acquire_task()
                success = await services.execution.process_doc(task)
                record = await services.queue.get_parse_record(task["id"])
                assert success, record["error"]
                assert record["page_range"] == f"1-{expected_pages}"
                batch = parse_batch_json_path(str(tmp_path), submitted.sha256, "flash", record["page_range"], record["done_at"])
                return parse_batch_derived_pdf_path(batch).read_bytes()

            original = await parse_frozen_copy()
            await services.queue.invalidate(hashlib.sha256(path.read_bytes()).hexdigest())
            await Compaction(db, 1, str(tmp_path))._compact()
            monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
            assert await parse_frozen_copy() == original
        finally:
            await db.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", [OSError, asyncio.CancelledError])
def test_doclib_partial_write_never_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: type[BaseException], native_doclib: None
) -> None:
    """在最后一个文件提升时注入故障或取消，两个已写出的分页附件均须回收。"""
    path = tmp_path / "long.pdf"
    path.write_bytes(_pdf())
    replace = os.replace

    def reject_json(src: Path, dst: Path) -> None:
        """只在已写好 PDF 和计划之后中断，保留此前的真实磁盘操作。"""
        if dst.name.endswith(".json") and not dst.name.endswith(".pagination.json"):
            assert parse_batch_derived_pdf_path(dst).exists() and parse_batch_plan_path(dst).exists()
            raise failure("failed final write")
        replace(src, dst)

    async def scenario() -> None:
        """核对失败状态、解锁、文件清理和可重试性。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        try:
            services = create_parse_services(db, FTSManager(db), ConfigService(db), str(tmp_path), parse_lock_timeout_sec=60)
            await services.queue.request_parse(str(path), tier="flash")
            task = await services.queue.acquire_task()
            with monkeypatch.context() as context:
                context.setattr(os, "replace", reject_json)
                if failure is asyncio.CancelledError:
                    with pytest.raises(asyncio.CancelledError):
                        await services.execution.process_doc(task)
                else:
                    assert not await services.execution.process_doc(task)
            row = await db.fetchone("SELECT status, done_at, locked_at FROM parses WHERE id=?", (task["id"],))
            assert row == {"status": "failed", "done_at": None, "locked_at": None}
            assert not any(p.is_file() for p in (tmp_path / "parsed").rglob("*"))
            await services.queue.request_parse(str(path), tier="flash")
            retry = await services.queue.acquire_task()
            assert retry and await services.execution.process_doc(retry)
        finally:
            await db.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("retry", ["force", "invalidate", "upgrade"])
def test_doclib_reuses_frozen_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_doclib: None, retry: str) -> None:
    """长图改变切片高度后，同档重试、失效回收和升档均使用首次解析的整本坐标。"""
    path = tmp_path / "scan.png"
    path.write_bytes(_image())

    async def scenario() -> None:
        """核对真实队列、冻结文件、末页截图，以及升级请求实际传给 API 的输入。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        try:
            services = create_parse_services(db, FTSManager(db), ConfigService(db), str(tmp_path), parse_lock_timeout_sec=60)
            receipt = await services.queue.request_parse(str(path), tier="flash")
            assert await services.execution.process_doc(await services.queue.acquire_task())
            saved_pdf = next((tmp_path / "parsed").rglob("*.source.pdf")).read_bytes()
            saved_plan = next((tmp_path / "parsed").rglob("*.pagination.json")).read_bytes()
            with PDFDocument(saved_pdf) as frozen:
                assert frozen.page_count == 4
                last_page = frozen.render_image(3, image_format="png").data
            monkeypatch.setenv("MINERU_LONG_PAGE_MAX_HEIGHT_PX", "160")
            assert prepare_image_for_mineru(path.read_bytes()).output_page_count == 7
            if retry == "invalidate":
                assert await services.queue.invalidate(receipt.sha256) == 1
                await Compaction(db, 1, str(tmp_path))._compact()
            tier = "basic" if retry == "upgrade" else "flash"
            if retry == "upgrade":
                from mineru.parser.api_client import MinerUApiParser

                services.execution.health.local.probe.tiers = [tier]
                monkeypatch.setattr(
                    services.execution, "_resolve_api_target", AsyncMock(return_value=("http://test", None, "local"))
                )

                async def parse_api(_client: MinerUApiParser, source: str, *, page_range: str) -> ParseResult:
                    """仅替换 API 传输，核对上传的是冻结 PDF 且整本图片不传局部选区。"""
                    upload = Path(source)
                    assert upload.suffix == ".pdf" and upload.read_bytes() == saved_pdf
                    assert page_range == ""
                    return MinerUParser(tier="flash", parse_mode="txt").parse(upload)

                monkeypatch.setattr(MinerUApiParser, "parse_async", parse_api)
            await services.queue.request_parse(str(path), tier=tier, force=retry == "force")
            task = await services.queue.acquire_task()
            assert await services.execution.process_doc(task)
            row = await services.queue.get_parse_record(task["id"])
            assert row["page_range"] == "1-4"
            batch = Path(parse_batch_json_path(str(tmp_path), receipt.sha256, tier, row["page_range"], row["done_at"]))
            assert parse_batch_derived_pdf_path(batch).read_bytes() == saved_pdf
            assert parse_batch_plan_path(batch).read_bytes() == saved_plan
            result = ParseResult.from_json(batch.read_text())
            assert [page.page_idx for page in result.pages] == list(range(4))
            assert result.middle_json.metadata.document.page_count is None
            assert (await db.fetchone("SELECT page_count FROM docs"))["page_count"] == 4
            reader = create_content_read_service(db, data_dir=str(tmp_path))
            screenshot = await reader.read_locator(
                f"doc:{receipt.short_id}/tier:{tier}/page:4", format="image", image_format="png"
            )
            assert Path(screenshot.asset.path).read_bytes() == last_page
        finally:
            await db.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(("height", "page_count", "read_tier"), [(960, 4, "basic"), (240, 1, "standard")])
def test_image_expansion_replaces_legacy_read_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, height: int, page_count: int, read_tier: str
) -> None:
    """图片首次分片后，默认读取、截图和索引使用新坐标；同为单页时保留高档缓存。"""
    path = tmp_path / "scan.png"
    raw = _image(height)
    path.write_bytes(raw)
    parser = MinerUParser(tier="flash", parse_mode="txt")
    with monkeypatch.context() as legacy_env:
        legacy_env.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
        legacy = parser.parse(path)
    current = parser.parse(path)
    with_mineru_metadata(legacy.middle_json, MinerUMetadata(tier="standard", parse_mode="txt"))
    with_mineru_metadata(current.middle_json, MinerUMetadata(tier="basic", parse_mode="txt"))
    assert len(legacy.pages) == 1 and len(current.pages) == page_count

    async def scenario() -> None:
        """仅替代推理服务，用真实队列发布两个档位的结果并通过定位器核对截图。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        try:
            fts = FTSManager(db)
            services = create_parse_services(db, fts, ConfigService(db), str(tmp_path), parse_lock_timeout_sec=60)
            reader = create_content_read_service(db, data_dir=str(tmp_path))
            replies = AsyncMock(side_effect=[(legacy, "local"), (current, "local")])
            monkeypatch.setattr(services.execution, "_parse_via_api", replies)

            old = await services.queue.request_parse(str(path), tier="standard")
            assert await services.execution.process_doc(await services.queue.acquire_task())
            locator = f"doc:{old.short_id}"
            assert (await reader.read_locator(locator)).tier == "standard"
            with PDFDocument.from_image(raw) as original:
                full_image = original.render_image(0, image_format="png").data
            before = await reader.read_locator(f"{locator}/tier:standard/page:1", format="image", image_format="png")
            assert Path(before.asset.path).read_bytes() == full_image

            await services.queue.request_parse(str(path), tier="basic")
            assert await services.execution.process_doc(await services.queue.acquire_task())
            selected = await reader.read_locator(locator)
            assert selected.tier == read_tier
            assert await fts.get_tier(old.sha256) == read_tier
            status = (await services.queue.get_parse_record(old.wait_parse_ids[0]))["status"]
            assert status == ("superseded" if page_count > 1 else "done")
            # 入库时排队的 Flash 任务也应使用当前整本范围。
            pending = await db.fetchone("SELECT page_range FROM parses WHERE sha256=? AND status='pending'", (old.sha256,))
            assert pending["page_range"] == ("1-4" if page_count > 1 else "1")
            if page_count > 1:
                with pytest.raises(MineruError) as expired:
                    await reader.read_locator(f"{locator}/tier:standard/page:1", format="image")
                assert expired.value.code == "not_cached"
            frozen_pdf = current.derived_pdf_bytes
            expected = PDFDocument(frozen_pdf) if frozen_pdf is not None else PDFDocument.from_image(raw)
            with expected:
                for number in range(1, page_count + 1):
                    image = await reader.read_locator(
                        f"{locator}/tier:{selected.tier}/page:{number}", format="image", image_format="png"
                    )
                    assert Path(image.asset.path).read_bytes() == expected.render_image(number - 1, image_format="png").data
        finally:
            await db.close()

    asyncio.run(scenario())


def test_single_image_worker_cannot_replace_published_slices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_doclib: None
) -> None:
    """单页推理在另一档位发布切片后返回时，不能把全本坐标改回一页。"""
    path = tmp_path / "concurrent.png"
    path.write_bytes(_image())

    async def scenario() -> None:
        """在旧任务已拿到单页推理结果但尚未发布时，完成第二个任务的多页发布。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        try:
            services = create_parse_services(db, FTSManager(db), ConfigService(db), str(tmp_path), parse_lock_timeout_sec=60)
            await services.queue.request_parse(str(path), tier="flash")
            first = await services.queue.acquire_task()
            await services.queue.request_parse(str(path), tier="basic")
            second = await services.queue.acquire_task()
            slices = MinerUParser(tier="flash", parse_mode="txt").parse(path)
            monkeypatch.setattr(services.execution, "_parse_via_api", AsyncMock(return_value=(slices, "local")))
            parse = services.execution._parse_via_local

            async def finish_single(file_row: dict, tier: str, page_range: str) -> ParseResult:
                """分别使用单页与分页设置，按发布顺序重放两个在途解析。"""
                with monkeypatch.context() as original:
                    original.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
                    single = await parse(file_row, tier, page_range)
                assert len(single.pages) == 1 and await services.execution.process_doc(second)
                return single

            monkeypatch.setattr(services.execution, "_parse_via_local", finish_single)
            assert not await services.execution.process_doc(first)
            assert (await services.queue.get_parse_record(first["id"]))["error"]["code"] == "stale_cache"
            assert (await services.queue.get_parse_record(second["id"]))["page_range"] == "1-4"
            assert (await db.fetchone("SELECT page_count FROM docs"))["page_count"] == 4
        finally:
            await db.close()

    asyncio.run(scenario())


def test_doclib_partial_pdf_uses_document_wide_coordinates(tmp_path: Path, native_doclib: None) -> None:
    """原件第二页切分后占派生第 2 到 5 页，后续单页重试沿用同一全本坐标。"""
    path = tmp_path / "mixed.pdf"
    path.write_bytes(_pdf(mixed=True))

    async def scenario() -> None:
        """走真实部分解析和定位器，防止覆盖首个普通页或从局部 PDF 截错页。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        try:
            services = create_parse_services(db, FTSManager(db), ConfigService(db), str(tmp_path), parse_lock_timeout_sec=60)
            await services.ingest.ensure_ingested(str(path))
            task = await services.queue.acquire_task()
            # 入库的自动任务通常覆盖整本，此处模拟解析规则指定原件第二页。
            await db.execute("UPDATE parses SET page_range='2' WHERE id=?", (task["id"],))
            task["page_range"] = "2"
            assert await services.execution.process_doc(task)
            row = await services.queue.get_parse_record(task["id"])
            assert row["page_range"] == "2-5"
            doc = await db.fetchone("SELECT short_id, page_count FROM docs WHERE sha256=?", (task["sha256"],))
            assert doc["page_count"] == 6
            original_batch = parse_batch_json_path(str(tmp_path), task["sha256"], "flash", "2-5", row["done_at"])
            frozen = parse_batch_derived_pdf_path(original_batch).read_bytes()
            reader = create_content_read_service(db, data_dir=str(tmp_path))
            locator = f"doc:{doc['short_id']}/tier:flash/page:5"
            response = await reader.read_locator(locator, format="image", image_format="png")
            with PDFDocument(frozen) as document:
                assert Path(response.asset.path).read_bytes() == document.render_image(4, image_format="png").data
            await services.queue.request_parse(str(path), tier="flash", page_range="6")
            retry = await services.queue.acquire_task()
            assert await services.execution.process_doc(retry)
            last = await reader.read_locator(locator.replace("page:5", "page:6"), no_marker=True)
            assert "Last short page" in last.content
            assert await Compaction(db, 60, str(tmp_path))._compact_doc_tier(task["sha256"], "flash") == 0
            assert parse_batch_derived_pdf_path(original_batch).read_bytes() == frozen
        finally:
            await db.close()

    asyncio.run(scenario())


def test_compaction_removes_only_evicted_sidecars(tmp_path: Path) -> None:
    """普通批次合并时回收已淘汰的冻结附件，保留未参与本轮合并的文件。"""
    from test_doclib_page_selection import _cached_library

    async def scenario() -> None:
        """向实际批次目录加入旧绑定及并发文件，检查清理边界。"""
        db, _ = await _cached_library(tmp_path, page_count=2)
        try:
            row = await db.fetchone("SELECT * FROM parses WHERE status='done'")
            sha, tier = row["sha256"], row["tier"]
            original = Path(parse_batch_json_path(str(tmp_path), sha, tier, row["page_range"], row["done_at"]))
            now = row["done_at"] + 1
            old = Path(parse_batch_json_path(str(tmp_path), sha, tier, "1", now))
            old.write_bytes(original.read_bytes())
            parse_batch_derived_pdf_path(old).write_bytes(_pdf())
            parse_batch_plan_path(old).write_text("{}")
            fresh = Path(parse_batch_json_path(str(tmp_path), sha, tier, "1", now + 1))
            fresh.write_bytes(original.read_bytes())
            for status, done_at in [("superseded", now), ("done", now + 1)]:
                await db.execute(
                    "INSERT INTO parses (sha256,tier,page_range,status,done_at,created_at,updated_at) VALUES (?,?,?,?,?,?,?)",
                    (sha, tier, "1", status, done_at, done_at, done_at),
                )
            inflight = original.with_name("not-published-yet.json")
            inflight.write_bytes(b"{}")
            assert await Compaction(db, 60, str(tmp_path))._compact_doc_tier(sha, tier) == 1
            assert (
                not old.exists() and not parse_batch_derived_pdf_path(old).exists() and not parse_batch_plan_path(old).exists()
            )
            assert inflight.is_file()
        finally:
            await db.close()

    asyncio.run(scenario())


def _failed_image_browser_state(path: Path, receipt_json: str, *, node: str) -> dict[str, object]:
    """把真实准备回执交给前端脚本，读取预览提示、就绪路径和转换按钮状态。"""
    script = """
        const fs = require("node:fs");
        const vm = require("node:vm");
        const path = process.argv[1];
        const resource = name => fs.readFileSync(name, "utf8");
        // DOM 替身只记录实际挂载的节点，固定随机字节以重放同一张准备票据。
        const host = { replaceChildren(node) { this.child = node; } };
        const context = vm.createContext({
            document: {
                querySelector: selector => selector === ".mineru-pdf-host" ? host : null,
                createElement: () => ({ setAttribute(key, value) { this[key] = value; } }),
            },
            crypto: { getRandomValues: bytes => bytes.fill(0xaa) },
            window: { addEventListener() {}, __mineruI18n: { text: key => key, message: value => value } },
        });
        const preview = vm.runInContext(resource("gradio_pdf_preview.js"), context);
        const range = vm.runInContext(resource("gradio_page_range.js")
            .replace("__MINERU_PAGE_RANGE_MODEL__", resource("gradio_page_range_model.js")), context);
        preview("prepare", { path });
        const sourceReady = preview("prepared", fs.readFileSync(0, "utf8"));
        const updates = range(["flash"], [], ["png"], null, path, 0, "{}", "{}", "{}", "{}", sourceReady);
        console.log(JSON.stringify({ sourceReady, role: host.child.role, text: host.child.textContent,
            interactive: updates[4].interactive }));
    """
    result = subprocess.run(
        [node, "-e", script, str(path)],
        cwd=Path(__file__).resolve().parents[2] / "webui" / "mineru_webui" / "resources",
        input=receipt_json,
        text=True,
        encoding="utf-8",
        stdout=subprocess.PIPE,
        check=True,
    )
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    ("name", "pages"), [("long.pdf", 4), ("long.png", 4), ("single.png", 1), ("short.pdf", 1), ("bad.png", 0)]
)
def test_gradio_browser_page_metadata_uses_prepared_source(
    tmp_path: Path, name: str, pages: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """就绪回执绑定原上传身份，优先复用已知页数并传递准备错误。"""
    from mineru_webui.document_io import LocalGradioDocumentIO
    from test_kit_gradio_conversion import _application, _callback

    path = tmp_path / name
    if name == "short.pdf":
        monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
    elif pages:

        def no_reread(*args: object) -> None:
            """已知页数不得再打开派生文件。"""
            pytest.fail("unexpected metadata lookup")

        monkeypatch.setattr(LocalGradioDocumentIO, "pdf_page_metadata", no_reread)
    if name.endswith(".pdf"):
        path.write_bytes(_pdf(height=200 if pages == 1 else 960))
    else:
        path.write_bytes(_image(height=120 if pages == 1 else 960) if pages else b"bad")
    app = _application(tmp_path, SimpleNamespace())
    request = SimpleNamespace(session_hash="prepared-pages")
    try:
        ticket = json.dumps({"id": "a" * 32, "revision": 1, "path": str(path)})
        receipt_json = asyncio.run(_callback(app, "prepare_uploaded_source")(str(path), ticket, request))
        receipt = json.loads(receipt_json)
        read_metadata = _callback(app, "read_page_metadata")
        if name == "long.pdf":
            assert receipt["replace_preview"] and receipt["pdf"]["path"].endswith(".paginated.pdf")
        if pages:
            assert receipt["error"] == ""
            assert json.loads(read_metadata(str(path), request)) == {"path": str(path), "page_count": pages, "error": ""}
        else:
            assert receipt["error"] and receipt["pdf"] is None
            assert json.loads(read_metadata("", request)) == {"path": "", "page_count": 0, "error": ""}
            # 直接读取失败租约的路径也应返回错误回执，浏览器实际提交的是上面的空路径。
            direct_metadata = json.loads(read_metadata(str(path), request))
            assert direct_metadata == {"path": str(path), "page_count": 0, "error": receipt["error"]}
            if (node := shutil.which("node")) is not None:
                browser = _failed_image_browser_state(path, receipt_json, node=node)
                assert browser == {"sourceReady": "", "role": "alert", "text": receipt["error"], "interactive": False}
    finally:
        app.close()


def test_concurrent_batch_reservations_preserve_frozen_paths(tmp_path: Path) -> None:
    """重叠持有同毫秒同范围的两个写入租约，第二个批次不能覆盖第一个。"""
    from mineru.doclib.core.parse_artifacts import reserve_parse_batch

    args = (str(tmp_path), "a" * 64, "flash", "1-4", 1234)
    with reserve_parse_batch(*args) as (first, first_time):
        with reserve_parse_batch(*args) as (second, second_time):
            assert (first_time, second_time) == (1234, 1235)
            first.write_text("first")
            second.write_text("second")
    assert first.read_text() == "first" and second.read_text() == "second"
    assert not list(first.parent.glob("*.pending"))


def test_doclib_page_winner_owns_the_screenshot(tmp_path: Path) -> None:
    """混合历史批次中，第 2 页使用实际提供该页的最新可读正文及其冻结 PDF。"""
    from test_doclib_page_selection import _cached_library, _page

    async def scenario() -> None:
        """新批次只覆盖第一页；更新但损坏的第二页批次不能偷换截图来源。"""
        db, _ = await _cached_library(tmp_path, page_count=2)
        try:
            row = await db.fetchone("SELECT * FROM parses WHERE status='done'")
            doc = await db.fetchone("SELECT short_id FROM docs WHERE sha256=?", (row["sha256"],))
            older = Path(parse_batch_json_path(str(tmp_path), row["sha256"], "flash", "1-2", row["done_at"]))
            images = prepare_image_for_mineru(_image())
            parse_batch_derived_pdf_path(older).write_bytes(images.pdf_bytes)
            plan = {**json.loads(images.plan_json), "source_sha256": row["sha256"]}
            parse_batch_plan_path(older).write_text(json.dumps(plan))
            for scope, timestamp in [("1", 2), ("2", 3)]:
                path = Path(parse_batch_json_path(str(tmp_path), row["sha256"], "flash", scope, timestamp))
                if scope == "1":
                    middle = ParseResult.from_json(older.read_text()).middle_json
                    middle.pages = [_page(0, "Newer first page")]
                    path.write_text(ParseResult(middle_json=middle).to_json())
                else:
                    path.write_text("broken JSON")
                parse_batch_derived_pdf_path(path).write_bytes(_pdf())
                await db.execute(
                    "INSERT INTO parses (sha256,tier,page_range,status,done_at,created_at,updated_at) VALUES (?,?,?,?,?,?,?)",
                    (row["sha256"], "flash", scope, "done", timestamp, timestamp, timestamp),
                )
            locator = f"doc:{doc['short_id']}/tier:flash/page:2"
            reader = create_content_read_service(db, data_dir=str(tmp_path))
            response = await reader.read_locator(locator, format="image", image_format="png")
            with PDFDocument(images.pdf_bytes) as document:
                assert Path(response.asset.path).read_bytes() == document.render_image(1, image_format="png").data
        finally:
            await db.close()

    asyncio.run(scenario())


def test_disabled_parser_without_pagination_modules(tmp_path: Path) -> None:
    """在干净解释器模拟旧轮子，禁用各别名均能从公共入口完成解析。"""
    path = tmp_path / "legacy.pdf"
    path.write_bytes(_pdf())
    script = """
import os, sys
# 已安装的开发版 PDF 基类在定义注解时会导入分页模块；预载基类来模拟旧版的独立 PDF 接口。
import docvortex.document.pdf
sys.modules.pop("docvortex.document.image_pagination", None)
class Block:
    # 导入钩子记录任何分页模块探测，包括被调用方吞掉的导入异常。
    def find_spec(self, fullname, *args):
        if fullname in ('docvortex.document.image_pagination', 'docvortex.document.pdf_pagination'):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from mineru.parser import MinerUParser
from mineru.parser.pagination import prepare_image_for_mineru
for mode in ('off', 'none', '0', 'false'):
    os.environ['MINERU_LONG_PAGE_PAGINATION'] = mode
    assert len(MinerUParser(tier='flash', parse_mode='txt').parse(sys.argv[1]).pages) == 1
    assert prepare_image_for_mineru(open(sys.argv[2], 'rb').read()).strategy == 'legacy'
"""
    image = tmp_path / "legacy.png"
    image.write_bytes(_image())
    subprocess.run(
        [sys.executable, "-c", script, str(path), str(image)],
        check=True,
        env={**os.environ, "MINERU_LONG_PAGE_PAGINATION": "off"},
    )


def test_selected_split_preserves_broken_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """模拟 PDFium 原有跳坏页回执，核对空页及四个幸存切片的冻结坐标。"""
    from docvortex.document.pdf import pdfium

    path = tmp_path / "broken.pdf"
    path.write_bytes(_pdf(mixed=True))
    rewrite = pdfium.safe_rewrite_pdf_bytes_with_pdfium_result

    def skip_first(data: bytes, *, page_indices: list[int]) -> object:
        """第一张选择页不可加载，第二张仍由真实 PDFium 提取。"""
        assert page_indices == [0, 1]
        result = rewrite(data, page_indices=[1])
        result.broken_page_indices = [0]
        return result

    monkeypatch.setattr(pdfium, "safe_rewrite_pdf_bytes_with_pdfium_result", skip_first)
    result = MinerUParser(tier="flash", parse_mode="txt").parse(path, page_range="1-2")
    assert not result.middle_json.is_full_document
    assert [p.page_idx for p in result.pages] == list(range(5))
    assert not result.pages[0].blocks
    with PDFDocument(result.derived_pdf_bytes) as frozen:
        assert frozen.page_count == 5
    mappings = json.loads(result.pagination_plan_json)["page_mappings"]
    assert [m["source_page_index"] for m in mappings] == [0, 1, 1, 1, 1]
    assert mappings[0]["strategy"] == "broken"


async def _fresh_pdf_queue(tmp_path: Path, source: bytes | None = None) -> tuple[Path, DatabaseManager, ParseServices]:
    """将样本 PDF 入库并清除自动排入的整本任务，默认使用三页混合样本。"""
    path = tmp_path / "source.pdf"
    path.write_bytes(_pdf(mixed=True) if source is None else source)
    db = DatabaseManager(str(tmp_path / "library.sqlite"))
    await db.initialize()
    services = create_parse_services(db, FTSManager(db), ConfigService(db), str(tmp_path), parse_lock_timeout_sec=60)
    await services.ingest.ensure_ingested(str(path))
    await db.execute("DELETE FROM parses WHERE status='pending'")
    return path, db, services


@pytest.mark.parametrize(
    "case,tier",
    [
        pytest.param("PageMode", "flash", marks=requires_pdf_preflight),
        pytest.param("PageMode", "basic", marks=requires_pdf_preflight),
        ("emptyForm", "flash"),
        pytest.param("emptyForm", "basic", marks=requires_pdf_preflight),
        pytest.param("pageTabs", "flash", marks=requires_pdf_preflight),
        pytest.param("pageTabs", "basic", marks=requires_pdf_preflight),
        pytest.param("resource", "flash", marks=requires_pdf_preflight),
        pytest.param("resource", "basic", marks=requires_pdf_preflight),
        ("clean", "flash"),
        ("clean", "basic"),
    ],
)
def test_doclib_partial_first_page_respects_document_pagination(
    tmp_path: Path, native_doclib: None, monkeypatch: pytest.MonkeyPatch, case: str, tier: Tier
) -> None:
    """相同长页随整本结构决定是否切分，局部解析必须沿用该决定并保留所有行。"""
    if tier == "flash" and case == "emptyForm":
        # 屏蔽原件预检以验证本地 Flash 仍通过 disable_pdf_pagination() 沿用整本跳过决定。
        monkeypatch.delattr(_pdf_pagination, "preflight_long_page_pdf", raising=False)

    async def scenario() -> None:
        """经真实队列解析第一页，核对批次正文、全本页数和冻结附件。"""
        source = _structure_pdf(case, 960, second_height=960 if case == "resource" else 240)
        path, db, services = await _fresh_pdf_queue(tmp_path, source)

        async def parse_via_api(file_row: FileRow, tier: Tier, page_range: str, privacy: str) -> tuple[ParseResult, str]:
            """用真实 SDK 解析服务端收到的文件与范围，并回传请求档位。"""
            assert tier == "basic"
            result = MinerUParser(tier="flash", parse_mode="txt", image_analysis=False).parse(
                file_row["path"], page_range=page_range
            )
            with_mineru_metadata(result.middle_json, MinerUMetadata(tier=tier, parse_mode="txt"))
            return result, "local"

        monkeypatch.setattr(services.execution, "_parse_via_api", parse_via_api)
        try:
            await services.queue.request_parse(str(path), tier=tier, page_range="1")
            task = await services.queue.acquire_task()
            assert task["page_range"] == "1"
            assert await services.execution.process_doc(task)
            row = await services.queue.get_parse_record(task["id"])
            assert row["status"] == "done"
            batch = Path(parse_batch_json_path(str(tmp_path), task["sha256"], tier, row["page_range"], row["done_at"]))
            cached = ParseResult.from_json(batch.read_text())
            rows = re.findall(r"Test row \d+", cached.markdown(mode=RenderMode.FULL))
            assert rows == [f"Test row {y}" for y in reversed(range(30, 960, 60))]
            doc = await db.fetchone("SELECT page_count FROM docs WHERE sha256=?", (task["sha256"],))
            plan_path = parse_batch_plan_path(batch)
            frozen = parse_batch_derived_pdf_path(batch)
            if case != "clean":
                assert doc["page_count"] == 2 and row["page_range"] == "1"
                assert [page.page_idx for page in cached.pages] == [0]
                assert not plan_path.exists() and not frozen.exists()
            else:
                plan = json.loads(plan_path.read_text())
                assert plan["scope"] == "document" and plan["source_page_count"] == 2
                with PDFDocument(frozen.read_bytes()) as document:
                    assert document.page_count == doc["page_count"] == plan["output_page_count"] == 5
                assert [page.page_idx for page in cached.pages] == list(range(4))
                assert row["page_range"] == "1-4"
        finally:
            await db.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("preclaim", [False, True])
def test_queued_source_pages_survive_expansion(tmp_path: Path, native_doclib: None, preclaim: bool) -> None:
    """第二个批次在切换页坐标前排队或抢占，最终只能读到原件末页。"""

    async def scenario() -> None:
        """模拟两个 worker 在全本页数切换的两边交接任务。"""
        path, db, services = await _fresh_pdf_queue(tmp_path)
        await services.queue.request_parse(str(path), tier="flash", page_range="2")
        first = await services.queue.acquire_task()
        submitted = await services.queue.request_parse(str(path), tier="flash", page_range="3")
        second = await services.queue.acquire_task() if preclaim else None
        assert await services.execution.process_doc(first)
        record = await services.queue.get_parse_record(submitted.wait_parse_ids[0])
        assert record["page_range"] == "6"
        second = second or await services.queue.acquire_task()
        assert await services.execution.process_doc(second)
        record = await services.queue.get_parse_record(second["id"])
        assert record["status"] == "done" and record["page_range"] == "6"
        batch = parse_batch_json_path(str(tmp_path), record["sha256"], "flash", "6", record["done_at"])
        cached = ParseResult.from_json(Path(batch).read_text())
        assert [p.page_idx for p in cached.pages] == [5]
        assert "Last short page" in cached.markdown() and "Text row" not in cached.markdown()
        assert (await db.fetchone("SELECT page_count FROM docs"))["page_count"] == 6

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["selection", "wrong_identity", "false_document"])
def test_unbound_remote_plan_cannot_overwrite_doclib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str) -> None:
    """主机关闭分页时，拒绝远端局部映射、错误原件或伪整本计划。"""

    async def scenario() -> None:
        """经服务执行边界返回真实分页结果，并检查失败后的数据库和缓存。"""
        path, db, services = await _fresh_pdf_queue(tmp_path)
        parser = MinerUParser(tier="flash", parse_mode="txt")
        remote = parser.parse(path, page_range="2" if failure == "selection" else "")
        if failure == "wrong_identity":
            plan = json.loads(remote.pagination_plan_json)
            plan["source_pdf_sha256"] = "0" * 64
            remote.pagination_plan_json = json.dumps(plan)
        monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
        monkeypatch.setattr(services.execution, "_parse_via_api", AsyncMock(return_value=(remote, "remote")))
        await services.queue.request_parse(str(path), tier="basic", page_range="all" if failure == "wrong_identity" else "2")
        task = await services.queue.acquire_task()
        assert not await services.execution.process_doc(task)
        record = await services.queue.get_parse_record(task["id"])
        assert record["error"]["code"] == "invalid_pagination_sidecar"
        assert (await db.fetchone("SELECT page_count FROM docs"))["page_count"] == 3
        assert not list((tmp_path / "parsed").rglob("*.json"))

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "mutation",
    [
        "plan_only",
        "pdf_only",
        "utf8",
        "syntax",
        "empty",
        "list",
        "count",
        "header",
        "oversize_pdf",
        "oversize_plan",
        "aggregate",
        "bool_count",
        "bad_cuts",
    ],
)
def test_reject_invalid_zip_pagination(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str) -> None:
    """用小型正常 ZIP 和缩小的预算验证附件边界、配对、格式及 PDF 页数。"""
    from mineru.parser import api_client

    path = tmp_path / "original.pdf"
    path.write_bytes(_pdf())
    result = MinerUParser(tier="flash", parse_mode="txt").parse(path)
    plan = result.pagination_plan_json.encode()
    pdf = result.derived_pdf_bytes
    variants = {
        "utf8": b"\xff",
        "syntax": b"x",
        "empty": b"{}",
        "list": b"[]",
        "bool_count": json.dumps({**json.loads(plan), "output_page_count": True}).encode(),
        "bad_cuts": json.dumps({"source_sha256": "a" * 64, "cuts": [0, 2, 1], "height_px": 1}).encode(),
    }
    if mutation == "oversize_pdf":
        monkeypatch.setattr(api_client, "_PDF_LIMIT", len(pdf) - 1)
    if mutation == "oversize_plan":
        monkeypatch.setattr(api_client, "_PLAN_LIMIT", len(plan) - 1)
    if mutation == "aggregate":
        monkeypatch.setattr(api_client, "_PAGINATION_LIMIT", len(plan) + len(pdf) - 1)
    with BytesIO() as buffer:
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("middle_json.json", result.to_json())
            if mutation != "pdf_only":
                archive.writestr("pagination/plan.json", variants.get(mutation, plan))
            if mutation != "plan_only":
                archive.writestr("pagination/source.pdf", {"count": path.read_bytes(), "header": b"dummy"}.get(mutation, pdf))
        with pytest.raises(_V1APIError) as error:
            _parse_result_from_zip_bytes(buffer.getvalue(), include_images=False)
        assert error.value.code == "invalid_pagination_sidecar"


@pytest.mark.parametrize("corrupt", ["syntax", "missing_key", "changed_plan", "both_deleted"])
def test_doclib_stale_sidecars(tmp_path: Path, native_doclib: None, monkeypatch: pytest.MonkeyPatch, corrupt: str) -> None:
    """损坏冻结计划或移除两附件后，重试和截图使用稳定的过期缓存错误。"""

    async def scenario() -> None:
        """先发布真实批次，再访问与原件页码重叠及超出原件的派生页。"""
        path, db, services = await _fresh_pdf_queue(tmp_path)
        submitted = await services.queue.request_parse(str(path), tier="flash", page_range="all")
        task = await services.queue.acquire_task()
        assert await services.execution.process_doc(task)
        record = await services.queue.get_parse_record(task["id"])
        batch = parse_batch_json_path(str(tmp_path), task["sha256"], "flash", "1-6", record["done_at"])
        if corrupt == "both_deleted":
            parse_batch_plan_path(batch).unlink()
            parse_batch_derived_pdf_path(batch).unlink()
        elif corrupt == "changed_plan":
            plan = json.loads(parse_batch_plan_path(batch).read_bytes())
            plan["page_mappings"][1]["source_page_index"] = 0
            parse_batch_plan_path(batch).write_text(json.dumps(plan))
        else:
            parse_batch_plan_path(batch).write_text("{}" if corrupt == "missing_key" else "!")
        monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
        with pytest.raises(MineruError) as expired:
            await services.queue.request_parse(str(path), tier="flash", page_range="2", coordinate_page_count=3)
        assert expired.value.code == "stale_cache" and await services.queue.get_queue_length() == 0
        requested = await services.queue.request_parse(str(path), tier="flash", page_range="2")
        assert not requested.cache_hit
        retry = await services.queue.acquire_task()
        assert not await services.execution.process_doc(retry)
        assert (await services.queue.get_parse_record(retry["id"]))["error"]["code"] == "stale_cache"
        reader = create_content_read_service(db, data_dir=str(tmp_path))
        for page in (3, 6):
            with pytest.raises(MineruError) as error:
                await reader.read_locator(f"doc:{submitted.short_id}/tier:flash/page:{page}", format="image")
            assert error.value.code == "stale_cache"

    asyncio.run(scenario())


def test_whole_frozen_retry_and_coverage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_doclib: None) -> None:
    """整本重试沿用六页冻结 PDF，并拒绝把缺页结果发布为六页覆盖。"""

    async def scenario() -> None:
        """切换环境开关后重跑，检查真实正文和冻结附件，以及短返回的失败状态。"""
        path, db, services = await _fresh_pdf_queue(tmp_path)
        await services.queue.request_parse(str(path), tier="flash", page_range="2")
        assert await services.execution.process_doc(await services.queue.acquire_task())
        monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
        await services.queue.request_parse(str(path), tier="flash", page_range="all", force=True)
        task = await services.queue.acquire_task()
        assert await services.execution.process_doc(task)
        row = await services.queue.get_parse_record(task["id"])
        assert row["page_range"] == "1-6"
        batch = parse_batch_json_path(str(tmp_path), task["sha256"], "flash", row["page_range"], row["done_at"])
        result = ParseResult.from_json(Path(batch).read_text())
        assert "Last short page" in result.markdown()
        assert [p.page_idx for p in result.pages] == list(range(6))
        monkeypatch.setattr(
            services.execution,
            "_parse_via_local",
            AsyncMock(return_value=MinerUParser(tier="flash", parse_mode="txt").parse(path)),
        )
        await services.queue.request_parse(str(path), tier="flash", page_range="all", force=True)
        task = await services.queue.acquire_task()
        assert not await services.execution.process_doc(task)
        assert (await services.queue.get_parse_record(task["id"]))["error"]["code"] == "parse_page_remap_failed"
        assert (await db.fetchone("SELECT page_count FROM docs"))["page_count"] == 6

    asyncio.run(scenario())


def test_failed_publication_is_not_searchable(tmp_path: Path, native_doclib: None) -> None:
    """真实 SQLite 在发布事务最后一步中止时，页数、正文与 FTS 一起保持旧状态。"""

    async def scenario() -> None:
        """数据库触发器在标记 done 时注入错误，验证此前的页数更新也回滚。"""
        path, db, services = await _fresh_pdf_queue(tmp_path)
        await services.queue.request_parse(str(path), tier="flash", page_range="all")
        await db.execute("""CREATE TRIGGER reject_done BEFORE UPDATE OF status ON parses WHEN NEW.status='done'
                            BEGIN SELECT RAISE(ABORT,'injected final write failure'); END""")
        task = await services.queue.acquire_task()
        assert not await services.execution.process_doc(task)
        assert (await services.queue.get_parse_record(task["id"]))["status"] == "failed"
        assert (await db.fetchone("SELECT page_count FROM docs"))["page_count"] == 3
        assert not await FTSManager(db).search("Last")
        assert not list((tmp_path / "parsed").rglob("*.json"))

    asyncio.run(scenario())


@pytest.mark.parametrize("fmt", ["GIF", "TIFF"])
def test_multiframe_legacy_first_frame(fmt: str) -> None:
    """多帧动画和多页 TIFF 的输出均应与原首帧 PDF 的渲染像素一致。"""
    with Image.new("RGB", (64, 96), "blue") as first, Image.new("RGB", first.size, "red") as second, BytesIO() as buffer:
        first.save(buffer, format=fmt, save_all=True, append_images=[second])
        raw = buffer.getvalue()
    prepared = prepare_image_for_mineru(raw)
    assert prepared.strategy == "legacy_multiframe" and not prepared.paginated
    with PDFDocument(prepared.pdf_bytes) as actual, PDFDocument.from_image(raw) as legacy:
        assert actual.page_count == 1 and actual.render_image(0).data == legacy.render_image(0).data


def test_doclib_single_transparent_image_pixels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_doclib: None) -> None:
    """单页透明 PNG 的 Doclib 截图必须逐像素等于解析输入的白底图像。"""
    path = tmp_path / "alpha.png"
    with Image.new("RGBA", (64, 64), (0, 0, 0, 0)) as pixels:
        pixels.putpixel((10, 10), (255, 0, 0, 255))
        pixels.save(path)

    async def scenario() -> None:
        """真实入库后走第一页定位器，无冻结附件时对照两种 PDF 编码。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        services = create_parse_services(db, FTSManager(db), ConfigService(db), str(tmp_path), parse_lock_timeout_sec=60)
        receipt = await services.queue.request_parse(str(path), tier="flash")
        assert await services.execution.process_doc(await services.queue.acquire_task())
        assert not list((tmp_path / "parsed").rglob("*.source.pdf"))
        monkeypatch.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
        reader = create_content_read_service(db, data_dir=str(tmp_path))
        response = await reader.read_locator(f"doc:{receipt.short_id}/tier:flash/page:1", format="image", image_format="png")
        raw = path.read_bytes()
        normalized = prepare_image_for_mineru(raw, options=ImagePaginationOptions())
        with PDFDocument(normalized.pdf_bytes) as white, PDFDocument.from_image(raw) as legacy:
            expected = white.render_image(0, image_format="png").data
            assert expected != legacy.render_image(0, image_format="png").data
            assert Path(response.asset.path).read_bytes() == expected

    asyncio.run(scenario())


def test_doclib_legacy_image_keeps_full_page(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_doclib: None) -> None:
    """关闭分页时生成的旧长图缓存，开启分页后仍返回原始整页和相同坐标的块截图。"""
    path = tmp_path / "legacy.png"
    path.write_bytes(_image())

    async def scenario() -> None:
        """通过真实队列写入单页，再通过定位器核对整页和块的像素。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        services = create_parse_services(db, FTSManager(db), ConfigService(db), str(tmp_path), parse_lock_timeout_sec=60)
        with monkeypatch.context() as context:
            context.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
            receipt = await services.queue.request_parse(str(path), tier="flash")
            task = await services.queue.acquire_task()
            assert await services.execution.process_doc(task)
        row = await services.queue.get_parse_record(task["id"])
        batch = Path(parse_batch_json_path(str(tmp_path), task["sha256"], "flash", row["page_range"], row["done_at"]))
        page = ParseResult.from_json(batch.read_text()).pages[0]
        reader = create_content_read_service(db, data_dir=str(tmp_path))
        locator = f"doc:{receipt.short_id}/tier:flash/page:1"
        block = next(block for block in page.blocks if block.index is not None and block.bbox)
        with PDFDocument.from_image(path.read_bytes()) as legacy:
            for suffix, bbox in (("", None), (f"/block:{block.index + 1}", block.bbox)):
                response = await reader.read_locator(locator + suffix, format="image", image_format="png")
                assert Path(response.asset.path).read_bytes() == legacy.render_image(0, bbox=bbox, image_format="png").data
        await db.close()

    asyncio.run(scenario())


def test_reclaim_during_frozen_retry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_doclib: None) -> None:
    """两个重试共用同一旧批次；其中一个完成并触发回收后，另一个仍能发布原冻结输入。"""

    async def scenario() -> None:
        """在第一个重试返回推理结果前，执行第二个任务和真实的后台回收。"""
        path, db, services = await _fresh_pdf_queue(tmp_path)
        await services.queue.request_parse(str(path), tier="flash", page_range="all")
        task = await services.queue.acquire_task()
        assert await services.execution.process_doc(task)
        old = next((tmp_path / "parsed").rglob("*.source.pdf"))
        expected = old.read_bytes()
        assert await services.queue.invalidate(task["sha256"], tier="flash") == 1
        for page in ("1", "6"):
            await services.queue.request_parse(str(path), tier="flash", page_range=page)
        first, second = await services.queue.acquire_task(), await services.queue.acquire_task()
        parse = services.execution._parse_via_local

        async def reclaim_after_parse(file_row: dict, tier: str, page_range: str) -> ParseResult:
            """在外层任务仍持有输入时将旧批次及其附件实际删除。"""
            result = await parse(file_row, tier, page_range)
            if page_range == first["page_range"]:
                assert await services.execution.process_doc(second)
                await Compaction(db, 1, str(tmp_path))._compact()
                assert not old.exists()
            return result

        monkeypatch.setattr(services.execution, "_parse_via_local", reclaim_after_parse)
        assert await services.execution.process_doc(first)
        copies = list((tmp_path / "parsed").rglob("*.source.pdf"))
        assert len(copies) == 2 and all(p.read_bytes() == expected for p in copies)
        await db.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("finished", [2, 3])
def test_cli_exports_after_waited_batches_are_compacted(
    tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, native_doclib: None, finished: int
) -> None:
    """等待期间部分或全部任务编号被压缩替换后，仍按实际覆盖导出三页。"""
    from typer.testing import CliRunner
    from mineru.cli.main import app

    harness = request.getfixturevalue("doclib_harness")
    path = tmp_path / "short.pdf"
    path.write_bytes(_pdf(mixed=True, height=200))
    harness.run(harness.service.ingest.ensure_ingested(str(path)))
    harness.run(harness.db.execute("DELETE FROM parses WHERE status='pending'"))
    for page in ("1", "2", "3"):
        harness.run(harness.service.queue.request_parse(str(path), tier="flash", page_range=page))
    process_pending = harness.process_pending

    async def compact_first_poll() -> None:
        """首轮查询前合并已完成的任务，下一轮再完成剩余任务。"""
        for _ in range(finished):
            task = await harness.service.queue.acquire_task()
            assert await harness.service.execution.process_doc(task)
        assert await Compaction(harness.db, 1, str(tmp_path / "data"))._compact() == finished - 1
        monkeypatch.setattr(harness, "process_pending", process_pending)

    monkeypatch.setattr(harness, "process_pending", compact_first_poll)
    output = tmp_path / "out.md"
    result = CliRunner().invoke(
        app, ["parse", str(path), "--pages", "all", "--tier", "flash", "--force", "--wait", "10", "-o", str(output)]
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert harness.output_ranges == ["1-3"]
    exported = output.read_text()
    assert all(label in exported for label in ("First short page", "Text row", "Last short page"))


@pytest.mark.parametrize("export", [False, True])
def test_cli_long_pdf_exports_all_slices(
    tmp_path: Path, request: pytest.FixtureRequest, native_doclib: None, export: bool
) -> None:
    """通过 CLI 的真实读写入口检查首轮等待后能导出全部二十三页。"""
    from typer.testing import CliRunner
    from mineru.cli.main import app

    harness = request.getfixturevalue("doclib_harness")
    path = tmp_path / "long.pdf"
    path.write_bytes(_pdf(height=6100))
    output = tmp_path / "long.md"
    args = ["parse", str(path), "--pages", "all", "--tier", "flash", "--no-marker"]
    if export:
        args += ["-o", str(output)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    assert harness.output_ranges == ["1-23"]
    assert "Text row 6086" in (output.read_text() if export else result.stdout)


@pytest.mark.parametrize("change", ["status", "page_range", "done_at", "deleted"])
def test_compaction_aborts_changed_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str) -> None:
    """替换前修改第二条快照，第一条删除也须回滚，暂存正文须清理。"""
    from test_doclib_page_selection import _cached_library

    async def scenario() -> None:
        """在合并产物已落盘时，通过独立 SQLite 连接提交并发变化。"""
        db, _ = await _cached_library(tmp_path, page_count=2)
        first = await db.fetchone("SELECT * FROM parses")
        sha = first["sha256"]
        second = await db.execute_insert(
            "INSERT INTO parses (sha256,tier,page_range,status,done_at,created_at,updated_at) "
            "VALUES (?,'flash','1','done',2,2,2)",
            (sha,),
        )
        original = Path(parse_batch_json_path(str(tmp_path), sha, "flash", "1-2", first["done_at"]))
        other = Path(parse_batch_json_path(str(tmp_path), sha, "flash", "1", 2))
        other.write_bytes(original.read_bytes())
        initial = {p: p.read_bytes() for p in original.parent.iterdir()}
        atomic = db.execute_atomic

        async def interrupt(statements: list, **kwargs: object) -> int:
            """只在合并文件出现后使快照失效，再执行真实替换事务。"""
            assert set(original.parent.iterdir()) - initial.keys()
            # 删除快照顺序为时间倒序，改变较旧的一行以检验前一次删除能回滚。
            sql = {
                "status": "UPDATE parses SET status='superseded' WHERE id=?",
                "done_at": "UPDATE parses SET done_at=42 WHERE id=?",
                "page_range": "UPDATE parses SET page_range='2' WHERE id=?",
                "deleted": "DELETE FROM parses WHERE id=?",
            }[change]
            await db.execute(sql, (first["id"],))
            return await atomic(statements, **kwargs)

        monkeypatch.setattr(db, "execute_atomic", interrupt)
        assert await Compaction(db, 60, str(tmp_path))._compact_doc_tier(sha, "flash") == 0
        assert {p: p.read_bytes() for p in original.parent.iterdir()} == initial
        rows = await db.fetchall("SELECT id, status, page_range, done_at FROM parses")
        assert {r["id"] for r in rows} == ({second} if change == "deleted" else {first["id"], second})
        assert next(r for r in rows if r["id"] == second)["status"] == "done"
        if change == "status":
            assert next(r for r in rows if r["id"] == first["id"])["status"] == "superseded"

    asyncio.run(scenario())


def test_compaction_reclaims_superseded_with_active_frozen(tmp_path: Path, native_doclib: None) -> None:
    """仅有一个仍有效的冻结批次也能触发后台回收，且其截图身份保留。"""

    async def scenario() -> None:
        """使旧批次过期，再完成重试并执行真正的周期扫描入口。"""
        path, db, services = await _fresh_pdf_queue(tmp_path)
        for _ in range(2):
            await services.queue.request_parse(str(path), tier="flash", page_range="all", force=True)
            task = await services.queue.acquire_task()
            assert await services.execution.process_doc(task)
            row = await services.queue.get_parse_record(task["id"])
            batch = Path(parse_batch_json_path(str(tmp_path), row["sha256"], "flash", row["page_range"], row["done_at"]))
            if _ == 0:
                old = batch
                assert await services.queue.invalidate(row["sha256"], tier="flash") == 1
                assert await Compaction(db, 1, str(tmp_path))._compact() == 0
                assert parse_batch_derived_pdf_path(old).is_file()
        assert old != batch
        assert await Compaction(db, 1, str(tmp_path))._compact() == 0
        assert (await db.fetchall("SELECT id,status FROM parses")) == [{"id": task["id"], "status": "done"}]
        for member in (old, parse_batch_plan_path(old), parse_batch_derived_pdf_path(old)):
            assert not member.exists()
        assert all(p.is_file() for p in (batch, parse_batch_plan_path(batch), parse_batch_derived_pdf_path(batch)))

    asyncio.run(scenario())


@pytest.mark.parametrize("cached_source", [None, 1, 3])
def test_cli_resolves_original_partial_range(
    tmp_path: Path,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    native_doclib: None,
    cached_source: int | None,
) -> None:
    """等待较宽任务及已有部分缓存两种情况下，都只导出原请求对应的派生页。"""
    from typer.testing import CliRunner
    from mineru.cli.main import app

    harness = request.getfixturevalue("doclib_harness")
    path = tmp_path / "mixed.pdf"
    path.write_bytes(_pdf(mixed=True))
    if cached_source:
        with monkeypatch.context() as context:
            context.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
            harness.run(harness.service.ingest.ensure_ingested(str(path)))
            harness.run(harness.db.execute("UPDATE parses SET page_range=?", (str(cached_source),)))
            harness.run(harness.process_pending())
    requested = {None: "2", 1: "1-2", 3: "2-3"}[cached_source]
    result = CliRunner().invoke(app, ["parse", str(path), "--pages", requested, "--tier", "flash", "--no-marker"])
    assert result.exit_code == 0, (result.stdout, result.exception)
    assert harness.output_ranges == [{None: "2-5", 1: "1-5", 3: "2-6"}[cached_source]]
    assert ("First short page" in result.stdout) == (cached_source == 1)
    assert ("Last short page" in result.stdout) == (cached_source == 3)
    assert "Text row" in result.stdout


@pytest.mark.parametrize("reclaim", [False, True])
def test_cli_retries_superseded_source_page(
    tmp_path: Path, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, native_doclib: None, reclaim: bool
) -> None:
    """另一档位发布分页后，旧任务编号即使被回收，也要导出源页的全部切片。"""
    from typer.testing import CliRunner
    from mineru.cli.main import app

    harness = request.getfixturevalue("doclib_harness")
    path = tmp_path / "mixed.pdf"
    path.write_bytes(_pdf(mixed=True))
    harness.run(harness.service.ingest.ensure_ingested(str(path)))
    harness.run(harness.db.execute("DELETE FROM parses WHERE status='pending'"))
    process_pending = harness.process_pending

    async def publish_before_poll() -> None:
        """先按源页完成 Flash 任务，再让 Basic 发布冻结计划，最后才允许 CLI 查询状态。"""
        task = await harness.service.queue.acquire_task()
        assert task["page_range"] == "2"
        with monkeypatch.context() as legacy:
            legacy.setenv("MINERU_LONG_PAGE_PAGINATION", "off")
            assert await harness.service.execution.process_doc(task)
        current = MinerUParser(tier="flash", parse_mode="txt").parse(path)
        with_mineru_metadata(current.middle_json, MinerUMetadata(tier="basic", parse_mode="txt"))
        monkeypatch.setattr(harness.service.execution, "_parse_via_api", AsyncMock(return_value=(current, "local")))
        await harness.service.queue.request_parse(str(path), tier="basic", page_range="all")
        await process_pending()
        assert (await harness.service.queue.get_parse_record(task["id"]))["status"] == "superseded"
        if reclaim:
            await Compaction(harness.db, 1, str(tmp_path / "data"))._compact()
            assert await harness.service.queue.get_parse_record(task["id"]) is None
        monkeypatch.setattr(harness, "process_pending", process_pending)

    monkeypatch.setattr(harness, "process_pending", publish_before_poll)
    output = tmp_path / "page2.md"
    result = CliRunner().invoke(app, ["parse", str(path), "--tier", "flash", "--pages", "2", "-o", str(output)])
    assert result.exit_code == 0, (result.output, result.exception)
    assert harness.output_ranges == ["2-5"]
    content = output.read_text(encoding="utf-8")
    assert all(f"Text row {y}" in content for y in range(14, 948, 22))
    assert "First short page" not in content and "Last short page" not in content


def test_all_broken_selection_cannot_return_unselected_pdf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """重写完全失败时不能使用原件整本冒充选区，避免发布错误全本绑定。"""
    from docvortex.document.pdf import pdfium

    path = tmp_path / "mixed.pdf"
    path.write_bytes(_pdf(mixed=True))
    fallback = pdfium.PdfiumRewriteResult(pdf_bytes=path.read_bytes(), retained_page_indices=None, used_original=True)
    monkeypatch.setattr(pdfium, "safe_rewrite_pdf_bytes_with_pdfium_result", Mock(return_value=fallback))
    with pytest.raises(InvalidRequestError) as error:
        MinerUParser(tier="flash", parse_mode="txt").parse(path, page_range="2")
    assert error.value.code == "file_corrupted"


def test_stream_limit_checks_actual_member_bytes() -> None:
    """即使成员声明的长度偏小，逐块读取仍在越过预算的第一个字节失败。"""
    from mineru.parser.api_client import _read_bounded_member

    source = BytesIO(b"p" * 70001)
    archive = Mock(spec=zipfile.ZipFile)
    archive.open.return_value = source
    member = zipfile.ZipInfo("pagination/plan.json")
    member.file_size = 1
    with pytest.raises(ValueError, match="size limit"):
        _read_bounded_member(archive, member, 70000)


@pytest.mark.parametrize("mode", ["same", "different"])
def test_concurrently_running_source_batches(
    tmp_path: Path, native_doclib: None, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """两个 worker 都从源坐标准备并进入解析后，只有同一份切分计划可以共用缓存。"""

    async def scenario() -> None:
        """阻塞第二个任务的解析返回，等第一个任务发布全本坐标后再继续。"""
        path, db, services = await _fresh_pdf_queue(tmp_path)
        for page in ("2", "3"):
            await services.queue.request_parse(str(path), tier="flash", page_range=page)
        first = await services.queue.acquire_task()
        second = await services.queue.acquire_task()
        parsed = asyncio.Event()
        resume = asyncio.Event()
        parse = services.execution._parse_via_local

        async def wait_second(file_row: dict, tier: str, page_range: str) -> ParseResult:
            """首个进入解析的 worker 保留其冻结输入，另一个 worker 可正常完成。"""
            result = await parse(file_row, tier, page_range)
            if not parsed.is_set():
                parsed.set()
                await resume.wait()
            return result

        monkeypatch.setattr(services.execution, "_parse_via_local", wait_second)
        if mode == "different":
            monkeypatch.setenv("MINERU_LONG_PAGE_MAX_HEIGHT_PX", "450")
        running = asyncio.create_task(services.execution.process_doc(second))
        await asyncio.wait_for(parsed.wait(), timeout=10)
        monkeypatch.delenv("MINERU_LONG_PAGE_MAX_HEIGHT_PX", raising=False)
        try:
            assert await services.execution.process_doc(first)
        finally:
            resume.set()
        assert await running == (mode == "same")
        record = await services.queue.get_parse_record(second["id"])
        assert record["page_range"] == "6"
        if mode == "different":
            assert record["error"]["code"] == "stale_cache"
        assert (await db.fetchone("SELECT page_count FROM docs"))["page_count"] == 6

    asyncio.run(scenario())
