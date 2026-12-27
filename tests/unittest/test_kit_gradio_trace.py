"""溯源预览的真实产物、公共门面和前端协议回归。"""

from dataclasses import replace
from pathlib import Path
import json
import shutil
import subprocess

import pytest
from bs4 import BeautifulSoup

from mineru_webui.artifacts import persist_parse_result, render_html_preview, render_download
from mineru_webui.conversion_service import _prepare_preview
from mineru_webui.sources import prepare_source
from mineru.parser.base import ParseResult
from test_kit_gradio import _middle_json, _pdf_bytes


def test_pdf_trace_preview_and_public_render(tmp_path: Path) -> None:
    """抽页预览携带原始页映射与来源属性，下载走普通渲染入口。"""
    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes())
    middle = _middle_json(with_image=False)
    artifacts = persist_parse_result(ParseResult(middle_json=middle), source, output_root=tmp_path, page_range="")
    assert _prepare_preview("pdf", artifacts).pdf_path is None
    assert not (artifacts.root / "layout.pdf").exists()
    preview = render_html_preview(artifacts, public_base_url="http://testserver")
    frame = BeautifulSoup(preview, "html.parser").iframe
    assert "allow-same-origin" not in frame["sandbox"]
    document = BeautifulSoup(frame["srcdoc"], "html.parser")
    assert document.select_one("[data-docvortex-trace-id]")
    assert artifacts.root.name in document.get_text() or artifacts.root.name in str(document)
    assert "initialPageIdx" in str(document)
    assert "pageIndices" not in str(document)
    trace_style = next(style.string for style in document.select("style") if ".mineru-trace-pages {" in (style.string or ""))
    assert "max-height: calc(100vh - var(--mineru-preview-offset, 8px) - 8px)" in trace_style
    assert "overflow-y: auto" in trace_style
    assert "box-sizing: border-box" in trace_style
    script = next(script.string for script in document.select("script") if script.string and '"layoutRegions"' in script.string)
    config = json.loads(script.rsplit(")(", 1)[1].removesuffix(");"))
    assert config["layoutRegions"]
    assert config["layoutRegions"][0]["type"] == str(middle.pages[0].blocks[0].type)
    assert config["layoutRegions"][0]["index"] == middle.pages[0].blocks[0].index
    assert config["layoutRegions"][0]["child_path"] == []
    download = render_download(artifacts.as_state(), "html", public_base_url="http://testserver")
    assert "data-docvortex-sources" not in Path(download).read_text()
    assert "layoutRegions" not in Path(download).read_text()


def test_trace_frontend_coordination() -> None:
    """用 Node 执行真实父窗口脚本的双向消息与失效回归。"""
    node = shutil.which("node")
    assert node is not None
    subprocess.run([node, str(Path(__file__).with_suffix(".cjs"))], check=True)


def test_visual_parent_trace_uses_own_box_and_body_number(tmp_path: Path) -> None:
    """图注排在主体前时，外框仍匹配整组来源，同框的另一页不重复标注。"""
    from mineru.types import ImageAnnotationBlock

    middle = _middle_json(page_indices=(0, 1))
    image = middle.pages[0].blocks[1]
    image.content.insert(
        0,
        ImageAnnotationBlock(
            type="image_caption",
            bbox=(0.05, 0.2, 0.9, 0.25),
            content=[{"type": "text", "content": "Caption"}],
        ),
    )
    image.bbox = image.enclosing_bbox()
    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes(2))
    artifacts = persist_parse_result(ParseResult(middle_json=middle), source, output_root=tmp_path, page_range="")
    frame = BeautifulSoup(render_html_preview(artifacts, public_base_url="http://testserver"), "html.parser").iframe
    document = BeautifulSoup(frame["srcdoc"], "html.parser")
    script = next(s.string for s in document.select("script") if s.string and '"layoutRegions"' in s.string)
    regions = json.loads(script.rsplit(")(", 1)[1].removesuffix(");"))["layoutRegions"]
    (parent,) = [region for region in regions if region.get("visual_parent")]
    body = next(region for region in regions if region["page_idx"] == 0 and region["type"] == "image_body")
    node = document.select_one('[data-block-type="image"][data-docvortex-sources]')
    (source_ref,) = json.loads(node["data-docvortex-sources"])
    assert parent == {**source_ref, "type": "image", "index": body["index"], "color": body["color"], "visual_parent": True}
    assert parent["bbox"] == list(image.bbox)
    assert body["child_path"] == [1]
    assert body["bbox"] == list(image.body.bbox)


@pytest.mark.parametrize(
    ("indices", "prepared_count", "sync"), [((0,), 1, False), ((0,), 21, True), ((20,), None, True), ((0, 1), 1, True)]
)
def test_image_trace_uses_derived_page_indices(
    tmp_path: Path, indices: tuple[int, ...], prepared_count: int | None, sync: bool
) -> None:
    """按预览总页数或结果页号判定联动，兼容旧记录和服务端再次拆页。"""
    middle = _middle_json(with_image=False, page_indices=indices)
    artifacts = persist_parse_result(
        ParseResult(middle_json=middle), tmp_path / "long.png", output_root=tmp_path, page_range=""
    )
    if prepared_count is not None:
        source = tmp_path / "preview.pdf"
        source.write_bytes(_pdf_bytes())
        prepared = prepare_source(source, source_id="a" * 32, output_root=tmp_path)
        artifacts.prepared_source = replace(prepared, file_suffix="png", output_page_count=prepared_count)
    frame = BeautifulSoup(render_html_preview(artifacts, public_base_url="http://testserver"), "html.parser").iframe
    scripts = BeautifulSoup(frame["srcdoc"], "html.parser").find_all("script")
    trace = next(script.string for script in scripts if script.string and '"layoutRegions"' in script.string)
    config = json.loads(trace.rsplit(")(", 1)[1].removesuffix(");"))
    assert config["initialPageIdx"] == indices[0]
    assert config["pdfPageSync"] is sync


def test_rectified_trace_maps_html_and_layout_without_changing_download(tmp_path: Path) -> None:
    """来源属性、父子块和布局层均使用原图坐标，持久化文档仍在矫正空间。"""
    from mineru.integrations.source_geometry import SOURCE_TRANSFORMS

    middle = _middle_json(with_image=True, page_indices=(2,))
    middle.extensions[SOURCE_TRANSFORMS] = {"2": [[0, 1, 0], [-1, 0, 1], [0, 0, 1]]}
    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes())
    artifacts = persist_parse_result(ParseResult(middle_json=middle), source, output_root=tmp_path, page_range="3")
    before = artifacts.middle_json_path.read_bytes()
    frame = BeautifulSoup(render_html_preview(artifacts, public_base_url="http://testserver"), "html.parser").iframe
    document = BeautifulSoup(frame["srcdoc"], "html.parser")
    source_ref = json.loads(document.select_one("[data-docvortex-sources]")["data-docvortex-sources"])[0]
    assert source_ref["page_idx"] == 2
    assert source_ref["bbox"] == pytest.approx([0.1, 0.2, 0.2, 0.9])
    script = next(s.string for s in document.select("script") if s.string and '"layoutRegions"' in s.string)
    regions = json.loads(script.rsplit(")(", 1)[1].removesuffix(");"))["layoutRegions"]
    assert regions[0]["bbox"] == source_ref["bbox"]
    assert any(region["child_path"] for region in regions)
    assert all(region["bbox"] == pytest.approx([0.3, 0.2, 0.8, 0.9]) for region in regions[1:])
    assert artifacts.middle_json_path.read_bytes() == before


def test_projected_parent_keeps_visible_caption_without_replacing_body(tmp_path: Path) -> None:
    """主体回投到页外时只标注可见图注，截图不改用图注，下载仍保留真实主体框。"""
    from mineru.doclib.services.content_read_svc import _block_image_bbox
    from mineru.integrations.source_geometry import SOURCE_TRANSFORMS, source_page
    from mineru.types import ImageAnnotationBlock

    middle = _middle_json(with_image=True)
    image = middle.pages[0].blocks[1]
    image.content.insert(
        0,
        ImageAnnotationBlock(
            type="image_caption",
            bbox=(0.85, 0.1, 0.95, 0.2),
            content=[{"type": "text", "content": "Caption"}],
        ),
    )
    image.bbox = (0.1, 0.1, 0.95, 0.8)
    middle.extensions[SOURCE_TRANSFORMS] = {"0": [[1, 0, -0.8], [0, 1, 0], [0, 0, 1]]}
    view = source_page(middle.pages[0], middle.extensions)
    projected = view.blocks[1]
    assert projected.bbox == pytest.approx([0.05, 0.1, 0.15, 0.2])
    assert projected.body.bbox is None
    assert _block_image_bbox(projected) is None
    assert image.body.bbox == (0.1, 0.3, 0.8, 0.8)

    source = tmp_path / "source.pdf"
    source.write_bytes(_pdf_bytes())
    artifacts = persist_parse_result(ParseResult(middle_json=middle), source, output_root=tmp_path, page_range="")
    before = artifacts.middle_json_path.read_bytes()
    frame = BeautifulSoup(render_html_preview(artifacts, public_base_url="http://testserver"), "html.parser").iframe
    document = BeautifulSoup(frame["srcdoc"], "html.parser")
    caption = document.select_one('[data-block-type="image_caption"]')
    assert json.loads(caption["data-docvortex-sources"])[0]["bbox"] == pytest.approx(projected.bbox)
    assert not document.select_one('[data-block-type="image_body"][data-docvortex-sources]')
    assert artifacts.middle_json_path.read_bytes() == before
