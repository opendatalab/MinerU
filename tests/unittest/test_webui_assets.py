"""离线预览的真实渲染器、静态目录和沙箱边界。"""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import pytest
from bs4 import BeautifulSoup
from fastapi import FastAPI
from fastapi.testclient import TestClient
from mineru_webui.artifacts import create_run_artifacts, render_html_preview
from mineru_webui.preview_assets import preview_assets_route
from test_kit_gradio import _middle_json

from mineru.parser.base import ParseResult
from mineru.types import CodeBlock, EquationBlock, ImageBlock


@pytest.mark.parametrize("prefix", ["", "/mineru"])
def test_local_render_assets(tmp_path: Path, prefix: str) -> None:
    """真实 HTML 组合公式、代码和流程图，核对入口摘要、按需模块、反代前缀和 CORS。"""
    result = ParseResult(middle_json=_middle_json(file_suffix="docx", with_image=False))
    blocks = result.middle_json.pages[0].blocks
    artifacts = create_run_artifacts(tmp_path / "sample.docx", tmp_path)
    base = "http://testserver" + prefix
    artifacts.middle_json_path.write_text(result.to_json(), encoding="utf-8")
    plain = BeautifulSoup(render_html_preview(artifacts, public_base_url=base), "html.parser")
    assert not BeautifulSoup(plain.iframe["srcdoc"], "html.parser").select("head script[src]")
    blocks.extend(
        [
            EquationBlock(type="equation", index=1, content=r"\Omega = \frac{V}{A}"),
            CodeBlock.model_validate(
                {
                    "type": "code",
                    "sub_type": "code",
                    "index": 2,
                    "guess_lang": "python",
                    "content": [{"type": "code_body", "index": 2, "content": "print(42)"}],
                }
            ),
            ImageBlock.model_validate(
                {
                    "type": "image",
                    "sub_type": "flowchart",
                    "index": 3,
                    "content": [{"type": "image_body", "index": 3, "content": "```mermaid\nflowchart LR\nA --> B\n```"}],
                }
            ),
        ]
    )
    artifacts.middle_json_path.write_text(result.to_json(), encoding="utf-8")
    wrapper = BeautifulSoup(render_html_preview(artifacts, public_base_url=base), "html.parser")
    assert "allow-same-origin" not in wrapper.iframe["sandbox"]
    preview = BeautifulSoup(wrapper.iframe["srcdoc"], "html.parser")
    assert "jsdelivr.net" not in str(preview.head)
    assert "ui/safe" in str(preview.head) and "mathjax-newcm" in str(preview.head)
    scripts = preview.select("head script[src]")
    assert len(scripts) == 4
    root = base + "/_mineru/render/"
    assert preview.select_one("[data-autoloader-path]")["data-autoloader-path"] == root + "prismjs/components/"
    app = FastAPI()
    app.mount(prefix or "/", FastAPI(routes=[preview_assets_route()]))
    with TestClient(app, headers={"Origin": "null"}) as client:
        for script in scripts:
            assert script["src"].startswith(root)
            response = client.get(script["src"])
            assert response.status_code == 200
            assert response.headers["access-control-allow-origin"] == "*"
            assert script["integrity"] == "sha384-" + base64.b64encode(hashlib.sha384(response.content).digest()).decode()
        for path in (
            "mathjax/core.js",
            "mathjax/ui/safe.js",
            "mathjax/input/mml.js",
            "mathjax/input/tex.js",
            "mathjax/output/svg.js",
            "mathjax/output/chtml.js",
            "mathjax/input/tex/extensions/cancel.js",
            "fonts/mathjax-stix2-font/svg.js",
            "fonts/mathjax-newcm-font/chtml/woff2/mjx-ncm-n.woff2",
            "prismjs/components/prism-python.min.js",
        ):
            assert client.get(root + path).status_code == 200
        assert client.get(root + "%2E%2E/gradio_header.html").status_code == 404
        assert "access-control-allow-origin" not in client.get(base + "/openapi.json").headers
