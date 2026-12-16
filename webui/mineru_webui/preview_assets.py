"""WebUI 专用的离线公式、代码高亮与流程图资源。"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
from starlette.middleware.cors import CORSMiddleware
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles

__all__ = ["localize_preview_scripts", "preview_assets_route"]

_ROUTE = "/_mineru/render"
_RESOURCES = Path(__file__).parent / "resources"
# 只处理 DocVortex 独立 HTML 页头的四个入口。文档正文及下载文件不参与替换。
_SCRIPTS = {
    "tex-chtml.js": "mathjax/startup.js",
    "prism-core.min.js": "prismjs/components/prism-core.min.js",
    "prism-autoloader.min.js": "prismjs/prism-autoloader.min.js",
    "mermaid.min.js": "mermaid/mermaid.min.js",
}


def preview_assets_route() -> Mount:
    """仅允许无凭据的沙箱读取随包分发的公开资源，不对上传文件和 API 放宽跨域限制。"""
    files = StaticFiles(directory=_RESOURCES / "render")
    return Mount(_ROUTE, app=CORSMiddleware(files, allow_origins=["*"]))


@cache
def _integrity() -> dict[str, str]:
    """读取前端构建时按本地文件生成的完整性摘要。"""
    return json.loads((_RESOURCES / "render" / "manifest.json").read_text(encoding="utf-8"))["integrity"]


def localize_preview_scripts(soup: BeautifulSoup, public_base_url: str) -> None:
    """保留渲染器的按需加载和安全配置，为 srcdoc 指定站点子路径下的绝对资源地址。"""
    if soup.head is None:
        return
    base = public_base_url.rstrip("/") + _ROUTE + "/"
    for script in soup.head.find_all("script", src=True):
        filename = urlsplit(str(script["src"])).path.rsplit("/", 1)[-1]
        path = _SCRIPTS.get(filename)
        if path is None:
            continue
        script["src"] = base + path
        script["integrity"] = _integrity()[path]
        if filename == "tex-chtml.js":
            config = soup.new_tag("script")
            config.string = (_RESOURCES / "gradio_mathjax.js").read_text(encoding="utf-8")
            script.insert_after(config)
        elif filename == "prism-autoloader.min.js":
            script["data-autoloader-path"] = base + "prismjs/components/"
            # Prism 已从标签读取语言目录，移除渲染器对 CDN 目录的二次指定。
            init = script.find_next_sibling("script")
            if init and "Prism.plugins.autoloader.languages_path" in (init.string or ""):
                init.string = (
                    "document.addEventListener('DOMContentLoaded', () => {"
                    "const root = document.querySelector('.docvortex-document');"
                    "if (root && window.Prism) Prism.highlightAllUnder(root);"
                    "});"
                )
