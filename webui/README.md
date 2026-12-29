# MinerU WebUI

Convert PDF/OFD files, images, and web documents to Markdown and structured JSON. You can also open Microsoft Office, WPS Office (`.wps`, `.et`, `.dps`), OpenDocument, and Apple iWork files directly. [See all supported input formats](https://opendatalab.github.io/MinerU/usage/tiers/#supported-formats).

Install the WebUI and the matching MinerU release together.

~~~bash
uv pip install -U "mineru[webui]"
mineru-kit webui
~~~

Use **mineru[all]** for the WebUI and the complete inference stack on your platform.
To connect to an existing server, run **mineru-kit webui --api-url http://127.0.0.1:8000**.

## Development

Run these commands from the repository root.

~~~bash
uv pip install -e ".[test,webui]" -e ./webui
uv build --wheel
uv build --wheel webui --out-dir "$PWD/dist"
~~~

The Python packages pin each other to the same release. When changing the version in
[mineru/version.py](../mineru/version.py), update the WebUI extra in the root pyproject.toml
and both version strings in webui/pyproject.toml. CI checks the source and both wheels before publication.

## Browser assets

The checked-in WebUI assets are ready to use offline. To update the Office reader or Markdown renderer,
use Node.js 22.12 or later, run the following commands and include the regenerated assets in the change.

~~~bash
cd webui/frontend
npm ci --ignore-scripts
npm run build
~~~

The build uses the locked exav and OOXML packages, React, MathJax, Prism and Mermaid.
The [local Exav patches](frontend/vendor/exav-0.0.4/README.md) preserve legacy DOC symbols, XLS images
and the orientation of flipped PPT and DPS shapes. They also keep RTF author metadata out of the
document body and let WebUI omit hidden worksheets from navigation.
Both Markdown and Office previews use MathJax to render formulas as SVG with NewCM.
The MathJax Consortium distributes `@mathjax/mathjax-newcm-font` under Apache-2.0.
The MathJax license and runtime versions are in the render directory. PDF.js is maintained separately
by scripts/vendor_pdfjs.py.

To embed the UI in another application, import build_gradio_app from mineru_webui and
pass the launch options stored on the returned Blocks object as **demo._mineru_kit_launch_kwargs**.
The options include the static asset route used by both preview frames.
