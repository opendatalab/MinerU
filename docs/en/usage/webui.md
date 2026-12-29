# Parse and review documents in the WebUI

Open the [Live Demo](../demo/index.md) (ModelScope or Hugging Face), or install the WebUI extra and start the local interface from a terminal.

```bash
uv pip install -U "mineru[webui]>=4.0,<5"
mineru-kit webui
```

Open the address printed in the terminal.

??? note "Advanced: External API & concurrency settings"
    By default the WebUI starts a local Router and one parsing worker. To submit files to an existing V1 service, run `mineru-kit webui --api-url http://127.0.0.1:8000`.

    The local WebUI and its managed worker each default to one concurrent conversion.
    For example, `mineru-kit webui --concurrency 4` sets both limits to four.
    With `--api-url`, the existing service schedules requests. An explicit limit
    applies only to this WebUI. Set `MINERU_WEBUI_CONCURRENCY` to a positive integer to cap
    the web UI and its Gradio API together. The CLI option takes precedence.
    `--api-server-concurrency` is an alias for `--concurrency`.

## Upload and select pages {#upload}

1. Choose or drop a [supported file](tiers.md#supported-formats) in the upload area, or use **Paste** for a file or image on your clipboard. You can start reading a local PDF as soon as you select it.
2. For a PDF or image, choose one of the service's available tiers. Native office documents, web pages, and other native formats use Flash and are parsed in full.
3. To parse consecutive PDF pages, drag the two ends of the page range. Page numbers start at 1 and include both endpoints. All pages are selected initially, up to any `--max-pages` limit set by the deployment. Turning a preview page only changes what you see.
4. Click **Convert**. MinerU automatically decides whether a PDF needs OCR. To ignore the text layer and recognize the pages again, turn on **Force OCR** before conversion.

<figure class="mineru-figure" markdown>

![WebUI upload area, parsing tier selector, and PDF page range](../../images/webui_upload_en.png){ loading=lazy width=1440 height=900 }

<figcaption>Pages 3–4 of this six-page PDF are selected for conversion. The preview is showing page 4.</figcaption>
</figure>

## Compare results with the source {#source-tracing}

After uploading a single-file iWork document or LaTeX source, preview it on the left. Select **Convert** to compare it with the parsed result on the right.

- **Pages** uses Quick Look when the WebUI server runs on macOS. You can browse and zoom the full document. Pagination, tables and images may differ from the original. Other platforms and failed previews fall back to the embedded first page. You can convert the original even if no preview is available.
- **Numbers** lets you switch sheets. Tables from the same sheet may appear on separate tabs.
- **Keynote** uses Quick Look to generate a PDF you can browse and zoom when the WebUI server runs on macOS. On other platforms or if the PDF preview fails, the browser opens the slide viewer, which may show hidden slides. Conversion always reads the original `.key` file and skips hidden slides.
- **LaTeX** shows the `.tex` or `.latex` source and automatically wraps long lines. Larger files open without highlighting or line numbers. The preview never compiles TeX or loads referenced files.

Before sharing, check for Keynote presenter notes and Word comments, including authors and resolved comments.

Preview DOC/DOCX, PPT/PPTX, XLS/XLSX, [modern WPS Office](tiers.md#native-document-inputs) (WPS/ET/DPS), ODT, ODS, ODP and RTF files, and switch sheets in workbooks. The WebUI includes the Office reader and the assets for Markdown equations, code highlighting and flowcharts. These previews work without a CDN. Complex layouts and symbols in legacy Office files may differ from the original. You can still submit a workbook for parsing if a large sheet exceeds the browser preview limit.

Open the **Markdown** tab to review the formatted result. Use **Contents** to jump to a heading. For PDFs and images, click a region in the source to highlight its parsed content. Click a paragraph, heading, formula, or figure with a source location to return to that region. For a paragraph or table merged across pages, use **Source page** to switch between its source pages.

Region boxes are drawn over the source preview. Even after parsing a selection, you can still browse the full PDF using its original page numbers.

<figure class="mineru-figure" markdown>

![Equation (4) highlighted in both the source PDF and the Markdown pane](../../images/webui_showcase_en.png){ loading=lazy width=1440 height=900 }

<figcaption>Select a source region to find its parsed content, or select a passage to return to the source.</figcaption>
</figure>

## Download results {#downloads}

Open **Download** in the results pane. The menu also offers DOCX, LaTeX, EPUB, and PDF. LaTeX includes the `.tex` file and images. The PDF is rendered from the parsed result for sharing.

!!! tip "Choose a download for your workflow"
    - **Offline reading or processing** — Markdown and JSON each download as a ZIP with the content and its `images/` assets. The JSON tab and download contain Structured Content.
    - **Further rendering** — Get Middle JSON from the Tasks `default` bundle or with `mineru-kit parse --format middle_json`.
    - **Single-file HTML** — Images are served by the running WebUI. Choose the Markdown ZIP for an offline copy with images.

[Output formats by interface](../reference/output_files.md)
