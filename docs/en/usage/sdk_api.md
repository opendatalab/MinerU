# Python SDK

| Task | Python entry point | Required service |
| --- | --- | --- |
| Convert a document locally | `parse()` or `parse_async()` | None |
| Reuse a local parser across files | `MinerUParser` | None |
| Connect to a self-hosted V1 API | `MinerUApiParser` | V1 API server |
| Cache, search, and read documents by page | [`DoclibClient`](#doclib) | Local document library |

## Local Python SDK

`mineru.parser` exports stateless `parse`, `parse_async`, `MinerUParser`, and a shared `ParseResult`; it does not create a document library. PDF page ranges default to all pages; `page_range="1-3"` uses one-based page numbers.

```python
from pathlib import Path

from mineru import ParseResult, parse

if __name__ == "__main__":
    result = parse("document.pdf", tier="flash", ocr_mode="txt", page_range="1-3")
    Path("document.md").write_text(result.markdown(), encoding="utf-8")
    Path("document.json").write_text(result.to_json(), encoding="utf-8")
    restored = ParseResult.from_json(result.to_json())
    assert restored.to_dict() == result.to_dict()
```

Use `result.middle_json.extensions.get("source_file_suffix")` to read the original
filename extension in lowercase without the dot. For `photo.JPEG` it returns
`jpeg`, while `metadata.file_suffix` is `pdf`, the format used for parsing.
For display, fall back to `result.middle_json.metadata.file_suffix` when the
input has no extension or an older result lacks the field.

Use the same entry point for WPS Office, Apple iWork, and LaTeX files. MinerU identifies the Office format of each WPS file by its contents. Both LaTeX extensions map to `tex`. Word comments and Keynote presenter notes appear as `page_footnote` blocks. See [supported input formats](tiers.md#supported-formats).

```python
from mineru.parser import parse

for path in (
    "report.wps", "budget.et", "slides.dps",
    "report.pages", "budget.numbers", "slides.key", "paper.tex",
):
    result = parse(path, tier="flash")
    print(result.middle_json.metadata.file_suffix, result.markdown())
```

For native documents, use `parse("report.docx", tier="flash")` without a PDF page range. For higher-quality PDF/image parsing, select `tier="standard"` or `tier="advanced"` and prepare the relevant runtime and models.

The asynchronous entrypoint accepts the same parsing options:

```python
import asyncio
from mineru.parser import parse_async

result = asyncio.run(parse_async("report.docx", tier="flash"))
print(result.markdown())
```

Inside an existing event loop, use `await parse_async(...)`. An async interface does not imply identical execution mechanisms across engines.

See the [local SDK parameter reference](../../next/sdk/parser.md) (in Chinese) for defaults and `MinerUParser` instance usage.

## Connect to a self-hosted V1 API

Start the service in its inference environment:

```bash
mineru-kit api-server --host 127.0.0.1 --port 8000 --tier standard
```

The Python client handles discovery, file submission, task polling, and result downloads:

```python
from mineru.parser import MinerUApiParser

parser = MinerUApiParser(
    api_url="http://127.0.0.1:8000",
    tier="standard",
    include_images=True,
)
result = parser.parse("document.pdf", page_range="1-3")
print(result.markdown())
```

`api_url` is the service root before `/v1`. Use `MINERU_API_KEY` for a configured key instead of embedding credentials in source. Connecting to another machine may upload files to that service. The WebUI can use the same address:

```bash
mineru-kit webui --api-url http://127.0.0.1:8000
```

### Batching and instance reuse

Reuse one `MinerUApiParser` instance for batch work instead of constructing a parser per file; each call opens and closes its own HTTP session, so there is nothing to release explicitly. HTTP failures are expressed as task statuses and per-file `error` entries; the Python SDK converts `failed`/`canceled` terminal tasks (and network/HTTP errors) into exceptions, so batch code should catch per file, record a summary, and exit with an explicit policy:

```python
import sys
from pathlib import Path
from mineru.parser import MinerUApiParser

pdfs = sorted(Path("./documents").glob("*.pdf"))
if not pdfs:
    sys.exit("no input files under ./documents")

output_dir = Path("out")
output_dir.mkdir(parents=True, exist_ok=True)

parser = MinerUApiParser(api_url="http://127.0.0.1:8000", tier="standard", include_images=True)
failures: list[tuple[str, str]] = []
for pdf in pdfs:
    try:
        result = parser.parse(str(pdf))
        (output_dir / f"{pdf.stem}.md").write_text(result.markdown(), encoding="utf-8")
    except Exception as exc:  # terminal job failures and transport errors both raise
        failures.append((pdf.name, str(exc)))
        print(f"failed: {pdf.name}: {exc}")

if failures:
    sys.exit(f"{len(failures)} of {len(pdfs)} files failed")
```

When throughput matters, check the service logs and `GET /v1/usage`. See [Tiers and Runtimes](tiers.md) for choosing `tier` and the [V1 HTTP API walkthrough](http_api.md) for the underlying request cycle.

## Use the local document library {#doclib}

Start the library and check which tiers the local parse server offers.

```bash
mineru server start
mineru server status --json
```

Check that `parse_server.local.supported_tiers` includes `standard`. If the local parse server is disabled, run `mineru config set parse_server.local.mode managed` to let MinerU start it. The default managed tier is Standard. Check the status again after startup.

The example requests just the first page and reads it from the cache. It uses an absolute path for compatibility with older clients. If you omit `page_range`, Doclib requests the first 10 pages of a PDF by default. The standalone `parse()` function processes the entire PDF by default.

```python
import time
from pathlib import Path

from mineru import DoclibClient
from mineru.doclib import ParseRequest

client = DoclibClient()
try:
    request = ParseRequest(path=str(Path("document.pdf").absolute()), tier="standard", page_range="1")
    submit = client.ensure_parse(request)
    for parse_id in submit.wait_parse_ids:
        task = client.get_parse(parse_id)
        while task.status in ("pending", "parsing"):
            time.sleep(1)
            task = client.get_parse(parse_id)
        if task.status != "done":
            raise RuntimeError(f"Parse {parse_id} ended as {task.status}: {task.error_code} {task.error_msg}")

    page = client.read_content(f"doc:{submit.short_id}/tier:{submit.tier}/page:1")
    print(page.content)
finally:
    client.close()
```

`ensure_parse()` returns a receipt. Wait for every task in `wait_parse_ids` before reading the result. Run the example again with the same file to reuse the cached page. On a full cache hit, the list is empty and the code reads the page immediately.

See the [Doclib SDK reference](../../next/sdk/doclib-client.md) (in Chinese) for search, watched directories, and reading more content with locators.

## HTTP API without the SDK

The same create → upload → poll → download cycle can be driven with plain HTTP calls. The [V1 HTTP API walkthrough](http_api.md) provides a single-file curl flow and a resumable script client for PUT uploads, terminal states, and downloads. No upload-complete request is needed.

The 4.1 main API uses `/v1/tasks` and does not provide legacy `/file_parse` or `/tasks` routes. The separate wrapper serves `/v1/file_parse`. See [migration](../reference/migration_4.md) for older clients and [output formats](../reference/output_files.md) for rendering and saving Python results.
