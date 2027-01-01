# Command Line Tools

MinerU exposes two primary command trees. `mineru` is the document-library client for interactive and agent workflows; `mineru-kit` contains stateless parsing, service, model, router, and WebUI tools.

## Stable release notifications

Interactive CLI commands check for new stable releases in the background and report updates through a warning on stderr,
respecting `log.level`. Checks query both official PyPI and the Tsinghua mirror. A successful official response takes
precedence; the mirror is used when PyPI is unavailable. Mirror synchronization may lag. Prereleases, development releases,
and yanked files are excluded. If the latest release requires a different Python version, the warning explains that requirement.

Successful results are cached for 24 hours, with at most one notification per installed environment and target version each day.
Failed attempts back off for 1, 2, 4, then 6 hours without reporting network errors or changing the command's exit code.
The cache is stored at `$MINERU_HOME/cache/update-check.json` (default: `~/.mineru/cache/update-check.json`).
Expired results are not reported when a refresh fails. Startup, execution, and exit never wait for the check, so a short command
may finish before its first check can complete or report an update.

Configure `~/.mineru/config.yaml` (or the file selected by `MINERU_CONFIG`):

```yaml
update_check:
  enabled: auto  # auto / true / false
  source: auto   # auto / pypi / tuna
```

`auto` checks only when stdin and stderr are terminals and CI is not detected. Set `MINERU_UPDATE_CHECK_ENABLED=false`
to disable both checks and notifications, or `true` to enable checks in scripts and CI. Set `MINERU_UPDATE_CHECK_SOURCE`
to `pypi` or `tuna` to select one source. Environment variables override YAML. Help, completion, version queries, `--json`,
Python SDK calls, and internal child processes always skip checks. Long-running services check once at CLI startup, without periodic polling.

## Document-library CLI

Use `mineru --help` to list all document-library commands. The most common parsing flow is:

```bash
mineru parse report.pdf --pages all -o report.md
```

When `-o/--output` is omitted, rendered content is written to stdout. PDF input defaults to the first 10 pages; pass `--pages all` for the complete document. The document library manages ingestion, caching, background parsing, reading, search, and cleanup.

Manage the local document-library service with:

```bash
mineru server start
mineru server status
mineru server stop
```

On first startup, Doclib generates a local token and saves it as `doclib.auth.token` in the active
`config.yaml`. Restarts and upgrades reuse it; the CLI reads and sends it automatically.
`MINERU_DOCLIB_AUTH_TOKEN` can override the file value. All UDS/TCP HTTP endpoints, including status,
export and shutdown, require a Bearer token. Integrations use `DoclibClient(base_url=..., token=...)`
or `Authorization: Bearer <token>`; discover the actual address from `doclib.endpoint.json`.
Programs sharing a token share full access to that document library.

Before upgrading from a version without authentication, stop the service using the previous CLI.
To rotate a token, stop the service, edit or remove `doclib.auth.token`, then start it and update
integrations. The configuration file is restricted with POSIX `0600` permissions or a protected
Windows DACL; startup fails if these protections cannot be enforced.

Run `mineru <command> --help` for the authoritative options of each command.

## Parsing, reading, exporting, and waiting

`mineru parse` combines four behaviors that are easy to conflate; keep them separate when scripting:

| Dimension | Default | What to know |
| --- | --- | --- |
| Pages requested | First 10 PDF pages; `--pages all` requests every page | Requesting all pages is not the same as receiving all text on stdout in one response |
| Stdout reading window | 30,000-character soft limit; `--limit` changes it, `--after` continues from a content cursor | When more content exists, a `<!-- Next: mineru parse ... -->` marker with the next command is appended |
| File export | `-o <path>` writes the complete rendered content of the **requested pages** | The export path ignores `--limit`/`--after`; it is not stdout redirected to a file. Exporting the whole document still needs `--pages all` |
| Client wait | `--wait` waits up to 60 seconds; `--no-wait` returns immediately | A wait timeout exits with code 1 but does not fail or cancel the parse |

A wait timeout is a client-side deadline, not a task failure: the parse keeps running in the document library. With `--json`, the response carries error code `parse_wait_timeout` and the tip to re-run the same command to continue waiting; in text mode the summary points to `mineru show parse <id>` for status. On slower devices or a first run (including model download), pass a larger window explicitly:

```bash
# Stateless conversion of the whole document
mineru-kit parse document.pdf -o document.md --tier standard

# Library parse with a complete export and an explicit 10-minute client wait
mineru parse document.pdf --pages all -o document.md --wait 600
```

When automating, keep three usage patterns apart: agent reading cares about bounded stdout, locators, and continuation; file conversion cares about complete artifacts; async tasks care about job status and the client wait window. Do not merge them into a single "command succeeded/failed" check.

## Stateless and service tools

Use `mineru-kit --help` to list the available tools.

### Batch parsing

```bash
mineru-kit parse report.pdf -o report.md --tier standard
mineru-kit parse slides.key -o slides.md
mineru-kit parse paper.tex -o paper.json --format middle_json
mineru-kit parse ./documents -o ./output --format zip
```

`mineru-kit parse` does not use the document-library database or cache. It supports local parsing and explicit V1 remote parsing; see `mineru-kit parse --help` for tier, page-range, and output options.

### V1 API server

```bash
mineru-kit api-server --host 127.0.0.1 --port 8000 --tier standard
```

Open `http://127.0.0.1:8000/docs` for the generated OpenAPI documentation. The supported API is `/v1/*`; the removed legacy `/file_parse` and `/tasks` routes are not available.

### Hardware diagnostics

Hardware recommendations and diagnostics:

```bash
mineru-kit hardware detect --json
mineru-kit hardware info --json
```

In 4.1, detect shares recommendations with `api-server --tier auto` and may trigger ONNX calibration. info reads environment and existing calibration records. See [Tiers and runtimes](tiers.md) for ceilings and device rules.

### Synchronous single-file service

For synchronous single-file HTTP responses, start the separate wrapper:

```bash
mineru-kit file-parse-server --api-url http://127.0.0.1:8000
```

The wrapper defaults to port 8003, accepts multipart, and calls upstream Tasks; see the [file-parse API](file_parse.md).

### Gradio WebUI

```bash
uv pip install -U "mineru[webui]>=4.0,<5"
mineru-kit webui --server-name 127.0.0.1 --server-port 7860
```

Without `--api-url`, Gradio manages a loopback Router with one API worker. With `--api-url`, it connects only to that V1 service. `mineru-webui` accepts the same options. For uploading, source tracing, and downloads, see the [WebUI guide](webui.md).

`--task-timeout` limits execution time per file in managed mode (default: `3600` seconds). For example: `mineru-webui --max-pages 20 --preload-models --task-timeout 600`. Uploads, queue time and model startup are excluded. On timeout, affected requests fail and Router replaces the worker before accepting more work; the failed document is not retried automatically. `MINERU_LOCAL_API_STARTUP_TIMEOUT_SECONDS` controls startup waiting separately.

Gradio accepts only `--tier auto|flash|basic|standard|advanced`, defaulting to `auto`, for the managed API Server ceiling. The old `--api-server-tier` option has been removed. The UI and Tasks share the Standard → Basic → Flash → Advanced default order; Advanced is automatic only when it is the sole available tier.

### Router and VLM server

```bash
mineru-kit router --host 127.0.0.1 --port 8002 --local-gpus auto
mineru-kit vlm-server --engine auto --port 30000
```

`mineru-router` remains a command-name alias for `mineru-kit router`. Router exposes only the V1 API and accepts only its documented worker options.

Set `--admin-api-key` or `MINERU_ROUTER_ADMIN_API_KEY` to enable independently authenticated upstream registration, listing, and safe deregistration. Dynamic membership lasts only for the current process; another Router can be registered as an upstream. See [Router management APIs and cascading](../deployment/router.md#upstreams).

## Environment variables

- `MINERU_HOME`: root for MinerU configuration, cache, and document-library state.
- `MINERU_CONFIG`: explicit `config.yaml` path.
- `MINERU_MODEL_SOURCE`: model source, such as `huggingface`, `modelscope`, or `local`.
- `MINERU_API_URL` / `MINERU_API_KEY`: default V1 API URL and bearer key for API clients.
- `MINERU_LOCAL_API_STARTUP_TIMEOUT_SECONDS`: startup timeout for the Gradio-managed local V1 server; default `300` seconds.
- `MINERU_API_ENABLE_FASTAPI_DOCS`: enable `/docs`, `/openapi.json`, and `/redoc` on the V1 API server; default `true`.
- `MINERU_PDF_RENDER_TIMEOUT` / `MINERU_PDF_RENDER_THREADS`: PDF rendering timeout and worker count.
- `MINERU_PROCESSING_WINDOW_SIZE`: processing window size used for large documents. Flash native text parsing renders only pages with visual blocks, preserving this window boundary, rendering timeout, and worker settings. A 32 MiB pixel budget can split batches further. OCR and other tiers still render entire windows.
- `MINERU_MAX_CONCURRENT_WINDOWS` controls parallel windows for Basic PDF OCR. The default `auto` allows two windows when MinerU selects an NVIDIA or AMD GPU on Windows or Linux, or Torch MPS on macOS. Set `1` to disable parallel windows or `2` to allow them on supported GPUs. Parallel windows on MPS require at least 16 GiB of unified memory. MinerU processes one window at a time when available memory is low. CPU scheduling stays unchanged. A single long document and concurrent tasks share the same per-device limit within each process.
- `MINERU_MALLOC_TRIM`: disabled by default; only `1/true/yes/on` enable it, ignoring case and surrounding whitespace. On Linux, when available, it attempts to return the current process's free glibc heap pages after inference windows and PDF document cleanup. Flash native parsing only attempts trimming at document completion. Unsupported platforms or missing symbols are a no-op. It does not release live objects, GPU memory, or render-worker memory. See [memory benchmarking](./pdf_memory.md).
- `MINERU_MODEL_IDLE_TIMEOUT_SECONDS`: idle timeout in seconds before V1 API server, Router-managed workers, and WebUI-managed local workers automatically unload cached models after all active tasks finish; defaults to `0` (disabled). When set to a positive value, staying idle for that duration releases cached small models and local VLM runtimes held by the server and reclaims device caches while keeping the server healthy, lazily reloading models on the next request. `mineru-kit api-server` and `mineru-kit router` also accept `--model-idle-timeout` (CLI takes precedence over the environment variable).
- `MINERU_MODEL_ONNX_DEVICE`: 4.1 ONNX device choice, `auto/cpu/gpu`, overriding file configuration. Torch and VLM devices are configured independently.
- `MINERU_INTRA_OP_NUM_THREADS` and `MINERU_INTER_OP_NUM_THREADS` set intra-op and inter-op thread counts per ONNX session, including CPU operators in GPU sessions. The usual defaults are `4` and `1`. On Apple Silicon Macs with at least 12 available CPU cores, using Torch MPS for table OCR sets the UNet and LynxTSR splitter defaults to `8` intra-op threads with spinning disabled. The LynxTSR merge head keeps `4`. Setting an explicit intra-op thread count skips this optimization. Explicit positive arguments or session settings take precedence over environment variables. Missing, non-integer, or non-positive environment values use the defaults. These settings do not cap the process's total thread count or automatically detect container CPU quotas.

Prefer each command's `--help` output and [model source documentation](./model_source.md) for current defaults.

## PDF page selection

Use `--pages "1-5,8,r3-r1"`: page numbers start at 1, ranges include both endpoints,
and `r1` means the last page. Use `all` for every page. Results are sorted and deduplicated;
partially out-of-bounds ranges select their valid intersection. Reversed or empty selections
fail with `page_range_invalid`. Without `--pages`, `mineru parse` starts with the first 10 pages;
`mineru-kit parse`, Python and Gradio select all pages. New requests use the current syntax. Historical positive result ranges using ASCII `~`
remain readable without rebuilding Doclib caches; result responses and new cache entries use `-`.
Fullwidth `～` and negative page-number notation are not supported.
See [page-range syntax and historical result compatibility](tiers.md).
