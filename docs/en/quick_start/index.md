---
hide: [navigation]
---

# Quick Start

Install MinerU 4.x, convert your first PDF, and inspect the resulting Markdown.

## Install MinerU

MinerU supports Python `>=3.11,<3.15`. Python 3.12 is recommended for a new environment.

```bash
uv venv --python 3.12 .venv
```

Activate the environment:

=== "Linux / macOS"

    ```bash
    source .venv/bin/activate
    ```

=== "Windows PowerShell"

    ```powershell
    .venv\Scripts\Activate.ps1
    ```

Install the latest published 4.x base package:

=== "uv (Recommended)"

    ```bash
    uv pip install -U "mineru>=4.0,<5"
    ```

=== "pip"

    ```bash
    python -m pip install -U "mineru>=4.0,<5"
    ```

**Upgrading to 4.5 on Windows x64?** Use a fresh virtual environment or uninstall `onnxruntime-directml` before upgrading MinerU. The new `onnxruntime-windowsml` package shares the same Python module files.

The base package includes ONNX Runtime and llama.cpp. Apple Silicon also gets Torch automatically. Add the [WebUI](../usage/webui.md) for browser access.

- **Cross-platform support**: Works on **Windows, Linux, and macOS**.
- **Broad GPU acceleration with CPU fallback**: Accelerates inference on mainstream **discrete and integrated GPUs** from **NVIDIA, AMD, and Intel** (as well as Apple Silicon). When no compatible GPU is available, MinerU runs directly on **CPU**.
- **High-throughput serving (NVIDIA only)**: Only **NVIDIA GPU** deployments that require high-throughput serving need the `full` extra (or `torch` for Torch small models) via [extension modules](extension_modules.md). Do not use legacy 3.x extras.

!!! tip "Package mirrors and engine compatibility"
    In mainland China, append `-i https://mirrors.aliyun.com/pypi/simple` to either install command. Optional engines (vLLM, LMDeploy, and Torch) depend on Python version, OS, and driver wheel support. To inspect accelerators or plan a server deployment, see [deployment](../deployment/index.md).

## First conversion

Convert a local PDF to Markdown with a single command:

```bash
mineru-kit parse document.pdf -o document.md --tier standard
```

Open `document.md` in the current directory to view the parsed output. `mineru-kit parse` processes all PDF pages by default. Converting office documents or an entire folder works the same way:

```bash
mineru-kit parse report.docx -o report.md --tier flash
mineru-kit parse ./documents -o ./output --format zip
```

For directories or multiple inputs, `-o` must be a directory; for single-file Markdown output, pass a file path.

!!! info "Model downloads (~2–3 GB)"
    On the first model-backed run, MinerU automatically downloads the required model weights (**~2–3 GB** in total).

    To download weights ahead of time, choose a mirror, or prepare an offline setup, run the `models` command manually:

    ```bash
    mineru-kit models download --tier standard
    ```

    For download sources, custom directories, and offline verification, see [Model downloads and configuration](../usage/model_source.md).

## Document library and agents

To keep results, search across documents, or continue reading by locator, follow the [document library guide](../usage/quick_usage.md) to start the local service and ingest your first file. The library command `mineru parse` requests the first 10 PDF pages by default.

### Document-library telemetry

??? note "Collection and controls"
    Doclib includes usage and diagnostic telemetry, initially enabled. Inspect it with `mineru telemetry status` or `preview`, and use `mineru telemetry disable` to stop collection and sending. Set `MINERU_TELEMETRY_DISABLED=1` before server startup when needed. Document contents, file names, and paths are excluded; see [telemetry details](../../next/telemetry-minimum.md) for scope and controls.

## WebUI and API

```bash
uv pip install -U "mineru[webui]>=4.0,<5"
mineru-kit webui --server-name 127.0.0.1 --server-port 7860
```

Open the [local WebUI](http://127.0.0.1:7860) and follow the [WebUI guide](../usage/webui.md) to upload a file, check its source, and download results. To call a parsing service from an application, start the API separately.

```bash
mineru-kit api-server --host 127.0.0.1 --port 8000 --tier standard
```

Inspect the running service through its [OpenAPI documentation](http://127.0.0.1:8000/docs). Send your [first HTTP request](../usage/http_api.md) to download an example result. Use [Tasks](../usage/tasks.md) for asynchronous batches; start the separate [file-parse service](../usage/file_parse.md) to upload one file and receive an attachment directly.

## Install from source

Run from a checkout of the corresponding version:

```bash
uv pip install -e .
mineru version --json
```

To run the WebUI from source, install both packages from the same checkout with `uv pip install -e ".[webui]" -e ./webui`.

Confirm a 4.x version; a development checkout may report a prerelease. For NVIDIA containers, see [Docker deployment](docker_deployment.md).

## Next steps

<div class="grid cards mineru-pairs" markdown>

-   :material-layers-outline:{ .lg .middle } **Choose a tier**

    :octicons-arrow-right-24: [Tiers and runtimes](../usage/tiers.md)

-   :material-download-outline:{ .lg .middle } **Prepare models**

    :octicons-arrow-right-24: [Model downloads and configuration](../usage/model_source.md)

-   :material-source-branch:{ .lg .middle } **Migrate an installation**

    :octicons-arrow-right-24: [3.x → 4.0 migration](../reference/migration_4.md) · [4.0.x → 4.1 migration](../reference/migration_4_1.md)

-   :material-web:{ .lg .middle } **Try MinerU online**

    :octicons-arrow-right-24: [Live Demo](../demo/index.md) · [Official application](https://mineru.net/)

</div>
