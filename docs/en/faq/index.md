---
hide: [navigation]
---

# Frequently Asked Questions

## Why did I only get the first 10 PDF pages? {#first-ten-pages}

`mineru parse` requests the first 10 pages by default. To export the whole document, run `mineru parse document.pdf --pages all -o document.md`. For a one-time conversion, `mineru-kit parse document.pdf -o document.md` processes all pages by default. If the terminal shows only part of the text, follow the continuation command or use `-o` to write the complete requested range. [Library and page selection](../usage/quick_usage.md#pdf-page-selection)

## How do I recover a failed model download or run offline? {#offline-models}

Use `mineru-kit models show` on the deployment host to identify its effective backend and engine. On a connected machine, download and verify the models for that target combination, for example with `mineru-kit models verify --tier standard` (use `basic` for a Basic-only deployment). If Hugging Face is unreachable, select ModelScope. On the offline host, use the prepared model directory, the same backend and engine, and `model.source` set to `local`. [Model downloads and offline setup](../usage/model_source.md#offline-models)

## How do I get my result after a wait timeout? {#wait-timeout}

| Interface | What to do next |
| --- | --- |
| `mineru parse` | On `parse_wait_timeout`, repeat the same command to keep waiting. Use `--wait 600` for a longer wait. [CLI waits and exports](../usage/cli_tools.md) |
| Tasks | Keep the `task_id` from creation, poll `GET /v1/tasks/{task_id}`, and download each completed file from its `result_url`. [Tasks client examples](../usage/tasks.md#client-examples) |
| file-parse | On `202`, use `status_url` or the `Location` header. If you supplied a `request_id` before a disconnect, use it to query the wrapper and follow `result_url` once complete. [Waiting and recovery](../usage/file_parse.md#recovery) |

## Runtime and upgrade questions

??? question "How do I enable Windows NVIDIA CUDA acceleration, or fix slow inference?"

    ### Windows CUDA acceleration {#windows-cuda-acceleration}

    **The base package already accelerates on mainstream GPUs**: On Windows x64, installing the base package (`mineru>=4.0,<5`) automatically supports GPU acceleration across mainstream discrete and integrated GPUs from **NVIDIA, AMD, and Intel** (ONNX DirectML / CPU for small models, llama.cpp for the VLM)—no manual CUDA setup is required for typical usage. Run `mineru-kit hardware info --json` to inspect your detected device and calibration status.

    If you want to run Torch small models or **high-throughput serving with LMDeploy on Windows + NVIDIA GPUs**, default PyPI installs CPU-only `torch` on Windows. Follow these steps to install **CUDA** and a **CUDA-enabled PyTorch build**:

    1. **Check your NVIDIA driver and install the CUDA Toolkit**

        Run `nvidia-smi` in PowerShell to verify your NVIDIA driver and note the maximum supported `CUDA Version` in the top-right corner. Download and install a matching Windows CUDA Toolkit (at or below your driver's maximum version) from the [NVIDIA CUDA Toolkit page](https://developer.nvidia.com/cuda-downloads), then verify with `nvcc --version`.

    2. **Install the extension module and CUDA-enabled PyTorch**

        Inside your activated virtual environment, install `full` (or `torch` if you only need Torch small models), then install the GPU builds of `torch` and `torchvision` from PyTorch's CUDA wheel index (example below uses CUDA 12.8; check [PyTorch Get Started](https://pytorch.org/get-started/locally/) for other CUDA versions):

        ```powershell
        uv pip install -U "mineru[full]>=4.0,<5"
        uv pip install --force-reinstall "torch>=2.7.0,<3" torchvision --index-url https://download.pytorch.org/whl/cu128
        ```

    3. **Verify CUDA availability**

        ```powershell
        python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-cuda')"
        mineru-kit hardware info --json
        ```

        Confirm that PyTorch prints `True` along with your NVIDIA GPU model name.

    The current version requires `torch>=2.7.0,<3`, `lmdeploy>=0.17.0,<0.19`, and Transformers 5; make sure your Python version matches the available wheels. Do not reuse old LMDeploy 0.11.x wheel recipes or bypass dependency checks. See [extension modules](../quick_start/extension_modules.md) and [tiers](../usage/tiers.md).

??? question "Should I install MinerU natively on Windows or inside WSL2?"

    ### Deploying with WSL2 on Windows {#windows-wsl2}

    **Native Windows installation is recommended by default**, rather than deploying inside WSL2. On native Windows, the base package already accelerates on mainstream NVIDIA, AMD, and Intel GPUs, and `mineru[full]` provides LMDeploy support.

    **Use WSL2 only when** you have a **high-end NVIDIA GPU** and specifically need **vLLM** serving on Linux for maximum throughput.

    When deploying inside WSL2, **you must install the `full` extra**:

    ```bash
    uv pip install -U "mineru[full]>=4.0,<5"
    ```

    WSL2 cannot reliably invoke Vulkan—which the base package's Linux GPU path depends on—so **without `full`, GPU acceleration will not work properly in WSL2**. See [extension modules](../quick_start/extension_modules.md) and [Docker deployment](../quick_start/docker_deployment.md) for details.

??? question "What changed in commands, APIs, and configuration?"

    The 4.x WebUI uses `mineru-kit webui` / `mineru-webui`, parsing APIs use `/v1/*`, and configuration uses `config.yaml`. Old `/file_parse`, `/tasks`, and `model.stack` cannot be reused directly. See [3.x migration](../reference/migration_4.md). The 4.1 release also replaces standalone uploads/jobs with Tasks; see [4.1 migration](../reference/migration_4_1.md) and the standalone [file-parse API](../usage/file_parse.md).

For other questions, consult [DeepWiki](https://deepwiki.com/opendatalab/MinerU) or contact the community on [Discord](https://discord.gg/Tdedn9GTXq) or [WeChat](https://mineru.net/community-portal/?aliasId=3c430f94).
??? question "First run is very slow / model download times out"

    The first run downloads the models, so it is slower than later runs. If the download stalls or times out on the Hugging Face Xet endpoint, disable Xet with `export HF_HUB_DISABLE_XET=1` and run the same command again. See [Download troubleshooting](../usage/model_source.md#download-troubleshooting) for details, and [Measured performance on low-spec CPU](../usage/tiers.md#measured-performance-on-low-spec-cpu) for expected parsing time and memory on small CPU-only machines.
