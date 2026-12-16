# Extension Modules

All examples target MinerU 4.x and run inside an activated virtual environment.

| Installation | Includes | Use case |
| --- | --- | --- |
| `mineru>=4.0,<5` | ONNX, llama.cpp, SDK/API. Torch is automatic on Apple Silicon | Native documents, ONNX small models (automatic GPU/CPU selection in 4.1), llama.cpp, or an existing service |
| `mineru[torch]>=4.0,<5` | Base package + Torch, Torchvision, Transformers, Accelerate | Torch small models with an independently selected VLM engine |
| `mineru[full]>=4.0,<5` | Torch extra + vLLM on Linux / LMDeploy on Windows | Higher-throughput serving on supported devices |
| `mineru[webui]>=4.0,<5` | Base package + matching `mineru-webui`, Gradio and local preview assets | Review documents and results in a browser |
| `mineru[all]>=4.0,<5` | `full` + `webui` | All supported inference engines and the WebUI in one environment |

```bash
uv pip install -U "mineru[torch]>=4.0,<5"
```

Or install the platform-specific inference engine:

```bash
uv pip install -U "mineru[full]>=4.0,<5"
```

!!! note "Windows notes"
    The base package already supports GPU acceleration on mainstream NVIDIA, AMD, and Intel GPUs on Windows. If you install `mineru[torch]` or `mineru[full]` for **NVIDIA CUDA acceleration or high-throughput serving on Windows**, you must also install **CUDA** and a **CUDA-enabled PyTorch build**—see [Windows CUDA acceleration](../faq/index.md#windows-cuda-acceleration). If you plan to deploy vLLM via WSL2 for peak throughput, read [Deploying with WSL2 on Windows](../faq/index.md#windows-wsl2) first (`full` is required in WSL2).

The `full` extra adds inference engines only. Keep `[webui]` or `[all]` in your install and upgrade commands to keep `mineru` and `mineru-webui` at the same version.

`core`, `pipeline`, `vlm`, `vllm`, `lmdeploy`, and `gradio` are no longer MinerU 4.0 extras. Tier names are not extras either.

## Optional engine constraints

Apple Silicon (macOS arm64) requires `torch>=2.14.0,<3` to enable the MPS optimizations for PP-OCRv6 text detection. On other platforms, the Torch extra still requires `torch>=2.7.0,<3`.

The Torch extra also requires `transformers>=5.25.1,<6`. The `full` and `all` extras require `vllm>=0.35.0,<0.36.0` on Linux and `lmdeploy>=0.17.0,<0.19` on Windows.

On Linux and WSL2, the official vLLM 0.35.0 NVIDIA binaries require a driver that supports CUDA 13. When installed together, MinerU and vLLM 0.35.0 require `transformers>=5.25.1,<5.26.0`. Choose a Python version with wheels for these dependencies. Check the [legacy platform policy](../usage/compatibility.md) before upgrading a vendor environment.

Apple Silicon defaults to llama.cpp for the VLM.

The WebUI uses Gradio 6 and bundled PDF.js preview assets; it does not require `gradio-pdf`. A separate UI environment can install `mineru[webui]` and connect with `mineru-kit webui --api-url http://127.0.0.1:8000`.

## Upgrade an existing environment

Stop that environment's MinerU services before upgrading with the original installer. Preserve the required extras, then check the version, dependencies, and model configuration. Downloads and inference must use the same `model.small_backend` and `model.vlm.engine`; see [Model Source](../usage/model_source.md).

## Explicit MLX on Apple Silicon

MLX is optional and must be selected explicitly. The standalone server requires Apple Silicon, macOS 14 or newer, and `mlx-vlm>=0.7.0,<0.8.0`; there is no `mineru[mlx]` extra.

```bash
uv pip install "mlx-vlm>=0.7.0,<0.8.0"
mineru-kit vlm-server --engine mlx --port 30000
```

For in-process parsing, set `model.vlm.engine: mlx`. Auto mode continues to choose llama.cpp on macOS.
