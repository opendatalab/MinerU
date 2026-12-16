# 扩展模块安装

所有示例面向 MinerU 4.x，在已激活的虚拟环境中执行。

| 安装方式 | 包含能力 | 适用场景 |
| --- | --- | --- |
| `mineru>=4.0,<5` | ONNX、llama.cpp、SDK/API；Apple Silicon 自动包含 Torch | 原生文档、ONNX 小模型（4.1 支持自动 GPU/CPU 选型）、llama.cpp 或连接已有服务 |
| `mineru[torch]>=4.0,<5` | 基础包 + Torch、Torchvision、Transformers、Accelerate | 使用 Torch 小模型，VLM 引擎独立选择 |
| `mineru[full]>=4.0,<5` | Torch extra + Linux 上的 vLLM / Windows 上的 LMDeploy | 支持设备上的高吞吐部署 |
| `mineru[webui]>=4.0,<5` | 基础包 + 同版本 `mineru-webui`、Gradio 和本地预览资源 | 在浏览器中核对原文与解析结果 |
| `mineru[all]>=4.0,<5` | `full` + `webui` | 在同一环境中使用完整推理能力和 WebUI |

```bash
uv pip install -U "mineru[torch]>=4.0,<5"
```

或安装平台对应的推理引擎：

```bash
uv pip install -U "mineru[full]>=4.0,<5"
```

!!! note "Windows 平台提示"
    基础包在 Windows 上已支持调用 NVIDIA、AMD、Intel 等多家主流 GPU 进行推理加速。若安装 `mineru[torch]` 或 `mineru[full]` 并在 Windows 上启用 **NVIDIA CUDA 加速与高吞吐部署**，需额外安装 **CUDA** 与**支持 CUDA 的 GPU 版 PyTorch**，详见 [Windows CUDA 加速](../faq/index.md#windows-cuda-acceleration)；计划通过 WSL2 使用 vLLM 获取最佳吞吐量时，请先阅读 [Windows 上使用 WSL2 部署说明](../faq/index.md#windows-wsl2)（WSL2 中必须安装 `full` 包）。

`full` 只扩展推理能力。需要 WebUI 时，安装或升级请保留 `[webui]` 或 `[all]`，包管理器会让 `mineru` 与 `mineru-webui` 的版本保持一致。

`core`、`pipeline`、`vlm`、`vllm`、`lmdeploy`、`gradio` 不再是 MinerU 4.0 的 extras。档位名称也不是 extra。

## 可选引擎约束

Apple Silicon（macOS arm64）要求 `torch>=2.14.0,<3`，以启用 PP-OCRv6 文字检测的 MPS 优化。其他平台的 Torch 扩展仍要求 `torch>=2.7.0,<3`。

Torch 扩展还要求 `transformers>=5.25.1,<6`。`full` 和 `all` 在 Linux 上要求 `vllm>=0.35.0,<0.36.0`，在 Windows 上要求 `lmdeploy>=0.17.0,<0.19`。

Linux 和 WSL2 使用 vLLM 0.35.0 官方 NVIDIA 预编译包时，驱动需支持 CUDA 13。该版本与 MinerU 共用环境时，Transformers 的可选范围为 `>=5.25.1,<5.26.0`。Python 版本还需匹配各依赖提供的 wheel。升级已有厂商环境前，先确认它是否属于[旧平台适配](../usage/compatibility.md)。

Apple Silicon 的默认 VLM 是 llama.cpp。

WebUI 使用 Gradio 6，包含本地 PDF.js 预览资源，无需额外安装 `gradio-pdf`。独立 UI 环境可安装 `mineru[webui]`，通过 `mineru-kit webui --api-url http://127.0.0.1:8000` 连接推理服务。

## 升级已有环境

先停止该环境的 MinerU 服务，再用原安装工具升级并保留需要的 extras，完成后确认版本、依赖与模型配置。模型下载与推理使用相同的 `model.small_backend` 和 `model.vlm.engine`，详见[模型源说明](../usage/model_source.md)。

## Apple Silicon 显式使用 MLX

MLX 是可选引擎，必须显式选择。独立服务入口要求 Apple Silicon、macOS 14 或更新版本，以及 `mlx-vlm>=0.7.0,<0.8.0`；不存在 `mineru[mlx]` extra。

```bash
uv pip install "mlx-vlm>=0.7.0,<0.8.0"
mineru-kit vlm-server --engine mlx --port 30000
```

进程内解析配置 `model.vlm.engine: mlx`；macOS 的 auto 仍选择 llama.cpp。
