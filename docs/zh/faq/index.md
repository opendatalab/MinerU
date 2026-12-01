---
hide: [navigation]
---

# 常见问题解答 {#_1}

## 为什么只得到 PDF 的前 10 页？ {#first-ten-pages}

`mineru parse` 默认只请求前 10 页。要导出整本，运行 `mineru parse document.pdf --pages all -o document.md`。只做一次文件转换时，用 `mineru-kit parse document.pdf -o document.md`，默认处理全部页。若终端只显示部分文字，按输出末尾的续读命令继续，或用 `-o` 保存所请求范围的完整 Markdown。[文档库与页范围](../usage/quick_usage.md#pdf)

## 模型下载失败，或需要离线运行怎么办？ {#offline-models}

在部署机用 `mineru-kit models show` 查看实际后端和引擎。在联网机器上按目标组合下载并验证模型，例如执行 `mineru-kit models verify --tier standard`（仅部署 Basic 时改用 `basic`）。Hugging Face 不可达时可选择 ModelScope。离线机器使用准备好的模型目录、相同的后端和引擎，并将 `model.source` 设为 `local`。[模型下载与离线步骤](../usage/model_source.md#offline-models)

## 等待超时后，如何取得原任务的结果？ {#wait-timeout}

| 入口 | 接下来的操作 |
| --- | --- |
| `mineru parse` | 客户端报告 `parse_wait_timeout` 时，重新执行相同命令继续等待，可用 `--wait 600` 延长这次等待。[CLI 等待与导出](../usage/cli_tools.md) |
| Tasks | 保存创建回执中的 `task_id`，继续查询 `GET /v1/tasks/{task_id}`，按已完成文件的 `result_url` 下载。[Tasks 客户端示例](../usage/tasks.md#client-examples) |
| file-parse | 收到 `202` 时读取 `status_url` 或 `Location`。如果断连前已指定 `request_id`，可以用它查询包装服务，已完成时按 `result_url` 下载。[等待与恢复](../usage/file_parse.md#recovery) |

## 运行环境与升级 {#runtime-and-upgrades}

??? question "Windows 如何启用 NVIDIA CUDA 高吞吐加速，或排查推理很慢？"

    ### Windows CUDA 加速 {#windows-cuda-acceleration}

    **默认基础包已支持多厂商 GPU 加速**：在 Windows x64 上，直接安装基础包（`mineru>=4.0,<5`）即可调用 **NVIDIA、AMD、Intel** 等多家主流独立显卡与集成显卡进行推理加速（小模型自动选型 ONNX DirectML / CPU，VLM 使用 llama.cpp），日常使用无需额外配置 CUDA。可运行 `mineru-kit hardware info --json` 查看当前硬件状态与校准记录。

    如果需要在 **Windows + NVIDIA 显卡** 上启用 Torch 小模型或基于 LMDeploy 的**高吞吐推理部署**，因为 Windows 默认 PyPI 源安装的是 CPU 版 `torch`，需要按以下步骤额外安装 **CUDA** 与 **GPU 版 PyTorch**：

    1. **确认显卡驱动并安装 CUDA Toolkit**

        在 PowerShell 中运行 `nvidia-smi`，确认 NVIDIA 驱动正常并记下右上角支持的最高 `CUDA Version`。随后前往 [NVIDIA CUDA Toolkit 下载页](https://developer.nvidia.com/cuda-downloads) 安装匹配版本的 Windows CUDA Toolkit（版本不高于驱动支持上限），安装完成后可运行 `nvcc --version` 核验。

    2. **安装扩展模块与支持 CUDA 的 PyTorch**

        在已激活的虚拟环境中先安装 `full`（或仅需 Torch 小模型时安装 `torch`），再从 PyTorch 官方 CUDA 源安装 GPU 版 `torch` 与 `torchvision`（以 CUDA 12.8 为例；其他 CUDA 版本请前往 [PyTorch 官网](https://pytorch.org/get-started/locally/) 选择对应命令）：

        ```powershell
        uv pip install -U "mineru[full]>=4.0,<5"
        uv pip install --force-reinstall "torch>=2.7.0,<3" torchvision --index-url https://download.pytorch.org/whl/cu128
        ```

    3. **验证 CUDA 可用性**

        ```powershell
        python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no-cuda')"
        mineru-kit hardware info --json
        ```

        确认输出为 `True` 且正确识别到你的 NVIDIA 显卡型号。

    当前版本使用 `torch>=2.7.0,<3`、`lmdeploy>=0.17.0,<0.19` 和 Transformers 5，安装时请确保 Python 版本与依赖 wheel 匹配；不要套用旧版 LMDeploy 0.11.x 的 wheel 或跳过依赖检查。详见[扩展模块](../quick_start/extension_modules.md)和[档位说明](../usage/tiers.md)。

??? question "Windows 上应该原生安装，还是在 WSL2 中部署？"

    ### Windows 上使用 WSL2 部署说明 {#windows-wsl2}

    **默认推荐在原生 Windows 系统中直接安装和部署**，而非通过 WSL2 部署：基础包在原生 Windows 上即可直接调用 NVIDIA、AMD、Intel 等主流 GPU 加速，配合 `mineru[full]` 也可使用 LMDeploy。

    **仅在以下场景建议使用 WSL2**：你拥有**高端 NVIDIA GPU**，并且希望通过 Linux 下的 **vLLM** 部署来获得最佳吞吐量。

    在 WSL2 中部署时，**必须安装 `full` 扩展包**：

    ```bash
    uv pip install -U "mineru[full]>=4.0,<5"
    ```

    原因是 WSL2 环境无法正常调用 Vulkan，而基础包在 Linux 下依赖 Vulkan 路径做 GPU 加速；**不安装 `full` 包将无法正常使用 GPU 加速**。更多说明见[扩展模块](../quick_start/extension_modules.md)和 [Docker 部署](../quick_start/docker_deployment.md)。

??? question "升级后旧命令、API 或配置不再工作怎么办？"

    4.x WebUI 使用 `mineru-kit webui` / `mineru-webui`，解析 API 使用 `/v1/*`，配置使用 `config.yaml`。旧 `/file_parse`、`/tasks` 和 `model.stack` 不能直接沿用，见 [3.x 迁移指南](../reference/migration_4.md)。4.1 将独立 uploads/jobs 替换为 Tasks，见 [4.1 迁移说明](../reference/migration_4_1.md)和独立 [file-parse 接口](../usage/file_parse.md)。

还有问题时，可查阅 [DeepWiki](https://deepwiki.com/opendatalab/MinerU)，或通过 [Discord](https://discord.gg/Tdedn9GTXq) 和 [WeChat](https://mineru.net/community-portal/?aliasId=3c430f94) 与社区交流。
