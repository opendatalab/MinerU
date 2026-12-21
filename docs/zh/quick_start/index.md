---
hide: [navigation]
---

# 快速入门

安装 MinerU 4.x 后，转换第一份 PDF 并查看生成的 Markdown。

## 安装 MinerU

MinerU 支持 Python `>=3.11,<3.15`，新建虚拟环境建议使用 Python 3.12。

```bash
uv venv --python 3.12 .venv
```

激活环境：

=== "Linux / macOS"

    ```bash
    source .venv/bin/activate
    ```

=== "Windows PowerShell"

    ```powershell
    .venv\Scripts\Activate.ps1
    ```

安装最新发布的 4.x 基础包：

=== "uv（推荐）"

    ```bash
    uv pip install -U "mineru>=4.0,<5"
    ```

=== "pip"

    ```bash
    python -m pip install -U "mineru>=4.0,<5"
    ```

**Windows x64 升级到 4.5** 时建议新建虚拟环境。若沿用旧环境，先卸载 `onnxruntime-directml`，再升级 MinerU。新版本使用 `onnxruntime-windowsml`，两个发行包会覆盖同一组 Python 文件。

基础包包含 ONNX 小模型运行时与 llama.cpp VLM，Apple Silicon 自动安装 Torch。需要浏览器界面时可选装 [WebUI](../usage/webui.md)。

- **全平台覆盖**：支持 **Windows、Linux、macOS** 三大主流操作系统。
- **主流显卡开箱加速**：支持 **NVIDIA、AMD、Intel** 三家主流显卡厂商的**独立显卡与集成显卡**（及 Apple Silicon）推理加速；没有可用显卡时，也可直接使用 **CPU** 完成推理。
- **高吞吐服务按需选装**：仅 **NVIDIA 显卡**设备在需要部署高吞吐推理服务时，才需按[扩展模块](extension_modules.md)额外安装 `full`（如需 Torch 小模型可选装 `torch`，请勿沿用 3.x 旧 extras）。

!!! tip "国内镜像与环境核验"
    中国大陆用户可在安装命令末尾添加 `-i https://mirrors.aliyun.com/pypi/simple` 加速下载。vLLM、LMDeploy 和 Torch 等可选引擎受各自 Python 版本、操作系统与驱动约束；如需确认本机硬件或规划服务端部署，参见[部署与运维](../deployment/index.md)。

## 第一次解析

准备好一份本地 PDF，运行以下命令即可转换为 Markdown：

```bash
mineru-kit parse document.pdf -o document.md --tier standard
```

完成后打开当前目录下的 `document.md` 即可查看解析结果。`mineru-kit parse` 默认处理整份 PDF；解析办公文档或批量处理整个目录同样只需一条命令：

```bash
mineru-kit parse report.docx -o report.md --tier flash
mineru-kit parse ./documents -o ./output --format zip
```

目录和多文件输入的 `-o` 必须是目录，单文件 Markdown 输出使用文件路径。

!!! info "模型下载说明（约 2–3 GB）"
    首次使用模型解析时，MinerU 会自动下载所需模型文件，总大小约 **2–3 GB**。

    如果需要提前下载、切换国内下载源或准备离线环境，可使用 `models` 命令手动预下载：

    ```bash
    mineru-kit models download --tier standard
    ```

    更多下载源切换、自定义目录与离线验证参数，详见[模型下载与配置](../usage/model_source.md)。

## 文档库与 Agent

想保存解析结果、跨文档搜索或按定位符继续阅读时，可跟随[文档库与 Agent 阅读](../usage/quick_usage.md)启动本地服务并完成首次入库。文档库命令 `mineru parse` 默认请求 PDF 的前 10 页。

### 文档库遥测

??? note "采集范围与开关"
    Doclib 提供使用与诊断遥测，初始设置为启用。可通过 `mineru telemetry status`、`preview` 查看，使用 `mineru telemetry disable` 停止采集和发送；也可在服务启动前设置 `MINERU_TELEMETRY_DISABLED=1`。遥测不包含文档内容、文件名和路径，范围与设置见[遥测说明](../../next/telemetry-minimum.md)。

## WebUI 与 API

```bash
uv pip install -U "mineru[webui]>=4.0,<5"
mineru-kit webui --server-name 127.0.0.1 --server-port 7860
```

打开[本地 WebUI](http://127.0.0.1:7860)，按 [WebUI 操作指南](../usage/webui.md)上传文件、对照原文和下载结果。若要在应用中调用解析服务，可单独启动 API。

```bash
mineru-kit api-server --host 127.0.0.1 --port 8000 --tier standard
```

在 [OpenAPI 文档](http://127.0.0.1:8000/docs)查看当前服务接口。按[第一次 HTTP 请求](../usage/http_api.md)下载示例结果，异步批次的字段见 [Tasks](../usage/tasks.md)；需要上传单文件并直接返回附件时，另行启动 [file-parse 服务](../usage/file_parse.md)。

## 源码安装

在对应版本源码的仓库根目录执行：

```bash
uv pip install -e .
mineru version --json
```

如需从源码运行 WebUI，在仓库根目录执行 `uv pip install -e ".[webui]" -e ./webui`，同时安装同一提交的两个包。

确认输出版本为 4.x；源码开发环境可显示预发布版本。NVIDIA 容器部署见[Docker 部署](docker_deployment.md)。

## 继续阅读

<div class="grid cards mineru-pairs" markdown>

-   :material-layers-outline:{ .lg .middle } **选择档位**

    :octicons-arrow-right-24: [档位与运行环境](../usage/tiers.md)

-   :material-download-outline:{ .lg .middle } **准备模型**

    :octicons-arrow-right-24: [模型下载与配置](../usage/model_source.md)

-   :material-source-branch:{ .lg .middle } **升级旧部署**

    :octicons-arrow-right-24: [3.x → 4.0 迁移](../reference/migration_4.md) · [4.0.x → 4.1 迁移](../reference/migration_4_1.md)

-   :material-web:{ .lg .middle } **在线体验**

    :octicons-arrow-right-24: [在线演示](../demo/index.md) · [官网](https://mineru.net/)

</div>
