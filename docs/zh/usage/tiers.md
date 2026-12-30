# 档位与运行环境

档位表达解析质量和成本；小模型后端与 VLM 引擎是独立配置，不是档位名称。

升级到 4.5 时，请按[模型下载与配置](model_source.md#offline-models)准备所选后端的小模型包。从 4.0.x 迁移的用户另请参阅 [4.1 迁移说明](../reference/migration_4_1.md)。

| 档位 | 主要用途 | 本地执行 |
| --- | --- | --- |
| `flash` | 快速预览、索引、原生文档解析 | 原生 PDF 文本 / 文档解析；扫描 PDF 与图片使用 Flash OCR |
| `basic` | 基础 OCR、公式和表格解析 | ONNX 或 Torch 小模型，不需要本地 VLM |
| `standard` | 复杂版面与高质量解析 | 小模型 + VLM |
| `advanced` | 更高质量需求 | 与 Standard 共用模型与运行环境，投入更多推理计算 |

Flash TXT 读取 DocVortex 提供的逐页版面伪置信度。MinerU 在分数小于 1 且严格小于 `flash.layout_confidence_threshold` 时调用 PP-DocLayoutV4。默认阈值为 `0.90`，可通过解析进程的 `MINERU_FLASH_LAYOUT_CONFIDENCE_THRESHOLD` 覆盖，取值范围为 0–1。命中页采用 PP 的区域、类型和阅读顺序，再回填 PDF 原生内容。推理失败的页保留原生结果。整份文档无命中页，或安装的 DocVortex 未提供分数时，均使用原生版面。

## 支持的输入格式 {#supported-formats}

PDF 和图片可选四档，只有 PDF 支持指定页范围。OFD 和其他原生文档固定使用本地 Flash 解析整份文档，在本地 Python SDK 中请显式传入 `tier="flash"`。文档库可直接索引和读取纯文本，无需解析。

| 文档类型 | 文件扩展名 |
| --- | --- |
| PDF/OFD | `.pdf`、`.ofd` |
| 图片 | `.jpg`、`.jpeg`、`.png`、`.webp`、`.gif`、`.bmp`、`.tif`、`.tiff`、`.jp2` |
| Word 与富文本 | `.doc`、`.docx`、`.rtf` |
| 演示文稿 | `.ppt`、`.pptx` |
| 电子表格 | `.xls`、`.xlsx`、`.csv`、`.tsv` |
| [WPS Office](#native-document-inputs) | `.wps`、`.et`、`.dps` |
| OpenDocument | `.odt`、`.ods`、`.odp` |
| [Apple iWork](#native-document-inputs) | `.pages`、`.numbers`、`.key` |
| [LaTeX 源文件](#native-document-inputs) | `.tex`、`.latex` |
| 电子书 | `.epub` |
| 网页文档 | `.html`、`.htm`、`.shtml`、`.mhtml`、`.mht` |

网页文档包括 HTML 网页和 MHTML 网页归档。用以下命令解析保存的网页归档。

```bash
mineru-kit parse saved-page.mhtml -o saved-page.md --tier flash
```

## 原生文档的输入范围 {#native-document-inputs}

- **WPS Office** 支持现代 WPS 文字（`.wps`）、表格（`.et`）和演示（`.dps`）文件。可直接运行 `mineru-kit parse 预算.et -o 预算.md --tier flash`，无需另存为 Excel 文件。文件须未加密且与 Microsoft Office 兼容。早期私有格式不受支持，部分 WPS 专有对象可能省略或仅保留预览图。Flash 按内容选择解析器，`extensions.source_file_suffix` 保留原始后缀，`metadata.file_suffix` 分别为 `doc/docx`、`xls/xlsx`、`ppt/pptx`。
- **Apple iWork** 支持未加密的现代单文件文档（`.pages`、`.numbers`、`.key`）。目录包请先在 iWork 中另存为单文件。Pages 按逻辑内容分页，Numbers 按可见工作表分页并读取已保存的值，Keynote 跳过隐藏幻灯片并保留演讲者备注。
- **LaTeX** 支持不超过 8 MiB 的 UTF-8 单文件源码（`.tex`、`.latex`），每份文件生成一个逻辑页。Flash 读取章节、公式和简单表格，展开支持的数学宏，不运行 TeX 或加载外部文件。无法可靠转换的公式或复杂结构会保留源码。JSON 只保存转换结果，导出 LaTeX 时直接使用当前公式，不还原已移除的标签或改写前的公式环境。
- **Word 批注** 在 DOC/DOCX 正文中显示为 `[C1]` 等上标链接，点击可查看本页末尾的批注和回复。有锚点的段落和标题支持回跳。导出的 DOCX 将批注保留为链接脚注，无法作为 Word 批注继续编辑。

**分享前请检查演讲者备注和批注。** 导出结果默认包含批注正文、作者姓名和已解决的批注。文档库沿用历史缓存。用 `mineru parse report.docx --force` 更新 Word 批注和搜索索引。已有 TeX 索引在下次成功解析时更新。

## 默认选择

- `mineru-kit parse` 和本地 Python `parse()` 的 PDF 默认档位为 Standard。
- 文档库发现服务能力后，PDF/图片默认优先 Standard，其次 Basic；不可用时报 `quality_tier_unavailable`，不会静默降为 Flash 或上传到官网。
- Tasks 与 Gradio 默认按 Standard → Basic → Flash → Advanced 选档，仅开放 Advanced 时自动选择它；Advanced 与 Standard 共用模型，不单独下载一套 Advanced 权重。服务需开放 Advanced 才能接受相应 PDF/图片请求。
- 文档库 `read` 读取已有缓存，不发起新解析；未指定档位时优先已有的 Advanced、Standard、Basic 结果。

API 启动 `--tier` 表示开放上限，包含自身和较低档位；`--tier standard` 不开放 Advanced。省略或 `--tier auto` 按实际后端和硬件推荐，ONNX 路径可能在启动时执行设备校准。HTTP 请求省略 tier 时按 Standard → Basic → Flash → Advanced 选择；原生文档固定 Flash，不受 PDF/图片开放档位限制。完整规则见 [Tasks](tasks.md)。

## 后端与引擎

| 环境 | 自动选择的小模型 | 自动选择的 VLM |
| --- | --- | --- |
| Apple Silicon / MPS | Torch / MPS | llama.cpp / Metal |
| Windows x64，基础包 | ONNX / GPU（DirectML、WebGPU）或 CPU（没有可用 Torch 加速环境时） | llama.cpp |
| Linux x86_64 或 aarch64，基础包 | ONNX / WebGPU 或 CPU（没有可用 Torch 加速环境时） | llama.cpp |
| Linux，有加速器并安装 `full` | Torch | vLLM；否则尝试已安装的 LMDeploy |
| Windows，有加速器并安装 `full` | Torch | LMDeploy |
| CPU 环境 | ONNX / CPU | llama.cpp |

自动选择依据已安装依赖和可用设备；显式指定的后端缺依赖时会报错，不会静默改用另一种。ONNX 设备由 `model.onnx_device=auto|cpu|gpu` 控制。环境变量 `MINERU_MODEL_ONNX_DEVICE` 高于文件配置，且不会将覆盖值写回文件。

在 Linux 和 Windows 上，当小模型使用 ONNX 时，llama.cpp 默认沿用 ONNX 选择的 CPU 或 GPU 模式，具体显卡由 llama.cpp 原生运行时选择。显式指定的 llama.cpp 设备设置优先。

MinerU 4.5 基础包在 Windows x64 上安装 `onnxruntime-windowsml`，其他平台安装 `onnxruntime`。各平台均安装 `onnxruntime-ep-webgpu` 插件。Windows 仍通过 DirectML 选卡，Linux 通过 Vulkan 运行 WebGPU。

ONNX 自动选型优先使用已确认兼容的独显。集显或类型未知的设备按需校准，收益不足或运行不可靠时使用 CPU。Linux 上的旧款 Intel GPU（Xe-LP 及更早架构）和架构未知的 Intel GPU 即使显式指定 `gpu` 也使用 CPU。因 GPU 不可用或初始化失败而回退到 CPU 时，MinerU 会记录原因。

有效自动选择可保存到配置；重新测速需将 `model.onnx_device` 改回 auto 并重启。设备变化后旧校准证据不再视为当前性能证据，显式或已保存的 cpu 不会因为后来接入独显而自动改写。首次校准可能下载识别模型；`hardware info` 不触发此过程。

Windows 上的 Intel DirectML 首次自动校准遇到异常慢的会话初始化时，MinerU 会检查当前进程实际使用的着色器缓存。若确认缓存异常且至少有 100 MiB，MinerU 会将它备份为同目录下的 `<原文件名>.mineru.bak` 并重试一次。两轮共用 15 秒。共用缓存的程序下次运行时可能需要重新编译着色器。

Torch 和 ONNX 都按所选设备加载**正文检测模型**，CPU 使用 PP-OCRv6 Tiny Det，GPU 使用 Small Det。表格文本检测始终使用 Small Det，印章检测使用专用的 PP-OCRv4 模型。

ONNX 选中 GPU 后，Windows 上的版面分析和文字识别使用 DirectML。正文、表格和印章检测优先使用同一张显卡上的 WebGPU，初始化失败时依次尝试 DirectML 和 CPU。Linux 上这些模型使用 WebGPU。

Torch 和 ONNX 默认使用 PP-FormulaNet Plus-M Lite 进行**公式识别（MFR）**。ONNX 每批最多处理 8 张公式图。选中 GPU 后，即使不足 8 张也使用 GPU 编码。NVIDIA 使用同一张 GPU 解码，Intel 和 AMD 使用 CPU 解码。

**表格结构模型**始终通过 ONNX Runtime 运行。无论小模型使用 Torch 还是 ONNX，只要当前运行时提供可加载的 CUDA EP，UNet、LynxTSR 切分模型和合并头就优先使用 CUDA，并关闭这三个会话的 TF32。无需安装 Torch。设置 `MINERU_TABLE_DEVICE=cpu` 可跳过表格 CUDA，ONNX 栈也遵循 `model.onnx_device=cpu`。

未使用 CUDA 时，合并头在 CPU 上运行。UNet 和 LynxTSR 切分模型的设备取决于小模型后端。

- ONNX 沿用已选的 DirectML、WebGPU 或 CPU。
- 在 Apple Silicon 上用 Torch MPS 做表内 OCR 时，`MINERU_TABLE_DEVICE=auto` 优先使用 WebGPU，不可用时回退到 CPU。其他 Torch 配置使用 CPU。

网格解码始终在 CPU 上完成。各模型的设备选择和回退条件见 [ONNX 模型预设](../../next/onnx-device.md#model-presets)。

Intel XPU 不会自动选择 LMDeploy。Linux 上安装了支持 XPU 的 vLLM 时优先使用 vLLM，否则回退 llama.cpp；Windows 上使用 llama.cpp。

```yaml
model:
  small_backend: auto
  onnx_device: auto
  vlm:
    engine: auto
```

`small_backend` 可选 `auto/onnx/torch`；`engine` 可选 `auto/llama-cpp/vllm/lmdeploy/mlx`。macOS 默认使用 llama.cpp。

```bash
mineru-kit hardware detect --json
mineru-kit hardware info --json
```

detect 与 API 自动启动共用推荐逻辑，可能执行适用的 ONNX 校准；info 只读采集硬件、已安装运行时、有效配置和校准记录，不测速、不下载权重、不写配置。

API/WebUI 的自动 tier 采用小模型后端的设备结论：GPU 开放全部四档；CPU 可用逻辑核至少 12 时开放到 Standard，4–11 核开放到 Basic，不足 4 核只开放 Flash。自动推荐不增加独立显存检查；Windows/Linux 的 ONNX 自动选型仅在独显总显存四舍五入后至少为 6 GB 时直接选择 GPU，不足或读取失败直接选择 CPU。同型号多卡取最小容量，GB 按 `1024³` 字节换算；已配置的 `cpu/gpu` 和 Torch 选型保持原有行为。开放 Standard 时默认请求 Standard，CPU 不自动开放 Advanced。显式启动上限跳过自动推荐。

## 资源与平台边界

原生文本解析不需要推理模型。Basic 可在 CPU 运行；Standard / Advanced 的速度和内存占用取决于 VLM 引擎、输入规模和并发。高吞吐本地部署建议至少 16 GB 系统内存；NVIDIA 部署还需要所选引擎支持的显卡、驱动和足够可用显存，8 GB 仅作为规划起点，不是所有任务的保证。

Basic 在 OCR 和原生文本（TXT）模式下均将 PDF 页面分组处理，每组称为一个窗口。在 Windows 或 Linux 上选中 NVIDIA 或 AMD GPU，或在 macOS 上选中 Torch MPS 时，默认允许同时处理两个窗口。内存不足时逐窗处理，MPS 双窗口还要求至少 16 GiB 统一内存。CPU 不启用双窗口。设置 `MINERU_MAX_CONCURRENT_WINDOWS=1` 可关闭双窗口，详见[命令行工具](cli_tools.md)。

Apple Silicon 建议使用至少 16 GB 统一内存并直接在 macOS 安装。Windows 和 Linux 上的 ONNX 后端支持兼容的 Intel、AMD、NVIDIA GPU。国产卡的旧适配教程仍以 [MinerU <4](compatibility.md) 为适用范围。

安装组合见[扩展模块](../quick_start/extension_modules.md)，下载与配置见[模型源](model_source.md)。
