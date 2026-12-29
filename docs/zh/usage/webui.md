# 在 WebUI 中解析和核对文档

使用[在线演示](../demo/index.md)（支持 ModelScope 与 Hugging Face），或安装 WebUI 扩展后在终端启动本地界面。

```bash
uv pip install -U "mineru[webui]>=4.0,<5"
mineru-kit webui
```

在浏览器打开终端打印的地址。

??? note "进阶：连接外部服务与并发控制"
    本地 WebUI 默认启动一个 Router 和一个解析 worker。已有 V1 服务时，使用 `mineru-kit webui --api-url http://127.0.0.1:8000`，文件会提交到指定服务。

    托管启动时，WebUI 和解析 worker 的转换并发默认都是 1。例如 `mineru-kit webui --concurrency 4` 会把两者都设为 4。
    连接已有服务时默认由服务端排队，`--api-url … --concurrency 2` 只限制这份 WebUI。
    也可以用正整数环境变量 `MINERU_WEBUI_CONCURRENCY` 设置网页与 Gradio API 共享的转换上限。命令行参数优先，`--api-server-concurrency` 是 `--concurrency` 的别名。

## 上传和选页 {#upload}

1. 在上传区选择或拖放[支持的文件](tiers.md#supported-formats)，也可以**粘贴**剪贴板里的文件或图片。选择 PDF 后即可浏览原文。
2. 为 PDF 或图片选择服务提供的档位。原生办公文档、网页等格式使用 Flash 并解析整份文档。
3. 要解析 PDF 的连续几页，拖动页范围的两个端点。页码从 1 开始，包含首尾页。默认选全部页，部署设置了 `--max-pages` 时，初始选区受该上限约束。翻动预览只改变正在看的页面。
4. 点击**转换**。默认自动判断 PDF 是否需要 OCR。需要忽略文字层并重新识别时，可在转换前打开**强制 OCR**。

<figure class="mineru-figure" markdown>

![WebUI 上传区、解析档位与 PDF 页范围](../../images/webui_upload_zh.png){ loading=lazy width=1440 height=900 }

<figcaption>这份 PDF 共 6 页，选区为第 3–4 页，右侧正在预览第 4 页。</figcaption>
</figure>

## 对照原文检查结果 {#source-tracing}

上传 iWork 单文件或 LaTeX 源文件后，可先在左侧查看原文，再点击**转换**对照右侧的解析结果。

- **Pages** 在运行 WebUI 的 Mac 上通过系统“快速查看”生成可翻页、缩放的全文预览。分页、表格和图片可能与原文有差异。其他平台或生成失败时显示内嵌首页。即使没有首页图，也可以直接转换原文件。
- **Numbers** 支持切换工作表。同一工作表的多个表格可能分开展示。
- **Keynote** 在运行 WebUI 的 Mac 上优先通过系统“快速查看”生成 PDF，可翻页和缩放。其他平台或预览失败时直接打开浏览器幻灯片阅读器，可能显示隐藏页。转换始终读取原始 `.key` 文件并跳过隐藏页。
- **LaTeX** 显示 `.tex` 或 `.latex` 源码，长行自动换行。较大的文件会关闭语法高亮和行号。预览不会编译源码或加载引用文件。

分享前请检查 Keynote 演讲者备注和 Word 批注（含作者及已解决的批注）。

可直接预览 DOC/DOCX、PPT/PPTX、XLS/XLSX、[现代 WPS Office](tiers.md#native-document-inputs)（WPS/ET/DPS）、ODT、ODS、ODP 和 RTF 原文。预览表格时可切换工作表。Office 阅读器、Markdown 公式、代码高亮和流程图资源随 WebUI 安装，无需访问外部 CDN。复杂排版和旧版 Office 符号可能与原文有差异。超大工作表可能超出浏览器预览限制，仍可提交解析。

在 **Markdown** 标签中查看排版结果，用**目录**跳到对应标题。对于 PDF 或图片，点击左侧原文区域会高亮右侧结果；点击右侧有来源位置的段落、标题、公式或图表，会定位到左侧原文。跨页合并的段落或表格可以通过**来源页**切换关联页面。

标框叠加在原文预览上。只解析部分页面时，预览仍使用原始页码，可继续翻阅整份 PDF。

<figure class="mineru-figure" markdown>

![原文 PDF 与 Markdown 结果中同时高亮的公式（4）](../../images/webui_showcase_zh.png){ loading=lazy width=1440 height=900 }

<figcaption>点击原文区域可查看对应的解析结果，也可从段落返回来源位置。</figcaption>
</figure>

## 下载结果 {#downloads}

在结果栏打开**下载**并选择格式。菜单还提供 DOCX、LaTeX、EPUB 和 PDF。LaTeX 压缩包含有 `.tex` 文件及图片，PDF 从解析结果渲染，可用于分享。

!!! tip "按用途选择下载格式"
    - **离线阅读或处理图片**：Markdown 和 JSON 分别下载为 ZIP，各包含正文和 `images/` 素材。JSON 标签和下载使用 Structured Content。
    - **继续渲染**：通过 Tasks 的 `default` 包或 `mineru-kit parse --format middle_json` 获取 Middle JSON。
    - **单文件 HTML**：图片引用依赖运行中的 WebUI 服务。需要离线携带图片时选择 Markdown ZIP。

[各入口的输出格式](../reference/output_files.md)
