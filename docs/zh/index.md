---
title: MinerU
hide:
  - navigation
  - toc
---

<section class="mineru-hero" markdown>

<span class="mineru-hero__pill">MinerU 4.x · 开源全能文档解析引擎</span>

![MinerU](../images/MinerU-logo-light.png#only-light){ .mineru-hero__logo width=1056 height=306 }
![MinerU](../images/MinerU-logo-dark.png#only-dark){ .mineru-hero__logo width=1056 height=306 }

# 将复杂的 PDF/OFD、图片与办公文档精准转化为 AI-Ready Markdown 与结构化数据 { #mineru .mineru-hero__title }

<p class="mineru-hero__subtitle">支持浏览器原文双向对照核对、本地批量解析、Python SDK / HTTP 服务集成，以及面向 Agent 的文档库检索与精准续读。</p>

<div class="mineru-hero__formats">
  <span class="mineru-hero__formats-label">支持格式</span>
  <span class="mineru-format-chip mineru-format-chip--primary">PDF/OFD</span>
  <span class="mineru-format-chip mineru-format-chip--primary">图片</span>
  <span class="mineru-format-chip">Word (DOC/DOCX)</span>
  <span class="mineru-format-chip">PowerPoint (PPT/PPTX)</span>
  <span class="mineru-format-chip">Excel (XLS/XLSX)</span>
  <span class="mineru-format-chip">WPS Office (WPS/ET/DPS)</span>
  <span class="mineru-format-chip">OpenDocument (ODT/ODS/ODP)</span>
  <span class="mineru-format-chip">Apple iWork</span>
  <span class="mineru-format-chip">RTF</span>
  <span class="mineru-format-chip">CSV / TSV</span>
  <span class="mineru-format-chip">LaTeX</span>
  <span class="mineru-format-chip">EPUB</span>
  <span class="mineru-format-chip">网页文档</span>
</div>

<p class="mineru-hero__actions" markdown>
[:material-rocket-launch: 快速开始](quick_start/index.md){ .md-button .md-button--primary }
[:material-play-circle-outline: 在线体验](demo/index.md){ .md-button }
[:material-web: MinerU 官网](https://mineru.net/){ .md-button target="_blank" rel="noopener" }
</p>

<p class="mineru-hero__badges" markdown>
[![GitHub Stars](https://img.shields.io/github/stars/opendatalab/MinerU?style=flat-square&logo=github&color=38bdf8)](https://github.com/opendatalab/MinerU)
[![PyPI 版本](https://img.shields.io/pypi/v/mineru?style=flat-square&color=2563eb)](https://pypi.org/project/mineru/)
[![Python 版本](https://img.shields.io/pypi/pyversions/mineru?style=flat-square&color=0f766e)](https://pypi.org/project/mineru/)
[![许可证](https://img.shields.io/badge/license-MinerU_Open_Source-475569?style=flat-square)](https://github.com/opendatalab/MinerU/blob/master/LICENSE.md)
[![MinerU2.5 Pro 论文](https://img.shields.io/badge/arXiv-MinerU2.5_Pro-b31b1b?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2604.04771)
[![Colab 示例](https://img.shields.io/badge/Colab-Try_Now-f9ab00?style=flat-square&logo=googlecolab)](https://colab.research.google.com/gist/myhloli/a3cb16570ab3cfeadf9d8f0ac91b4fca/mineru_demo.ipynb)
</p>

</section>

<figure class="mineru-showcase" markdown>

![MinerU 提取 PDF 中的插图和公式，拼接跨栏与跨页正文并合并跨页表格](../images/mineru-paper-zh.svg){ width=1360 height=660 loading=lazy }

<figcaption class="mineru-showcase__caption" markdown>你可以[在线体验](demo/index.md)或[在本地部署并使用](quick_start/index.md) MinerU。</figcaption>
</figure>

## 开始使用 {#_2}

<div class="grid cards mineru-pairs" markdown>

-   :material-file-eye-outline:{ .lg .middle } **在线试一份文档**

    上传一份 PDF，对照原页核对识别结果，再下载所需格式。

    :octicons-arrow-right-24: [在线演示](demo/index.md) · [WebUI 指南](usage/webui.md)

-   :material-console:{ .lg .middle } **本机把文件转成 Markdown**

    安装基础包，在终端转换第一份文件并打开生成的 `.md`。

    :octicons-arrow-right-24: [快速入门](quick_start/index.md)

-   :material-code-braces:{ .lg .middle } **在应用中集成解析服务**

    在 Python 进程内解析，或向独立服务发送文件。

    :octicons-arrow-right-24: [Python SDK](usage/sdk_api.md) · [第一次 HTTP 请求](usage/http_api.md)

-   :material-bookshelf:{ .lg .middle } **文档库与 Agent 精准阅读**

    保存解析结果，搜索相关段落，再按定位符继续阅读。

    :octicons-arrow-right-24: [文档库与 Agent 阅读](usage/quick_usage.md)

</div>

## 核心能力与产品概览 {#_1}

<div class="grid cards mineru-pairs" markdown>

-   :material-layers-outline:{ .lg .middle } **四档解析引擎**

    PDF 与图片可选 Flash、Basic、Standard 或 Advanced，按版面复杂度、速度与设备选档。

    :octicons-arrow-right-24: [比较档位](usage/tiers.md)

-   :material-file-multiple-outline:{ .lg .middle } **多格式原生解析**

    通过 DocVortex 在本地直接解析 Microsoft Office、WPS Office、OpenDocument、Apple iWork、LaTeX、EPUB 和网页文档等，无需先转为 PDF。

    :octicons-arrow-right-24: [查看支持的格式](usage/tiers.md#supported-formats) · [用 Flash 转换文件](quick_start/index.md)

-   :material-file-export-outline:{ .lg .middle } **结构化与多格式导出**

    获取 Markdown、Structured Content 或 Middle JSON。HTML、DOCX、LaTeX、EPUB 和 PDF 等导出选项随入口而异。

    :octicons-arrow-right-24: [查看各入口的输出格式](reference/output_files.md)

-   :material-server-network:{ .lg .middle } **按硬件部署**

    按设备选用 CPU、CUDA、Apple Silicon MPS 或 WebGPU。可通过 Docker 部署服务，或用 Router 调度多 GPU。

    :octicons-arrow-right-24: [部署与运维](deployment/index.md)

</div>

## 版本、论文与社区资源 {#_3}

<div class="grid cards mineru-resources" markdown>

-   :material-source-branch:{ .lg .middle } **版本与迁移**

    [更新日志](reference/changelog.md)记录功能与兼容性变化。升级时请选择与当前版本对应的指南。

    :octicons-arrow-right-24: [3.x → 4.0](reference/migration_4.md) · [4.0.x → 4.1](reference/migration_4_1.md){#mineru-41}

-   :material-text-box-search-outline:{ .lg .middle } **技术报告**

    按发表顺序了解解析方法的演进。[MinerU](https://arxiv.org/abs/2409.18839) · [MinerU2.5](https://arxiv.org/abs/2509.22186) · [MinerU2.5 Pro](https://arxiv.org/abs/2604.04771)

    :octicons-arrow-right-24: [运行 Colab 示例](https://colab.research.google.com/gist/myhloli/a3cb16570ab3cfeadf9d8f0ac91b4fca/mineru_demo.ipynb)

-   :material-account-group-outline:{ .lg .middle } **开源社区**

    MinerU 源自 InternLM 与 OpenDataLab。欢迎在 [GitHub](https://github.com/opendatalab/MinerU) 交流，也可以到[官网](https://mineru.net/)体验。

    :octicons-arrow-right-24: [Discord](https://discord.gg/Tdedn9GTXq) · [微信社区](https://mineru.net/community-portal/?aliasId=3c430f94) · [许可证](https://github.com/opendatalab/MinerU/blob/master/LICENSE.md)

</div>
