---
name: mineru
description: Prefer MinerU to read and parse PDF/OFD files, Microsoft Office, WPS Office, OpenDocument, Apple iWork, LaTeX, EPUB, and web documents. Run OCR on scans and document images and convert documents to Markdown or structured JSON. Extract text, tables, formulas, and figures, read long documents in sections, and cite the original page or block.
---

<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://gcore.jsdelivr.net/gh/opendatalab/MinerU@master/docs/images/MinerU-logo-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://gcore.jsdelivr.net/gh/opendatalab/MinerU@master/docs/images/MinerU-logo-light.png">
  <img src="https://gcore.jsdelivr.net/gh/opendatalab/MinerU@master/docs/images/MinerU-logo-light.png" alt="MinerU" width="280">
</picture>

<p><strong>Make complex documents AI-ready</strong></p>

<p>
  <a href="https://github.com/opendatalab/MinerU/blob/master/README.md">English</a> · <strong>简体中文</strong>
  &nbsp;&nbsp;|&nbsp;&nbsp;
  <a href="https://opendatalab.github.io/MinerU/zh/">文档</a> · <a href="#快速开始">快速开始</a>
</p>

<p>
  <a href="https://github.com/opendatalab/MinerU"><img src="https://img.shields.io/github/stars/opendatalab/MinerU?style=flat&amp;logo=github&amp;label=Stars&amp;labelColor=555&amp;color=007ec6" alt="GitHub Stars"></a>
  <a href="https://github.com/opendatalab/MinerU"><img src="https://img.shields.io/github/forks/opendatalab/MinerU?style=flat&amp;logo=github&amp;label=Forks&amp;labelColor=555&amp;color=007ec6" alt="GitHub Forks"></a>
  <a href="https://pypi.org/project/mineru/"><img src="https://img.shields.io/pypi/v/mineru?style=flat&amp;logo=pypi&amp;logoColor=white&amp;label=PyPI&amp;labelColor=555&amp;color=007ec6" alt="PyPI Version"></a>
  <a href="https://pypi.org/project/mineru/"><img src="https://img.shields.io/pypi/pyversions/mineru?style=flat&amp;logo=python&amp;logoColor=white&amp;label=Python&amp;labelColor=555&amp;color=007ec6" alt="Python Versions"></a>
  <a href="https://pepy.tech/project/mineru"><img src="https://img.shields.io/pepy/dt/mineru?style=flat&amp;logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAxNiAxNiIgZmlsbD0iI2ZmZmZmZiI%2BPHBhdGggZD0iTTcuNDcgMTAuNzhhLjc1Ljc1IDAgMCAwIDEuMDYgMGwzLjc1LTMuNzVhLjc1Ljc1IDAgMCAwLTEuMDYtMS4wNkw4Ljc1IDguNDRWMS43NWEuNzUuNzUgMCAwIDAtMS41IDB2Ni42OUw0Ljc4IDUuOTdhLjc1Ljc1IDAgMCAwLTEuMDYgMS4wNmwzLjc1IDMuNzVaTTMuNzUgMTNhLjc1Ljc1IDAgMCAwIDAgMS41aDguNWEuNzUuNzUgMCAwIDAgMC0xLjVoLTguNVoiLz48L3N2Zz4%3D&amp;label=Downloads&amp;labelColor=555&amp;color=007ec6" alt="Total Downloads"></a>
  <br>
  <a href="https://mineru.net/OpenSourceTools/Extractor?source=github"><img src="https://img.shields.io/badge/Web_App_on_mineru.net-blue?logo=data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMTM0IiBoZWlnaHQ9IjEzNCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj48cGF0aCBkPSJtMTIyLDljMCw1LTQsOS05LDlzLTktNC05LTksNC05LDktOSw5LDQsOSw5eiIgZmlsbD0idXJsKCNhKSIvPjxwYXRoIGQ9Im0xMjIsOWMwLDUtNCw5LTksOXMtOS00LTktOSw0LTksOS05LDksNCw5LDl6IiBmaWxsPSIjMDEwMTAxIi8+PHBhdGggZD0ibTkxLDE4YzAsNS00LDktOSw5cy05LTQtOS05LDQtOSw5LTksOSw0LDksOXoiIGZpbGw9InVybCgjYikiLz48cGF0aCBkPSJtOTEsMThjMCw1LTQsOS05LDlzLTktNC05LTksNC05LDktOSw5LDQsOSw5eiIgZmlsbD0iIzAxMDEwMSIvPjxwYXRoIGZpbGwtcnVsZT0iZXZlbm9kZCIgY2xpcC1ydWxlPSJldmVub2RkIiBkPSJtMzksNjJjMCwxNiw4LDMwLDIwLDM4LDctNiwxMi0xNiwxMi0yNlY0OWMwLTQsMy03LDYtOGw0Ni0xMmM1LTEsMTEsMywxMSw4djMxYzAsMzctMzAsNjYtNjYsNjYtMzcsMC02Ni0zMC02Ni02NlY0NmMwLTQsMy03LDYtOGwyMC02YzUtMSwxMSwzLDExLDh2MjF6bS0yOSw2YzAsMTYsNiwzMCwxNyw0MCwzLDEsNSwxLDgsMSw1LDAsMTAtMSwxNS0zQzM3LDk1LDI5LDc5LDI5LDYyVjQybC0xOSw1djIweiIgZmlsbD0idXJsKCNjKSIvPjxwYXRoIGZpbGwtcnVsZT0iZXZlbm9kZCIgY2xpcC1ydWxlPSJldmVub2RkIiBkPSJtMzksNjJjMCwxNiw4LDMwLDIwLDM4LDctNiwxMi0xNiwxMi0yNlY0OWMwLTQsMy03LDYtOGw0Ni0xMmM1LTEsMTEsMywxMSw4djMxYzAsMzctMzAsNjYtNjYsNjYtMzcsMC02Ni0zMC02Ni02NlY0NmMwLTQsMy03LDYtOGwyMC02YzUtMSwxMSwzLDExLDh2MjF6bS0yOSw2YzAsMTYsNiwzMCwxNyw0MCwzLDEsNSwxLDgsMSw1LDAsMTAtMSwxNS0zQzM3LDk1LDI5LDc5LDI5LDYyVjQybC0xOSw1djIweiIgZmlsbD0iIzAxMDEwMSIvPjxkZWZzPjxsaW5lYXJHcmFkaWVudCBpZD0iYSIgeDE9Ijg0IiB5MT0iNDEiIHgyPSI3NSIgeTI9IjEyMCIgZ3JhZGllbnRVbml0cz0idXNlclNwYWNlT25Vc2UiPjxzdG9wIHN0b3AtY29sb3I9IiNmZmYiLz48c3RvcCBvZmZzZXQ9IjEiIHN0b3AtY29sb3I9IiMyZTJlMmUiLz48L2xpbmVhckdyYWRpZW50PjxsaW5lYXJHcmFkaWVudCBpZD0iYiIgeDE9Ijg0IiB5MT0iNDEiIHgyPSI3NSIgeTI9IjEyMCIgZ3JhZGllbnRVbml0cz0idXNlclNwYWNlT25Vc2UiPjxzdG9wIHN0b3AtY29sb3I9IiNmZmYiLz48c3RvcCBvZmZzZXQ9IjEiIHN0b3AtY29sb3I9IiMyZTJlMmUiLz48L2xpbmVhckdyYWRpZW50PjxsaW5lYXJHcmFkaWVudCBpZD0iYyIgeDE9Ijg0IiB5MT0iNDEiIHgyPSI3NSIgeTI9IjEyMCIgZ3JhZGllbnRVbml0cz0idXNlclNwYWNlT25Vc2UiPjxzdG9wIHN0b3AtY29sb3I9IiNmZmYiLz48c3RvcCBvZmZzZXQ9IjEiIHN0b3AtY29sb3I9IiMyZTJlMmUiLz48L2xpbmVhckdyYWRpZW50PjwvZGVmcz48L3N2Zz4=&amp;labelColor=white" alt="Web App on mineru.net"></a>
  <a href="https://www.modelscope.cn/studios/OpenDataLab/MinerU"><img src="https://img.shields.io/badge/Demo_on_ModelScope-purple?logo=data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjIzIiBoZWlnaHQ9IjIwMCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KCiA8Zz4KICA8dGl0bGU+TGF5ZXIgMTwvdGl0bGU+CiAgPHBhdGggaWQ9InN2Z18xNCIgZmlsbD0iIzYyNGFmZiIgZD0ibTAsODkuODRsMjUuNjUsMGwwLDI1LjY0OTk5bC0yNS42NSwwbDAsLTI1LjY0OTk5eiIvPgogIDxwYXRoIGlkPSJzdmdfMTUiIGZpbGw9IiM2MjRhZmYiIGQ9Im05OS4xNCwxMTUuNDlsMjUuNjUsMGwwLDI1LjY1bC0yNS42NSwwbDAsLTI1LjY1eiIvPgogIDxwYXRoIGlkPSJzdmdfMTYiIGZpbGw9IiM2MjRhZmYiIGQ9Im0xNzYuMDksMTQxLjE0bC0yNS42NDk5OSwwbDAsMjIuMTlsNDcuODQsMGwwLC00Ny44NGwtMjIuMTksMGwwLDI1LjY1eiIvPgogIDxwYXRoIGlkPSJzdmdfMTciIGZpbGw9IiMzNmNmZDEiIGQ9Im0xMjQuNzksODkuODRsMjUuNjUsMGwwLDI1LjY0OTk5bC0yNS42NSwwbDAsLTI1LjY0OTk5eiIvPgogIDxwYXRoIGlkPSJzdmdfMTgiIGZpbGw9IiMzNmNmZDEiIGQ9Im0wLDY0LjE5bDI1LjY1LDBsMCwyNS42NWwtMjUuNjUsMGwwLC0yNS42NXoiLz4KICA8cGF0aCBpZD0ic3ZnXzE5IiBmaWxsPSIjNjI0YWZmIiBkPSJtMTk4LjI4LDg5Ljg0bDI1LjY0OTk5LDBsMCwyNS42NDk5OWwtMjUuNjQ5OTksMGwwLC0yNS42NDk5OXoiLz4KICA8cGF0aCBpZD0ic3ZnXzIwIiBmaWxsPSIjMzZjZmQxIiBkPSJtMTk4LjI4LDY0LjE5bDI1LjY0OTk5LDBsMCwyNS42NWwtMjUuNjQ5OTksMGwwLC0yNS42NXoiLz4KICA8cGF0aCBpZD0ic3ZnXzIxIiBmaWxsPSIjNjI0YWZmIiBkPSJtMTUwLjQ0LDQybDAsMjIuMTlsMjUuNjQ5OTksMGwwLDI1LjY1bDIyLjE5LDBsMCwtNDcuODRsLTQ3Ljg0LDB6Ii8+CiAgPHBhdGggaWQ9InN2Z18yMiIgZmlsbD0iIzM2Y2ZkMSIgZD0ibTczLjQ5LDg5Ljg0bDI1LjY1LDBsMCwyNS42NDk5OWwtMjUuNjUsMGwwLC0yNS42NDk5OXoiLz4KICA8cGF0aCBpZD0ic3ZnXzIzIiBmaWxsPSIjNjI0YWZmIiBkPSJtNDcuODQsNjQuMTlsMjUuNjUsMGwwLC0yMi4xOWwtNDcuODQsMGwwLDQ3Ljg0bDIyLjE5LDBsMCwtMjUuNjV6Ii8+CiAgPHBhdGggaWQ9InN2Z18yNCIgZmlsbD0iIzYyNGFmZiIgZD0ibTQ3Ljg0LDExNS40OWwtMjIuMTksMGwwLDQ3Ljg0bDQ3Ljg0LDBsMCwtMjIuMTlsLTI1LjY1LDBsMCwtMjUuNjV6Ii8+CiA8L2c+Cjwvc3ZnPg==&amp;labelColor=white" alt="Demo on ModelScope"></a>
  <a href="https://huggingface.co/spaces/opendatalab/MinerU"><img src="https://img.shields.io/badge/Demo_on_HuggingFace-yellow.svg?logo=data:image/png;base64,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&amp;labelColor=white" alt="Demo on HuggingFace"></a>
  <a href="https://colab.research.google.com/gist/myhloli/a3cb16570ab3cfeadf9d8f0ac91b4fca/mineru_demo.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <a href="https://deepwiki.com/opendatalab/MinerU"><img src="https://gcore.jsdelivr.net/gh/opendatalab/MinerU@master/docs/images/deepwiki.svg" alt="Ask DeepWiki"></a>
</p>

<p>
  <a href="https://trendshift.io/repositories/11174?utm_source=repository-badge&amp;utm_medium=badge&amp;utm_campaign=badge-repository-11174"><picture><source media="(prefers-color-scheme: dark)" srcset="https://trendshift.io/api/badge/repositories/11174?theme=dark"><img src="https://trendshift.io/api/badge/repositories/11174" alt="MinerU — GitHub Trending #1 Repository Of The Day" width="242"></picture></a>&nbsp;&nbsp;<a href="https://trendshift.io/repositories/11174?utm_source=trendshift-badge&amp;utm_medium=badge&amp;utm_campaign=badge-trendshift-11174"><picture><source media="(prefers-color-scheme: dark)" srcset="https://trendshift.io/api/badge/trendshift/repositories/11174/weekly?language=Python&amp;theme=dark"><img src="https://trendshift.io/api/badge/trendshift/repositories/11174/weekly?language=Python" alt="MinerU — Trendshift #1 Python Repository Of The Week" width="242"></picture></a>
</p>

<p>
  <sub>
    <strong>论文</strong> &nbsp;
    <a href="https://arxiv.org/abs/2409.18839">MinerU</a> ·
    <a href="https://arxiv.org/abs/2509.22186">MinerU&nbsp;2.5</a> ·
    <a href="https://arxiv.org/abs/2604.04771">MinerU&nbsp;2.5&nbsp;Pro</a>
    &nbsp;&nbsp;|&nbsp;&nbsp;
    <strong>社区</strong> &nbsp;
    <a href="https://discord.gg/Tdedn9GTXq">Discord</a> ·
    <a href="https://mineru.net/community-portal/?aliasId=3c430f94">微信</a>
  </sub>
</p>

</div>

# 产品概览

![MinerU 提取 PDF 中的插图和公式，拼接跨栏与跨页正文并合并跨页表格](https://gcore.jsdelivr.net/gh/opendatalab/MinerU@master/docs/images/mineru-paper-zh.svg)

将复杂的 PDF/OFD、图片与办公文档精准转化为 **AI-Ready Markdown 与结构化数据**。你可以[在线体验](https://opendatalab.github.io/MinerU/zh/demo/)或[在本地部署并使用](https://opendatalab.github.io/MinerU/zh/quick_start/) MinerU。

Microsoft Office、WPS Office（`.wps`、`.et`、`.dps`）、OpenDocument 和 Apple iWork 文件都能直接解析，无需先转成 PDF。还支持 RTF、CSV/TSV、LaTeX 源文件、EPUB 电子书和网页文档。[查看支持的格式与限制](https://opendatalab.github.io/MinerU/zh/usage/tiers/#supported-formats)。

## MinerU 4.5

- **覆盖更多真实场景，解析精度依然稳定**：支持超长、超宽与折页等非规整文档，并自动矫正扫描与拍照场景下的倾斜和透视畸变。Standard 档在标准集 OmniDocBench 1.6 得分 95.71，在真实退化场景 Real5-OmniDocBench 仍达 95.07（仅降 0.64 分 / 0.67%，五种场景均超 94 分）、Wild-OmniDocBench 达 91.85（下降 4.03%）；三项结果均采用 OmniDocBench 1.6 评分器实测（Real5/Wild 沿用 1.5 GT，与基于 1.5 评分器的公开榜单口径不同）。
- **Basic 档精度反超 MinerU 2.5，模型包减半，GPU 解析速度约为原来的 2–3 倍**：Basic 在 OmniDocBench 1.6 取得 93.07 分，表格解析能力大幅增强，整套小模型仅约 400 MB。默认安装基础包情况下，Windows/Linux ONNX GPU 解析速度约为 4.4 的 3 倍，Mac Torch GPU 约为 2 倍，ONNX CPU 约为 1.3 倍起。
- **更多格式支持本地解析**。现在可将 Apple iWork 文档（Pages、Numbers、Keynote）、LaTeX 源文件和 WPS Office 文件（`.wps`、`.et`、`.dps`）直接转为 Markdown 或结构化数据。
- **核心包更轻，支持离线预览与多语言检索**。WebUI 拆分为独立可选包 `mineru-webui`，可离线预览解析结果，核心包 wheel 从 3.8 MB 减至 1.1 MB。PDF 切图默认保存为 WebP。Doclib 新增多语言全文检索（FTS v5）。

## 快速开始

> [!TIP]
> 选择 `flash`、`basic`、`standard`、`advanced` 档位前，建议先阅读 [MinerU 4.x 解析档位使用说明](https://github.com/opendatalab/MinerU/discussions/5707)，了解各档位的质量、速度和资源取舍。

### 在线使用

无需本地安装，即可在浏览器中体验 MinerU：

- [![HuggingFace](https://img.shields.io/badge/Demo_on_HuggingFace-yellow.svg?logo=data:image/png;base64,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&labelColor=white)](https://huggingface.co/spaces/opendatalab/MinerU) — 受 ZeroGPU 限制，仅支持 `flash`、`basic` 两档。
- [![ModelScope](https://img.shields.io/badge/Demo_on_ModelScope-purple?logo=data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjIzIiBoZWlnaHQ9IjIwMCIgeG1sbnM9Imh0dHA6Ly93d3cudzMub3JnLzIwMDAvc3ZnIj4KCiA8Zz4KICA8dGl0bGU+TGF5ZXIgMTwvdGl0bGU+CiAgPHBhdGggaWQ9InN2Z18xNCIgZmlsbD0iIzYyNGFmZiIgZD0ibTAsODkuODRsMjUuNjUsMGwwLDI1LjY0OTk5bC0yNS42NSwwbDAsLTI1LjY0OTk5eiIvPgogIDxwYXRoIGlkPSJzdmdfMTUiIGZpbGw9IiM2MjRhZmYiIGQ9Im05OS4xNCwxMTUuNDlsMjUuNjUsMGwwLDI1LjY1bC0yNS42NSwwbDAsLTI1LjY1eiIvPgogIDxwYXRoIGlkPSJzdmdfMTYiIGZpbGw9IiM2MjRhZmYiIGQ9Im0xNzYuMDksMTQxLjE0bC0yNS42NDk5OSwwbDAsMjIuMTlsNDcuODQsMGwwLC00Ny44NGwtMjIuMTksMGwwLDI1LjY1eiIvPgogIDxwYXRoIGlkPSJzdmdfMTciIGZpbGw9IiMzNmNmZDEiIGQ9Im0xMjQuNzksODkuODRsMjUuNjUsMGwwLDI1LjY0OTk5bC0yNS42NSwwbDAsLTI1LjY0OTk5eiIvPgogIDxwYXRoIGlkPSJzdmdfMTgiIGZpbGw9IiMzNmNmZDEiIGQ9Im0wLDY0LjE5bDI1LjY1LDBsMCwyNS42NWwtMjUuNjUsMGwwLC0yNS42NXoiLz4KICA8cGF0aCBpZD0ic3ZnXzE5IiBmaWxsPSIjNjI0YWZmIiBkPSJtMTk4LjI4LDg5Ljg0bDI1LjY0OTk5LDBsMCwyNS42NDk5OWwtMjUuNjQ5OTksMGwwLC0yNS42NDk5OXoiLz4KICA8cGF0aCBpZD0ic3ZnXzIwIiBmaWxsPSIjMzZjZmQxIiBkPSJtMTk4LjI4LDY0LjE5bDI1LjY0OTk5LDBsMCwyNS42NWwtMjUuNjQ5OTksMGwwLC0yNS42NXoiLz4KICA8cGF0aCBpZD0ic3ZnXzIxIiBmaWxsPSIjNjI0YWZmIiBkPSJtMTUwLjQ0LDQybDAsMjIuMTlsMjUuNjQ5OTksMGwwLDI1LjY1bDIyLjE5LDBsMCwtNDcuODRsLTQ3Ljg0LDB6Ii8+CiAgPHBhdGggaWQ9InN2Z18yMiIgZmlsbD0iIzM2Y2ZkMSIgZD0ibTczLjQ5LDg5Ljg0bDI1LjY1LDBsMCwyNS42NDk5OWwtMjUuNjUsMGwwLC0yNS42NDk5OXoiLz4KICA8cGF0aCBpZD0ic3ZnXzIzIiBmaWxsPSIjNjI0YWZmIiBkPSJtNDcuODQsNjQuMTlsMjUuNjUsMGwwLC0yMi4xOWwtNDcuODQsMGwwLDQ3Ljg0bDIyLjE5LDBsMCwtMjUuNjV6Ii8+CiAgPHBhdGggaWQ9InN2Z18yNCIgZmlsbD0iIzYyNGFmZiIgZD0ibTQ3Ljg0LDExNS40OWwtMjIuMTksMGwwLDQ3Ljg0bDQ3Ljg0LDBsMCwtMjIuMTlsLTI1LjY1LDBsMCwtMjUuNjV6Ii8+CiA8L2c+Cjwvc3ZnPg==&labelColor=white)](https://www.modelscope.cn/studios/OpenDataLab/MinerU) — 支持 `flash`、`basic`、`standard`、`advanced` 四档。

<a id="agent-guide"></a>

### 在 AI Agent 中使用 MinerU

让 Agent 按需阅读长文档，对照原文核查表格和公式，并为回答标注页码和段落，方便你随时查证。你也可以让它把整个目录中的 PDF、扫描件和办公文档批量转换为 Markdown 或结构化 JSON。

#### 安装 MinerU Skill

将下面的指令发给你的 Agent。

```text
请安装或更新 opendatalab/MinerU 提供的全局 mineru Skill。
检查 MinerU 4.x 命令行工具是否可用，并帮我配置本地解析环境。
向远程服务上传文档前，请先征得我的同意。
```

你也可以在终端中安装 Skill。

```bash
npx skills add opendatalab/MinerU --skill mineru --global --yes
```

如果没有 `npx`，请下载 [SKILL.md](https://gcore.jsdelivr.net/gh/opendatalab/MinerU/skills/mineru/SKILL.md)，在 Agent 的全局技能目录中保存为 `mineru/SKILL.md`。

Skill 为 Agent 提供操作指南，实际解析还需[安装 MinerU 命令行工具](#手动安装)。如果希望 Agent 阅读本地文档时默认使用 MinerU，可以在 Agent 的个人偏好中单独设置。

#### 试试这些任务

- “总结这篇论文的方法和实验结论，为每条结论标注原文页码。”
- “提取这份扫描报告中的表格和公式，保存为 Markdown。”
- “在已索引的合同中查找交付条款，引用相关原文。”
- “把这个目录下的文档转换为结构化 JSON，每份文档单独保存。”

<details>
<summary>查看 Agent 常用命令</summary>

一次性转换使用 `mineru-kit parse`，默认处理 PDF 全部页面，无需启动文档库服务。首次运行时可能会下载模型。

| 任务 | 命令 |
| --- | --- |
| 导出完整 Markdown 文件 | `mineru-kit parse report.pdf -o report.md` |
| 导出结构化文档 JSON | `mineru-kit parse report.pdf -f middle_json -o report.json` |
| 阅读文档并缓存解析结果 | `mineru parse report.pdf --json` |
| 读取已缓存的指定位置 | `mineru read "<locator>" --json` |
| 搜索已索引的文档内容 | `mineru search "交付条款" --json` |

使用文档库命令前，先运行 `mineru server start` 启动文档库。本地解析服务默认关闭。按默认质量阅读 PDF 或图片时，用 `mineru server status --json` 确认标准解析（`standard`）或基础解析（`basic`）可用。若两档都不可用，可以让 Agent 帮你配置本地解析服务。Word 等原生文档直接使用本地极速解析（`flash`）。

`mineru parse` 默认请求 PDF 前 10 页。续读时对同一文件再次执行 `parse`，将 `content.next_request` 中非空的 `page_range` 和 `after` 分别传给 `--pages` 和 `--after`。`read` 只读取已缓存内容。要通过文档库将整份 PDF 导出为 Markdown，使用 `mineru parse report.pdf --pages all -o report.md`。

</details>

[完整 Skill](skills/mineru/SKILL.md) · [文档库与 Agent 阅读](https://opendatalab.github.io/MinerU/zh/usage/quick_usage/) · [命令行指南](https://opendatalab.github.io/MinerU/zh/usage/cli_tools/)

### 手动安装

Python `>=3.11,<3.15`，在虚拟环境中安装最新 4.x 正式版：

```bash
pip install uv
uv venv .mineru --python 3.12

# Linux/macOS
source .mineru/bin/activate
# Windows (PowerShell)
.\.mineru\Scripts\Activate.ps1
```

```bash
uv pip install -U "mineru>=4.0,<5"
mineru-kit parse document.pdf -o document.md --tier standard

# 可选：在浏览器中预览原文、核对解析结果
uv pip install -U "mineru[webui]>=4.0,<5"
mineru-kit webui
```

基础包已包含 ONNX Runtime 和 llama.cpp，仅用 CPU 即可在本地运行。首次使用模型时，MinerU 会[按需下载模型](https://opendatalab.github.io/MinerU/zh/usage/model_source/)。

Windows 和 Linux 支持兼容的 Intel、AMD、NVIDIA 集显与独显加速，macOS 支持 Apple Silicon 加速。

> [!TIP]
>
> - **NVIDIA 高吞吐部署**：在 Linux 或 Windows 上可选装 `mineru[full]`，分别使用 vLLM 或 LMDeploy。同时需要 WebUI 时安装 `mineru[all]`。详见[扩展模块安装](https://opendatalab.github.io/MinerU/zh/quick_start/extension_modules/)。
> - **Windows CUDA 加速**：基础包已支持 NVIDIA、AMD、Intel GPU 加速，日常使用无需额外配置 CUDA。若使用 `mineru[torch]` 或 `mineru[full]` 启用 NVIDIA CUDA 加速，则需额外安装 **CUDA** 和**支持 CUDA 的 GPU 版 PyTorch**。详见 [Windows CUDA 加速指南](https://opendatalab.github.io/MinerU/zh/faq/#windows-cuda-acceleration)。
> - **Windows + WSL2**：通常建议直接在 Windows 中安装。若需通过 WSL2 使用 vLLM，必须在 **WSL2 环境中安装 `mineru[full]`**。部署前请阅读 [WSL2 部署说明](https://opendatalab.github.io/MinerU/zh/faq/#windows-wsl2)。

### Python SDK

用 Python 直接解析 PDF、图片和办公文档，无需启动额外服务。下面的示例只需解析一次整份 PDF，就能同时保存 Markdown 和结构化 JSON。

```python
from pathlib import Path

from mineru import parse

if __name__ == "__main__":
    result = parse("document.pdf", tier="standard")
    Path("document.md").write_text(result.markdown(), encoding="utf-8")
    Path("document.json").write_text(result.to_json(), encoding="utf-8")
```

异步解析可使用 `parse_async()`，连接自部署的 API 可使用 `MinerUApiParser`。如果需要缓存解析结果、跨文档搜索、监听目录变化或按页阅读，可以用 `DoclibClient` 接入本地文档库。

[Python SDK 使用指南](https://opendatalab.github.io/MinerU/zh/usage/sdk_api/) · [本地文档库 SDK](https://opendatalab.github.io/MinerU/zh/usage/sdk_api/#doclib)

[安装指南](https://opendatalab.github.io/MinerU/zh/quick_start/) · [档位与运行环境](https://opendatalab.github.io/MinerU/zh/usage/tiers/) · [HTTP API](https://opendatalab.github.io/MinerU/zh/usage/http_api/) · [Docker 部署](https://opendatalab.github.io/MinerU/zh/quick_start/docker_deployment/) · [3.x → 4.0 迁移](https://opendatalab.github.io/MinerU/zh/reference/migration_4/) · [完整更新历史](https://opendatalab.github.io/MinerU/zh/reference/changelog/)

> 非 NVIDIA 设备的 Docker 部署方案待更新，期间可参考[旧平台指南](https://opendatalab.github.io/MinerU/zh/usage/compatibility/)。

## 持续关注

更全面的格式支持、更高的解析精度与效率、更广泛的平台适配正在持续演进。[点亮 **Star**](https://github.com/opendatalab/MinerU#top)，第一时间跟进 MinerU 的精彩更新与新版本发布。

<p align="center">
  <a href="https://github.com/opendatalab/MinerU#top">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="https://gcore.jsdelivr.net/gh/opendatalab/MinerU@master/docs/images/mineru-star.svg#still">
      <img src="https://gcore.jsdelivr.net/gh/opendatalab/MinerU@master/docs/images/mineru-star.svg" width="560" alt="一颗星从土星论文的插图中飞出，点亮 MinerU 仓库的 Star 按钮">
    </picture>
  </a>
</p>

# All Thanks To Our Contributors

<a href="https://github.com/opendatalab/MinerU/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=opendatalab/MinerU" />
</a>

# License Information

本仓库采用 [MinerU 开源许可证](https://github.com/opendatalab/MinerU/blob/master/LICENSE.md) 进行许可，基于 Apache 2.0 并附带额外条款。

# Acknowledgments

- [DocVortex](https://github.com/myhloli/docvortex) — 原生解析 PDF、Office 等文档，并将结果导出为 Markdown、HTML 等格式。
- [metafile-render](https://github.com/myhloli/metafile-render) — 渲染 Office 文档中嵌入的 WMF 和 EMF 矢量图。
- [TableStructureRec](https://github.com/RapidAI/TableStructureRec) — 通过检测表格线还原单元格边界。
- [LynxTSR](https://github.com/Torvexlabs/LynxTSR) — 识别表格的行列结构和合并单元格。
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) — 提供版面分析、文字检测与识别、公式识别模型。
- [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) — 渲染 PDF 页面，提取文字及其坐标。
- [pypdf](https://github.com/py-pdf/pypdf) — 读写 PDF 页面，支持长页拆分和版面标注叠加。
- [magika](https://github.com/google/magika) — 根据内容识别文件类型和代码块的编程语言。
- [vLLM](https://github.com/vllm-project/vllm) — 在 Linux 上为 MinerU 的视觉语言模型提供高吞吐推理。
- [LMDeploy](https://github.com/InternLM/lmdeploy) — 在 Windows 上为 MinerU 的视觉语言模型提供高吞吐推理。


# Citation

```bibtex
@article{wang2026mineru2,
  title={MinerU2. 5-Pro: Pushing the Limits of Data-Centric Document Parsing at Scale},
  author={Wang, Bin and He, Tianyao and Ouyang, Linke and Wu, Fan and Zhao, Zhiyuan and Chu, Tao and Qu, Yuan and Jin, Zhenjiang and Zeng, Weijun and Miao, Ziyang and others},
  journal={arXiv preprint arXiv:2604.04771},
  year={2026}
}

@article{niu2025mineru2,
  title={Mineru2. 5: A decoupled vision-language model for efficient high-resolution document parsing},
  author={Niu, Junbo and Liu, Zheng and Gu, Zhuangcheng and Wang, Bin and Ouyang, Linke and Zhao, Zhiyuan and Chu, Tao and He, Tianyao and Wu, Fan and Zhang, Qintong and others},
  journal={arXiv preprint arXiv:2509.22186},
  year={2025}
}

@article{wang2024mineru,
  title={Mineru: An open-source solution for precise document content extraction},
  author={Wang, Bin and Xu, Chao and Zhao, Xiaomeng and Ouyang, Linke and Wu, Fan and Zhao, Zhiyuan and Xu, Rui and Liu, Kaiwen and Qu, Yuan and Shang, Fukai and others},
  journal={arXiv preprint arXiv:2409.18839},
  year={2024}
}

@article{he2024opendatalab,
  title={Opendatalab: Empowering general artificial intelligence with open datasets},
  author={He, Conghui and Li, Wei and Jin, Zhenjiang and Xu, Chao and Wang, Bin and Lin, Dahua},
  journal={arXiv preprint arXiv:2407.13773},
  year={2024}
}
```

# Star History

<a>
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=opendatalab/MinerU&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=opendatalab/MinerU&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=opendatalab/MinerU&type=Date" />
 </picture>
</a>


# Links
- [Easy Data Preparation with latest LLMs-based Operators and Pipelines](https://github.com/OpenDCAI/DataFlow)
- [Vis3 (OSS browser based on s3)](https://github.com/opendatalab/Vis3)
- [LabelU (A Lightweight Multi-modal Data Annotation Tool)](https://github.com/opendatalab/labelU)
- [LabelLLM (An Open-source LLM Dialogue Annotation Platform)](https://github.com/opendatalab/LabelLLM)
- [PDF-Extract-Kit (A Comprehensive Toolkit for High-Quality PDF Content Extraction)](https://github.com/opendatalab/PDF-Extract-Kit)
- [OmniDocBench (A Comprehensive Benchmark for Document Parsing and Evaluation)](https://github.com/opendatalab/OmniDocBench)
- [Magic-HTML (Mixed web page extraction tool)](https://github.com/opendatalab/magic-html)
- [Magic-Doc (Fast speed ppt/pptx/doc/docx/pdf extraction tool)](https://github.com/InternLM/magic-doc) 
- [Dingo: A Comprehensive AI Data Quality Evaluation Tool](https://github.com/MigoXLab/dingo)
