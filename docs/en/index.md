---
title: MinerU
hide:
  - navigation
  - toc
---

<section class="mineru-hero" markdown>

<span class="mineru-hero__pill">MinerU 4.x · Open-Source Document Parsing Engine</span>

![MinerU](../images/MinerU-logo-light.png#only-light){ .mineru-hero__logo width=1056 height=306 }
![MinerU](../images/MinerU-logo-dark.png#only-dark){ .mineru-hero__logo width=1056 height=306 }

# Turn complex PDF/OFD files, images, and office documents into AI-ready Markdown and structured data { #mineru .mineru-hero__title }

<p class="mineru-hero__subtitle">Inspect results alongside the source in WebUI, convert files locally in batch, integrate via Python SDK or HTTP API, and power Agent workflows with a searchable document library.</p>

<div class="mineru-hero__formats">
  <span class="mineru-hero__formats-label">Supported Formats</span>
  <span class="mineru-format-chip mineru-format-chip--primary">PDF/OFD</span>
  <span class="mineru-format-chip mineru-format-chip--primary">Images</span>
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
  <span class="mineru-format-chip">Web documents</span>
</div>

<p class="mineru-hero__actions" markdown>
[:material-rocket-launch: Quick Start](quick_start/index.md){ .md-button .md-button--primary }
[:material-play-circle-outline: Live Demo](demo/index.md){ .md-button }
[:material-web: Official App](https://mineru.net/){ .md-button target="_blank" rel="noopener" }
</p>

<p class="mineru-hero__badges" markdown>
[![GitHub Stars](https://img.shields.io/github/stars/opendatalab/MinerU?style=flat-square&logo=github&color=38bdf8)](https://github.com/opendatalab/MinerU)
[![PyPI version](https://img.shields.io/pypi/v/mineru?style=flat-square&color=2563eb)](https://pypi.org/project/mineru/)
[![Python versions](https://img.shields.io/pypi/pyversions/mineru?style=flat-square&color=0f766e)](https://pypi.org/project/mineru/)
[![License](https://img.shields.io/badge/license-MinerU_Open_Source-475569?style=flat-square)](https://github.com/opendatalab/MinerU/blob/master/LICENSE.md)
[![MinerU2.5 Pro paper](https://img.shields.io/badge/arXiv-MinerU2.5_Pro-b31b1b?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2604.04771)
[![Colab demo](https://img.shields.io/badge/Colab-Try_Now-f9ab00?style=flat-square&logo=googlecolab)](https://colab.research.google.com/gist/myhloli/a3cb16570ab3cfeadf9d8f0ac91b4fca/mineru_demo.ipynb)
</p>

</section>

<figure class="mineru-showcase" markdown>

![MinerU extracts figures and equations from a PDF and joins text and tables across pages](../images/mineru-paper-en.svg){ width=1360 height=660 loading=lazy }

<figcaption class="mineru-showcase__caption" markdown>[Try the web demo](demo/index.md) or [run MinerU locally](quick_start/index.md).</figcaption>
</figure>

## Get started

<div class="grid cards mineru-pairs" markdown>

-   :material-file-eye-outline:{ .lg .middle } **Try a document online**

    Upload a PDF, review recognition alongside the original page, and download the result.

    :octicons-arrow-right-24: [Live Demo](demo/index.md) · [WebUI guide](usage/webui.md)

-   :material-console:{ .lg .middle } **Convert a local file to Markdown**

    Install the base package, convert your first file in a terminal, and open the generated `.md`.

    :octicons-arrow-right-24: [Quick start](quick_start/index.md)

-   :material-code-braces:{ .lg .middle } **Parse documents from an application**

    Run the parser inside your Python process or submit files to a separate service.

    :octicons-arrow-right-24: [Python SDK](usage/sdk_api.md) · [First HTTP request](usage/http_api.md)

-   :material-bookshelf:{ .lg .middle } **Search and read with the document library**

    Keep parsed files, find a passage, and give an agent its locator to resume reading.

    :octicons-arrow-right-24: [Document library and agents](usage/quick_usage.md)

</div>

## Overview

<div class="grid cards mineru-pairs" markdown>

-   :material-layers-outline:{ .lg .middle } **Four parsing tiers**

    Choose Flash, Basic, Standard, or Advanced for PDFs and images based on layout complexity, speed, and hardware.

    :octicons-arrow-right-24: [Compare tiers](usage/tiers.md)

-   :material-file-multiple-outline:{ .lg .middle } **Native document formats**

    DocVortex parses Microsoft Office, WPS Office, OpenDocument, Apple iWork, LaTeX, EPUB, and web documents locally without converting them to PDF first.

    :octicons-arrow-right-24: [See supported formats](usage/tiers.md#supported-formats) · [Convert a native file](quick_start/index.md)

-   :material-file-export-outline:{ .lg .middle } **Structured outputs and exports**

    Get Markdown, Structured Content, or Middle JSON. HTML, DOCX, LaTeX, EPUB, and PDF exports are available through selected interfaces.

    :octicons-arrow-right-24: [Output formats by interface](reference/output_files.md)

-   :material-server-network:{ .lg .middle } **Flexible deployment**

    Use CPU, CUDA, Apple Silicon MPS, or WebGPU on supported hardware. Deploy with Docker or share multiple GPUs through a Router.

    :octicons-arrow-right-24: [Deployment guide](deployment/index.md)

</div>

## Releases, research, and community {#releases-and-project-resources}

<div class="grid cards mineru-resources" markdown>

-   :material-source-branch:{ .lg .middle } **Releases and migration**

    Read the [changelog](reference/changelog.md) for features and compatibility changes, or pick the guide for your installed version.

    :octicons-arrow-right-24: [3.x → 4.0](reference/migration_4.md) · [4.0.x → 4.1](reference/migration_4_1.md){#mineru-41-automatic-acceleration-and-updated-parsing-apis}

-   :material-text-box-search-outline:{ .lg .middle } **Technical reports**

    Follow the evolution of the parser in [MinerU](https://arxiv.org/abs/2409.18839) · [MinerU2.5](https://arxiv.org/abs/2509.22186) · [MinerU2.5 Pro](https://arxiv.org/abs/2604.04771).

    :octicons-arrow-right-24: [Run the Colab notebook](https://colab.research.google.com/gist/myhloli/a3cb16570ab3cfeadf9d8f0ac91b4fca/mineru_demo.ipynb)

-   :material-account-group-outline:{ .lg .middle } **Open-source community**

    MinerU grew out of InternLM and OpenDataLab. Join us on [GitHub](https://github.com/opendatalab/MinerU) or try the [official app](https://mineru.net/).

    :octicons-arrow-right-24: [Discord](https://discord.gg/Tdedn9GTXq) · [WeChat](https://mineru.net/community-portal/?aliasId=3c430f94) · [License](https://github.com/opendatalab/MinerU/blob/master/LICENSE.md)

</div>
