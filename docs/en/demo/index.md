---
title: Live Demo
hide:
  - navigation
  - toc
---

<section class="mineru-demo-header" markdown>

<span class="mineru-hero__pill">No Login · Instant Browser Access</span>

# Try MinerU Online { #live-demo .mineru-demo-header__title }

<p class="mineru-hero__subtitle">Upload a document and inspect parsed results in your browser with no installation or login required. Available parsing tiers differ by hosting platform—choose the one that fits your test.</p>

</section>

<div class="mineru-demo-grid" markdown>

<div class="mineru-demo-card mineru-demo-card--featured" markdown>

<div class="mineru-demo-card__top">
  <span class="mineru-demo-badge mineru-demo-badge--featured">All 4 Tiers · Recommended</span>
</div>

## ![ModelScope](../../images/modelscope-logo.svg){ .mineru-demo-brand-logo } ModelScope Studio

<div class="mineru-demo-tiers">
  <span class="mineru-tier-chip mineru-tier-chip--on">Flash</span>
  <span class="mineru-tier-chip mineru-tier-chip--on">Basic</span>
  <span class="mineru-tier-chip mineru-tier-chip--on">Standard</span>
  <span class="mineru-tier-chip mineru-tier-chip--on">Advanced</span>
</div>

Exposes all four parsing tiers—from Flash native parsing and Basic OCR to VLM-powered Standard and Advanced accuracy on complex layouts, formulas, and tables. No login required; best for evaluating full MinerU 4.x quality.

<p class="mineru-demo-card__action" markdown>
[:material-open-in-new: Open ModelScope Demo](https://www.modelscope.cn/studios/OpenDataLab/MinerU){ .md-button .md-button--primary target="_blank" rel="noopener" }
</p>

</div>

<div class="mineru-demo-card" markdown>

<div class="mineru-demo-card__top">
  <span class="mineru-demo-badge">ZeroGPU · 2 Tiers</span>
</div>

## ![Hugging Face](../../images/huggingface-logo.svg){ .mineru-demo-brand-logo } Hugging Face Spaces

<div class="mineru-demo-tiers">
  <span class="mineru-tier-chip mineru-tier-chip--on">Flash</span>
  <span class="mineru-tier-chip mineru-tier-chip--on">Basic</span>
  <span class="mineru-tier-chip mineru-tier-chip--off" title="Unavailable due to ZeroGPU limits">Standard</span>
  <span class="mineru-tier-chip mineru-tier-chip--off" title="Unavailable due to ZeroGPU limits">Advanced</span>
</div>

Due to Hugging Face ZeroGPU invocation constraints, only `Flash` and `Basic` tiers are enabled here. No login is required, and signing in to Hugging Face grants additional usage time; convenient for fast global access to native parsing and basic OCR.

<p class="mineru-demo-card__action" markdown>
[:material-open-in-new: Open Hugging Face Demo](https://huggingface.co/spaces/opendatalab/MinerU){ .md-button target="_blank" rel="noopener" }
</p>

</div>

</div>

<div class="mineru-demo-aux" markdown>

<div class="mineru-demo-aux__item" markdown>
**:material-web:{ .mineru-demo-aux__icon } MinerU Official App**

Need higher throughput, larger files, a desktop client, or hosted APIs? Visit the [MinerU Official App (mineru.net)](https://mineru.net/){ target="_blank" rel="noopener" }.
</div>

<div class="mineru-demo-aux__item" markdown>
**:material-laptop:{ .mineru-demo-aux__icon } Run the Same WebUI Locally**

Working with private documents or full local GPU tiers? Launch `mineru-kit webui` after installing `mineru[webui]`. See the [WebUI guide](../usage/webui.md) and [tiers overview](../usage/tiers.md).
</div>

</div>
