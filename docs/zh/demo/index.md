---
title: 在线演示
hide:
  - navigation
  - toc
---

<section class="mineru-demo-header" markdown>

<span class="mineru-hero__pill">免登录 · 浏览器即开即用</span>

# 在线体验 MinerU { #live-demo .mineru-demo-header__title }

<p class="mineru-hero__subtitle">无需安装与登录，打开浏览器即可上传文档体验解析效果。两个开源演示平台开放的解析档位不同，可按需自由选择。</p>

</section>

<div class="mineru-demo-grid" markdown>

<div class="mineru-demo-card mineru-demo-card--featured" markdown>

<div class="mineru-demo-card__top">
  <span class="mineru-demo-badge mineru-demo-badge--featured">全四档开放 · 推荐</span>
</div>

## ![ModelScope](../../images/modelscope-logo.svg){ .mineru-demo-brand-logo } ModelScope Studio

<div class="mineru-demo-tiers">
  <span class="mineru-tier-chip mineru-tier-chip--on">Flash</span>
  <span class="mineru-tier-chip mineru-tier-chip--on">Basic</span>
  <span class="mineru-tier-chip mineru-tier-chip--on">Standard</span>
  <span class="mineru-tier-chip mineru-tier-chip--on">Advanced</span>
</div>

开放完整四档解析能力，覆盖原生文档解析、小模型 OCR 到 VLM 复杂版面、公式与表格的高精度还原，适合全面评估 MinerU 4.x 效果。免登录，国内网络访问流畅。

<p class="mineru-demo-card__action" markdown>
[:material-open-in-new: 前往 ModelScope 体验](https://www.modelscope.cn/studios/OpenDataLab/MinerU){ .md-button .md-button--primary target="_blank" rel="noopener" }
</p>

</div>

<div class="mineru-demo-card" markdown>

<div class="mineru-demo-card__top">
  <span class="mineru-demo-badge">ZeroGPU · 基础两档</span>
</div>

## ![Hugging Face](../../images/huggingface-logo.svg){ .mineru-demo-brand-logo } Hugging Face Spaces

<div class="mineru-demo-tiers">
  <span class="mineru-tier-chip mineru-tier-chip--on">Flash</span>
  <span class="mineru-tier-chip mineru-tier-chip--on">Basic</span>
  <span class="mineru-tier-chip mineru-tier-chip--off" title="受 ZeroGPU 限制暂未开放">Standard</span>
  <span class="mineru-tier-chip mineru-tier-chip--off" title="受 ZeroGPU 限制暂未开放">Advanced</span>
</div>

受 Hugging Face ZeroGPU 调用方式的限制，当前仅开放 `Flash` 与 `Basic` 两档。免登录即可使用，登录 Hugging Face 账号后可获得更多使用时长；适合海外网络环境快速体验基础解析与 OCR。

<p class="mineru-demo-card__action" markdown>
[:material-open-in-new: 前往 Hugging Face 体验](https://huggingface.co/spaces/opendatalab/MinerU){ .md-button target="_blank" rel="noopener" }
</p>

</div>

</div>

<div class="mineru-demo-aux" markdown>

<div class="mineru-demo-aux__item" markdown>
**:material-web:{ .mineru-demo-aux__icon } MinerU 官方在线应用**

需要免排队、处理大文件、使用全功能客户端或在线开发者 API？前往 [MinerU 官网应用 (mineru.net)](https://mineru.net/){ target="_blank" rel="noopener" }。
</div>

<div class="mineru-demo-aux__item" markdown>
**:material-laptop:{ .mineru-demo-aux__icon } 本地一键启动同款 WebUI**

处理敏感文档或想在本机体验全四档解析？安装 `mineru[webui]` 后执行 `mineru-kit webui`，详见 [WebUI 操作指南](../usage/webui.md) 与 [档位说明](../usage/tiers.md)。
</div>

</div>
