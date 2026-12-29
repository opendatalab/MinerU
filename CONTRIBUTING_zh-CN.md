# MinerU 贡献指南

[English](CONTRIBUTING.md) · **简体中文**

感谢你关注并参与 MinerU。在提交 Issue 或 Pull Request 之前，请先阅读以下规范。

- 使用咨询、答疑或新功能建议，请前往 [GitHub Discussions](https://github.com/opendatalab/MinerU/discussions)。
- 安全漏洞请按 [SECURITY.md](SECURITY.md) 私下报告，不要在公开 Issue 中披露。
- 项目架构、核心工程原则与本地开发检查命令，请查阅 [AGENTS.md](AGENTS.md)。

## 1. 提交 Issue

提交 Bug 反馈前，请先搜索现有 [Issues](https://github.com/opendatalab/MinerU/issues) 和 [Discussions](https://github.com/opendatalab/MinerU/discussions)，避免重复提交。

- **必须附带可复现样例文件**：凡涉及文档解析、OCR、版面分析、公式、表格、渲染或文件处理的问题，**必须**附带能够复现问题的样例文件（原始文件，或从真实文档裁剪/脱敏后仍能复现问题的最小样例），并注明出问题的页码或区域。
- **非文档类问题**：纯安装、构建或与具体输入文件无关的 CLI / 配置 / 服务问题无需附文档样例，但必须提供最小可复现命令、配置及完整报错输出。
- **环境与诊断信息**：请按模板填写 MinerU 版本、使用入口、解析档位、复现步骤，并附上 `mineru-kit hardware info` 的完整输出。
- 缺少可复现样例文件或必要复现信息的 Issue 可能会被直接关闭。

## 2. 提交 Pull Request

除非维护者另有说明，Pull Request 默认提交至 `dev` 分支。

- **必须提供真实使用场景与可复现样本文件**：所有 Bug 修复或行为变更类 PR，均**必须**说明真实使用场景，并附带在真实场景下可复现的样本文件（可直接上传为 PR 附件，或附在关联的真实 Issue 中）以及可验证的修复前后对比结果。
  - 若改动不依赖具体输入文档（如 CLI、配置、Doclib 或 API 行为），须提供真实使用场景下的端到端复现步骤及修复前后输出。
  - 允许在单元测试中使用脚本生成的最小合成测试桩作为回归用例，**但合成测试桩不能替代真实样本文件**，不能仅凭静态读码或脱离真实场景的臆测提交修复。
  - 体积较大或二进制的样本文件请以 GitHub Issue/PR 附件形式上传，不要直接提交进 Git 仓库。
- **聚焦且克制**：单个 PR 只解决一个明确问题。改动须遵守 [AGENTS.md](AGENTS.md) 中的核心工程原则——工程复杂度须匹配真实风险与影响面，处理 PDF、TeX、HTML、Markdown、OCR 等开放格式时优先保守退化，避免无真实样本支撑的过度设计。
- **关联 Issue 规范**：统一使用 `Refs #123` 或 `Related to #123` 关联 Issue，**禁止**在 commit message 或 PR 描述中使用会自动关闭 Issue 的 `Fixes` / `Closes` / `Resolves` 关键词。
- **本地验证**：提交前请在本地运行 `ruff` 与相关 `pytest` 单元测试（见 [AGENTS.md](AGENTS.md)），并为改动补充对应的回归测试。
- **签署 CLA**：所有贡献者均需签署 [MinerU 贡献者许可协议（CLA）](MinerU_CLA.md)（PR 提交后 CLA 机器人会给出签署指引）。

## 3. AI 辅助贡献与批量提交规范

我们不反对合理使用 AI 工具辅助开发，但**严禁未经人工核验的自动化批量提交**。

- **必须经提交者本人亲自验证**：如果问题的发现、分析或修复方案使用了 AI 或 AI Agent（包括自动化批量代码分析工具），**必须经过提交者本人亲自在真实场景下复现问题、完整审查每一处改动并验证修复效果后，方可提交**。
- **提交者负全责**：提交者应对自己提交的全部内容与后续 Review 沟通承担全部责任；请在 Issue 或 PR 中如实说明 AI 参与情况，一次聚焦一个已核实的问题，不要在短时间内向仓库倾倒大量未经讨论的批量 Issue 或 PR（包括批量自建 Issue 后立即批量提交 PR）。
- **处置措施**：对于未经本人验证、脱离真实使用场景或低质量的 AI 批量提交（包括 Issue 与 Pull Request），**项目维护者有权在不事先通知的情况下直接关闭该提交者的所有提交，并禁止其后续向本仓库提交**。
