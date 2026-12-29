# Contributing to MinerU

**English** · [简体中文](CONTRIBUTING_zh-CN.md)

Thank you for your interest in contributing to MinerU. Please read these guidelines before opening an Issue or Pull Request.

- For general questions, usage help, or feature ideas, use [GitHub Discussions](https://github.com/opendatalab/MinerU/discussions).
- For security vulnerabilities, follow [SECURITY.md](SECURITY.md) instead of opening a public issue.
- For architecture overview, engineering principles, and local check commands, see [AGENTS.md](AGENTS.md).

## 1. Reporting Issues

Before submitting a bug report, search existing [Issues](https://github.com/opendatalab/MinerU/issues) and [Discussions](https://github.com/opendatalab/MinerU/discussions) to avoid duplicates.

- **Reproducible sample file (required)**: For any document parsing, OCR, layout, formula, table, rendering, or file-handling issue, you **must** attach a sample file that reproduces the problem—either the original file or a minimal trimmed/anonymized sample extracted from a real document—and specify the affected pages or regions.
- **Non-document issues**: For pure installation, build, CLI, configuration, or service issues that do not depend on a specific document, a document file is not required, but you must provide the exact minimal command/configuration and complete error output.
- **Environment diagnostics**: Include your MinerU version, usage entry, parsing tier, reproduction steps, and the full output of `mineru-kit hardware info`.
- Issues without reproducible sample files or essential reproduction details may be closed directly.

## 2. Submitting Pull Requests

Target pull requests to the `dev` branch unless maintainers ask otherwise.

- **Real-world scenario and sample file (required)**: Every bug-fix or behavior-changing PR **must** be grounded in a real-world usage scenario and include reproducible sample file(s) (attached in the PR or in the linked real Issue) along with verifiable before/after results.
  - For document-independent changes (such as CLI, configuration, Doclib, or API behavior), provide concrete end-to-end reproduction steps and before/after outputs from a real usage scenario.
  - Synthetic test fixtures created purely in code for unit tests are welcome for regression testing, **but they do not replace real-world sample files** demonstrating that the problem actually occurs in practice.
  - Upload large or binary sample files as GitHub Issue/PR attachments rather than committing them into the Git repository.
- **Keep changes focused and proportionate**: Solve one well-defined problem per PR. Follow the engineering principles in [AGENTS.md](AGENTS.md)—change complexity must match real-world impact, and heuristic handling of open formats (PDF, TeX, HTML, Markdown, OCR) should prefer minimal, conservative fallbacks over speculative complexity.
- **Issue references**: Link related issues with `Refs #123` or `Related to #123`. **Do not** use auto-closing keywords (`Fixes`, `Closes`, `Resolves`) in commit messages or PR descriptions.
- **Local verification**: Run `ruff` and relevant `pytest` unit tests locally before submitting (see the development commands in [AGENTS.md](AGENTS.md)), and add unit tests covering your change.
- **CLA**: All contributors must sign the [MinerU Contributor License Agreement](MinerU_CLA.md) (the CLA bot will prompt you on your PR).

## 3. AI-Assisted Contributions & Bulk Submission Policy

We do not ban responsible use of AI coding tools, **but we strictly prohibit unverified or automated bulk submissions**.

- **Mandatory personal verification**: If an issue analysis, bug discovery, or proposed fix was produced using an AI or AI agent (including automated/batch code-scanning workflows), **the contributor must personally reproduce the problem in a real scenario, review every changed line, and verify the fix themselves before submitting**.
- **Full contributor accountability**: You are fully responsible for the accuracy, scope, and review follow-up of everything you submit. Disclose AI-assisted analysis/implementation honestly in the Issue or PR, focus on one verified issue at a time, and do not flood the repository with bulk unverified Issues or PRs (such as batch-opening Issues followed immediately by batch-opened PRs).
- **Enforcement**: For low-quality, unverified, or bulk AI-generated submissions (Issues or Pull Requests), **maintainers reserve the right to close all submissions from that contributor without prior notice and block them from submitting further Issues or Pull Requests to this repository**.
