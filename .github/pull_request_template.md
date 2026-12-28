Thanks for contributing to MinerU! Before submitting, please read our [Contributing Guide](https://github.com/opendatalab/MinerU/blob/master/CONTRIBUTING.md) ([简体中文](https://github.com/opendatalab/MinerU/blob/master/CONTRIBUTING_zh-CN.md)).

> **Important:**
> - Bug-fix and behavior-changing PRs must include a **real-world usage scenario** and **reproducible sample file(s)** (or real end-to-end steps for non-document changes), with verified before/after results.
> - If an AI or AI agent was used to analyze the issue or draft the fix, **you must personally reproduce the issue and verify all changes before submitting**.
> - **Low-quality or unverified AI bulk submissions may result in maintainers closing all of your submissions without prior notice and blocking further submissions to this repository.**

## Motivation

Please describe the real-world problem this PR solves and the goal of this change.
Link related issues with `Refs #<id>` (do **not** use `Fixes` / `Closes` / `Resolves`).

## Real-World Reproduction & Sample Files

Describe the real usage scenario and attach reproducible sample file(s) here (or link the Issue containing them). For non-document changes (e.g. CLI, config, Doclib, API), provide the exact end-to-end reproduction commands/config and before/after outputs.

- **Scenario**:
- **Sample file(s)** (GitHub attachment or linked Issue; do not commit large raw files to Git):
- **Before / After verification**:

## Modification

Briefly describe the code and documentation changes made in this PR.

## BC-breaking (Optional)

Does this change break backward compatibility for downstream users or APIs? If so, describe the impact and migration path.

## Use cases (Optional)

If this PR introduces a new feature, describe concrete use cases and update the relevant documentation.

## Checklist

**Before PR**:

- [ ] I have read the [Contributing Guide](https://github.com/opendatalab/MinerU/blob/master/CONTRIBUTING.md).
- [ ] I have provided a real-world reproducible scenario and sample file(s) (or real end-to-end reproduction steps for non-document changes) and personally verified the before/after results.
- [ ] If AI / AI agents were used for analysis or implementation, I have personally reviewed every changed line and verified the fix in a real scenario (and understand that low-quality AI bulk submissions may be closed without notice and blocked).
- [ ] Linting (`ruff`) and relevant unit tests (`pytest`) pass locally, and regression tests are included.
- [ ] Documentation / docstrings have been updated where applicable.
- [ ] Issue links use `Refs #<id>` instead of auto-closing keywords.

**After PR**:

- [ ] CLA has been signed by all committers in this PR.
