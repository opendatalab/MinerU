# MinerU 项目指南

MinerU 将复杂 PDF、扫描件、图片及各类办公与网页文档转化为高保真、AI-ready 的 Markdown 与结构化数据（Middle JSON），
旨在成为开发者与 AI Agent 处理本地文档的默认基础设施。

核心产品理念：**本地优先与隐私可控**、**质量分层与诚实契约**
（`flash` / `basic` / `standard` / `advanced` 与底层模型后端解耦）、**一次解析多格式复用与精准溯源**。

## 架构与单一真相源

- **双仓分工（单向依赖 `MinerU -> DocVortex` 公开接口）**：
  - `docvortex`（Python + Rust）独立拥有原生文档解析、PDF 基础访问/长页分页准备、共享 Schema 2.0、
    确定性后处理、素材、七种通用渲染
    （Markdown/HTML/LaTeX/DOCX/EPUB/PDF/Structured Content）与导出，不得反向依赖 MinerU。
  - `MinerU` 专注 AI 推理（Layout/OCR/MFR/Table/VLM/Hybrid）、
    多硬件运行时调度、可选 LLM 增强、Content List V1/V2 及产品层。
    不得导入 DocVortex 私有实现，也不保留已迁移能力的第二份实现。
- **代码分层**：
  - 推理与分析：`mineru/model/`（模型与 `runtime/` 设备/会话/资产管理）
    → `mineru/backend/`（`analyze.py` 统一分析门面、PDF OCR/VLM/Hybrid 与可选 LLM 增强）
  - 协议与渲染：`mineru/types.py`、`mineru/integrations/docvortex.py`（`MinerUMetadata` 校验）、
    `mineru/render/`（九种输出门面，自有 Content List V1/V2）
  - 三层产品面：无状态 Tool SDK 与工具（`mineru/parser/`、`mineru/kit/`、`webui/`）、
    异步 V1 服务（`mineru/tasks/`、`mineru/kit/router/`、`mineru/kit/file_parse/`）、
    有状态本地文档库与 Agent 入口（`mineru/doclib/`、`mineru/cli/`、`skills/mineru/`）
- **真相源索引**（不在本文件重复抄写易漂移的版本号、参数表与历史细则）：
  - 依赖与 Ruff/Pytest 配置：`pyproject.toml`
  - 架构与不变量：`docs/next/architecture.md`、`docs/next/code-map.md`、
    `docs/next/invariants.md`、`docs/next/pitfalls.md`
  - 档位、配置、设备与协议：`docs/next/tiers.md`、`docs/next/config.md`、
    `docs/next/onnx-device.md`、`docs/next/middle-json/`、`docs/next/decisions/`
  - 人工/交互式深度需求审阅与故障验收指南（按需查阅）：`docs/next/review-guide.md`

## 核心工程原则：收益匹配与全局防“打地鼠”

本节适用于**全项目所有模块的代码编写与评审**：

- **改动规模与真实风险匹配**：工程复杂度必须匹配问题在真实文档与生产环境中的发生概率和影响面。
  禁止为了极难触发的微小概率边角，堆叠大量特判分支、复杂状态机或重写重量级模块
  （如内置 TeX 渲染器、通用文档解析/渲染主干）。
- **启发式边界优先保守退化**：处理开放格式与非确定性输入
  （PDF、TeX、HTML、Markdown、OCR、表格文本、文件路径等）时，
  若安全改写需要完整语法或全局上下文知识，优先采用**原地保守退化或保持原样**，
  不手写半吊子词法/语法解析器。
- **共享层保持最大公约数**：进入 `MiddleJson` 的规范化文本与公式服务于多套下游消费者
  （Markdown/KaTeX、HTML/MathJax、LaTeX、DOCX/EPUB `latex2mathml`、PDF `ziamath`、AI Agent）。
  清洗时优先转为通用的标准 LaTeX 或等价 Unicode，
  避免主动引入单一渲染引擎专有方言（如仅 MathJax 识别的扩展宏）；
  无通用替代时优先保守保留原样，不为极罕见命令在渲染层叠加重型转译。
- **发现“打地鼠”及时做减法**：如果某条启发式路径在修补中不断膨胀、反复暴露同类边角反例，
  优先收敛范围或做减法退化，停止继续叠补丁。

## 核心不变量（最高优先级红线）

1. **隐私与凭证边界**：无显式远端授权（请求参数、规则或显式远端配置）绝不静默上传文档；
   API Key 与 `doclib.auth.token` 不落日志、不进诊断输出、不做匿名降级。
2. **档位诚实与路由语义**：显式请求的 PDF/图片档位不可用时必须报错，不静默降档；
   `extensions["mineru"]` 仅记录实际执行的 `tier` 与 `parse_mode`（`extra="forbid"`），
   生产者版本位于 `metadata.producer.version`。
   原生解析路径允许已设计的局部质量增强（如低置信度布局回落、单字异常修复），
   但不得破坏显式策略边界或无控制地退化为整页 OCR。
3. **协议、缓存与坐标一致性**：通用 SDK、HTTP 与 ZIP 严格读写共享 Middle JSON 2.0；
   历史协议兼容仅限定在 Doclib 持久化缓存读取边界（`mineru/doclib/core/middle_json.py`）。
   渲染与导出不得修改原始语义树，也不得依赖已关闭的 PDFium 对象或源文件。
   SQLite 迁移、缓存覆盖、compaction、FTS 索引与冻结分页坐标必须保持原子性与一致。
4. **多硬件并发与生命周期安全**：同一 PDFium 运行时必须经 DocVortex 共享锁访问；
   跨进程只传递字节与物化数据，不传裸句柄。
   自动档位、Windows/Linux llama 自动模式与默认小模型加载统一经 `resolve_runtime_device()` 进程快照；
   ONNX（DirectML/WebGPU）、MPS 与双窗口共享模型实例遵守既有推理锁。
   取消后的迟到结果不得覆写终态；失败清理只释放本实例资源且不得掩盖原始异常。
5. **多入口协议隔离**：Tasks HTTP（`mineru/tasks/contracts.py`）、`file-parse` 与 CLI/Doclib
   各守独立的响应结构与错误模型，不得跨层混用字段；默认选档按 `docs/next/tiers.md` 分入口维护（`file-parse` 委托 Tasks 选档）。
6. **确定性优先与惰性边界（仅约束 `mineru/` 公开库与包边界）**：
   `mineru/` 内部模块使用 relative import，用显式映射替代动态注册，
   禁止运行时改写 `globals()` 等命名空间，公开包边界导出 `__all__`；
   `import` 阶段不得执行配置读取、创建目录、启动服务、下载模型或导入重推理依赖（torch、transformers 等）。
   *此条不约束 `tests/`、`scripts/`、`tools/`。*

## Code Review Rules

本节专为自动 PR Code Review 设定信号门槛与注意力分配策略。

### 优先级与上报门槛

- **只报可核验的 P0 / P1 问题**；默认**抑制纯 P2 细碎建议、风格偏好与推测性重构**。
  若无明确 P0/P1 风险，直接通过，不要为了显得全面而凑评论。
  - **P0（阻塞）**：隐私越界或凭证泄露；数据/缓存/迁移/分页坐标损坏；
    原生崩溃、死锁、漏锁或跨进程句柄误用；取消/异常状态机破坏；
    破坏已发布公开 API/协议/定位符兼容性。
  - **P1（应修）**：真实执行路径上的确定性逻辑错误、静默吞错或核心失败伪装成功、
    显式档位静默降级、资源或子进程生命周期泄漏、
    明显回归主路径解析质量或吞吐的缺陷。
- **大 PR 注意力优先级**：当变更跨越多个模块时，优先深入审查
  **数据库迁移与事务、缓存/索引/坐标一致性、并发锁与设备生命周期、取消与错误传播、跨边界协议变更**，
  而非把评审预算消耗在边缘文本清洗或微小概率边角上。

### 禁止上报（Anti-Noise）

1. **CI / Linter 已覆盖项**：格式化、行宽、import 排序、类型注解风格、ruff 规则不报。
2. **非库代码的作用域误报**：不对 `tests/`（含 `conftest.py`）、`scripts/`、`tools/` 或 CLI 入口脚本
   套用“import 无副作用 / 必须导出 `__all__` / 惰性加载”规则。
3. **极小概率合成反例与过度工程要求**：在任何模块中，禁止针对现实中极难触发的构造输入
   （如手造畸形 TeX 宏/注释/嵌套 `\verb`、故意把合法 PDF 改名成 `.csv` 等）
   要求继续叠补丁、扩展规则表或重写重量级基础模块。
   若发现启发式逻辑已显臃肿，应建议做减法保守退化而非补齐边角。
4. **范围外代码与既定演进**：不对本次未修改的存量代码提重构建议；
   不机械套用文档中的历史表述去否决明确的新能力
   （仅当实际破坏公开契约或用户预期时提示同步文档与测试）。

## 开发与协作命令

- 环境管理使用 **uv**，在项目根目录执行模块与检查：

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev,test]"
.venv/bin/python -m mineru.path.to.submodule
uvx ruff check --select E9,F63,F7,F82 mineru webui/mineru_webui scripts tests  # 改动文件可再跑 uvx ruff check path/to/file.py
.venv/bin/python -m pytest -q tests/unittest/test_sdk_exports.py
```

- 新增公开函数或复杂内部逻辑应提供简明中文说明与完整类型注解。
- GitHub Issue 关联统一使用 `Refs #123` / `Related to #123` / `Issue: #123`，
  **禁止**在 commit message 或 PR body 中使用会自动关闭 issue 的 `fixes` / `closes` / `resolves` 关键词。
