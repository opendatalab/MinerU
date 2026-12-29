# mineru-kit parse

页码规范与历史结果兼容说明见 [PDF 页码范围规范](../page-ranges.md)。

状态: Draft
读者: 批处理开发者、解析内核开发者
范围: `mineru-kit parse` 的输入、输出、local/remote 规则和命名约定
非目标: 本地文档库缓存；Agent 默认渐进式阅读体验；stdin 和路径列表输入
来源: 由根目录旧 CLI 底稿迁移整理而来

## 1. 定位

`mineru-kit parse` 是无状态解析命令。它面向批处理和开发者工作流，接受文件和目录输入，输出到指定文件或目录。

与 `mineru parse` 不同，它不维护本地文档库，也不复用 `doclib.db` 或 doclib 解析缓存。

## 2. Usage

```bash
mineru-kit parse <input...> -o <output> [flags]
```

`-o` 应作为批处理输出的核心参数。默认输出到文件系统，而不是面向 Agent 的 STDOUT 阅读。

## 3. 输入

当前支持的输入形态：

| 输入 | 说明 |
|------|------|
| 单文件 | 解析一个文件 |
| 多文件 | 一次提交多个文件 |
| 目录 | 展开目录中的可解析文件 |

[支持的输入格式](https://opendatalab.github.io/MinerU/zh/usage/tiers/#supported-formats)包括 PDF/OFD、图片、Microsoft Office（DOC/DOCX、XLS/XLSX、PPT/PPTX）、WPS Office（`.wps`、`.et`、`.dps`）、OpenDocument（ODT/ODS/ODP）、Apple iWork（`.pages`、`.numbers`、`.key`）、RTF、CSV/TSV、LaTeX（`.tex`、`.latex`）、EPUB 和网页文档（HTML/HTM/SHTML、MHTML/MHT）。除 PDF 和图片外，其余格式均按原生文档处理。

目录输入只展开一层，不递归。只有 PDF 支持 `--pages`，图片及其他非 PDF 输入均整文件解析，显式 `--pages` 返回 `page_range_invalid`。EPUB 页面严格遵循 OPF spine 顺序，并保留作者目录中可解析的内部跳转。

HTML/HTM/SHTML 使用静态源码 Flash 解析：固定 `auto` 正文选择、单逻辑页、无 JavaScript/浏览器布局。远程图片只保留
HTTP(S) URL，解析器不会下载；本地相对图片只能从 HTML 文件所在安全根目录读取。

MHTML/MHT 是包含网页及其资源的归档，使用 DocVortex 原生 Flash 路径按整份文档解析。两个后缀都归一为 `mhtml`，不执行 JavaScript 或浏览器布局。例如：

```bash
mineru-kit parse saved-page.mhtml -o saved-page.md --tier flash
```

当前不支持：

- `--recursive`
- URL 作为输入文档源
- stdin 文件内容
- stdin 路径列表
- 文件列表输入

## 4. 输出

当前输出格式：

- markdown
- middle_json
- zip

默认格式是 `markdown`。

`--output` 必填，并自动创建父目录。

### 单文件输出

单文件时，`--output` 可以是文件路径，也可以是目录路径。

当 `--output` 是目录路径时，命名规则为：

- `markdown` -> `<原文件名去扩展>.md`
- `middle_json` -> `<原文件名去扩展>.json`
- `zip` -> `<原文件名去扩展>.zip`

### 多文件输出

多文件或目录输入固定按批处理执行，`--output` 只能是目录路径；即使过滤或处理后只剩一个文档也不改变模式。已有目录按实际类型接受；不存在的路径按目录创建，`results.v1`、`results.md` 等名称均有效。

如果批处理的 `--output` 指向已有普通文件，应在参数校验阶段直接报错。显式单文件输入仍允许覆盖指定输出文件。

多文件命名规则与单文件目录模式一致。

### 冲突处理

如果一个批次中多个输入在输出目录里产生同名目标：

- 直接报错
- 整个批次都不解析

示例：

```text
a/report.pdf
b/report.pdf
```

上例中两个输入都会映射到 `out/report.md`，因此应直接报错。

## 5. 执行模式

`mineru-kit parse` 支持 local 和 remote 两类执行路径。

| 模式 | 说明 |
|------|------|
| local | 使用本地解析能力 |
| remote | 调用 `mineru.net/api` 或指定 API |

remote 模式必须由用户显式选择，不得静默上传文档。

本地模式也保持无状态：即使同一文件已经被 `mineru` 或 doclib 解析过，`mineru-kit parse` 也不会查询或复用 doclib 缓存。

### local 模式

local 模式支持：

- `--tier`

规则：

1. 可以只传 `--tier`
2. 不传 `--tier` 时，PDF/image 当前默认为 `standard`
3. 单个原生文档未指定 tier 时归一为 `flash`，显式指定质量 tier 时报错
4. 多文件或目录输入按批量规则处理，其中的原生文档即使遇到质量 tier 也归一为 `flash`
5. PDF/image 的 `flash` 只能通过 `--tier flash` 显式指定

### remote 模式

remote 模式通过以下参数进入：

- `--remote`
- `--remote-url <url>`
- `--api-key <key>`

规则：

1. `--remote` 与 `--remote-url` 互斥
2. remote 模式允许传 `--tier`
3. remote 模式未传 `--tier` 时，PDF/image 使用目标服务的默认选择策略，按 `standard` → `basic` → `flash` → `advanced` 选择，仅开放 Advanced 时才自动选择它
4. remote 模式传了 `--tier` 时：
   - 服务提供该 tier，则按该 tier 解析
   - 服务不提供该 tier，则报错
5. `mineru-kit parse` 是低层工具特例，允许 remote 模式处理原生文档，这类输入按批量归一规则使用 `flash` 语义。

## 6. 参数分组

| 分组 | 示例 |
|------|------|
| 文档参数 | pages、ocr-mode |
| local 模式 | tier、disable-image-analysis |
| remote 模式 | remote、remote-url、api-key |
| 输出控制 | format、output |

local 模式的 `ocr-mode`、`disable-image-analysis` 与 `mineru-kit api-server` 一致；`mineru-kit parse --tier` 选择单次解析档位，`api-server --tier` 则选择最高开放档位并包含较低档位，或通过 auto 推荐。`--language` OCR 语言参数已从全部命令移除，传入会报错。

完整决策背景见 [ADR-0016](../decisions/0016-mineru-kit-parse-command.md)。

## 批次结果与错误处理

目录候选仍按后缀进行非递归、稳定排序的发现；实际准入复用 DocVortex 内容签名和容器识别。不按 `~$` 名称过滤，合法特殊文件名正常处理。本地与远程请求执行相同的输入校验。

- 确认为不支持的内容：批处理中记录路径、原因并跳过；显式单文件报错。
- 文件损坏、加密、超出资源限制、缺失或无读取权限时，记录失败并继续处理其他文件。`--pages` 语法错误会在批次开始前报错。若某个 PDF 没有选中任何有效页，或文件不支持选页，仅将该文件记为 `page_range_invalid` 并继续。
- 引擎失效、依赖或连接/认证故障、输出写入故障及无法分类的异常：停止后续工作，不把未知异常当成可跳过输入。

结果摘要报告成功、跳过、失败、未处理数量。至少一个成功且没有失败或全局中止时退出 `0`；有失败、中止或没有成功文档时退出 `1`。已完成产物保留。输出映射和同名冲突在执行前确定，不随最终成功数量变化。
