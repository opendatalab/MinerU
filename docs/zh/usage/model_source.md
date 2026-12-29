# 模型下载与配置

MinerU 4.5 独立配置小模型后端和 VLM 引擎。配置文件默认位于 `$MINERU_HOME/config.yaml`（`MINERU_HOME` 默认 `~/.mineru`），可通过 `MINERU_CONFIG` 指定其他文件。

```yaml
model:
  source: auto
  base_dir: ~/.mineru/models
  small_backend: auto
  vlm:
    engine: auto
```

## 模型源

`model.source` 支持 `auto`、`huggingface`、`modelscope`、`local`。`auto` 优先探测 Hugging Face，不可访问时选择 ModelScope；来自默认值或配置文件的自动选择可写回配置。环境变量优先于文件配置：

```bash
export MINERU_MODEL_SOURCE=modelscope
mineru-kit parse document.pdf -o document.md --tier standard
```

Windows PowerShell：

```powershell
$env:MINERU_MODEL_SOURCE = "modelscope"
```

小模型包 `MinerU-4.5_models_torch` 和 `MinerU-4.5_models_onnx` 在 Hugging Face 与 ModelScope 均已登记；VLM 原始权重与 llama.cpp 的 GGUF/mmproj 使用不同模型仓库，由所选引擎决定。Basic 需要对应小模型包，Standard 还需要 VLM 模型，并同时支持 Advanced 请求。

## 下载、检查和离线使用 {#offline-models}

<span id="_3"></span>

按当前配置下载并验证 Standard 部署模型：

```bash
mineru-kit models download --tier standard --source modelscope
mineru-kit models verify --tier standard
mineru-kit models show
```

CPU 小模型和 llama.cpp 的显式组合：

```bash
mineru-kit models download --tier standard --small-backend onnx --vlm-engine llama-cpp --source huggingface
mineru-kit models verify --tier standard --small-backend onnx --vlm-engine llama-cpp
```

NVIDIA / vLLM 部署可以在无 GPU 的构建机下载目标模型；下载时必须显式指定目标后端，不能依赖构建机自动选择：

```bash
mineru-kit models download --tier standard --small-backend torch --vlm-engine vllm --source modelscope
mineru-kit models verify --tier standard --small-backend torch --vlm-engine vllm
```

这些命令选项只覆盖本次操作，不修改持久配置。运行解析前使用相同组合，例如：

```bash
export MINERU_MODEL_SMALL_BACKEND=torch
export MINERU_MODEL_VLM_ENGINE=vllm
export MINERU_MODEL_SOURCE=local
mineru-kit parse document.pdf -o document.md --tier standard
```

只需 Basic 时将下载档位改为 `basic`；Advanced 不使用独立下载档位。`model.base_dir` 控制模型根目录，请在下载前设置。

### 从 4 升级到 4.5

保留当前模型根目录，运行上面的下载命令。4.5 会独立下载所选后端的小模型包，ONNX 约 433 MB，Torch 约 412 MB。旧版目录保持原样。后续下载只补齐本版缺失或校验失败的文件。

启动和 `models show` 只检查 4.5 小模型文件的类型和大小。若怀疑权重损坏，用 `models verify` 核对 SHA-256，再用 `models download` 修复。

已安装早期 4.5 公式模型的用户也需补齐所选后端的 `MFR/pp_formulanet_plus_m_lite/`。ONNX 只需同目录下的 `graphs.zip` 和 `weights.data`（共约 202 MB），包含 GPU 所需的 FP16 图，无需手动解压。Torch 约 170 MB，离线部署请完整复制该目录。旧的 `.derived/mfr/` 缓存不再读取或生成。

`local` 模式只使用就绪的本地模型，缺失时报错，不自动下载。显式执行 `models download` 是下载操作，即使配置为 `local`，该命令也会临时采用自动远端模型源。

本地 VLM 也支持显式选择 `mlx`；auto 不会选中它，也没有 MinerU MLX extra。独立依赖安装见 [扩展模块](../quick_start/extension_modules.md)。

## 远程 VLM 服务

`model.vlm.server_url` 配置已有 VLM 服务时，优先使用该服务，不要求本地 VLM 权重；它是模型推理接口，不是 MinerU V1 文档解析 API。小模型依赖仍由所选档位决定。完整字段如下：

| 字段 | 默认值 | 用途 |
| --- | --- | --- |
| `model.vlm.engine` | `auto` | 本地引擎选择：`auto/llama-cpp/vllm/lmdeploy/mlx`；设置远程 `server_url` 时不使用 |
| `model.vlm.server_url` | （未设置） | 远程 VLM 推理地址。必须是 HTTP(S)，不允许携带凭据、query 或 fragment；结尾的 `/v1` 会被去掉并保证以 `/` 结尾（保留反向代理路径前缀） |
| `model.vlm.api_key` | （未设置） | 远程 VLM 服务的 Bearer Key；环境变量 `MINERU_MODEL_VLM_API_KEY` |
| `model.vlm.model` | （未设置） | 请求远程服务使用的模型名；环境变量 `MINERU_MODEL_VLM_MODEL` |
| `model.vlm.http_timeout` | `600` | 单请求超时（秒） |
| `model.vlm.max_concurrency` | `100` | VLM 最大并发请求数 |

旧变量 `MINERU_VL_API_KEY` / `MINERU_VL_MODEL_NAME` 与这些字段冲突时会被拒绝，见[迁移指南](../reference/migration_4.md)。

`model.stack`、`MINERU_MODEL_STACK` 和 `--stack` 已移除。修改配置后重启相关服务。

## 三种远程连接对照 {#_4}

MinerU 会连接三类不同的远程服务，它们互不通用——不要把其中一个服务的地址、密钥或模型名复用到另一个上：

| 连接对象 | 用途 | 配置位置 |
| --- | --- | --- |
| V1 文档解析服务 | 上传文档、提交解析任务、下载结果（自部署 `mineru-kit api-server`、router 或官方云服务） | 每个客户端的 `MINERU_API_URL` / `MINERU_API_KEY`，或 SDK 的 `MinerUApiParser(api_url=..., api_key=...)`。文档库的默认远端目标是库内运行时设置，不在 `config.yaml` |
| 远程 VLM 推理服务 | 为本地解析流程（Standard/Advanced）提供模型推理，OpenAI 兼容 | `config.yaml` 的 `model.vlm.server_url` / `api_key` / `model` |
| LLM 辅助后处理 | 标题分级、跨页表格单元格续接 | `config.yaml` 的 `llm_aided.api_key` / `base_url` / `model`；两个功能默认关闭 |

## LLM 辅助后处理 {#llm-post-processing}

LLM 辅助标题分级和跨页表格单元格续接读取 `$MINERU_HOME/config.yaml`，兼容 OpenAI 协议的模型服务：

```yaml
llm_aided:
  api_key: ${MINERU_LLM_API_KEY:-}
  base_url: https://dashscope.aliyuncs.com/compatible-mode/v1
  model: qwen3.8-flash
  enable_thinking: false
  send_temperature: true
  max_concurrency: 16
  features:
    title_leveling: false
    cross_page_table_cell_merge: false
```

- `title_leveling`：仅在 `MiddleJson.is_full_document=true` 的整本 PDF 输入中，以文档标题为边界分组优化 2～6 级段落标题；抽页结果持久化为 `false` 并跳过该功能。
- `cross_page_table_cell_merge`：在现有规则确认跨页续表后，通过 LLM 判断边界行中各组相邻单元格是否续接。
- table cell merge 不要求整本输入；两个功能默认关闭，并通过同一个异步客户端共享连接参数和 `max_concurrency` 请求上限，默认值为 16。
- `max_concurrency` 必须是不小于 1 的整数，可通过 `MINERU_LLM_AIDED_MAX_CONCURRENCY` 覆盖。
- 启用任一功能前必须配置非空的 `api_key`、`base_url` 和 `model`。
- `enable_thinking` 可省略；省略后不会向模型服务发送该扩展参数。
- MinerU 默认在标题分级时发送 `temperature=0.7`，在跨页表格单元格续接时发送 `temperature=0.1`。如果模型只接受默认采样设置，可在配置中写入 `send_temperature: false` 或设置环境变量 `MINERU_LLM_AIDED_SEND_TEMPERATURE=false`，两种请求都会省略 `temperature` 参数。
- 旧 `mineru.json` 中的 `llm-aided-config` 不再读取。

## 下载问题 {#_5}

Hugging Face 默认使用 `hf_xet`。如果网络无法访问 Xet CAS，可在下载前设置 `HF_HUB_DISABLE_XET=1` 使用普通 HTTP；也可切换 ModelScope。离线部署先完成下载和验证，再设置 `local`。更多安装组合见[扩展模块](../quick_start/extension_modules.md)。
