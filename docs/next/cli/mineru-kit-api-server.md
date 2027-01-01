# mineru-kit api-server

状态: Implemented
读者: 服务部署者、核心开发者、`mineru server` 集成开发者
范围: `mineru-kit api-server` 的定位、self-hosted 边界、与 doclib 的协作和参数契约
非目标: 统一 REST API 的字段级定义；模型服务内部实现
来源: 由根目录旧 CLI 底稿迁移整理而来

## 1. 定位

`mineru-kit api-server` 是正式的 self-hosted parse-server 启动入口。`--tier` 是 PDF/图片的最高开放档位，接受 `flash/basic/standard/advanced/auto`；省略时根据硬件推荐上限。所有服务都支持现有原生文档格式，固定使用 flash。

`mineru doclib` 可以通过 HTTP 调用它执行解析任务。

## 2. 与 doclib 的协作

```text
mineru CLI
  -> doclib
    -> local parse-server (`mineru-kit api-server`)
```

doclib 负责：

- 文件入库。
- SHA256 缓存。
- 任务排队。
- 解析产物存储。
- 搜索索引。
- parse-server 健康检查。

api-server 负责：

- 暴露可用 tier。
- 接收解析请求。
- 执行模型解析。
- 返回解析产物。
- 负责模型下载、预热、重试和退避。

## 3. Tier 能力发现

api-server 必须提供能力发现接口，让 doclib 或客户端知道当前服务支持哪个 tier。

启动上限包含自身及全部较低档位。`/v1/tiers` 仅发布 PDF/图片可选档位，不用于判断原生文档能否解析。

| api-server 启动配置 | PDF/图片公开档位 | PDF/image 请求未指定 tier 时 |
|---------------------|-------------|--------------------|
| `--tier flash` | `flash` | `flash` |
| `--tier basic` | `flash`、`basic` | `basic` |
| `--tier standard` | `flash`、`basic`、`standard` | `standard` |
| `--tier advanced` | 全部四档 | `standard` |

Tasks 的请求 `tier` 仍可选，只对 PDF/图片生效。省略或 JSON `null` 时按 `standard -> basic -> flash -> advanced` 选择，仅开放 advanced 时也可使用默认值。所有服务均支持 OFD/EPUB/Office/HTML/MHTML/CSV/TSV 等现有原生格式，固定使用 flash，不检查公开列表中是否有 flash。非法枚举或空字符串仍报错。完整规则见 [Tasks](https://opendatalab.github.io/MinerU/zh/usage/tasks/#tier-selection)。

### 自动推荐

省略 `--tier` 等价于 `--tier auto`。启动时取推荐集合的最高档作为上限并展开，运行中不重新选档：

| 设备结论 | 进程可用逻辑核数 | 启动上限 | PDF/图片公开集合 | 请求默认档位 |
|----------|------------------|----------|------------------|--------------|
| GPU | 不限 | advanced | 全部四档 | standard |
| CPU | 至少 12 | standard | `flash,basic,standard` | standard |
| CPU | 4–11 | basic | `flash,basic` | basic |
| CPU | 不足 4 | flash | `flash` | flash |

CPU 数沿用进程可用逻辑核数，考虑亲和性和 Linux cgroup 配额。计数失败回退 1 核并给出警告，不影响已确认的 GPU 结果。CPU 不自动开放 Advanced。显式上限可以覆盖推荐，随后仍执行正常依赖预检。

自动推荐先解析有效小模型后端。Torch（包括 auto 最终选择 Torch）使用经过可用性验证的 CUDA/ROCm、MPS、XPU 等加速设备，开放全部四档；显式 CPU、设备不可用或探测失败时按 CPU 核数推荐。该分支不调用 ONNX 选型、不下载校准模型或改写其配置/记录。

ONNX 分支直接调用现有设备选择入口，不再进行独立的显卡库存初选或显存检查；ONNX auto 的独显容量检查在设备选型内部完成。无论 CPU 核数多少，均在发布服务能力前完成适用选型：GPU 开放全部四档，CPU 按表中核数规则推荐。不受支持平台的 CPU 回退由 ONNX 入口处理，不额外探测 Apple Metal。显式 `--tier` 和 Python 精确集合跳过自动推荐。

推荐、llama.cpp 自动模式和默认模型加载统一复用 `resolve_runtime_device()` 的不可变进程快照，不读取 llama 专用参数，也不增加显卡匹配或独立测速。推荐自身不增加显存检查；ONNX auto 的独显容量不足或未知会先选择 CPU，再按 CPU 规则推荐；`hardware detect --json` 为兼容保留 `gpu_memory: null`。

启动选型继续遵守 `model.onnx_device`：`auto` 才按设备策略决定是否测速，显式或已保存的 `cpu/gpu` 不强制重新校准。Windows 确认的独显，以及 Linux 通过兼容检查、由 Vulkan 确认并限制到相同型号的独显，在 auto 下总显存四舍五入后至少 6 GB 才跳过 OCR 校准；不足或未知直接使用 CPU，不再尝试集显或校准。首次真实 GPU 会话成功后才保存 GPU 偏好，容量回退不写回配置。集显或类型无法确认的候选继续按 0.8 阈值测速。需要测速时会按正常模型生命周期准备或下载 OCR rec 权重，并复用已有进程缓存、文件锁、采样阈值及失败回退。校准子进程的总时限为 15 秒，含 [Intel DirectML 慢启动恢复](../onnx-device.md#intel-dml-recovery)，不含模型下载和准备时间。校准失败或结果不稳定不会阻止后续推荐，但不作为 GPU 胜出证据。

实际 OCR 校准把证据保存在 `<配置文件路径>.onnx-calibration.json`。自动推荐直接采用本次设备结论，历史记录只供诊断，不额外要求有效性能证据。显式或已保存的 `gpu` 只要实际选型为 GPU 就开放全部四档；本次 CPU 或失败结果不会被静态库存覆盖。之后 `/v1/tiers` 和默认设备决策在进程生命周期内固定；配置写回不会改变当前模型缓存。

远程 VLM 配置不自动扩大推荐上限，也不增加 VLM 性能测试。上述 OCR 选型不要求 `--preload-models`；该参数仍另外控制完整模型或 VLM 客户端的提前初始化。

`mineru-kit hardware detect` 使用同一结构化推荐流程；`hardware info` 只读输出诊断报告，详见 [hardware 命令](mineru-kit-hardware.md)。API 工厂的 VLM 配置覆盖也参与推荐，避免与实际运行配置不一致。

### 内嵌部署与 SaaS

Python 工厂保留 `create_app(tiers={"standard"})` 的非空精确集合接口。这里的集合只约束 PDF/图片：上述服务只发布 standard，却仍能解析原生文档并返回实际 flash 结果。`tiers=None` 使用硬件推荐上限。空集合、裸字符串和未知档位均报错。

SaaS 可按共同契约仅发布 standard，原生文档由同一服务解析。无需新增原生能力声明、额外请求字段或本地补充服务。Router 对原生文件仅检查 worker 健康状态、来源和输出格式，转发时省略 tier；PDF/图片继续携带已确定的档位。

### 参数与托管迁移

`--tiers`、`--no-flash`、`--no-advanced` 均不接受，也不保留别名。

| 原完整集合 | 新启动上限 |
|------------|------------|
| `--tiers flash` | `--tier flash` |
| `--tiers flash,basic` | `--tier basic` |
| `--tiers flash,basic,standard` | `--tier standard` |
| `--tiers flash,basic,standard,advanced` | `--tier advanced` |

非连续精确集合只用于 Python 工厂或部署方自己的服务配置，不能通过本地 CLI 表达。原 `--tiers standard` 只开放 standard，与新 `--tier standard` 的上限展开语义不同。

WebUI、Router、Doclib 的托管 standard 均只开放到 standard，不再隐含 advanced；需要时显式配置 advanced。WebUI 和 Router 默认配置为 auto，Doclib 仍为 standard。Doclib 的 `parse_server.local.managed_tier` 支持 basic、standard、advanced，其原生执行路径保持现状。Advanced 的模型检查与下载使用 Standard 模型配置。

## 4. self-hosted 与 managed

`mineru-kit api-server` 对用户只对应 self-hosted 场景。

- self-hosted：用户自行启动，doclib 或其它客户端连接指定 URL
- managed：由 `mineru server` / doclib 在运行时拉起和停止 parse-server 进程

managed 是生命周期管理方式，不是用户直接执行的命令模式。

## 5. Usage

启动示例：

```bash
mineru-kit api-server
mineru-kit api-server --tier auto
mineru-kit api-server --tier standard --port 8000
mineru-kit api-server --tier advanced --preload-models
mineru-api --tier basic
python -m mineru.parser.api_server --tier flash
```

Standard/Advanced 上限复用 Standard 模型配置，Basic 上限使用 Basic 配置，共享模型只预加载一次。原生文档始终保留独立 Flash 执行路径，内部 Flash 能力不会额外开放 PDF 的 Flash 请求。

OCR 模式通过每次 `POST /v1/tasks` 请求的 `ocr_mode` 设置，可选 `auto`、`txt`、`ocr`，省略时为 `auto`。启动参数 `--ocr-mode` 已移除，传入会报错；Python `create_app()` 同样不再接受该参数。

模型默认在首次解析时懒加载。`--preload-models` 会在 Basic、Standard 或 Advanced 服务启动时提前初始化所需模型或 VLM 客户端，并在失败时让能力接口返回明确错误；该参数对 Flash 无操作，但 Flash OCR 首次使用时仍需要小模型资源。Doclib managed parse-server 会自动启用模型预加载。

### 执行超时

`--task-timeout` 控制每个文件的实际执行期限，默认 `3600` 秒，必须为正整数；Python 工厂对应 `task_timeout_seconds`。计时从取得执行名额开始，包含解析和产物打包，不包含上传、排队、下载及启动预加载。
超时后任务进入失败终态、服务拒绝继续接单；独立 API 不自行杀死宿主，由部署方重建。Router 托管模式另有父进程监督，即使 API 事件循环或取消清理挂起，也能回收整个 worker 并恢复。

### 空闲自动卸载模型

`--model-idle-timeout`（对应环境变量 `MINERU_MODEL_IDLE_TIMEOUT_SECONDS`、Python 工厂参数 `model_idle_timeout_seconds`）控制无在途任务时自动卸载缓存模型的空闲时长，默认 `0`（禁用）。
设为正数后，服务在完成最后一笔任务（或启动预加载）且持续空闲满该秒数时，会自动释放该应用持有的本地小模型与 VLM 运行时并回收可用设备缓存；若启用了 `MINERU_MALLOC_TRIM`，还会一并尝试归还 Linux 空闲堆页。卸载期间服务保持健康；新请求到达时会等待正在进行的卸载收尾，再按需懒加载模型继续解析。

### 服务日志级别

`mineru-kit api-server`、`mineru-api` 和 `python -m mineru.parser.api_server` 均支持 `--log-level`，
可选 `critical`、`error`、`warning`、`info`、`debug`、`trace`，大小写不敏感。未显式传入时使用全局
`log.level`（默认 `info`，可被 `MINERU_LOG_LEVEL` 覆盖）。该参数仅控制服务侧日志：Uvicorn 的启停、
HTTP 访问、ASGI 日志和 API 服务自身日志。模型加载/解析阶段的 Loguru 默认 stderr sink 不受该参数
影响，始终跟随全局 `log.level`（即 `MINERU_LOG_LEVEL` > YAML `log.level` > 默认 `info`）；宿主程序
显式添加的 Loguru sink 和 tqdm 进度条同样保留各自原有设置。

```bash
mineru-kit api-server --log-level warning
mineru-api --log-level error
python -m mineru.parser.api_server --log-level debug
```

Doclib（包括命令行解析时使用的本地服务及自动重启）、Gradio 和 Router 自动拉起的 api-server
均显式使用 `--log-level warning`，保留警告与错误并隐藏服务 info 日志（含每条 HTTP 请求的访问日志）；
这些托管子进程的模型/解析日志仍由 `MINERU_LOG_LEVEL` 控制，例如排障时设
`MINERU_LOG_LEVEL=debug` 后启动 `mineru-kit webui`，可在控制台看到模型 DEBUG 日志而不会被
HTTP 访问日志刷屏。连接外部服务时，其日志级别由服务部署者控制。
`mineru-kit parse` 的本地模式直接调用 parser，不启动 api-server。

### 使用远程 MinerU VLM 服务 {#remote-vlm}

```bash
mineru-kit api-server --tier standard --vlm-server-url http://127.0.0.1:30000/v1
mineru-api --vlm-server-url https://vlm.example.com/proxy/v1 --vlm-model mineru-model --preload-models
```

两个命令和 `python -m mineru.parser.api_server` 支持相同的连接参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--vlm-server-url` | 空 | 远程服务地址，空值选择本地 VLM |
| `--vlm-api-key` | 空 | 远程 VLM 服务的 Bearer Key |
| `--vlm-model` | 空 | 上游模型名；为空时通过 `/v1/models` 唯一发现 |
| `--vlm-http-timeout` | 600 | VLM HTTP 读写超时，单位秒，必须为正整数 |
| `--vlm-max-concurrency` | 100 | VLM 推理请求并发，必须为正整数 |

表中为未配置时的默认值。命令行只覆盖显式传入的字段，其余读取全局 `model.vlm`；
环境变量覆盖 YAML。详见 [远程 VLM 配置](../config.md#remote-vlm)。例如：

```bash
export MINERU_MODEL_VLM_SERVER_URL=http://127.0.0.1:30000/v1
export MINERU_MODEL_VLM_API_KEY=your-vlm-key
mineru-kit api-server --vlm-http-timeout 120 --vlm-max-concurrency 16
# 本次启动覆盖全局地址，恢复本地 VLM：
mineru-kit api-server --vlm-server-url ""
```

`--api-key` 认证解析 API 的调用方，`--vlm-api-key` 认证 API server 对上游 VLM 的请求，
两者独立。远程连接只用于 Standard/Advanced 的 VLM 推理，仍需本地 Hybrid 模型；
启动依赖预检不要求本地 VLM 引擎。Basic/Flash 不会连接远程 VLM。

启用 `--preload-models` 时，Standard 服务连接上游进行模型发现或校验，并预加载本地
Hybrid 模型；否则上游连接推迟到首次 Standard/Advanced 解析。连接、认证或模型校验失败
通过已有预加载错误或解析任务错误返回，不自动回退本地 VLM。推理重试继续使用底层默认设置。

Python 可使用 `create_app(vlm_config=VlmConfig(...))` 完整覆盖全局配置。配置由服务实例
传入其任务，不写回全局设置。此功能不增加 HTTP 请求字段；`/v1/models` 和 `/v1/tiers`
继续发布 MinerU 逻辑模型及质量档位，上游 serving 模型别名仅用于推理请求。

启动完成后，HTTP API 不暴露 backend。`GET /v1/tiers` 也不新增 backend 字段；调用方如需推断实现，只能从 `current_model` 做弱推断。

裸 `vlm` / `hybrid` 不是合法的 api-server 启动 backend；它们只可作为 Middle JSON 来源标记或内部分类概念。

正式参数分层：

### 稳定公开参数

- host / port
- tier，单值 `auto` / `flash` / `basic` / `standard` / `advanced`
- preload-models
- API key
- vlm-server-url / vlm-api-key / vlm-model / vlm-http-timeout / vlm-max-concurrency

### 稳定解析参数

- disable-image-analysis
- concurrency
- upload-dir
- retention-seconds（默认 86400 秒，0 关闭自动回收）
- url-timeout
- allow-http-source

### 专家参数

- 当前 `mineru-kit api-server` 命令层不暴露 `--backend`

`--reload` 不进入正式命令设计。

本地 api-server 默认监听 loopback。它可以通过 `--api-key` 设置固定 API Key；默认不设置 API Key。设置后，客户端必须发送 `Authorization: Bearer <api-key>`。

URL 来源仅允许公网单播目标。worker 校验全部 DNS 地址并固定连接已校验的 IP，内网、回环、
链路本地、云元数据和特殊地址返回逐文件 `unsupported_source` 错误。`--allow-http-source` 仅放行
公网 HTTP。URL 下载使用直连并拒绝重定向，环境代理对此下载无效，环境 CA 配置继续用于 TLS 校验。
对外部署应配置 API Key 和 worker 出站限制。内网文档可以通过客户端上传。

## 6. API 覆盖范围

`mineru-kit api-server` 目标是实现 v1 API（非 doclib API）中的绝大多数 path。

当前明确排除：

- chat 的两个 path

同时明确不实现：

- doclib 的 `/docs`
- `/parses`
- `/search`
- `/invalidate`

完整设计背景见 [ADR-0017](../decisions/0017-mineru-kit-api-server-command.md)。

## 资源保留、引擎状态与离线文档

API 创建参数 `create_app(retention_seconds=...)`、API/Router 的 `--retention-seconds`
及环境变量 `MINERU_API_RETENTION_SECONDS` 使用同一设置，显式参数优先，默认 86400 秒。
零关闭自动回收；上传的显式 `expires_after` 期限继续生效。每 300 秒扫描一次，已到期资源
立即对新的读取/提交返回 404，磁盘删除可延迟至下一次扫描。任务和产物的保留时间从任务
取消或推理结束后的实际清理完成时计算，排队和运行时间不计入。长时间运行任务已产生的
产物在清理完成前不会到期。

```bash
mineru-kit api-server --retention-seconds 172800
mineru-kit router --retention-seconds 172800
# 持久保留：
mineru-kit api-server --retention-seconds 0
```

源文件的多个名字视图和多个任务共享内容寻址字节。排队、运行、哈希预检、下载、写入
及跨 worker 传输期间保护字节，最后一个引用释放后才允许回收。元数据保持内存模式；
服务重启后旧资源 ID 不恢复，启动扫描只清理超过保留时间的受管无引用文件。一个上传目录
只能由一个 API 服务实例占用；多实例应分别配置目录。Router 同步回收过期路由及源缓存，
等待重试的输入副本清理仍由后台处理，过期资源不重新向用户开放。

明确的本地引擎死亡（例如 vLLM `EngineDeadError`）使健康检查和后续提交返回现有错误
封装及 HTTP 503，错误码为 `engine_dead`。当前任务取消后等清理完成，排队任务失败，
用户主动取消仍为 `canceled`。普通解析错误或远程超时不会判定本地引擎死亡。Router
立即剔除故障 worker；托管进程按现有启停超时重建，失败按 5/10/20/30 秒退避；外部
worker 由其管理方恢复。旧 generation 的未完成任务保留失败快照供查询至到期。

`/docs`、`/redoc`、`/openapi.json` 默认启用，JS/CSS/图标位于 `/docs/assets` 下并来自
安装包。Swagger 的 Bearer 授权和 OAuth 回调支持代理 `root_path`；ReDoc 的品牌图标也
使用本地资源。`MINERU_API_ENABLE_FASTAPI_DOCS=false` 同时关闭文档入口及资源挂载。

Torch 小模型首次初始化时限制 CPU 线程，并传播到后续工作线程。有效 OMP/MKL 显式
配置优先，否则依次使用 `MINERU_CPU_NUM_THREADS`、`MINERU_INTRA_OP_NUM_THREADS`、8。
按 CPU 亲和性及 cgroup 配额裁剪，且不调高已有更低值。单独设置 OpenBLAS 不视为 Torch
线程限制。纯 ONNX/Flash 的启动路径保持惰性加载。

### 文件准备与解析排队

Tasks 使用 waiting-file 表示等待上传、服务端下载或校验，准备完成后进入 pending，取得解析名额后进入 running。
URL 输入由独立准备阶段处理，其并发上限沿用 concurrency；等待解析名额的已准备输入也占准备预算，防止源字节无界缓冲。准备阶段不占解析名额，已上传就绪的文件可以正常执行。
文件 duration_ms 包含实际下载、校验、解析和导出耗时，不包含准备或解析队列等待时间。
