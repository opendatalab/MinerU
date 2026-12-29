# mineru-kit webui

上传、选页、双向定位和下载见 [WebUI 操作指南](https://opendatalab.github.io/MinerU/zh/usage/webui/)。接口的页码语法与历史结果兼容见 [PDF 页码范围规范](../page-ranges.md)。

状态: Implemented

## PDF 预览与版本要求

WebUI 要求 `gradio>=6.32,<7`，以兼容 MinerU 和 DocVortex 要求的 `pillow>=13.0.0`。PDF 预览无需安装 `gradio-pdf`。
PDF 预览使用独立 iframe 和随 `mineru-webui` 分发的 PDF.js 6.3.289，支持连续阅读、翻页、页码跳转、缩放和适应宽度。
核心模块、worker、CMap、标准字体及解码资源均从当前 Gradio 站点加载，预览无需外部 CDN 或 npm。

本地 PDF 选择后使用浏览器文件立即预览完整文档，与上传并行，不从服务端回下载 PDF。
图片上传完成后，服务端立即生成供预览和解析共用的 PDF。普通图片生成单页 PDF，长图触发拆页时生成多页 PDF。
两类输入在解析完成后都保留原有查看器，只更新布局区域并跳到本次解析范围的第一页，保留缩放。
每次切换文档回到第一页并适应宽度；浏览页码不改变解析页范围，翻页和缩放不调用 Python 解析接口。
需要密码或损坏的 PDF 会显示预览错误。文字搜索、编辑、打印和缩略图不在当前预览功能范围内。
原文阅读器与上传文件沿用 Gradio 的认证与文件路由，支持反向代理子路径；自定义挂载仍需传入自己的结果目录 `allowed_paths`。

Gradio 6.32.0 要求 `starlette>=1.0.1,<2` 和 `huggingface-hub>=1.16,<3`，与当前 MinerU 的 Transformers 5 依赖范围兼容。
安装时让依赖解析器同时处理 MinerU 和推理后端，无需为 WebUI 单独提高 Transformers、vLLM 或 LMDeploy 的下限。
UI 也可安装在独立环境，通过 `--api-url` 连接推理服务。

维护预览资源时执行 `python scripts/vendor_pdfjs.py`，脚本会校验固定上游压缩包并生成逐文件 SHA-256 清单。
构建后使用 `python scripts/verify_pdfjs_distribution.py dist/mineru_webui-*.whl` 检查 WebUI 包内的资源和许可证。
如果也构建了 WebUI 源码包，可在命令末尾追加 `dist/mineru_webui-*.tar.gz`。
浏览器样本可用 `python tests/browser/gradio_pdf_fixtures.py output/playwright/pdfjs-fixtures` 生成。

`mineru-kit webui` 提供一个基于 MinerU V1 API 的文档解析界面。它不直接调用旧 `/file_parse` 或 `/tasks` 接口，也不使用 `doclib` 缓存。

## 双向溯源

解析完成后，点击左侧区域可以定位并高亮右侧正文，点击右侧段落、标题、公式、图表主体或有独立坐标的子块可以返回原文区域。
“显示区域框”默认开启。关闭后，区域在悬停或选中时显示。选中文字、点击正文链接及操作折叠控件分别执行对应的正文操作。

跨页合并的段落、列表和表格会记录多个原文区域。点击右侧内容先定位首个来源，选中内容旁的“来源页”按钮可以切换关联原文页。
来源页和左侧查看器的页码输入均使用原文页号，部分页解析不改变完整预览 PDF 的页序。键盘 Tab、Enter 和空格可用于激活区域。

溯源映射由 DocVortex HTML renderer 提供，WebUI 通过浏览器消息完成定位。文件切换、清除及重新转换会重置来源与选中状态。

## 启动

基础包保留两个命令入口。启动界面需要安装与核心包版本一致的 `mineru-webui`。`full` 仅扩展推理能力，`all` 同时包含 `full` 和 `webui`。

```bash
uv pip install -U "mineru[webui]>=4.0,<5"
```

自动启动本地 Router 和唯一的 V1 API worker：

```bash
mineru-kit webui
# 与省略参数等价，自动推荐自托管服务上限
mineru-kit webui --tier auto
# 显式限制最高档位
mineru-kit webui --tier basic
```

连接已有 self-hosted 或 remote V1 API server：

```bash
mineru-kit webui \
  --api-url http://127.0.0.1:16580 \
  --api-key "$MINERU_API_KEY"
```

未指定 `--api-url` 时，Gradio 会托管一个 loopback Router，由 Router 监督唯一的 API worker。worker 继承设备可见性，默认 `--tier auto`，由 API Server 按硬件和有效后端推荐 PDF/图片上限；可显式指定上限。原生文档始终支持并固定 flash。所有文件通过 Tasks 提交 hash 清单，缓存未命中时上传。

未指定 `--server-port` 时，界面由 Gradio 从 `7860` 开始寻找空闲端口；可通过 `GRADIO_SERVER_PORT` 设置起始端口、`GRADIO_NUM_PORTS` 设置尝试数量（默认 `100`）。显式指定 `--server-port 7861` 时只尝试该端口，覆盖环境变量；该端口已被占用则启动失败。界面最终访问地址以启动输出为准，与内部 API server 的端口不同。

## 主要参数

| 参数 | 说明 |
|------|------|
| `--api-url` | 已有 V1 API base URL；不传则自动启动本地 server。 |
| `--api-key` | Bearer API Key；省略时读取 `MINERU_API_KEY`。 |
| `--server-name` / `--server-port` | Gradio UI 的监听地址和端口；省略端口时自动寻找空闲端口。 |
| `--output-dir` | 本地 UI 产物根目录，默认 `./output`。 |
| `--max-pages` | PDF 和拆成多页的图片每次最多可解析的页数。取值为正整数，省略时不限页数。单页图片及其他格式不受此限制。 |
| `--task-timeout` | 托管 worker 的单文件执行期限，单位秒，默认 `3600`，必须为正整数；外部 `--api-url` 模式由远端配置期限。 |
| `--tier` | 自托管 API Server 的上限：`auto`（默认）、`flash`、`basic`、`standard`、`advanced`；指定 `--api-url` 时忽略。 |
| `--concurrency`、`--api-server-concurrency` | 网页与 Gradio API 共用的转换并发数，必须为正整数。托管 worker 使用相同的值，默认 1。指定 `--api-url` 时默认由服务端排队，显式值只限制这份 WebUI。命令行优先于环境变量 `MINERU_WEBUI_CONCURRENCY`。 |
| `--api-server-preload-models` | 在自动启动阶段预加载模型。 |
| `--api-server-disable-image-analysis` | 自动启动 server 时关闭图片分析。 |
| `--enable-example` | 显示当前工作目录 `examples/` 中的示例文件。 |
| `--enable-api` | 暴露 Gradio 转换事件 API。 |

Gradio 只保留 `--tier`，不接受旧名 `--api-server-tier`。Gradio 不接受 `--api-server-no-flash`、`--no-flash`、`--api-server-no-advanced`、`--no-advanced`；传入会报错。独立 API 与 WebUI 的单值托管配置统一表示能力上限，并包含自身和全部较低档位。

指定外部 `--api-url` 时，Gradio 校验 `/v1/health` 和 `/v1/tiers` 后直接使用该服务。公开 tiers 只约束 PDF/图片；原生文档同样上传给远端，不因列表中缺少 flash 而启动本地补充服务或增加 PDF 档位。认证只用于所连接服务，连接或解析失败保持原错误。

## 执行超时与恢复

```bash
mineru-webui --max-pages 20 --preload-models --task-timeout 600
```

执行期限从取得解析名额开始，到解析和服务端产物写出完成；上传、排队、客户端下载及启动预加载不计入。取消后的实际清理仍受监督。
超时请求返回 `task_timeout`，同一旧 worker 上其他未完成请求返回 `worker_restarted`。Router 回收旧进程及模型子进程后重新加载，期间界面显示“解析服务恢复中”。问题文件不自动重试；本地尚未提交的排队请求在恢复后继续。

连续三次启动恢复失败后停止自动重试，并显示恢复失败。已物化到 WebUI 的产物保留；尚未取得的旧 worker 产物不保证可用。
`MINERU_LOCAL_API_STARTUP_TIMEOUT_SECONDS` 继续单独控制模型启动等待，默认 `300` 秒，ModelScope 可保留 `1800` 秒；它不受 `--task-timeout 600` 缩短。

SDK 的 `MinerUApiParser(poll_timeout_seconds=3600)` 控制客户端等待预算；显式 `None` 等待服务端终态。托管 WebUI 使用后者并由 Router 监督执行，外部 API 模式保留一小时客户端等待预算。

## 解析流程

界面一次提交一个文件，[支持的输入格式](https://opendatalab.github.io/MinerU/zh/usage/tiers/#supported-formats)由 `filetypes.PARSEABLE_EXTENSIONS` 决定，包括 PDF/OFD、图片、Microsoft Office、WPS Office、OpenDocument、Apple iWork、RTF、CSV/TSV、LaTeX、EPUB 和网页文档。

解析 tier 使用原生离散滑块选择，上方即时显示当前档位。滑块按 `flash → basic → standard → advanced` 排列，只包含所连接服务发布的 PDF/图片档位。界面与 Tasks 省略 tier 共用 `standard → basic → flash → advanced` 选择规则，仅服务只开放 advanced 时默认选 advanced；仅有一个档位时隐藏滑块，保留固定档位说明。

上传 PDF 和图片以外的原生文档时，显示固定 `flash` 并隐藏滑块，不要求服务在 tiers 中发布 flash。界面记住本会话最后一次未锁定的档位，连续更换这类文件不会覆盖记忆；切回 PDF/图片或清除文件时恢复此前选择。PDF/图片之间切换继续保留当前档位。锁定与恢复同时更新档位标签、页码控件和转换按钮，无需向 Python 发送滑块拖动请求。

原生文档不校验隐藏滑块的位置，实际请求固定走原生解析路径；PDF/图片继续校验位置及服务公开的档位。

上传原始 PDF 时，tier 下方显示“强制 OCR”开关，所有档位（包括 Flash）均可使用。默认关闭，提交 `ocr_mode:"auto"` 自动判断；开启时提交 `ocr_mode:"ocr"`，忽略 PDF 文本层并进行 OCR。更换或清除文件会重置开关，同一文件切换 tier 保留选择。图片与其他格式隐藏开关，提交时固定使用 `auto`。

Gradio 转换事件新增 `force_ocr` 布尔参数，默认 `false`，位于 `raw_page_range` 之后。服务端处理转换事件时仍会检查原始文件类型，非 PDF 即使传入 `true` 也不会强制 OCR。

OCR 模式由每次 V1 解析任务决定；API Server 不再提供启动时的 OCR 配置，Gradio 的 `--api-server-ocr-mode` 及其 `--ocr-mode` 别名已移除，传入会报错。连接外部 V1 服务时，需要该服务支持任务级 `ocr_mode` 字段。

启用 Gradio 事件 API 时，转换事件的 `tier_position` 参数为从 `0` 开始的整数位置，替代原来的 tier 字符串。例如四档齐全时 `3` 对应 `advanced`；远端仅支持 `basic/standard` 时，`0` 对应 `basic`，`1` 对应 `standard`。位置始终按照上述顺序对实际可用档位编号，越界位置会报错。V1 API 的 `tier` 参数仍使用字符串。

上传 PDF 或拆成多页的图片时，所有档位（包括 Flash）都显示页码双滑块，即使总页数未超过 `--max-pages`。轨道覆盖准备好的 PDF 的全部页码，两端对应包含首尾页的连续选区。单页图片及其他格式隐藏控件，提交时忽略隐藏的选区值并解析整个文件。

默认选择全部页；配置 `mineru-kit webui --max-pages 20` 后，100 页 PDF 的初始选区为 `[1-20]`，轨道仍为 `1～100`。选区最多 20 页，允许缩小；只有超限时才联动另一端。例如将右端拖到 40 得到 `[21-40]`，再把左端拖到 15 得到 `[15-34]`，随后把左端拖到 20 得到 `[20-34]`。

两个滑块可以互相越过并实时交换起止角色，拖动过程中始终抓住同一个滑块，不需要松手。显示和提交的范围始终从小到大排列。例如从 `[20-35]` 把原左滑块拖到 40，得到 `[35-40]`；同一滑块继续到 60，按上限联动为 `[41-60]`；不松手退到 30，则得到 `[30-41]`。两端重合表示单页，此时保留原来的角色，直到严格越过才交换；键盘操作遵循相同规则。

更换或清除文件会重置选区与角色。同一 PDF 或拆成多页的图片切换 tier 时保留两个滑块的位置和角色，包括切到 Flash 后再切回。PDF 和图片在页数就绪前暂不可提交。文件准备或页数读取失败时，界面显示错误并禁用转换按钮。

Gradio 转换事件保留 `raw_page_range` 字符串接口，仍接受 V1 `page_range` 语法，例如 `1-5,8,r1`。对 PDF 和拆成多页的图片，省略 `raw_page_range` 时默认解析全部页。若设置了 `--max-pages`，则默认解析前 `min(page_count, max_pages)` 页。显式选区（包括 `all`）超限会返回 `page_range_invalid`。提交端按真实页数复核，直接调用事件也不能绕过上限。该限制不改变通用 Python、V1 API 或 Doclib 的选页规则。

Gradio 首先发现 `/v1/health` 和 `/v1/tiers`，然后通过 `MinerUApiParser` 提交 hash 清单到 `/v1/tasks`、按需上传、轮询父任务并下载逐文件默认 ZIP 结果。解析结果保存为严格 Middle JSON 2.1。

左下角使用与 3.4.5 一致的两列步骤卡片，展示准备请求、检查服务、提交任务、排队、解析中、下载结果、整理输出和完成。文件准备状态来自 V1 的 `waiting-file` 响应；排队状态来自本地任务槽或 V1 的 `pending` 响应，圆点每秒循环更新；不显示前方任务数。每个界面服务仍一次执行一个转换，等待中的会话也会立即显示排队动画。

收到 V1 的 `running` 后开始解析计时，由浏览器本地刷新；收到任务终态时冻结。API 路径的最终完成文案优先使用响应中已有的 `files[0].parse.duration_ms`，包含服务端解析和结果导出/打包，不包含排队、客户端下载和 WebUI 整理输出，因此即使轮询跳过 `running` 也能显示亚秒耗时。HF 等直接调用解析函数的适配层继续使用实际阶段通知之间的计时；缺少 API 耗时字段时也保留这种计时回退。完成数值按两位小数四舍五入，最低显示 `0.01 秒`。两种路径均不承诺该值等同于日志中的纯 `infer` 耗时。界面动画不增加 API 请求，任务轮询仍为每秒一次。

清除、更换文件、同会话重新提交或正常关闭页面会立即停止旧任务的界面状态流，并向该任务所属 V1 服务发送 `POST /v1/tasks/{task_id}/cancel`。每个任务最多发起一次取消，本地执行槽在取消清理结束后释放；已知服务端任务终结时不会再次取消，也不删除已完成产物。创建回执尚未返回时先等待同一次创建取得 ID（整体最多 120 秒），随后取消请求最多等待 5 秒；网络故障可能使远端取消无法确认，此时记录日志。页面关闭联动依赖服务端收到 Gradio unload 事件。HF 进程内适配层没有 HTTP Tasks，仍等待已进入同步 CPU/ZeroGPU 的工作安全结束后释放执行槽。

`MinerUApiParser.parse()` 和 `parse_async()` 提供可选的 `status_callback` 参数，接收公开的 `ApiTaskStatus`（`waiting-file`、`pending`、`running`、`completed`、`partial`、`failed`、`canceled`）。回调在任务提交响应及每次轮询响应后同步调用；回调异常只记录日志。这里的 `completed` 表示服务端任务完成，解析方法仍需下载并构造 `ParseResult` 后才返回。可选的 `duration_callback` 在最终成功响应之后、开始下载之前接收既有文件耗时（浮点毫秒）；缺失或非法耗时不触发回调，回调异常不影响解析结果。该值属于本次调用，不存放在共享 parser 实例或 `ParseResult` 中。

## 结果与下载

结果栏提供两个标签：

- Markdown：实际展示 HTML renderer 的完整输出，保留表格、公式和代码高亮。
- JSON：以只读、可复制的语法高亮视图展示本次保存的 `structured_content.json`，与 JSON 下载包中的内容一致。
  新转换开始、失败、更换文件和清除时同步清空；切换标签不会重新解析或渲染。

Gradio 转换事件在原有输出末尾追加 Structured Content JSON 文本，既有输出的位置保持不变。

下载按钮位于右侧结果栏的标签行最右端，图标右侧按界面语言显示“下载”或“Download”，鼠标悬停或键盘聚焦即可展开菜单。菜单包含 Markdown、JSON、HTML、DOCX、LaTeX、EPUB 和 PDF。下载文件由 Gradio 从本次保存的结果按需生成，不新增 API job 输出格式。Markdown 和 JSON 分别下载独立 ZIP，根目录放置同名 `.md` 或 `.json`，图片放在 `images/`，正文及 JSON 图片字段使用相对路径。JSON 内容使用 Structured Content，不包含 Middle JSON。LaTeX 下载包包含 `.tex` 与 `images/`，可交给 XeLaTeX 使用；Gradio 不自动执行 TeX 编译。预览和下载的单个 HTML 均使用当前 Gradio 服务的图片 HTTP 链接，不嵌入 base64；链接可用性取决于当前服务和任务文件。

图片名称使用从 0 开始的原始页索引和所属父块的 `type/index`，选取部分页面不会重新编号。解析生成的切图统一使用有损 WebP（`quality=90`、`method=0`）。例如，`images/page_1_image_3.webp` 表示原第 2 页、索引为 3 的图片块。整表截图的文件名形如 `page_1_table_3.webp`，表内图片按出现顺序命名为 `page_1_table_image_3_1.webp`、`page_1_table_image_3_2.webp`。代码和算法不生成截图。

Markdown 和 JSON 下载包保留图片原格式，已有的 JPG、PNG 等素材也可保留原扩展名。LaTeX 下载包会将 WebP 转成 PNG 并同步更新 `.tex` 中的引用。历史任务不迁移，重新转换后使用上述命名。

每次选择格式后，按钮会显示“准备中”，文件就绪后自动开始下载，无需再次点击。再次下载时，HTML 根据当前访问地址重新生成，其他格式复用已有文件；生成失败时显示错误并允许重试。清除、更换文件或重新解析会使旧下载请求失效。

每次上传的稳定输入保存在 `output-dir/gradio/sources/<source-id>/`，图片只在此转换一次 PDF。每次解析的 Middle JSON、基础文本产物和图片资源保存在独立的 `output-dir/gradio/<run-id>/`。PDF 输入不生成 `origin.pdf`，结果持久化也不重新生成预览文件。清除或关闭会话会释放无使用者且无成功结果引用的准备文件；成功结果引用的输入沿用输出目录的保留周期。所有路径都限定在各自的源目录或结果目录中。

## 界面语言

MinerU 自定义文案跟随浏览器首选语言：中文（包括 `zh-CN`、`zh-TW` 等）统一显示简体中文，其他语言或无法识别时显示英文。Header、控件说明、页码提示、任务状态及下载提示使用同一规则；文件名、文档正文和服务端原始错误详情保持原文。Gradio 原生控件保留框架自带的国际化能力，上传提示、复制工具栏、页脚等可以按浏览器语言显示日语、法语等其他受支持语言。

强制 OCR 的说明为“忽略 PDF 文本层并进行 OCR”；英文为“Ignore the PDF text layer and perform OCR”。

## 预览与兼容边界

iWork 和 LaTeX 沿用异步原文预览回执，切换或清除文件后丢弃迟到回执。转换成功或失败都保留原文浏览位置。
WebUI 通过 DocVortex 识别单文件 iWork 容器。Pages 优先显示可缩放的内嵌首页。macOS 宿主还会在后台用系统“快速查看”生成全文预览，
按 Quick Look 索引中的阅读顺序合并单页 PDF 并用本地 PDF.js 显示。预览 PDF 随上传租期清理，不参与解析、下载或页码联动。
分页、表格和图片可能与原文有差异。每个进程最多同时生成两份预览，系统命令超时为 15 秒，最多合并 1,000 页、总计 64 MiB 的 PDF 附件。
系统不可用、繁忙、超时或无法生成完整预览时保留首页，不影响转换。

Keynote 优先显示封面，打开幻灯片或没有封面时再由浏览器读取原件并使用 exav 近似预览。Numbers 通过 exav 切换表格，同一工作表可能拆成多个标签。
预览可能缺图、改变版式或显示隐藏幻灯片，不参与解析。Keynote 解析仍跳过隐藏页。

浏览器按 UTF-8 读取单个 `.tex` 或 `.latex` 文件（最多 8 MiB），支持换行和复制，不执行 TeX 或加载外部引用。
超过 512 KiB 或 10,000 行时使用纯文本预览，避免语法高亮和行号占用大量浏览器资源。

Office 类文件（DOC/DOCX、XLS/XLSX、PPT/PPTX、现代 WPS Office 的 WPS/ET/DPS、RTF、ODT/ODS/ODP）上传后，浏览器从当前 WebUI 读取原文件，使用随包分发的 exav 只读预览，无需将文件链接提供给第三方服务。预览与解析互相独立。Office 原文预览和 Markdown 结果预览均使用 MathJax，以 NewCM 字体将公式渲染为 SVG。特殊符号、图表和嵌入图片可能与原文有差异。

公式引擎、字体、Prism 和 Mermaid 由站点下的 `/_mineru/render/` 路由提供。只有随包分发的公开静态资源允许跨域读取，结果页保留独立沙箱。下载 HTML 保留 DocVortex 的原有外链，上传 HTML/MHTML 的原文也可能引用外部资源。

转换开始、排队、解析和整理输出期间保留当前预览及浏览位置。PDF 和图片成功生成结果后添加溯源浮层，并定位到解析结果的第一页。转换失败也保留当前预览；点击清除会恢复空预览，更换文件会显示新文件的源预览或对应格式提示。

PDF.js 默认沿用上传阶段准备的 PDF。若 V1 服务端对整本或选区重新分页，转换完成后会切换到服务端实际解析的 PDF，标框、标签和双向溯源使用该结果的页索引。WebUI 不因 bbox 重新打开 PDF 补裁素材；解析端负责生成所需图片，打包和恢复边界检查引用完整性。合法的无截图块不要求补图。结果导出只使用已保存语义树与素材，不依赖源文件。

`mineru-webui` 提供为 `mineru-kit webui` 的独立命令名，参数与行为完全相同；旧 HTTP 协议和旧 Gradio 专属参数不再提供。

Gradio 使用 Tasks 能力发现和逐文件 `upload` 描述，固定使用 PUT 上传；仅保存 Middle JSON 和素材，下载菜单从保存的 Middle JSON 按需导出。

## 嵌入宿主的文档操作

自定义应用从 `mineru_webui` 导入 `build_gradio_app` 和 `preview_assets_route`。通过 `gr.mount_gradio_app` 挂载时传入 `app_kwargs={"routes": [preview_assets_route()]}`，将渲染资源挂在相同的子路径下。

`mineru_webui` 公开导出 `GradioDocumentIO` 协议。调用 `build_gradio_app()` 时可通过关键字参数
`document_io` 注入宿主实现，统一接管 `prepare_source()`、`pdf_page_metadata()`、`effective_page_range()` 和
`persist_parse_result()`。`prepare_source(path, *, source_id, output_root)` 返回公开的 `PreparedSource` 路径记录，图片转换和 PDFium 生命周期由此边界隔离。默认实现使用进程内工作线程；上传准备独立于模型解析槽，同一选择的并发准备会合并。

界面页数回调与转换服务共享同一实例，各应用之间互不影响。选页与持久化仍在工作线程中执行，
取消必须等待同步工作结束后再释放转换槽。实现的构造过程应只定义行为，不启动进程、打开 PDF 或加载模型。

HF Demo 使用该接口将输入准备、页数、选页与持久化委托 CPU sidecar，生产与预检共用界面构建入口，不再替换 Gradio 模块函数。
HF 适配代码要求支持此协议与 `document_io` 参数的 MinerU；跨越该接口升级边界时，应成对更新或回滚宿主与 MinerU。
