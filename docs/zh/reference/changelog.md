# 更新日志

本文档记录 MinerU 项目的版本更新历史、主要能力演进和重要兼容性变动。

## 4.5.8

- **混合方向扫描件。** 横放的表格转正后，MinerU 会回到原图核对疑似被转歪的页码，减少将正向页码 `089` 误读为 `680` 的情况。[#6003](https://github.com/opendatalab/MinerU/issues/6003)
- **PDF 表格。** 利用表格线、行底色和文字位置找回漏检的表格，修复部分表格被拆成两段或末行落在表格外的问题。
- **正文和标题。** 减少相邻段落或分栏交界处的重复文字。扫描件解析时，利用 OCR 复核容易漏掉的正文和小标题。

使用 WebUI 时，请将 `mineru` 和 `mineru-webui` 一起升级到 4.5.8。

[完整变更](https://github.com/opendatalab/MinerU/compare/mineru-4.5.7-released...mineru-4.5.8-released)

## 4.5.7

现在可以直接将现代 WPS Office 文档、Apple iWork 单文件和 LaTeX 源码转成 Markdown 和结构化数据，无需先转成 PDF。

- **新增输入格式。** Flash 支持未加密且与 Microsoft Office 兼容的 WPS 文字、表格和演示文件（`.wps`、`.et`、`.dps`），以及未加密的现代 Pages、Numbers 和 Keynote 单文件。LaTeX 支持不超过 8 MiB 的 UTF-8 单文件（`.tex`、`.latex`），解析时不运行 TeX，也不加载外部文件。[输入要求](../usage/tiers.md#native-document-inputs)
- **批注和备注。** Word 批注及回复可从正文跳转到页末查看。Keynote 跳过隐藏幻灯片，保留演讲者备注。**分享前请检查导出内容，其中默认包含批注作者、已解决的批注和演讲者备注。** 已入库的 Word 文档可用 `mineru parse report.docx --force` 更新批注和搜索索引。
- **扫描件和多语言 PDF。** 优化页面矫正和文字、公式的局部裁切，减少矫正后表格边缘多出的单元格。Basic 在文本模式下优先用 PDF 可见文字回填表格，减少西里尔字母等被 OCR 误改的情况。修正从右到左书写的文本片段顺序，避免被裁掉的表单文字混入标题。[#5982](https://github.com/opendatalab/MinerU/issues/5982) [#5990](https://github.com/opendatalab/MinerU/issues/5990)
- **WebUI。** 支持离线预览 WPS Office、iWork 和 LaTeX 源码。向下滚动 Markdown 表格时，表头保持可见。未标明表头时固定首行，遇到跨行单元格会保留完整的合并区域。
- **文档库和批处理。** 修复相对路径查找、大批量移除文档和重启后已删除的默认排除规则重新生效的问题。批量解析时，单个文件的页码范围错误不再中断其他文件的处理。

本版要求 `docvortex>=0.11.2,<0.12`。使用 WebUI 时，请将 `mineru` 和 `mineru-webui` 一起升级到 4.5.7。

[完整变更](https://github.com/opendatalab/MinerU/compare/mineru-4.5.6-released...mineru-4.5.7-released)

## 4.5.6

图片、表格、图表和代码现在可以连同题注、脚注一起定位。只需要主体时，文档库截图和结构化导出仍保留原来的裁切范围。

- **原文定位。** 在 WebUI 中选中整组内容可以看到说明文字覆盖的范围。多张子图共用一段图注时，仍可单独点击各张子图或图注。页眉恢复了显示 GitHub 星标数的 Shields.io 缓存徽章，离线时保留项目链接。
- **坐标协议。** Middle JSON 升至 2.1，包括算法在内的视觉块用一级 `bbox` 表示主体及同页已绑定且有坐标的说明。PDF 和 OFD 必须提供主体框。自行裁图请读取 `block.body.bbox`。Content List V1/V2、Structured Content 和 Doclib 截图继续使用主体框。[坐标示例](output_files.md#visual-block-bounds)
- **升级。** 请配套升级 SDK、服务端和 WebUI。本版要求 `docvortex>=0.10.0,<0.11`。Doclib 可直接读取支持的历史缓存。独立保存的旧 Middle JSON 可用原始 Model JSON 2.0 和素材重新生成，或重新解析源文档。[迁移说明](migration_4.md)

[完整变更](https://github.com/opendatalab/MinerU/compare/mineru-4.5.5-released...mineru-4.5.6-released)

## 4.5.5

- **Apple 芯片 Mac。** 修复了使用 MPS 和 `safetensors 0.8.x` 时，首次加载版面模型可能卡住的问题。使用 Python 3.11 至 3.13 的用户现在也能在并行加载前完成预热，避免文档入库或解析服务启动时失去响应。[#5941](https://github.com/opendatalab/MinerU/issues/5941)
- **文档库。** 在监听目录内重命名子文件夹，或将整个文件夹移入、移出监听目录时，文档库会同步更新其中的文件记录，无需手动重新扫描。[#5940](https://github.com/opendatalab/MinerU/pull/5940)

[完整变更](https://github.com/opendatalab/MinerU/compare/mineru-4.5.4-released...mineru-4.5.5-released)

## 4.5.4

带噪点的扫描件现在能更快地生成切图，结果包也更小。本版还修复了文档库并发入库和目录监听恢复时可能遗漏文件的问题。

- **扫描件切图。** 各档位生成的切图统一使用有损 WebP（`quality=90`、`method=0`）。在用户提供的 36 页合成扫描件上，本地测试中切图处理耗时从 2.56 秒降至 0.28 秒，默认结果包合计从 7.12 MB 降至 1.16 MB。实际收益取决于页面内容。有损压缩可能改变细线和色彩边缘的像素。[#5927](https://github.com/opendatalab/MinerU/issues/5927)
- **文档库。** 多个刷新任务同时发现同一新文件时，文档库会一并保存文件哈希和首次解析任务。目录监听因错误中断后会自动重连，恢复时补扫一次，找回中断期间的变更。[#5935](https://github.com/opendatalab/MinerU/pull/5935) [#5934](https://github.com/opendatalab/MinerU/pull/5934)
- **Word 和网页。** 保留 Word 注音对应的正文和 HTML 中直接嵌套的子列表。表格中的空链接或无效链接不再中断 DOCX 导出。本版要求 `docvortex>=0.9.5,<0.10`。[DocVortex 0.9.5](https://github.com/myhloli/DocVortex/releases/tag/v0.9.5)

[完整变更](https://github.com/opendatalab/MinerU/compare/mineru-4.5.3-released...mineru-4.5.4-released)

## 4.5.3

修复 Basic 和 Standard 解析盖章表格时，印章所在区域的文字被图片替换、格线被遮掉的问题。

- **盖章表格。** 印章位于表内或压住表格边缘时，MinerU 会将检测到的印章单独输出，保留原始裁图和印章识别结果。对于能与正文区分的红章，表格识别时会淡化印色，减少章文混入单元格的情况。[#5926](https://github.com/opendatalab/MinerU/issues/5926)
- **跨页续表。** 与表格重叠的印章不再打断原本可以合并的续表。阅读版合并表格，逐页结果保留印章的原始位置和顺序。此版本要求 `docvortex>=0.9.3,<0.10`。
- **公式识别。** 嵌套的 LaTeX 环境在公式首尾被截断时，按嵌套顺序补齐缺失的标签，并正确区分 `align` 和 `align*`。[#5924](https://github.com/opendatalab/MinerU/pull/5924)

[完整变更](https://github.com/opendatalab/MinerU/compare/mineru-4.5.2-released...mineru-4.5.3-released)

## 4.5.2

改进命令行表格显示，方便在窄终端中区分文件，也方便将完整路径保存到文件。

- **终端显示。** 资源列表和服务状态等表格统一采用无边框布局，改善中英文混排时的列对齐。列表中的长路径从左侧省略，优先显示文件名。详情、监控目录和规则中的长字段会换行显示。
- **管道与重定向。** 将表格传给其他命令或写入文件时，保留完整路径，去掉行尾多余的空格。`--json` 输出格式保持不变。

[完整变更](https://github.com/opendatalab/MinerU/compare/mineru-4.5.1-released...mineru-4.5.2-released)

## 4.5.1

改进 Advanced 档的 PDF 版面识别。

- **标题。** 使用 PDF 文本层解析时，如果标题被拆成多个页眉片段，MinerU 会核对每个片段的可见文字和位置，确认后将它们合并为标题。
- **脚注。** 在文本层和 OCR 模式下，MinerU 能识别页面下半部被误当作正文的脚注，也能识别同栏紧随其后的续行，保留原有阅读顺序。
- **表格。** OCR 模式下保留视觉语言模型识别出的表格结构，避免将名单、双栏词条等表格拆成普通文本。

[完整变更](https://github.com/opendatalab/MinerU/compare/mineru-4.5.0-released...mineru-4.5.1-released)

## 4.5.0

### 扫描件、拍照文档和宽幅折页

- **自动矫正页面。** OCR 默认校正页面旋转、倾斜和透视变形。WebUI 定位和 Doclib 截图会将识别区域映射回原页。
- **按折面拆分宽图。** 自动分页识别出至少三个独立折面时，从左到右逐面解析。对符合条件、未经矫正的单页宽图，Standard OCR 会从原图重新裁取小字区域，保留整页的阅读顺序。
- **升级版面检测。** Torch 和 ONNX 均使用 PP-DocLayoutV4。Flash 处理原生 PDF 时，低置信度页面也使用新模型辅助判断版面和阅读顺序。

### Basic 表格、公式与速度

- **自动选择表格识别模型。** Basic 根据表格线和文字分布选择 UNet 或 LynxTSR，更准确地将文字、图片和公式放入对应单元格。
- **缩小模型包。** 默认公式模型换为 PP-FormulaNet Plus-M Lite。与 4.4 相比，Basic 小模型包缩小约一半，ONNX 约 433 MB，Torch 约 412 MB。
- **加快多页解析。** 表格结构识别可与文字识别并行。支持的 GPU 在内存和显存充足时可以同时处理两个页面窗口。

### WebUI、检索与导出

- **离线核对办公文档。** WebUI 可直接预览 DOC/DOCX、PPT/PPTX、XLS/XLSX、ODT/ODS/ODP 和 RTF，支持切换工作表。公式、代码高亮和流程图所需资源随包安装。
- **按正文、标题和作者搜索。** Doclib 改进中文分词、西文重音匹配和多语种检索，升级时自动迁移已有索引。
- **保留段内小图的位置。** 能确定插入位置时，正文中的 `[IMG-1]` 等链接会指向同页小图。PDF 切图和 Basic 表格内切图默认使用无损 WebP。Tasks 和 WebUI 的 LaTeX 压缩包会自动提供 PNG 并更新引用。

### 从 4.4 升级

- **安装。** 按用途选择下方一条命令。`mineru[full]` 只扩展推理能力。嵌入 WebUI 的应用请将导入路径从 `mineru.kit.gradio` 改为 `mineru_webui`，并挂载[预览资源路由](https://github.com/opendatalab/MinerU/blob/mineru-4.5.0-released/webui/README.md#browser-assets)。
- **离线部署。** 4.5 使用独立的小模型目录，旧目录保持原样。联网时运行 `mineru-kit models download --tier basic`。使用 Standard 或 Advanced 时，将下载档位改为 `standard`。详见[模型下载与校验](../usage/model_source.md#offline-models)。
- **集成。** 自定义导出程序请按实际引用读取 `.webp`。原文标框请使用 Middle JSON 的 `extensions.mineru_source_transforms`。详见[输出格式](output_files.md)。可设 `MINERU_MODEL_PAGE_RECTIFICATION=false` 关闭自动矫正，或设 `MINERU_MAX_CONCURRENT_WINDOWS=1` 让 Basic 每次处理一个窗口。
- **运行环境。** DocVortex 要求 `>=0.9.2,<0.10`。Windows x64 改用 `onnxruntime-windowsml`。Linux 的 `full` 使用 vLLM 0.35.x。默认 Docker 镜像使用 CUDA 13.2.1，旧环境请参考 [Docker 部署指南](../quick_start/docker_deployment.md)。

```bash
# CLI、API 和文档库
pip install -U "mineru==4.5.0"

# 包含 WebUI
pip install -U "mineru[webui]==4.5.0"

# 完整推理环境与 WebUI
pip install -U "mineru[all]==4.5.0"
```

[完整变更](https://github.com/opendatalab/MinerU/compare/mineru-4.4.6-released...mineru-4.5.0-released)

## 4.4.6

- 默认 200 DPI 下，常规放大后长边仍不足 1600 像素的 PDF 小页，可根据矢量内容或整页扫描图的实际精度等比放大至长边 1600 像素。已达标页保持原分辨率，Flash 的分类与识别路径不变。
- 移除 `MINERU_PDF_MAX_UPSCALE_DPI` 和 `DOCVORTEX_PDF_MAX_UPSCALE_DPI`。常规放大上限为 320 DPI，符合条件的极小页可超过该值。保留基础 DPI 和自动放大开关，底层 Python 调用可显式传入 `max_upscale_dpi=320` 沿用原上限。最低依赖提升至 DocVortex 0.8.8。
- 在 Apple 芯片 Mac 上使用 MPS 运行 PP-OCRv6 文本检测，减少不同尺寸图像首次推理时的重复编译。macOS arm64 的 PyTorch 最低版本提升至 2.14.0。

## 4.4.0

- **新增长图与长页面 PDF 自适应分页**：自动将网页长截图等纵向长图和超长 PDF 页面切分为接近常规页面比例的多页后再解析。原生 PDF 优先矢量切分，保留文字层与图形；超高表格在完整行边界处分割。命令行、WebUI、API 与 Doclib 统一使用分页结果，WebUI 的预览与双向溯源自动切换到实际解析的 PDF。
- **改善布局检测**：PP-DocLayoutV2 的 Torch 与 ONNX 后端统一使用 Pillow Lanczos 缩放，提高跨后端结果一致性；多个独立子表已覆盖整体表格框时过滤外层总框，减少表格重复输出。
- **修复公式定界符配对**：修复公式识别结果中 `\left`/`\right` 跨花括号分组的配对和数量失衡问题，保留可见分隔符及其上下标，减少公式渲染失败。
- **提升 Router 长时间运行稳定性**：修复任务租约续期导致的 HTTP 连接池耗尽，为续期请求设置读取期限，并将 worker 健康探测隔离到独立连接池，避免高负载下服务失去响应。API 客户端未指定页范围时不再提交空的 `page_range`。
- **兼容 Transformers 5.26+**：加载布局模型时关闭默认启用的 Hub kernels，避免离线或受限网络环境下在线校验失败。
- **改版文档站**：重新设计文档站主题，新增在线演示选择页，完善快速开始与 Windows 安装指南；WebUI 页头新增文档入口。

**依赖更新**：DocVortex 最低版本提升至 `0.8.1`；vLLM 版本范围调整为 `>=0.29.0,<0.31.0`，Docker 基础镜像更新至 `vllm/vllm-openai:v0.30.0`。

**兼容性提示**：长页面分页默认开启，可设置 `MINERU_LONG_PAGE_PAGINATION=off` 关闭，或通过 `MINERU_LONG_PAGE_MAX_HEIGHT_PX` 调整单页高度上限（默认 `3400`）。发生分页时，Tasks 默认结果包附带 `pagination/source.pdf` 与 `pagination/plan.json`，记录实际解析的 PDF 及其与源页的映射。Docker 镜像的 GPU 要求提升至 Turing 及以上架构（Compute Capability ≥ 7.5）。

升级 / Upgrade

```bash
pip install -U "mineru==4.4.0"
```

[完整变更 / Full changes](https://github.com/opendatalab/MinerU/compare/mineru-4.3.0-released...mineru-4.4.0-released)

## 4.3.0

- **增强 Flash 原生 PDF 解析**：基于逐页伪置信度自动回落，样本中约 7% 的页面使用布局模型，以较小的额外性能开销显著提升困难页面的解析精度。
- **PDF 小页面自适应渲染**：根据页面尺寸自动提高渲染分辨率，改善小幅面文档的识别效果。
- **改善表格解析**：优化表格结构与单元格文本恢复，自动处理换行文本拼接，支持保留原生粗体、斜体样式。
- **优化 WebUI**：新增原文与解析结果的双向滚动联动，支持启动时配置转换并发数。
- **新增命令行更新提示**：后台检查并提示新稳定版，不阻塞命令执行，支持按需关闭。

**依赖更新**：DocVortex 最低版本提升至 `0.7.2`。

## 4.2.3

- **新增单文件执行超时与托管恢复**。WebUI、Router 和 API Server 支持 `--task-timeout`，默认 `3600` 秒，从取得解析名额开始计时，覆盖解析和服务端产物打包。超时任务返回 `task_timeout`，独立 API 停止接收新任务，由部署方重建服务。Router 通过父进程监督回收超时 worker 及模型子进程，并重新启动服务，即使执行线程、事件循环或取消清理挂起也能触发恢复。
- **改善 WebUI 恢复体验与进程清理**。本地 WebUI 由 Router 托管唯一 worker，恢复期间显示状态，尚未提交的排队请求在服务就绪后继续。旧 worker 上其他未完成请求返回 `worker_restarted`，问题文件可手动重试。完善 Windows 进程树、临时目录与控制通道回收，明确报告模型预加载失败，并在连续三次启动恢复失败后停止自动重试。
- **修复 Doclib 全文检索被图片载荷挤占**。构造检索文本时提取正文、公式和图表说明，再应用字符预算，避免内嵌图片的 base64 内容占满索引而遗漏正文。升级后从解析缓存重建已有索引，并保留跨页内容续接。缓存不完整的文档会记录迁移原因，补齐缓存或重新解析后重启 Doclib 可继续迁移。
- **提前检查 vLLM 与 Transformers 兼容性**。启动引擎前识别 `vllm<0.29.0` 与 `transformers>=5.23.0` 的不兼容组合，并给出升级 vLLM 或调整 Transformers 版本范围的明确提示，减少模型加载阶段难以定位的失败。
- **更新 DocVortex 依赖**。最低版本提升至 `0.6.24`，同步原生文档解析与共享渲染能力的改进。

**配置提示**。Router 的 `--worker-tier` 默认改为 `auto`，由各 worker 根据自己的设备环境确定档位上限。需要固定上限时可显式指定 `flash`、`basic`、`standard` 或 `advanced`。`--task-timeout` 必须为正整数，上传、排队、客户端下载及模型启动预加载各自使用独立的等待与生命周期设置。

## 4.2.2

- **完善本地 VLM 引擎的故障传播与生命周期管理**。统一消费 LMDeploy、vLLM、llama.cpp 和 MLX 的公共健康与失效契约；确认引擎失效后停止复用缓存实例，并通知关联宿主，避免把全局故障当作普通识别失败而静默降级。普通单片识别失败仍保留既有回退。
- **增强解析服务的健康检查与任务清理**。周期探测已加载且支持健康检查的运行时；暂时不可用时拒绝新推理，恢复健康后重新开放。确认引擎死亡时，健康与能力接口返回明确错误，运行及排队任务按既有边界清理，恢复由宿主管理。完善关闭期间的在途探测、取消和资源释放顺序。
- **修复批量解析的输入与错误处理**。使用内容签名和容器识别验证文件，避免 Office 锁文件阻断后续文档，同时保留名称以 `~$` 开头的合法文档。明确的损坏、加密、资源限制、输入缺失及权限错误记录为单项失败并继续；引擎、服务或输出故障停止后续处理。摘要分别报告成功、跳过、失败和未处理数量，部分失败返回非零退出码。
- **修复批量输出路径判断**。目录和多文件输入始终采用目录输出，只有一个文档时也保持相同语义。支持已有或新建的 `results.v1`、`results.md` 等带点目录，拒绝将批量结果写入已有普通文件；显式单文件输出继续支持覆盖目标文件。
- **明确阅读与导出的职责**。`mineru read` 的 Markdown 输出用于渐进阅读，保留 stdout、JSON 和续读提示；`--output PATH` 仅用于图片。保存当前文本片段可使用重定向或 SDK，完整导出指定页范围使用 `mineru parse ... -o ...`，避免把受阅读预算限制的片段误当成完整产物。
- **改善服务启动与退出体验**。服务成功监听后打印可直接访问的 API 文档地址；正常 Ctrl+C 退出不再显示中断堆栈。移除未实现的 webhook 能力声明及对应文档。
- **更新运行时依赖**。最低版本调整为 `mineru-llama-cpp 0.2.1` 和 `mineru-vl-utils 2.0.9`，与本次公共生命周期契约保持一致。

**兼容性提示**。原有 `mineru read <locator> -o part.md` 需要改为 stdout 重定向或 SDK 保存；需要完整产物时使用 `mineru parse <path> --pages <range> -o result.md`。批量调用方应根据新的结果摘要和退出码区分完整成功、部分失败和全局中止。

## 4.2.1

- **修复 Doclib 截断续读遗漏内容**。Markdown 文档或单页读取在 `context=0` 时，达到长度限制后通过 `next_request.locator` 与 `next_request.after` 继续读取当前页的剩余内容，读完后再建议下一页。CLI 续读标记和 SDK 文档同步更新。
- **完善托管解析服务的故障恢复**。连续启动或重启失败达到上限后停止自动重试，并清理残留进程。重新设置托管模式或档位、重启文档库服务后可再次尝试恢复。切换模式、档位及关闭服务时，完善旧进程和控制通道的回收。
- **修复 Windows 托管服务端口探测**。按照服务实际绑定行为检查端口，在非严格端口模式下跳过已占用或被系统保留的端口，减少探测成功后仍无法启动的问题。
- **改善文档库服务的优雅退出**。通过宿主停机回调执行生命周期清理，使 Windows 关闭流程也能回收后台任务、托管解析进程和数据库资源。
- **修复 Windows GPU 显存信息缺失**。完善 DXGI 与硬件库存的 PCI 地址匹配，在同型号设备条目存在歧义时保留一致的显存和设备属性，提高硬件诊断信息的完整性。
- **修复原生 PDF 正文缺失**。接受因浮点误差接近 360° 的正常文本方向，避免水平文字在原生文本回填时被错误过滤。

**集成提示**。嵌入式 Doclib 宿主需要设置 `shutdown` 回调以支持关闭接口，缺少回调时返回 `service_unavailable`。标准 `mineru server` 入口已配置该回调。

## 4.2.0

MinerU 4.2.0 重点升级 WebUI 交互与结果溯源，改善复杂 PDF、公式和表格的解析质量，并完善设备选择、模型缓存、服务管理与输入安全。以下为相对 4.1.0 的累计更新，包含 4.1.x 期间已发布的改进。

### WebUI 交互与结果溯源

- **新增原文与结果双向定位**：点击 PDF 或图片中的区域，即可定位并高亮对应的解析内容；点击结果中的段落、标题、公式或图表，也可返回原文位置。跨页合并内容支持切换来源页。
- **增强布局可视化**：合并后的段落、列表和表格可关联多个原文区域，并通过连线展示合并关系，方便检查阅读顺序、内容归属和跨页合并结果。
- **新增结果目录导航**：根据标题生成可折叠目录，支持快速跳转到对应内容。
- **重新设计上传区域**：集中呈现文件选择、拖放、粘贴、文件类型、上传进度和取消操作，让上传过程更清晰。
- **重做档位与页范围控件**：采用更紧凑的布局，优化选择与拖动体验，并展示解析服务的 CPU/GPU 运行状态。
- **加快 PDF 预览**：选择本地 PDF 后，浏览器直接预览完整文档，并行完成上传，减少预览等待和重复传输。
- **保持解析前后的预览状态**：解析完成后复用已加载的查看器，保留缩放状态，并以叠加标框展示布局结果。
- **减少重复处理**：复用已准备的输入文件、语义结果和素材，减少原文 PDF、布局 PDF 及预览文件的重复生成，加快结果预览与导出。

### PDF、公式与表格解析

- **改进行内公式识别**：Standard/Advanced 在 PDF 原生文本路径中，使用 VLM 识别表外行内公式区域；识别结果为空或无效时，保留局部公式识别模型回退。
- **保护脚注公式并改进页边区域处理**：修复脚注公式被错误改标或过滤的问题，减少公式、编号与正文之间的归属错误。
- **改进嵌套与重叠区域处理**：优化重复区域筛选与合并范围，减少重复文本和过度合并；修正图内标注的归属，并改善合并图片的阅读顺序。
- **统一布局检测行为**：恢复 ONNX 与 Torch 后端的逐类输出阈值，提高不同后端处理结果的一致性。
- **改善原生文本恢复**：完善空 ToUnicode 映射下的字符恢复，并在后置 OCR 和失败恢复后清理残留的 Unicode 私用区字符，减少缺字和乱码。
- **保留仿斜体正文**：修复整行字符经过倾斜变换时，正常正文被误判并丢失的问题。
- **修复旋转页面中的表格方向判断**：结合页面旋转信息解释原生文字方向，减少表格被错误旋转的问题。
- **保持表格内图片与公式完整**：避免表格恢复过程中将图片、公式拆散，或错误分配到多个单元格。
- **改善跨页表格输出**：保留单元格拼接处的文本边界，完善空白续接、稀疏空白行和共享跨行单元格的处理。

### 原生文档解析

- **利用 Tagged PDF 结构语义**：Flash 原生 PDF 文本解析可利用 Tagged PDF/PDF/UA 文档中的结构信息与阅读顺序；未覆盖或不可信的内容继续由几何规则处理。
- **改进段落续接**：结合缩进、句末位置等页面证据，改善大写字母开头的续接判断，以及跨页、跨栏段落合并。
- **改进原生表格恢复**：修复异常字形边界导致的行划分错误，以及部分数字表格中跨行单元格的归属问题。
- **改善字体粗细判断**：增强嵌入字体的字重解析，减少正常正文被误判为粗体的情况。
- **改善 Office 图片异常处理**：对部分超出图片处理资源限制的内容使用占位表示，避免单张图片导致整份文档解析失败。

### 设备选择、档位推荐与硬件诊断

- **统一进程内的设备选择**：模型加载、自动档位推荐和 llama.cpp 自动模式共享已确定的运行设备，减少重复探测与不同入口之间的行为差异。
- **改善多显卡识别**：通过物理 PCI 地址关联 Windows GPU 与显存信息，提高多显卡及同型号设备的匹配准确性。
- **调整自动档位推荐**：根据小模型后端实际选择的设备推荐档位。GPU 可开放全部档位；CPU 可用逻辑核数达到 4 核时开放 Basic，达到 12 核时开放 Standard。
- **完善 ONNX 独显自动选型**：Windows/Linux 自动模式增加独显总显存检查。总显存按 GiB 换算并四舍五入后达到 6 及以上，才直接选择 GPU；容量不足或无法确认时使用 CPU。
- **增加设备状态查询**：解析服务健康接口可返回已初始化的 CPU/GPU 运行状态，查询本身不触发设备选择。
- **加快硬件诊断**：并行执行隔离的运行时探测，按节输出报告；统一容量显示与设备摘要，并在 JSON 中保留完整诊断信息及候选设备的选择原因。
- **加快 CLI 帮助与版本查询**：按需加载命令入口，避免仅查看帮助或版本时初始化运行环境、读取用户配置。
- **改善运行时退出**：完善 VLM 关闭与资源释放，减少进程退出阶段的清理失败。

### Router 与 API

- **新增动态上游节点管理**：支持在运行期间查询、注册和移除远程解析节点，无需重启 Router。
- **支持节点平滑移除**：先停止向节点分配新任务，待已有任务、传输和结果引用释放后，再完成移除。
- **支持 Router 级联**：复用现有 V1 协议与结果租约，支持将下层 Router 作为上游节点接入，便于组织多层服务入口。
- **提供独立管理认证**：动态节点管理使用独立的管理凭证，与解析请求认证分离。
- **修复路径识别并统一文件名校验**：修复 CLI 相对路径和隐藏文件路径的格式识别；统一 Tasks、Router 与同步上传入口的文件名校验，拒绝路径型名称和控制字符。

### 模型下载与缓存校验

- **引入模型文件清单**：为整仓、目录和单文件资源记录预期文件及大小，在缓存复用时检查文件缺失、截断、失效链接和清单异常。
- **支持离线校验**：正常缓存可在不联网的情况下完成校验与复用，无需读取大体积权重文件计算哈希。
- **改善增量修复**：识别缺失或大小不符的文件，在重新下载时修复，并继续复用有效文件。
- **兼容旧完成标记**：旧缓存通过必要文件与分片检查后，可继续离线使用；具备网络条件时，后台核对对应版本的远端元数据并升级文件清单，不更新模型权重。

### 本机认证与输入安全

- **Doclib 增加持久化 Bearer Token 认证**：SDK 默认发现本机服务时自动读取凭证；直接调用 HTTP 接口时，需要携带有效 Token。
- **加强本机凭证保护**：按平台设置并校验 POSIX 私有权限及 macOS、Windows ACL，限制其他账户访问或替换凭证文件。
- **加强 URL 输入的 SSRF 防护**：连接前校验域名解析得到的全部地址，并固定连接已校验的公网 IP，拒绝内网、回环、链路本地、云元数据及其他特殊地址。
- **收紧 URL 输入下载行为**：采用直连方式，不跟随重定向，不使用环境中的 HTTP/HTTPS/ALL 代理设置。
- **执行文档资源限制**：当文档解压或结构展开超出预算时终止处理，覆盖 OOXML 解压、XLSX 合并区域展开等场景；通过 `resource_limit` 返回明确错误，并保留 Tasks 的逐文件失败信息。

### 升级提示

- **直接调用 Doclib HTTP 接口的客户端需要适配 Bearer Token 认证。** SDK 默认发现本机服务时自动读取凭证；显式指定服务地址或 Socket 路径时，需要同时提供 Token。
- **依赖内网 URL、重定向或环境代理下载输入文件的部署需要调整输入方式。** 内网文档可改为通过客户端上传。
- **设备配置变更需要重启相关进程后生效。** 运行设备确定后，在当前进程内保持稳定；ONNX 新增的独显显存门槛仅作用于自动模式。
- 最低依赖版本更新为 **DocVortex 0.6.21** 和 **ModelScope 1.39.1**。

## 4.1.7

- **本机文档库认证**：Doclib 要求持久化 bearer token，SDK 自动读取本机凭证，直接调用 HTTP 接口时须携带 token。凭证文件通过 POSIX 私有权限或 macOS、Windows 原生 ACL 保护。
- **版面检测**：统一恢复 ONNX 与 Torch 的逐类输出阈值，按几何位置将吸收的图片区域放回阅读顺序。
- **原生文档解析**：最低依赖升级至 DocVortex 0.6.13。

## 4.1.2

- **硬件诊断效率与输出**：`mineru-kit hardware info` 并行执行隔离的运行时探测，文本报告按固定顺序逐节输出并刷新；统一容量显示，精简设备与运行时摘要，JSON 保留完整诊断信息并补充 ONNX 只读候选设备及原因。
- **CLI 帮助按需加载**：根帮助、硬件帮助和版本查询不再初始化运行环境或读取用户配置，仅在实际执行命令时加载对应入口。
- **问题反馈表单**：提供独立的中英文表单，精简必填信息，解析档位默认选中“未知”；发布后自动同步最近五个稳定版本供选择。
- **CI 与发布流程**：问题表单变更使用轻量检查，发布重跑仍执行完整测试，避免被后续分支提交取消。

## 4.1.1

- **Windows GPU 识别**：通过物理 PCI 地址关联 GPU 与显存信息，改善多显卡和同型号设备的匹配。
- **llama.cpp 运行策略**：Linux 和 Windows 自动模式复用小模型后端的 CPU/GPU 选择，由 llama.cpp 选择具体显卡；这些平台上的 GPU 主模型默认使用 4 个生成线程，保留用户显式设置。
- **自动档位推荐**：根据小模型后端实际选择的设备推荐档位，不再以显存容量作为准入条件。GPU 可开放全部档位；CPU 可用核数至少 4 核开放 Basic，至少 12 核开放 Standard。默认请求仍按 Standard → Basic → Flash → Advanced 选择；仅开放 Advanced 时才自动选择 Advanced。
- **PDF 文本清理**：原生正文在后置 OCR 和失败恢复后，将残留的 Unicode 私用区字符替换为空格，覆盖基本和补充私用区。

## 4.1.0

- **主流平台与 GPU 自动加速**：默认安装支持 Windows、Linux 和 macOS 上的 CPU 运行，以及 Intel、AMD、NVIDIA 和 Apple Silicon 兼容独显或集显的推理加速。自动选择合适的 GPU 或 CPU；代表性核心推理场景的速度约为 CPU 的 **2～3 倍**。
- **统一 Tasks 异步接口**：以 `/v1/tasks` 替换旧 `/v1/uploads`、`/v1/parse/jobs` 工作流，支持文件清单、URL 输入、缓存免传、逐文件执行与结果下载，以及统一的状态查询和取消操作。详见 [Tasks 接口说明](../usage/tasks.md)。
- **可恢复的同步解析服务**：独立的 `file-parse-server` 提供 `/v1/file_parse`，支持单文件上传和附件返回、等待超时后查询，以及通过请求 ID 恢复已知任务。详见 [file-parse 接口说明](../usage/file_parse.md)。
- **硬件诊断与档位推荐**：新增 `mineru-kit hardware detect` 和 `hardware info`，帮助选择合适的服务档位，并查看设备、运行环境与校准信息。

**升级提示：** Python 支持范围调整为 **3.11–3.14**。此次包含破坏性 HTTP 接口变更，请协调升级服务端、Router、SDK 和客户端，详见 [4.1 迁移说明](migration_4_1.md)。

## 4.0

MinerU 4.0 将多格式文档解析、文档库和服务工具整合到统一工作流，面向文档转换、应用集成和 Agent 阅读。

- **四档解析**：Flash 用于快速预览与索引，Basic 提供基础 OCR/模型解析，Standard 与 Advanced 面向更复杂的版面和更高的质量需求。
- **多格式输入**：PDF、图片，以及 DOC/DOCX、PPT/PPTX、XLS/XLSX、RTF、ODT/ODS/ODP、EPUB、OFD、HTML/MHTML、CSV/TSV。原生文档由 [DocVortex](https://github.com/myhloli/docvortex) 提供解析能力。
- **文档库与 Agent 阅读**：发现文件、缓存结果、搜索内容，按页或块继续阅读，并保留稳定引用位置。
- **独立模型配置**：小模型选择 ONNX 或 Torch；VLM 独立选择 llama.cpp、vLLM、LMDeploy。
- **统一工具入口**：Python SDK、V1 API、无状态批处理、多服务 Router 和基于 Gradio 的 WebUI。
- **结构化结果与渲染**：统一文档模型支持 Markdown、HTML、LaTeX、DOCX、EPUB、PDF、Structured Content、Content List V1/V2 九种渲染目标；各 CLI/API 的导出范围见[输出格式与结果协议](output_files.md)。

PDF 和图片支持四档解析；Office、OpenDocument、EPUB、OFD、HTML/MHTML、CSV/TSV 使用本地 Flash 原生解析。纯文本直接读取，不进入解析流程。默认不会自动将文档上传到官网服务，远程解析需要显式配置。

接口与部署调整见 [4.0 迁移指南](migration_4.md)。

## 3.x 系列版本

- 2026/06/18 3.4 发布

  本次版本更新聚焦于 **pipeline 后端 OCR 能力升级**、**OCR 处理链路优化** 与 **模型下载体验改进**。主要更新内容包括：

  - OCR 模型升级与处理加速
    - `pipeline` 后端 OCR 模型更新至 `PP-OCRv6`，在 OmniDocBench v1.6 评测中，OCR 相关指标提升约 `11%`。
    - 移除 OCR 语言选择中的日语、繁体中文、英语、拉丁文选项，相关场景统一路由到 `ch` OCR 模型，简化模型配置与语言选择逻辑。
    - 优化 OCR 推理与处理链路，OCR 处理速度提升约 `100%`，显著改善批量文档和 OCR 密集型文档的解析效率。

  - 模型下载逻辑优化
    - 新增模型源自动选择能力，首次安装时可根据当前网络环境自动选择更合适的模型源。
    - 下载模型前会优先检查本地已下载的模型缓存文件，命中缓存时可直接复用，减少重复下载和不必要的远端请求。
    - 更多模型源配置、自动选择策略与本地模型使用说明，请参考 [模型源说明](https://opendatalab.github.io/MinerU/zh/usage/model_source/)。

  在 3.4 版本，MinerU 进一步提升了 `pipeline` 后端在 OCR 场景下的解析精度与处理效率，同时优化了模型下载、缓存复用和本地配置写入流程，让首次安装、模型更新和多环境部署更加稳定、自动化。

- 2026/06/11 3.3 发布

  本次版本更新聚焦于 **Hybrid 解析性能优化** 与 **VLM 模型能力升级**。主要更新内容包括：

  - Hybrid 后端新增 `effort` 解析强度参数
    - 新增 `medium` 与 `high` 两档解析强度，用户可根据解析速度、解析精度和功能需求灵活选择。
    - 在 OmniDocBench v1.6 评测中，`medium` 相比 `high` 综合精度仅降低 `0.13`，但在不同设备和场景下可获得 `35%` ~ `220%` 的解析速度提升。
    - 默认 Hybrid 后端将使用 `effort=medium`，在保持高解析精度的同时显著提升整体解析效率。
    - `medium` 档不支持 `image analysis`（图片/图表分析）功能；如需极致解析精度或启用 `image analysis`，可通过 `effort=high` 切换至高强度解析模式。

  - VLM 模型升级至 `MinerU2.5-Pro-2605-1.2B`
    - 修复 `2604` 版本中存在的多处模型问题，进一步提升复杂文档场景下的解析稳定性。
    - 原生支持多语言 OCR，降低多语言文档解析时对额外语言参数配置的依赖。

- 2026/04/18 3.1.0 发布

  本次版本更新聚焦于**许可协议开放性、解析精度提升与全格式原生支持**。主要更新内容包括：

  - 许可协议升级
    - MinerU 已正式从 `AGPLv3` 切换至基于 `Apache 2.0` 的 [MinerU 开源许可证](https://github.com/opendatalab/MinerU/blob/master/LICENSE.md)。
    - 新的许可方式在兼顾开源协作与商业落地的同时，进一步降低了社区使用和商业化接入门槛，让 MinerU 更容易融入真实业务流程。
  - VLM 主模型升级
    - VLM 主模型正式切换为 `MinerU2.5-Pro-2604-1.2B`，整体解析精度提升至业内领先水平。
    - 新模型现已支持子图切分合并、图像与图表解析、截断段落合并、跨页面表格合并以及表格内图像识别，复杂版面场景下的解析能力进一步增强。
  - 全格式原生解析支持
    - 新增 `PPTX` 与 `XLSX` 原生解析能力。
    - 至此，MinerU 已完整支持图片、`PDF`、`DOCX`、`PPTX`、`XLSX` 全格式解析，为多类型文档统一处理提供了更完整的能力闭环。

  通过 3.1.0 版本，MinerU 在开放性、解析精度和落地能力上进一步提升。新的许可协议降低了社区使用和商业接入门槛，`MinerU2.5-Pro-2604-1.2B` 提升了复杂内容的解析质量，而 `PPTX` 与 `XLSX` 原生解析的补齐，也让 MinerU 完成了主流文档格式的端到端覆盖。

- 2026/03/29 3.0.0 发布

  本次版本更新围绕**解析能力、系统架构与工程可用性**进行了系统升级。主要更新内容包括：

  - `DOCX` 原生解析
    - 正式支持 `DOCX` 原生解析，在无幻觉前提下实现高精度解析。
    - 相较于“先将 `DOCX` 转为 `PDF` 再解析”的传统流程，端到端速度提升数十倍以上，更适合对精度与吞吐均有要求的场景。
  - `pipeline` 后端升级
    - `pipeline` 后端在 OmniDocBench (v1.5) 上取得 `86.2` 分，精度超过上一代主流 VLM `MinerU2.0-2505-0.9B`。
    - 新增表格内图片/公式解析、印章文字识别、竖排文本支持、行间公式序号识别等能力，持续提升复杂文档场景下的解析效果。
    - 在保持高精度的同时，资源占用极低，并继续支持纯 CPU 环境推理。
  - `API / CLI / Router` 编排升级
    - `mineru` 现作为基于 `mineru-api` 的编排客户端运行；在未传入 `--api-url` 时，会自动拉起本地临时服务。
    - `mineru-api` 新增异步任务接口 `POST /tasks`，支持任务提交、状态查询与结果获取；同时保留同步解析接口 `POST /file_parse`，以兼容老版本插件。
    - 新增 `mineru-router`，适用于多服务、多 GPU 的统一入口部署与任务路由；其接口与 `mineru-api` 完全兼容，并支持任务自动负载均衡。
  - 部署与使用体验优化
    - 解决了 `torch >= 2.8` 的兼容问题，基础镜像升级为 `vllm0.11.2 + torch2.9.0`，统一了不同 Compute Capability 的安装路径。
    - 通过滑动窗口优化解析链路，显著降低长文档场景下的内存峰值占用，上万页文档解析不再需要手动拆分。
    - `pipeline` 的 batch 推理支持流式落盘，已完成的解析结果可及时写出，进一步提升长任务处理体验。
    - 完成线程安全优化，全面支持多线程并发推理；配合 `mineru-router`，可一键实现多卡部署，轻松构建高并发、高吞吐解析系统。
    - 完全移除了两个 AGPLv3 模型（`doclayoutyolo` 和 `mfd_yolov8`）以及一个 CC-BY-NC-SA 4.0 模型（`layoutreader`）的使用。

  本次更新不仅是若干功能点的补强，更是 MinerU 在系统能力上的一次关键跃迁。我们重点解决了长文档解析过程中的内存峰值占用问题，通过滑动窗口、流式落盘等链路优化，让超长文档解析从“需要手动拆分、谨慎处理”走向“稳定可跑、规模可扩展”。同时，我们完成了线程安全优化，全面支持多线程并发推理，进一步提升了单机资源利用率与高并发场景下的运行稳定性。在此基础上，基于 mineru-router 与全新的 API / CLI 编排体系，MinerU 已具备一键多卡部署、多服务统一接入、任务自动负载均衡的能力，显著降低了大规模部署难度。至此，MinerU 正在从单一的数据生产工具，进一步演进为面向高并发、高吞吐场景的大规模文档解析基座，为企业级文档数据处理提供更稳定、更高效、更易扩展的基础设施能力。

## 2.7 系列版本

### 2.7.6 (2026/02/06)

- 新增国产算力平台昆仑芯、太初元碁的适配支持。
- 目前已由官方和厂商适配并支持的国产算力平台包括：昇腾、平头哥、沐曦、海光、燧原、摩尔线程、天数智芯、寒武纪、昆仑芯、太初元碁、壁仞。
- MinerU 持续兼容国产硬件平台，支持主流芯片架构，助力科研、政企用户迈向文档数字化新高度。

### 2.7.4 (2026/01/30)

- 新增国产算力平台天数智芯、寒武纪的适配支持。

### 2.7.2 (2026/01/23)

- 新增国产算力平台海光、燧原、摩尔线程的适配支持。
- 跨页表合并优化，提升合并成功率与合并效果。

### 2.7.1 (2026/01/06)

- bug 修复：#4300
- 更新 `pdfminer.six` 依赖版本以解决 [CVE-2025-64512](https://github.com/advisories/GHSA-wf5f-4jwr-ppcp)
- 支持输入图像的 EXIF 方向自动校正，提升 OCR 识别效果。#4283

### 2.7.0 (2025/12/30)

- 简化安装流程，使用 `uv pip install mineru[all]` 即可安装所有可选后端依赖。
- 增加全新后端 `hybrid`，结合 `pipeline` 与 `vlm` 的优势：
  - 从文本 PDF 中直接抽取文本，在文本 PDF 场景原生支持多语言识别，并大幅减少解析幻觉；
  - 通过指定 OCR 语言，在扫描 PDF 场景支持 109 种语言的文本识别；
  - 支持独立的行内公式识别开关，在不需要时可单独关闭以改善结果视觉效果。
- 简化 `vlm/hybrid` 后端的引擎选择逻辑，用户只需指定 `*-auto-engine` 即可自动选择合适的推理引擎。
- 默认解析后端从 `pipeline` 切换至 `hybrid-auto-engine`，提升新用户开箱即用时的结果一致性。
- Gradio 应用增加 i18n 适配，支持中英文切换。

---

## 2.6 系列版本

### 2.6.7 (2025/12/12)

- bug修复： #4168

### 2.6.6 (2025/12/02)

**`Ascend`适配优化**

- 优化命令行工具初始化流程，使Ascend适配方案中`vlm-vllm-engine`后端在命令行工具中可用。
- 为Atlas 300I Duo(310p)设备更新适配文档。

**`mineru-api`工具优化**

- 为`mineru-api`接口参数增加描述性文本，优化接口文档可读性。
- 可通过环境变量`MINERU_API_ENABLE_FASTAPI_DOCS`控制是否启用自动生成的接口文档页面，默认为启用。
- 为`vlm-vllm-async-engine`、`vlm-lmdeploy-engine`、`vlm-http-client`后端增加并发数配置选项，用户可通过环境变量`MINERU_API_MAX_CONCURRENT_REQUESTS`控制api接口的最大并发请求数，默认为不限制数量。

### 2.6.5 (2025/11/26)

- 增加新后端`vlm-lmdeploy-engine`支持，使用方式与`vlm-vllm-(async)engine`类似，但使用`lmdeploy`作为推理引擎，与`vllm`相比额外支持Windows平台原生推理加速。
- 新增国产算力平台`昇腾/npu`、`平头哥/ppu`、`沐曦/maca`的适配支持，用户可在对应平台上使用`pipeline`与`vlm`模型，并使用`vllm`/`lmdeploy`引擎加速vlm模型推理，具体使用方式请参考[其他加速卡适配](https://opendatalab.github.io/MinerU/zh/usage/)。
  - 国产平台适配不易，我们已尽量确保适配的完整性和稳定性，但仍可能存在一些稳定性/兼容问题与精度对齐问题，请大家根据适配文档页面内红绿灯情况自行选择合适的环境与场景进行使用。
  - 如在使用国产化平台适配方案的过程中遇到任何文档未提及的问题，为便于其他用户查找解决方案，请在discussions的[指定帖子](https://github.com/opendatalab/MinerU/discussions/4064)中进行反馈。

### 2.6.4 (2025/11/04)

- 为pdf渲染图片增加超时配置，默认为300秒，可通过环境变量`MINERU_PDF_RENDER_TIMEOUT`进行配置，防止部分异常pdf文件导致渲染过程长时间阻塞。
- 为onnx模型增加cpu线程数配置选项，默认为系统cpu核心数，可通过环境变量`MINERU_INTRA_OP_NUM_THREADS`和`MINERU_INTER_OP_NUM_THREADS`进行配置，以减少高并发场景下的对cpu资源的抢占冲突。

### 2.6.3 (2025/10/31)

- 增加新后端`vlm-mlx-engine`支持，在Apple Silicon设备上支持使用`MLX`加速`MinerU2.5`模型推理，相比`vlm-transformers`后端，`vlm-mlx-engine`后端速度提升100%~200%。
- bug修复:  #3849  #3859

### 2.6.2 (2025/10/24)

**`pipline`后端优化**

- `OCR`速度大幅提升200%~300%，感谢 [@cjsdurj](https://github.com/cjsdurj) 提供的优化方案
- `OCR`模型优化拉丁文识别的准度和广度，并更新西里尔文(cyrillic)、阿拉伯文(arabic)、天城文(devanagari)、泰卢固语(te)、泰米尔语(ta)语系至`ppocr-v5`版本，精度相比上代模型提升40%以上

**`vlm`后端优化**

- `table_caption`、`table_footnote`匹配逻辑优化，提升页内多张连续表场景下的表格标题和脚注的匹配准确率和阅读顺序合理性
- 优化使用`vllm`后端时高并发时的cpu资源占用，降低服务端压力
- 适配`vllm`0.11.0版本

**通用优化**

- 跨页表格合并效果优化，新增跨页续表合并支持，提升在多列合并场景下的表格合并效果
- 为表格合并功能增加环境变量配置选项`MINERU_TABLE_MERGE_ENABLE`，表格合并功能默认开启，可通过设置该变量为`0`来关闭表格合并功能

---

## 2.5 系列版本

### 2.5.4 (2025/09/26)

- 🎉🎉 MinerU2.5[技术报告](https://arxiv.org/abs/2509.22186)现已发布，欢迎阅读全面了解其模型架构、训练策略、数据工程和评测结果。
- 修复部分`pdf`文件被识别成`ai`文件导致无法解析的问题

### 2.5.3 (2025/09/20)

- 依赖版本范围调整，使得Turing及更早架构显卡可以使用vLLM加速推理MinerU2.5模型。
- `pipeline`后端对torch 2.8.0的一些兼容性修复。
- 降低vLLM异步后端默认的并发数，降低服务端压力以避免高压导致的链接关闭问题。
- 更多兼容性相关内容详见[公告](https://github.com/opendatalab/MinerU/discussions/3547)

### 2.5.2 (2025/09/19)

我们正式发布 MinerU2.5，当前最强文档解析多模态大模型。仅凭 1.2B 参数，MinerU2.5 在 OmniDocBench 文档解析评测中，精度已全面超越 Gemini2.5-Pro、GPT-4o、Qwen2.5-VL-72B等顶级多模态大模型，并显著领先于主流文档解析专用模型（如 dots.ocr, MonkeyOCR, PP-StructureV3 等）。

模型已发布至[HuggingFace](https://huggingface.co/opendatalab/MinerU2.5-2509-1.2B)和[ModelScope](https://modelscope.cn/models/opendatalab/MinerU2.5-2509-1.2B)平台，欢迎大家下载使用！

**核心亮点**

- 极致能效，性能SOTA: 以 1.2B 的轻量化规模，实现了超越百亿乃至千亿级模型的SOTA性能，重新定义了文档解析的能效比。
- 先进架构，全面领先: 通过 "两阶段推理" (解耦布局分析与内容识别) 与 原生高分辨率架构 的结合，在布局分析、文本识别、公式识别、表格识别及阅读顺序五大方面均达到 SOTA 水平。

**关键能力提升**

- 布局检测: 结果更完整，精准覆盖页眉、页脚、页码等非正文内容；同时提供更精准的元素定位与更自然的格式还原（如列表、参考文献）。
- 表格解析: 大幅优化了对旋转表格、无线/少线表、以及长难表格的解析能力。
- 公式识别: 显著提升中英混合公式及复杂长公式的识别准确率，大幅改善数学类文档解析能力。

**仓库调整**

此外，伴随vlm 2.5的发布，我们对仓库做出一些调整：

- vlm后端升级至2.5版本，支持MinerU2.5模型，不再兼容MinerU2.0-2505-0.9B模型，最后一个支持2.0模型的版本为mineru-2.2.2。
- vlm推理相关代码已移至[mineru_vl_utils](https://github.com/opendatalab/mineru-vl-utils),降低与mineru主仓库的耦合度，便于后续独立迭代。
- vlm加速推理框架从`sglang`切换至`vllm`,并实现对vllm生态的完全兼容，使得用户可以在任何支持vllm框架的平台上使用MinerU2.5模型并加速推理。
- 由于vlm模型的重大升级，支持更多layout type，因此我们对解析的中间文件`middle.json`和结果文件`content_list.json`的结构做出一些调整，请参考[文档](https://opendatalab.github.io/MinerU/zh/reference/output_files/)了解详情。

**其他仓库优化**

- 移除对输入文件的后缀名白名单校验，当输入文件为PDF文档或图片时，对文件的后缀名不再有要求，提升易用性。

---

## 2.2 - 2.4 系列版本

### 2.2.2 (2025/09/10)

- 修复新的表格识别模型在部分表格解析失败时影响整体解析任务的问题

### 2.2.1 (2025/09/08)

- 修复使用模型下载命令时，部分新增模型未下载的问题

### 2.2.0 (2025/09/05)

**主要更新**

- 在这个版本我们重点提升了表格的解析精度，通过引入新的[有线表识别模型](https://github.com/RapidAI/TableStructureRec)和全新的混合表格结构解析算法，显著提升了`pipeline`后端的表格识别能力。
- 另外我们增加了对跨页表格合并的支持，这一功能同时支持`pipeline`和`vlm`后端，进一步提升了表格解析的完整性和准确性。

**其他更新**

- `pipeline`后端增加270度旋转的表格解析能力，现已支持0/90/270度三个方向的表格解析
- `pipeline`增加对泰文、希腊文的ocr能力支持，并更新了英文ocr模型至最新，英文识别精度提升11%，泰文识别模型精度 82.68%，希腊文识别模型精度 89.28%（by PPOCRv5）
- 在输出的`content_list.json`中增加了`bbox`字段(映射至0-1000范围内)，方便用户直接获取每个内容块的位置信息
- 移除`pipeline_old_linux`安装可选项，不再支持老版本的Linux系统如`Centos 7`等，以便对`uv`的`sync`/`run`等命令进行更好的支持

---

## 2.1 系列版本

### 2.1.10 (2025/08/01)

- 修复`pipeline`后端因block覆盖导致的解析结果与预期不符 #3232

### 2.1.9 (2025/07/30)

- `transformers` 4.54.1 版本适配

### 2.1.8 (2025/07/28)

- `sglang` 0.4.9.post5 版本适配

### 2.1.7 (2025/07/27)

- `transformers` 4.54.0 版本适配

### 2.1.6 (2025/07/26)

- 修复`vlm`后端解析部分手写文档时的表格异常问题
- 修复文档旋转时可视化框位置漂移问题 #3175

### 2.1.5 (2025/07/24)

- `sglang` 0.4.9 版本适配，同步升级dockerfile基础镜像为sglang 0.4.9.post3

### 2.1.4 (2025/07/23)

**bug修复**

- 修复`pipeline`后端中`MFR`步骤在某些情况下显存消耗过大的问题 #2771
- 修复某些情况下`image`/`table`与`caption`/`footnote`匹配不准确的问题 #3129

### 2.1.1 (2025/07/16)

**bug修复**

- 修复`pipeline`在某些情况可能发生的文本块内容丢失问题 #3005
- 修复`sglang-client`需要安装`torch`等不必要的包的问题 #2968
- 更新`dockerfile`以修复linux字体缺失导致的解析文本内容不完整问题 #2915

**易用性更新**

- 更新`compose.yaml`，便于用户直接启动`sglang-server`、`mineru-api`、`mineru-gradio`服务
- 启用全新的[在线文档站点](https://opendatalab.github.io/MinerU/zh/)，简化readme，提供更好的文档体验

### 2.1.0 (2025/07/05)

这是 MinerU 2 的第一个大版本更新，包含了大量新功能和改进，包含众多性能优化、体验优化和bug修复，具体更新内容如下：

**性能优化**

- 大幅提升某些特定分辨率（长边2000像素左右）文档的预处理速度
- 大幅提升`pipeline`后端批量处理大量页数较少（<10）文档时的后处理速度
- `pipeline`后端的layout分析速度提升约20%

**体验优化**

- 内置开箱即用的`fastapi服务`和`gradio webui`，详细使用方法请参考[文档](../usage/quick_usage.md)
- `sglang`适配`0.4.8`版本，大幅降低`vlm-sglang`后端的显存要求，最低可在`8G显存`(Turing及以后架构)的显卡上运行
- 对所有命令增加`sglang`的参数透传，使得`sglang-engine`后端可以与`sglang-server`一致，接收`sglang`的所有参数
- 支持基于配置文件的功能扩展，包含`自定义公式标识符`、`开启标题分级功能`、`自定义本地模型目录`，详细使用方法请参考[文档](https://opendatalab.github.io/MinerU/zh/usage/quick_usage/#mineru_1)

**新特性**

- `pipeline`后端更新 PP-OCRv5 多语种文本识别模型，支持法语、西班牙语、葡萄牙语、俄语、韩语等 37 种语言的文字识别，平均精度涨幅超30%。[详情](https://paddlepaddle.github.io/PaddleOCR/latest/version3.x/algorithm/PP-OCRv5/PP-OCRv5_multi_languages.html)
- `pipeline`后端增加对竖排文本的有限支持

---

## 2.0 系列版本

### 2.0.6 (2025/06/20)

- 修复`vlm`模式下，某些偶发的无效块内容导致解析中断问题
- 修复`vlm`模式下，某些不完整的表结构导致的解析中断问题

### 2.0.5 (2025/06/17)

- 修复了`sglang-client`模式下依然需要下载模型的问题
- 修复了`sglang-client`模式需要依赖`torch`等实际运行不需要的包的问题
- 修复了同一进程内尝试通过多个url启动多个`sglang-client`实例时，只有第一个生效的问题

### 2.0.3 (2025/06/15)

- 修复了当下载模型类型设置为`all`时，配置文件出现键值更新错误的问题
- 修复了命令行模式下公式和表格功能开关不生效导致功能无法关闭的问题
- 修复了`sglang-engine`模式下，0.4.7版本sglang的兼容性问题
- 更新了sglang环境下部署完整版MinerU的Dockerfile和相关安装文档

### 2.0.0 (2025/06/13)

**全新架构**

MinerU 2.0 在代码结构和交互方式上进行了深度重构，显著提升了系统的易用性、可维护性与扩展能力。

- **去除第三方依赖限制**：彻底移除对 `pymupdf` 的依赖，推动项目向更开放、合规的开源方向迈进。
- **开箱即用，配置便捷**：无需手动编辑 JSON 配置文件，绝大多数参数已支持命令行或 API 直接设置。
- **模型自动管理**：新增模型自动下载与更新机制，用户无需手动干预即可完成模型部署。
- **离线部署友好**：提供内置模型下载命令，支持完全断网环境下的部署需求。
- **代码结构精简**：移除数千行冗余代码，简化类继承逻辑，显著提升代码可读性与开发效率。
- **统一中间格式输出**：采用标准化的 `middle_json` 格式，兼容多数基于该格式的二次开发场景，确保生态业务无缝迁移。

**全新模型**

MinerU 2.0 集成了我们最新研发的小参数量、高性能多模态文档解析模型，实现端到端的高速、高精度文档理解。

- **小模型，大能力**：模型参数不足 1B，却在解析精度上超越传统 72B 级别的视觉语言模型（VLM）。
- **多功能合一**：单模型覆盖多语言识别、手写识别、版面分析、表格解析、公式识别、阅读顺序排序等核心任务。
- **极致推理速度**：在单卡 NVIDIA 4090 上通过 `sglang` 加速，达到峰值吞吐量超过 10,000 token/s，轻松应对大规模文档处理需求。
- **在线体验**：您可以在[MinerU.net](https://mineru.net/OpenSourceTools/Extractor)、[Hugging Face](https://huggingface.co/spaces/opendatalab/MinerU), 以及[ModelScope](https://www.modelscope.cn/studios/OpenDataLab/MinerU)体验我们的全新VLM模型

**不兼容变更说明**

为提升整体架构合理性与长期可维护性，本版本包含部分不兼容的变更：

- Python 包名从 `magic-pdf` 更改为 `mineru`，命令行工具也由 `magic-pdf` 改为 `mineru`，请同步更新脚本与调用命令。
- 出于对系统模块化设计与生态一致性的考虑，MinerU 2.0 已不再内置 LibreOffice 文档转换模块。如需处理 Office 文档，建议通过独立部署的 LibreOffice 服务先行转换为 PDF 格式，再进行后续解析操作。

---

## 1.x 系列历史版本

### 1.3.12 (2025/05/24)

增加ppocrv5模型的支持，将`ch_server`模型更新为`PP-OCRv5_rec_server`，`ch_lite`模型更新为`PP-OCRv5_rec_mobile`（需更新模型）

- 在测试中，发现ppocrv5(server)对手写文档效果有一定提升，但在其余类别文档的精度略差于v4_server_doc，因此默认的ch模型保持不变，仍为`PP-OCRv4_server_rec_doc`。
- 由于ppocrv5强化了手写场景和特殊字符的识别能力，因此您可以在日繁混合场景以及手写文档场景下手动选择使用ppocrv5模型
- 您可通过lang参数`lang='ch_server'`(python api)或`--lang ch_server`(命令行)自行选择相应的模型：
  - `ch` ：`PP-OCRv4_rec_server_doc`（默认）（中英日繁混合/1.5w字典）
  - `ch_server` ：`PP-OCRv5_rec_server`（中英日繁混合+手写场景/1.8w字典）
  - `ch_lite` ：`PP-OCRv5_rec_mobile`（中英日繁混合+手写场景/1.8w字典）
  - `ch_server_v4` ：`PP-OCRv4_rec_server`（中英混合/6k字典）
  - `ch_lite_v4` ：`PP-OCRv4_rec_mobile`（中英混合/6k字典）

增加手写文档的支持，通过优化layout对手写文本区域的识别，现已支持手写文档的解析

- 默认支持此功能，无需额外配置
- 可以参考上述说明，手动选择ppocrv5模型以获得更好的手写文档解析效果

`huggingface`和`modelscope`的demo已更新为支持手写识别和ppocrv5模型的版本，可自行在线体验

### 1.3.10 (2025/04/29)

- 支持使用自定义公式标识符，可通过修改用户目录下的`magic-pdf.json`文件中的`latex-delimiter-config`项实现。

### 1.3.9 (2025/04/27)

- 优化公式解析功能，提升公式渲染的成功率

### 1.3.8 (2025/04/23)

`ocr`默认模型(`ch`)更新为`PP-OCRv4_server_rec_doc`（需更新模型）

- `PP-OCRv4_server_rec_doc`是在`PP-OCRv4_server_rec`的基础上，在更多中文文档数据和PP-OCR训练数据的混合数据训练而成，增加了部分繁体字、日文、特殊字符的识别能力，可支持识别的字符为1.5万+，除文档相关的文字识别能力提升外，也同时提升了通用文字的识别能力。
- [PP-OCRv4_server_rec_doc/PP-OCRv4_server_rec/PP-OCRv4_mobile_rec 性能对比](https://paddlepaddle.github.io/PaddleX/latest/module_usage/tutorials/ocr_modules/text_recognition.html#_3)
- 经验证，`PP-OCRv4_server_rec_doc`模型在`中英日繁`单种语言或多种语言混合场景均有明显精度提升，且速度与`PP-OCRv4_server_rec`相当，适合绝大部分场景使用。
- `PP-OCRv4_server_rec_doc`在小部分纯英文场景可能会发生单词粘连问题，`PP-OCRv4_server_rec`则在此场景下表现更好，因此我们保留了`PP-OCRv4_server_rec`模型，用户可通过增加参数`lang='ch_server'`(python api)或`--lang ch_server`(命令行)调用。

### 1.3.7 (2025/04/22)

- 修复表格解析模型初始化时lang参数失效的问题
- 修复在`cpu`模式下ocr和表格解析速度大幅下降的问题

### 1.3.4 (2025/04/16)

- 通过移除一些无用的块，小幅提升了ocr-det的速度
- 修复部分情况下由footnote导致的页面内排序错误

### 1.3.2 (2025/04/12)

- 修复了windows系统下，在python3.13环境安装时一些依赖包版本不兼容的问题
- 优化批量推理时的内存占用
- 优化旋转90度表格的解析效果
- 优化财报样本中超大表格的解析效果
- 修复了在未指定OCR语言时，英文文本区域偶尔出现的单词黏连问题（需要更新模型）

### 1.3.1 (2025/04/08)

修复了一些兼容问题

- 支持python 3.13
- 为部分过时的linux系统（如centos7）做出最后适配，并不再保证后续版本的继续支持，[安装说明](https://github.com/opendatalab/MinerU/issues/1004)

### 1.3.0 (2025/04/03)

**安装与兼容性优化**

- 通过移除layout中`layoutlmv3`的使用，解决了由`detectron2`导致的兼容问题
- torch版本兼容扩展到2.2~2.6(2.5除外)
- cuda兼容支持11.8/12.4/12.6/12.8（cuda版本由torch决定），解决部分用户50系显卡与H系显卡的兼容问题
- python兼容版本扩展到3.10~3.12，解决了在非3.10环境下安装时自动降级到0.6.1的问题
- 优化离线部署流程，部署成功后不需要联网下载任何模型文件

**性能优化**

- 通过支持多个pdf文件的batch处理（[脚本样例](https://github.com/opendatalab/MinerU/blob/ae9fd9adaa336c171938f0ccd509cdf13a09087b/demo/batch_demo.py)），提升了批量小文件的解析速度 (与1.0.1版本相比，公式解析速度最高提升超过1400%，整体解析速度最高提升超过500%)
- 通过优化mfr模型的加载和使用，降低了显存占用并提升了解析速度(需重新执行[模型下载流程](https://github.com/opendatalab/MinerU/blob/magic_pdf-1.1.0-released/docs/how_to_download_models_zh_cn.md)以获得模型文件的增量更新)
- 优化显存占用，最低仅需6GB即可运行本项目
- 优化了在mps设备上的运行速度

**解析效果优化**

- mfr模型更新到`unimernet(2503)`，解决多行公式中换行丢失的问题

**易用性优化**

- 通过使用`paddleocr2torch`，完全替代`paddle`框架以及`paddleocr`在项目中的使用，解决了`paddle`和`torch`的冲突问题，和由于`paddle`框架导致的线程不安全问题
- 解析过程增加实时进度条显示，精准把握解析进度，让等待不再痛苦

### 1.2.1 (2025/03/03)

修复了一些问题

- 修复在字母与数字的全角转半角操作时对标点符号的影响
- 修复在某些情况下caption的匹配不准确问题
- 修复在某些情况下的公式span丢失问题

### 1.2.0 (2025/02/24)

这个版本我们修复了一些问题，提升了解析的效率与精度：

**性能优化**

- auto模式下pdf文档的分类速度提升

**解析优化**

- 优化对包含水印文档的解析逻辑，显著提升包含水印文档的解析效果
- 改进了单页内多个图像/表格与caption的匹配逻辑，提升了复杂布局下图文匹配的准确性

**问题修复**

- 修复在某些情况下图片/表格span被填充进textblock导致的异常
- 修复在某些情况下标题block为空的问题

### 1.1.0 (2025/01/22)

在这个版本我们重点提升了解析的精度与效率：

**模型能力升级**（需重新执行 [模型下载流程](https://github.com/opendatalab/MinerU/docs/how_to_download_models_zh_cn.md) 以获得模型文件的增量更新）

- 布局识别模型升级到最新的 `doclayout_yolo(2501)` 模型，提升了layout识别精度
- 公式解析模型升级到最新的 `unimernet(2501)` 模型，提升了公式识别精度

**性能优化**

- 在配置满足一定条件（显存16GB+）的设备上，通过优化资源占用和重构处理流水线，整体解析速度提升50%以上

**解析效果优化**

- 在线demo（[mineru.net](https://mineru.net/OpenSourceTools/Extractor) / [huggingface](https://huggingface.co/spaces/opendatalab/MinerU) / [modelscope](https://www.modelscope.cn/studios/OpenDataLab/MinerU)）上新增标题分级功能（测试版本，默认开启），支持对标题进行分级，提升文档结构化程度

### 1.0.1 (2025/01/10)

这是我们的第一个正式版本，在这个版本中，我们通过大量重构带来了全新的API接口和更广泛的兼容性，以及全新的自动语言识别功能：

**全新API接口**

- 对于数据侧API，我们引入了Dataset类，旨在提供一个强大而灵活的数据处理框架。该框架当前支持包括图像（.jpg及.png）、PDF、Word（.doc及.docx）、以及PowerPoint（.ppt及.pptx）在内的多种文档格式，确保了从简单到复杂的数据处理任务都能得到有效的支持。
- 针对用户侧API，我们将MinerU的处理流程精心设计为一系列可组合的Stage阶段。每个Stage代表了一个特定的处理步骤，用户可以根据自身需求自由地定义新的Stage，并通过创造性地组合这些阶段来定制专属的数据处理流程。

**更广泛的兼容性适配**

- 通过优化依赖环境和配置项，确保在ARM架构的Linux系统上能够稳定高效运行。
- 深度适配华为昇腾NPU加速，积极响应信创要求，提供自主可控的高性能计算能力，助力人工智能应用平台的国产化应用与发展。 [NPU加速教程](https://github.com/opendatalab/MinerU/docs/README_Ascend_NPU_Acceleration_zh_CN.md)

**自动语言识别**

- 通过引入全新的语言识别模型， 在文档解析中将 `lang` 配置为 `auto`，即可自动选择合适的OCR语言模型，提升扫描类文档解析的准确性。

---

## 0.x 系列历史版本

### 0.10.0 (2024/11/22)

通过引入混合OCR文本提取能力：

- 在公式密集、span区域不规范、部分文本使用图像表现等复杂文本分布场景下获得解析效果的显著提升
- 同时具备文本模式内容提取准确、速度更快与OCR模式span/line区域识别更准的双重优势

### 0.9.3 (2024/11/15)

为表格识别功能接入了[RapidTable](https://github.com/RapidAI/RapidTable),单表解析速度提升10倍以上，准确率更高，显存占用更低

### 0.9.2 (2024/11/06)

为表格识别功能接入了[StructTable-InternVL2-1B](https://huggingface.co/U4R/StructTable-InternVL2-1B)模型

### 0.9.0 (2024/10/31)

这是我们进行了大量代码重构的全新版本，解决了众多问题，提升了性能，降低了硬件需求，并提供了更丰富的易用性：

- 重构排序模块代码，使用 [layoutreader](https://github.com/ppaanngggg/layoutreader) 进行阅读顺序排序，确保在各种排版下都能实现极高准确率
- 重构段落拼接模块，在跨栏、跨页、跨图、跨表情况下均能实现良好的段落拼接效果
- 重构列表和目录识别功能，极大提升列表块和目录块识别的准确率及对应文本段落的解析效果
- 重构图、表与描述性文本的匹配逻辑，大幅提升 caption 和 footnote 与图表的匹配准确率，并将描述性文本的丢失率降至接近0
- 增加 OCR 的多语言支持，支持 84 种语言的检测与识别，语言支持列表详见 [OCR 语言支持列表](https://paddlepaddle.github.io/PaddleOCR/latest/ppocr/blog/multi_languages.html#5)
- 增加显存回收逻辑及其他显存优化措施，大幅降低显存使用需求。开启除表格加速外的全部加速功能(layout/公式/OCR)的显存需求从16GB降至8GB，开启全部加速功能的显存需求从24GB降至10GB
- 优化配置文件的功能开关，增加独立的公式检测开关，无需公式检测时可大幅提升速度和解析效果
- 集成 [PDF-Extract-Kit 1.0](https://github.com/opendatalab/PDF-Extract-Kit)
  - 加入自研的 `doclayout_yolo` 模型，在相近解析效果情况下比原方案提速10倍以上，可通过配置文件与 `layoutlmv3` 自由切换
  - 公式解析升级至 `unimernet 0.2.1`，在提升公式解析准确率的同时，大幅降低显存需求
  - 因 `PDF-Extract-Kit 1.0` 更换仓库，需要重新下载模型，步骤详见 [如何下载模型](https://github.com/opendatalab/MinerU/docs/how_to_download_models_zh_cn.md)

### 0.8.1 (2024/09/27)

修复了一些bug，同时提供了[在线demo](https://opendatalab.com/OpenSourceTools/Extractor/PDF/)的[本地化部署版本](https://github.com/opendatalab/MinerU/projects/web_demo/README_zh-CN.md)和[前端界面](https://github.com/opendatalab/MinerU/projects/web/README_zh-CN.md)

### 0.8.0 (2024/09/09)

支持Dockerfile快速部署，同时上线了huggingface、modelscope demo

### 0.7.1 (2024/08/30)

集成了paddle tablemaster表格识别功能

### 0.7.0b1 (2024/08/09)

简化安装步骤提升易用性，加入表格识别功能

### 0.6.2b1 (2024/08/01)

优化了依赖冲突问题和安装文档

### 首次开源 (2024/07/05)

MinerU项目首次开源发布
