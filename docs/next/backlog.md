# 当前待办与待决问题

本页是后续工作的唯一索引，不授权自动执行历史计划。D-01 至 D-12 基于 4.1.2 整理。标为“待复核”的项目来自旧评审，
领取前必须用当前调用链和回归验证仍然存在，不把旧报告的“未处理”直接当作当前缺陷。

## 已收敛，不再重复排期

- Tasks 是唯一异步解析接口，创建／查询／取消／上传响应独立；公共协议位于双语用户文档。
- API 共享模型已集中在 `mineru/tasks/contracts.py`，Doclib 解析职责已拆分为入库、队列、执行、读取服务。
- Middle JSON 采用 DocVortex schema 2.0；历史兼容仅限 Doclib 缓存。旧 HTTP 3.x 兼容计划已结束。
- `mineru-kit version`、四档名称、页码规范和服务启动上限已有实现，不再按早期计划重做。
- 结构优化 PR #5665 的完成记录已归档。

## 待办

| ID | 范围与下一步 | 状态／验收入口 |
|---|---|---|
| D-01 | 嵌入式宿主的自定义公式分隔符：核对初次 FTS 写入与重建索引是否使用同一宿主配置 | 待复核；源自结构优化记录的非阻断后续项；比较真实 DB 中两条路径的文本 |
| D-02 | Doclib ingest 失败后的显式重试、错误阶段及时间元数据 | 待设计；合并旧 E-003/E-004 与 G-004；保持 scan 刷新语义，不引入无界自动重试 |
| D-03 | Doclib 解析后索引／元数据持久化失败、服务重启中断的错误分类 | 待复核；旧 E-005/E-007；检查 parse_execution_svc、parse_errors、app startup 及失败恢复测试 |
| D-04 | failed parse 的显式重试语义与历史成功缓存保护 | 待设计；旧 E-006；先决定新建批次或重置批次，不能覆盖已完成产物 |
| D-05 | compaction 的数据库替换事务与磁盘产物的一致性 | 待复核；旧 E-008；检查当前事务与进程中断恢复，而非重新实现已有 JSON-first 写入 |
| D-06 | watch 失败的结构化状态、scan/refresh 日志与内部扫描重试策略 | 待设计；旧 E-009/E-011、G-006；区分人工 scan 与后台 watch |
| D-07 | CLI/Doclib 错误的 HTTP 状态、诊断信息和可操作扩展 | 待设计；旧 E-012/E-013、OQ-B-004/OQ-S-015；与公共 Tasks 及 file-parse 协议分开 |
| D-08 | Doclib 作为第三方 SDK/API 的稳定性等级、服务发现命名空间及便利接口 | 待决策；旧 OQ-C-012/C-013、OQ-S 系列；不恢复已经删除的别名或旧参数 |
| D-09 | 搜索结果可信度、更细粒度引用与解析版本追踪 | 待设计；旧 G-008/G-009/G-010；先复核现有 locator、metadata 和缓存能力 |
| D-10 | 公共 JSON Schema 发布方式及新增文档字段／结构化输出提案 | 待决策；共享 schema 变更归 DocVortex，MinerU 产品扩展归宿主；不把旧草案当成现行协议 |
| D-11 | 质量评测语料、性能基线、可靠性指标、语言覆盖与公开路线图 | 待确定范围；旧 OQ-R 系列；历史性能结果只能证明其记录的版本和设备 |
| D-12 | 第三方插件的本地 4.1 Tasks 集成验收及可导入工作流 | 待上游兼容证据；分别记录插件版本、云／本地模式和真实调用结果，不从旧截图推断兼容 |
| D-13 | [4.5 迭代计划 · Basic PDF 双窗口调度](#basic-window-scheduling) | 已按所选设备自动开启。待补原生 Linux、低内存和真实长文档验证 |
| D-14 | Windows 与 Linux 的 ONNX 推理路径统一 | 4.5 在 Windows x64 迁移到 [Windows ML + WebGPU](onnx-device.md#installation)，各厂商保留混合路径。后续固定运行时、权重和公式输入，优先解决 Intel 公式耗时和比较符误识别，复测 AMD 双窗口吞吐后再评估统一使用 WebGPU |

## 4.5 迭代计划 · Basic PDF 双窗口调度 {#basic-window-scheduling}

**本轮目标是缩短 Basic 长 PDF 和批量 OCR 的处理时间。** Torch MPS 与 CUDA 同批开发，ONNX GPU 复用调度逻辑。
Windows 和 Linux 选中 NVIDIA 或 AMD GPU、macOS 选中 Torch MPS 时默认允许双窗口。保留现有后端选型、ORT 版本约束和默认 64 页分窗。
首轮覆盖 Basic PDF 强制 OCR 及自动分类后走 OCR 的路径。保留同步批量的文件顺序和现有 API 语义。

### 排期依据

以下为 dev `5ecbcb97d` 隔离原型的强制 OCR 热跑。三份原件共 29 页，重复拼接成 128 页后按 64 + 64 处理。
单文档对比包含窗口调度、PDF 句柄和缓存回收变化。结果只用于安排开发优先级。

| 128 页单文档 | 原调度 → 双窗口 | 耗时降幅 | 资源与验证边界 |
|---|---:|---:|---|
| Apple M6 24 GiB · Torch MPS | 85.10 → 71.96 秒 | 15.43% | 两轮，MPS 驱动分配峰值平均增加 1.02 GiB。首轮系统发生换出，反序复测无新增换出 |
| RTX 3060 Ti · Torch CUDA | 143.36 → 115.01 秒 | 19.78% | 两轮，进程工作集峰值平均增加 1.96 GiB，Torch 分配峰值增加 290 MiB |
| AMD 8060S · ONNX DML + WebGPU | 215.42 → 167.70 秒 | 22.16% | 单轮，保留跨后端执行互斥，进程工作集峰值由 5,938 增至 6,668 MiB |

Mac 三文档保持两路输入，整批从 21.24 秒降到 18.65 秒，减少 12.19%。与逐份串行相比，整批耗时减少 15.71%，
首份完成时间从 8.34 秒延长到 12.54 秒。含预热的 39 份输出逐一与各自基准比较，Markdown 和完整 Middle JSON 均一致。
仍需验证低内存机型、真实长文档和长短任务混跑。

### 实施顺序

1. **管理共享资源和内存。** 在 `mineru/model/runtime/execution.py` 按进程内的实际运行设备管理窗口名额。
   复用[运行时设备选择](decisions/0036-process-runtime-device.md)，避免把 ONNX GPU 的本地 `cpu` 标记当作纯 CPU。
   分配页图前申请名额，取消或失败后停止派发，等在途工作和资源清理结束再归还。保留 PDFium 共享锁和文档租约。
   设备仍有窗口工作时避免清缓存，所有者退出后核验回收。派发第二窗前检查页图预估、可用内存和加速器余量。
   MPS 还要检查系统内存压力，避免重复累加共享内存指标。预算不足时保持原分窗和后端，等待当前窗结束。
2. **先让两份 Basic 文档交错执行。** 在 `mineru/backend/analysis/pdf/window.py` 的模型调用处保护共享实例，分开版面、公式、
   表格、检测、识别和印章。跨档位或跨阶段复用同一实例时共用保护，特别核对正文、表格和公式编号的 OCR。
   CUDA 按模型互斥。MPS 跨窗口共享推理锁，避免 Metal 命令编码冲突。WebGPU 保留进程级执行锁。Windows 混合路径须让 DML 与 WebGPU 共用可重入执行锁，
   覆盖普通推理和公式解码的 I/O 绑定、上传与读回。三台 Windows 直接去掉外层锁均发生过原生崩溃，禁止以此方式启用。
3. **再支持一份长 PDF 滚动并发。** 在 `mineru/backend/analysis/pdf/window.py` 沿用既有窗口边界。每窗独立管理 PDF 句柄、
   页图和几何回填，按原页序归并并只做一次文档后处理。限制在途窗口及等待归并的结果，避免慢窗导致后续页图堆积。
   短文档不为并发改小分窗。第二个任务排队后，下一空闲名额优先给它，避免长文档持续占用两窗。
4. **按设备自动调度。** `MINERU_MAX_CONCURRENT_WINDOWS` 默认为 `auto`，跨文档和单文档使用同一设备策略。
   Intel、未知设备和 CPU 默认沿用原调度。`1` 恢复原调度，`2` 允许支持的 GPU 尝试双窗口，仍受资源和安全条件限制。

API 的 `--concurrency` 仍限制任务数，默认 1。一个长任务可使用两窗，多个 Basic 任务共用同一设备的两个名额。
VLM 请求并发额度独立，详见[现有异步运行时](../native-async-analysis.md)。

### 验收与回退

| 验收项 | 覆盖与放行条件 |
|---|---|
| 正确性 | 同版本、同权重、同后端、同分窗比较原调度与候选。覆盖强制和自动 OCR、1／64／65／128／129 页边界、至少 256 页的真实长 PDF，以及旋转页、公式、跨页表格和指定页范围。核对 Markdown、完整 Middle JSON、素材、页序和几何，未解释的差异阻止该路径自动启用 |
| 性能与内存 | 分别测单文档、两路文档、长短混跑。冷启动单列，热跑正反序重复，记录整批、首份、排队、各阶段、峰值和批末内存。验证低内存 Mac 与 CUDA 显存不足时只派一窗。收益无法复现或持续换出时保留原调度 |
| 稳定性 | 覆盖 CLI、SDK、API、WebUI，测试任务并发 1、2、4，混合档位、乱序完成、排队与执行中取消、异常、模型卸载和连续运行。检查实际在途数、无资源泄漏、无死锁、无静默 CPU 回退，失败或取消后不发布残缺结果 |
| 平台 | 三台 Windows 分别核对实际执行后端。Intel 单独定位 DML 与 llama.cpp Vulkan 交错时的设备丢失，验证跨引擎隔离和故障传播。Windows 模拟 Linux 未覆盖原生驱动，需补原生 Linux WebGPU 实测。各后端独立回退 |

**后续迭代。** Standard 暂保留本地阶段锁，仅评估等待 VLM 时提前准备下一窗。AMD 和 RTX 的 Standard、Advanced
三文档全文对照中，VLM 调用覆盖整批用时的 93.7%–97.0%，缩小本地锁均未提速。Advanced、Flash、纯 CPU 维持现状。
独立 Session 并发不纳入双窗口调度。Windows 运行时迁移和纯 WebGPU 评估单独跟踪，见 D-14。

## 证据与历史背景

- [结构优化验收](https://github.com/opendatalab/MinerU/blob/master/docs/archive/reviews/architecture-optimization-status.md)
- [Doclib 错误评审](https://github.com/opendatalab/MinerU/blob/master/docs/archive/design/doclib-error-handling-gap-review.md)
- [EveryDoc 差异评审](https://github.com/opendatalab/MinerU/blob/master/docs/archive/design/everydoc-doclib-gap-review.md)
- [原开放问题](https://github.com/opendatalab/MinerU/blob/master/docs/archive/design/open-questions.md)
- [原实现计划](https://github.com/opendatalab/MinerU/blob/master/docs/archive/design/implementation-plan.md)
- [历史性能报告及原始数据](https://github.com/opendatalab/MinerU/tree/master/docs/archive/performance)

新工作在此登记目标和验证边界；形成决定后更新相应规范或 ADR，再从本表移除。旧实验失败、环境限制和未实现提案不追溯抹去。
