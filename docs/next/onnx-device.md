# ONNX 设备选择、DirectML 与 WebGPU

`model.onnx_device` 控制 ONNX 小模型栈的 CPU/GPU 选择。Windows 使用 DirectML 选卡，正文、表格和印章文本检测以及部分设备的文字识别优先使用同卡 WebGPU。Linux 的 GPU 路径使用 WebGPU。

```yaml
model:
  small_backend: onnx
  onnx_device: auto
```

环境变量 `MINERU_MODEL_ONNX_DEVICE` 高于文件配置。`small_backend=auto` 仍按原有规则选择
Torch 或 ONNX；此选项不强制切换模型栈，也不改变 Torch 的设备。小模型使用 ONNX 时，
llama.cpp 自动模式复用这里的 CPU/GPU 结论。

### 共享 GPU 分类与选型

OCR 和硬件诊断共用 `discrete / integrated / virtual / unknown` 分类；auto tier 直接复用 OCR 设备选择的最终结果。
Windows 优先读取渲染设备的集显标志，必要时查询 D3D12 UMA。Linux 使用 Vulkan 原生设备类型，macOS 复用系统显示设备信息。
统一内存属性单独保存，不将 Apple Silicon 的集显分类解释为低性能设备。

ONNX 先应用显式配置、设备可见性及兼容限制，再按“确认独显 → 确认集显 → 虚拟 GPU → 类型未知”排序；
同类设备保留 Windows 高性能排序或 Vulkan 原生顺序。自动 tier 直接复用选型结果，不独立查询显存。
身份匹配优先使用 LUID、PCI 地址，再使用双方唯一的厂商/设备型号；名称只用于原生库存的唯一关联。
通用身份关联遇到重复库存时仍保留未知；ONNX auto 可将同型号且全部为独显的可见设备按组确认，并取最小总容量。原生查询失败直接使用 CPU。

llama.cpp 的 CPU/GPU 自动决策直接复用小模型后端，具体显卡交给原生引擎。
MinerU 不在启动推荐或模型构造时枚举 ggml、匹配 ONNX/llama 显卡、绑定 Vulkan 编号或重映射设备名。
`hardware info` 仍可显式运行隔离的 llama 诊断；Windows 诊断读取有效 Vulkan LUID 与 DXGI 关联，
但诊断库存不参与推荐或推理决策。

| 值 | Windows DML | Linux WebGPU |
|---|---|---|
| `cpu` | 全部使用 CPU，不枚举显卡、不测速 | 全部使用 CPU，不加载插件、不探测 GPU |
| `gpu` | 首次使用时发现 GPU，独显优先，不测速 | 通过 Intel 架构检查后使用 GPU，不测速；旧 Intel 回退 CPU |
| `auto` | 独显总显存四舍五入后至少 6 GB 才直接使用；不足或未知直接 CPU；集显或类型未知执行 rec 测速 | 通过架构检查的独显按相同总显存门槛选型；集显或类型未知执行自适应 rec 测速 |

仅 `model.onnx_device=auto` 对确认的独显检查总显存，GB 按 `1024**3` 字节换算并四舍五入到整数，结果至少为 6 才返回 GPU；例如 5.49 GB 返回 CPU，5.50 GB 返回 GPU。Windows 在已有 DXGI 枚举中读取 `DedicatedVideoMemory`，Linux 在已有 Vulkan 枚举中读取独显 device-local 堆总量，每个堆只计一次。不计算剩余预算、不加载 Torch 或额外 Python 绑定。同型号多张独显采用最小总容量，不因无法区分物理卡而退为未知。

独显容量不足、为零或读取失败时直接返回 CPU，不下载校准模型、不执行集显/CPU OCR 测速，也不继续尝试集显；CPU 结果只缓存于当前进程，不写回配置。显式或历史保存的 `cpu/gpu` 不增加显存门槛。Torch 及 macOS 的既有设备选择保持不变。

Windows 保留 DXGI 高性能顺序和适配器 LUID，适配器编号不写入配置。
已保存的 `gpu` 只做无需创建设备的 D3D12 能力检查。自动选型、硬件诊断和缺少高性能排序接口的旧系统需要分类。
分类时按 LUID 查询 `KMTQAITYPE_ADAPTERTYPE_RENDER`，间接显示设备也以对应渲染设备为准。
系统明确标记为硬件集显且通过 D3D12 能力检查时，记录 `kind_source=d3dkmt`，跳过创建和释放临时设备。
此时未查询 UMA，`unified_memory` 为 `null`。其余情形沿用 D3D12 UMA 查询，包括无法读取标志或标志冲突的情况。
`gpu` 模式下移除显卡会在本次使用 CPU，仍保留配置中的 `gpu`。
其他操作系统、驱动探测错误、运行时缺少所需 EP 或 GPU 会话初始化失败时，日志会说明 CPU 回退原因。

Linux 使用原生 `onnxruntime-ep-webgpu`，通过 Dawn/Vulkan 执行。
插件在每个进程首次需要 GPU 时注册；只保留可哈希、可序列化的设备描述，原生 EP 句柄在创建会话时重新获取。
WebGPU 0.4 的 ORT 设备枚举项用于注册 EP，并不绑定 Dawn 的物理显卡。通常仍使用
`powerPreference=high-performance`；参数固定为 `preferredLayout=NHWC`、`enableGraphCapture=0`、
`dawnBackendType=Vulkan`，其他计算参数沿用运行时默认值。
独显/集显分类读取 Vulkan 的 `VkPhysicalDeviceProperties.deviceType`，不依据厂商名称、显存大小或 ORT 元数据猜测。
自动模式按 ORT 已有厂商/设备型号关联 Vulkan 可见库存；同型号候选全部为 `DISCRETE_GPU` 且会话限制到该型号时，按组检查最小总显存并决定是否免校准。重复 EP 描述或多张同型号独显不再要求逐卡唯一匹配；无法确认类型时保留校准，虚拟 GPU 不视为独显。

### Linux Intel 架构策略

按 `mineru.model.runtime.intel_gpu` 的显式 PCI ID 家族表分类（`device_id & 0xff00`），
不解析商品名称、不按 ID 大小或 CPU 发布时间猜测架构。映射依据为
[Dawn GPU 表](https://github.com/google/dawn/blob/main/src/dawn/gpu_info.json)，以下范围只对 vendor `0x8086` 的 GPU 生效：

| PCI ID 家族前缀 | 架构 / 策略 |
|---|---|
| 01、04、0a、0c、0d、0f、16、22、19、31、3e、5a、59、87、9b、8a、45、4e、98 | 旧架构，CPU |
| 46、4c、49、9a、a7 | Xe-LP，CPU（包含 DG1 独显） |
| 4f、56 | Xe-HPG，允许 GPU；按 Vulkan 类型决定是否校准 |
| 7d、b6 | Xe-LPG 系，允许 GPU；按 Vulkan 类型决定是否校准 |
| 64、e2 | Xe2-LPG / Xe2-HPG，允许 GPU；按 Vulkan 类型决定是否校准 |
| b0、fd | Xe3-LPG / Xe3-LPG XS，允许 GPU；按 Vulkan 类型决定是否校准 |
| 未识别的 Intel PCI ID 家族 | 保守使用 CPU，补充显式映射后才启用 |

例如 `8086:4680`、`8086:a780`、`8086:9a49` 直接走 CPU；`8086:7d51`、`8086:7d55`、
`8086:56a0`、`8086:64a0`、`8086:e20b`、`8086:b080` 进入 GPU 选型，其中确认的独显免校准。
这张架构表只用于 Linux WebGPU 的 Intel 设备。Windows DirectML 的选型和 metacommands 设置见下方模型预设。
这是 MinerU 的产品支持策略，不是宣称旧 Intel 硬件不支持 WebGPU。

检查发生在下载校准模型、创建推理会话和校准之前，覆盖 auto、显式 gpu 以及已经保存的 gpu。
架构回退记录 `webgpu_architecture_policy`，不改写用户原来的 auto/gpu 配置；低层会话工厂也拒绝旧 Intel 描述符。
显式 cpu 仍然不发现 GPU、不加载插件。

### 混合显卡的物理设备约束

Linux GPU 选型查询 Vulkan 实际可见设备，尊重用户的 ICD/驱动筛选；全部架构受支持的机器同样执行此查询。
该查询仅创建实例、枚举属性，不创建 logical device、不编译 shader、不进行 GPU 推理。
从实际可见且架构允许的设备中优先选择独显，避免“发现一张 UHD 就禁用整个 WebGPU”。
例如 UHD 770＋3060 Ti 仍选择独显；若用户通过 `VK_DRIVER_FILES` 仅开放 Intel ICD，则直接走 CPU，
不会把 ORT 中仍然存在的 NVIDIA 枚举项误当成可用物理独显。

确认的独显及多卡场景在每次 WebGPU 会话创建期间临时设置 Vulkan 厂商/设备 ID 过滤，并在创建 Dawn 前重新枚举，
确认只剩目标设备才继续。优先使用 Vulkan-Loader 1.4.326 起支持的 `VK_LOADER_VENDOR_ID_FILTER` /
`VK_LOADER_DEVICE_ID_FILTER`；旧 loader 尝试 Mesa device-select 的 `vendor:device!`，同样必须验证结果。
若两种约束都不可用或被忽略，则记录原因、回退 CPU，不保存独显 GPU 偏好，也不进行可能落到其他卡的模型推理。
此时需升级 Vulkan loader 或安装/启用 Mesa device-select；不依赖 `vulkaninfo` 命令或新增 Python 包。

过滤值随设备描述传入校准子进程；临时环境变量在成功和异常退出时均恢复。
MinerU 的 WebGPU 运行时锁覆盖过滤与会话初始化，后续每次会话创建仍重设约束，以覆盖原生 context 的释放/重建。
同进程初始化后不能切换物理设备约束，需新进程；不会把 provider 的 `deviceId` 误用为物理选卡参数。
这些环境变量是进程级的，宿主若另有独立 Vulkan 消费者，应避免在同一进程同时初始化它们。
宿主也不应在 MinerU 之前自行初始化同一插件的默认 Dawn context；已有外部 WebGPU 会话时需使用新进程，
本策略无法重新绑定外部提前创建的原生 context。
单张集显保持默认物理选择。若原生类型查询失败且 ORT 库存中的架构均受支持，则保留默认候选并继续校准，
不会据此授予独显免校准资格；存在受限 Intel 架构时，查询失败直接回退 CPU。

本机双卡及仅 Intel ICD 的验证见 [Intel 架构过滤报告](https://github.com/opendatalab/MinerU/blob/master/docs/archive/performance/onnx-intel-architecture-policy-validation.md)。

通常在首次实际使用 ONNX 模型时选型。API/WebUI 使用自动 tier 且有效小模型后端为 ONNX 时，会在所有 CPU 核数下提前同步调用相同的设备选择流程，不依赖 `--preload-models`。选中 GPU 就开放全部四档；选中 CPU 时，可用逻辑核至少 12 开放到 Standard，4–11 核开放到 Basic，不足 4 核只开放 Flash。推荐不查询显存、不增加独立测速，也不额外要求历史校准证据。`onnx_device=gpu` 无论来自用户偏好还是自动选型写入，均不强制测速。显式启动档位和 Python 精确集合跳过推荐。有效小模型后端为 Torch 时采用已验证的加速设备结论，不调用 ONNX 或修改其配置/证据。llama.cpp 自动模式也复用相同的小模型设备选择入口。

`mineru-kit hardware detect` 与 API 自动启动共享推荐逻辑；`hardware info` 只读报告环境与校准记录，不测速。界面启动本身、导入 SDK、查询配置和模型列表不会运行测速；界面托管的 API 服务仍遵循其启动参数。
自动决策成功后原子更新有效配置文件中的 `model.onnx_device`，保留其余键；进程间通过文件锁协调。
校准证据显式保存设备、运行时与线程指纹；分类来源等诊断字段不进入指纹，原有有效记录可继续复用。
实际设备或物理绑定改变后，诊断报告会显示旧记录不再匹配；这不会覆盖配置中的设备偏好，也不会单独限制已选 GPU 的档位。
Windows/Linux 自动模式下容量达标的免校准独显，只在首次真实 GPU 会话成功后保存 `gpu`；仅运行硬件推荐时仍保留 `auto`，
不下载校准权重、不生成性能校准记录。初始化错误或静默回退 CPU 不保存 GPU 偏好。
环境变量覆盖不写入文件；只读配置保留本进程选择。测速失败不保存为 CPU 性能优胜，同进程不重复尝试。已配置的设备偏好不受新增门槛限制；显存门槛只位于 ONNX 自动选型的独显分支，自动 tier 继续消费最终设备结论。
Linux 插件缺失、没有可用设备、物理绑定失败、校准超时或输出不一致时保留 `auto`。
通过环境变量强制 `auto` 时，每个新进程重新选择，并使用选择锁避免同时测速。
显式或已保存的 `cpu` 不会因后来接入独显而改变。

要重新测量，将配置改回 `auto` 并重启应用。修改程序阈值也不主动覆盖已保存的选择。

## 进程设备快照

`model.onnx_device` 是选型输入和跨进程保存的偏好，不承担模块间运行状态传递。
自动 tier、llama 自动模式及默认小模型加载统一调用 `resolve_runtime_device()`，
首次选型后固定本进程后端、CPU/GPU 模式及具体设备；配置写回或运行期间修改环境不会创建第二份决策。
模型卸载后再次加载仍复用原决策；修改默认设备需要新进程。

`cached_runtime_device()` 只读，尚未初始化时返回 None，不执行探测或校准。
GPU 泛指非 CPU 加速模式，包括 Torch MPS、XPU、NPU 等；它不保证每个模型或远程 VLM 都在 GPU 上执行。
单个模型回退 CPU、显式设备覆盖和 llama 原生选卡不修改默认快照。
显式模型覆盖通过构造作用域传给嵌套会话，不影响其他线程。

正式离线运行缺少校准权重而采用 CPU 后，该决策也固定到进程结束；后续允许下载不会重新选型。
独立底层预探测和 `hardware info` 不发布正式决策，因此预探测失败不会污染后续正式初始化。
具体契约见 [ADR-0036](decisions/0036-process-runtime-device.md)。


## llama.cpp 自动模式与手动覆盖 {#llama-auto-mode}

Windows/Linux 的 Engine 和 `llama-server` 复用同一 CPU/GPU 决策：

- 小模型为 ONNX：使用 `resolve_runtime_device()` 快照中的 ONNX 具体选型。兼容独显免测速；集显或类型未知按既有 OCR 校准决定。
- 小模型为 Torch：使用已核验的 Torch 加速器可用性，不调用 ONNX、不下载 OCR 校准模型。
- CPU：模型、视觉投影均使用 CPU，server 同时关闭额外算子卸载。
- GPU：允许原生运行时按默认规则选择显卡；不要求它与 ONNX 使用同一物理卡，不新增 VLM 测速。
- macOS：保持原生 Metal/CPU 路径。

显式 `MINERU_LLAMA_CPP_BACKEND`、GPU 层数、server 设备或投影设备参数优先于自动模式。
原生设备名称与用户提供的可见设备环境变量保持原样；“主模型 CPU、投影 GPU”等显式组合继续支持。
原生引擎负责实际显卡选择及参数合法性；其自动 GPU 不可用回退保持原样，显式后端不可用及推理错误直接报告，不另行重试。
`llama.cpp device policy` 日志说明共享决策来源；原生 Engine 的 `verbosity=LOG_LEVEL_INFO` 可查看实际设备。

仅自动 ONNX 路径在 Linux 选择 WebGPU、已选适配器为 Intel legacy/Xe-LP/Xe-LPG 架构时，
MinerU 才在初始化期间补充 `GGML_VK_SERIALIZE_SUBMISSIONS=1`。依据来自 ONNX 已有适配器信息，
不再探测 llama 的实际显卡。用户已设置的值（包括 `0`）优先；Torch 和手动选卡路径需自行设置该兼容变量。
临时环境设置使用互斥锁并在成功或异常后恢复；不生成 `GGML_VK_VISIBLE_DEVICES`。
离线 server 仍禁止为自动选型下载校准模型，缺少本地权重时沿用现有 ONNX CPU 回退。

档位推荐只消费小模型后端的 GPU/CPU 结论和进程可用逻辑核数，不受 llama 专用后端参数或诊断失败影响。
GPU 开放全部四档；CPU 至少 12 核开放到 Standard，至少 4 核开放到 Basic，否则只开放 Flash。存在 Standard 时请求默认仍为 Standard。

## 模型预设 {#model-presets}

表格结构模型单独检查 ONNX Runtime 的 `CUDAExecutionProvider`。无论小模型使用 Torch 还是 ONNX，
UNet、LynxTSR 切分模型和合并头都优先使用可加载的 CUDA EP，三个会话均设置 `use_tf32=0`。
Torch 模型指定 `cuda:N` 时，三个会话使用同一逻辑卡号 `N`。未指定编号时使用逻辑卡 `0`。
CUDA EP 负责其支持的算子，网格解码仍由 CPU 完成。该选择不改写全局 ONNX 设备配置。

`MINERU_TABLE_DEVICE` 默认为 `auto`，设为 `cpu` 会跳过 CUDA，`cuda` 在 EP 缺失时还会输出警告。
ONNX 栈的 `model.onnx_device=cpu` 同样禁止表格使用 CUDA。未启用 CUDA 时，ONNX 栈沿用下表或 CPU 策略。

在 Apple Silicon 上使用 Torch MPS 做表内 OCR 时，`auto` 让 UNet 和 LynxTSR 切分模型优先使用 WebGPU，
合并头保留在 CPU。macOS 不传 `dawnBackendType`，由 Dawn 自动选择 Metal。插件不可用或会话初始化失败时，
相应模型回退到 CPU。设置 `MINERU_TABLE_DEVICE=cpu` 可让这三个结构模型都使用 CPU，OCR 继续使用 MPS。
其他 Torch 设备未启用 CUDA 时，表格结构使用 CPU。

选中 GPU 后，Windows 默认使用 DirectML，Linux 使用 WebGPU。Plus-M 根据选中适配器的厂商决定解码设备。
Linux 的 Intel 架构限制在选设备时生效，影响该设备上的全部 ONNX 模型。

| 模型 | Windows | Linux WebGPU |
|---|---|---|
| layout / UNet | GPU | GPU |
| OCR 识别 | 指定型号优先使用同卡 WebGPU，其余使用 DirectML | GPU |
| MFR（Plus-M） | GPU FP16 编码，NVIDIA GPU 解码，其余 CPU 解码 | 同左，NVIDIA 需确认 Vulkan 设备绑定 |
| 正文和表格 OCR 检测（Small Det） | WebGPU 优先，DirectML 备用 | GPU |
| 印章 OCR 检测（PP-OCRv4） | WebGPU 优先，DirectML 备用 | GPU |
| LynxTSR 切分（`eyes_splitter.onnx`） | GPU | GPU |
| LynxTSR 合并（`head.onnx`） | CPU | CPU |

正文、表格和印章检测在模型入口分别标记为 `ocr_det`、`table_det` 和 `seal_det`。
正文按 `RuntimeDevice` 的选型加载权重，CPU 使用 Tiny Det，GPU 使用 Small Det。表格始终使用 Small Det。
印章检测按需加载专用的 PP-OCRv4 模型，保留多边形后处理和弯曲文字裁剪。
三类检测共享设备选型，不单独测速，各自保留独立的参数和会话。选中 CPU 时均使用 CPU，单个会话初始化降级时沿用已选权重。

Windows 的设备选择和自动校准仍使用 DirectML。三类检测优先使用同卡 WebGPU。
OCR 识别只在实测受益的 Radeon 8060S（`1002:1586`）和 RTX 3060 Ti（`10de:2489`）上沿用这一策略。
这些会话按 DXGI LUID、厂商和设备 ID 匹配 WebGPU 注册项。Vulkan 按型号过滤后，
仅在唯一可见显卡的 LUID 与所选适配器一致时启用 WebGPU。插件不可用、无法确认同卡或会话初始化失败时，使用原适配器的 DirectML。
若 DirectML 初始化也失败，仅该会话回退到 CPU。
Windows 上的 LynxTSR 切分模型沿用 ORT 默认的 DirectML metacommands 设置。

| 厂商 | layout | MFR | rec | UNet | 正文、表格和印章检测 |
|---|---|---|---|---|---|
| Intel | 关 | 开 | 关 | 关 | 关 |
| AMD | 开 | 开 | 开 | 开 | 关 |
| NVIDIA | 开 | 开 | 关 | 关 | 关 |
| 其他 | ORT 默认 | ORT 默认 | ORT 默认 | ORT 默认 | ORT 默认 |

厂商表中的开关只控制 DML 的 metacommands。关闭时传入 `disable_metacommands=true`，模型仍由 DML 加速。WebGPU 不使用这些预设。
Intel layout 优先首轮响应；NVIDIA layout 采用后续补测结论。

### Plus-M 公式识别

[Plus-M Lite R4](model-assets.md#plus-m) 直接读取随包发布的编码图和解码图，使用已选适配器的厂商 ID 决定解码路径。K 为单轮最多提议的词数，主模型同时校验 K+1 个位置。

| 已选设备 | 编码 | 解码 |
| --- | --- | --- |
| CPU | CPU FP32 | CPU K2 |
| Intel DirectML 或 WebGPU | GPU FP16 | CPU K2 |
| AMD DirectML 或 WebGPU | GPU FP16 | CPU K4 |
| NVIDIA DirectML | GPU FP16 | 同卡 DirectML K1 |
| NVIDIA WebGPU | GPU FP16 | 同卡 WebGPU K2 |

Intel 和 AMD 上，CPU 会话将有效行的 12 路交叉注意力缓存转成 FP32。解码使用四线程且有多批输入时，
可同时编码下一批。用户设置或进程配额限制为一至三线程时按顺序执行。纯 CPU 路径始终按顺序编解码。Apple Silicon 的 CPU 编码按单图并行，调用线程计入线程预算。
每批最多 8 张，DirectML 编码尾批补零，WebGPU 和 CPU 按实际行数编码，输出只保留真实行。

Windows NVIDIA 在进程选择 DirectML 且未显式指定执行后端时，仅公式模型优先尝试同卡 WebGPU K2。
初始化或推理失败时改用同卡 DirectML K1 的编码器和解码器，推理中的批次用原输入重试。
显式指定的执行后端保持固定。Linux NVIDIA WebGPU 需要确认 Vulkan 设备绑定。
已选 GPU 时，如果所需的 GPU 会话最终不可用，公式识别会报错。其他模型的设备选择保持不变。

### 会话执行与回退

MinerU 在 Windows 创建 DirectML 会话前将进程内 ORT 默认日志等级设为 3（Error）。
同一进程中使用 ORT 默认日志的组件都会屏蔽警告（包括 `ep.dmlexecutionprovider.device_id` 重复设置），
保留错误和致命错误。此设置无法屏蔽导入 ONNX Runtime 时已输出的警告。

每个 DML 会话的 `run` 都串行化，不依赖宿主是否打开全局推理锁。
WebGPU 的所有会话创建和 `run` 共用进程内锁，因为多个会话共享 Dawn 状态；CPU 会话不使用此锁。
参见 [上游并发问题](https://github.com/microsoft/onnxruntime/issues/32561)。
GPU 会话必须实际启用目标 EP，关闭 Python 层整会话静默回退；不支持的图中算子仍可由 ORT 分配给 CPU。
WebGPU 初始化失败时，Windows 的 OCR 检测和识别使用原会话选项重试 DirectML，Linux 和 macOS 使用独立选项创建 CPU 会话。回退保留线程、内存及 profiling 设置，隔离插件绑定。

## 六图测速和阈值

### OCR rec 精简输出

CPU、DML 和 WebGPU 的 ONNX rec 共用 `ctc-ids-scores-v1` 派生图。保留原始 Softmax，在图末端增加
ArgMax / ReduceMax，只返回 `[batch,time]` 的 int64 字符 ID 与 float32 最大置信度。
CTC 去重、blank 删除、置信度平均和输入顺序还原继续由识别器处理；Torch 路径保持现有实现。
对于 `[6,3,48,320]` 输入，原始 `[6,40,18710]` 概率输出约 17.13 MiB，精简输出仅 2.81 KiB。

原始下载权重不被修改。首次使用时惰性加载 `onnx`，在 `model.base_dir/.derived/ocr-rec/` 中按
源文件 SHA256 和输出格式版本生成派生模型，使用文件锁和原子替换保护并发创建。
已安装的 4.5 模型直接使用发布清单中的摘要定位缓存，命中时只检查元数据和文件大小。旧缓存缺少大小记录或文件截断时会重建。
外部传入的模型仍按文件内容计算摘要。当前转换支持内嵌权重的 float32、三维概率输出、固定字符数和 opset ≥ 11 的 rec 图。
正常会话和 CPU 回退都使用同一输出契约；精简模型不是 ORT 特定 EP 的预编译文件。

自动选型也使用该派生图，图转换不计入校准子进程的时限。报告记录源模型、派生模型 SHA256
及 `output_format`，阈值工具拒绝混合完整概率输出和精简输出的报告。已有保存的 cpu/gpu 不会被覆盖；
需要重新测速时设置 `auto`。历史完整概率输出测速保留作为优化前对照，不据此重新推导精简图阈值。
本机阶段耗时、输出一致性和 EP 验证见 [精简 rec 生产验证](https://github.com/opendatalab/MinerU/blob/master/docs/archive/performance/onnx-compact-rec-validation.md)。

### 测量协议

图片和 manifest 位于包内 `resources/onnx_calibration`，包含原始中英数字句子、来源和 SHA256。
重新生成工具 `scripts.make_onnx_calibration_samples` 需要显式提供字体；部署时直接读取固定 PNG，
不需要系统字体。输入复用生产 rec 的 BGR、动态宽度和归一化逻辑；CPU/GPU 使用同一份 batch6。

CPU/GPU 先各预热 1 次、计时 3 次。通常先测 CPU，Windows Intel DirectML 的首次自动校准先测 GPU。
默认线程为 4/1，生产显式线程配置同时应用于测速。
初步比值为 GPU 三次中位数 / CPU 三次中位数。以下任一条件触发追加：

- 比值与当前后端阈值的绝对距离 ≤ 0.1（阈值 0.8 时为 0.7–0.9，含边界）；
- 任一后端的 `(max-min)/median > 0.15`；
- 观测范围 `[min(gpu)/max(cpu), max(gpu)/min(cpu)]` 包含阈值。该范围不是统计置信区间。

追加时复用原来的两个会话，按首轮顺序串行各运行 6 次，使每端总计 10 次：
前 3 次重新归为预热，后 7 次取中位数。已有第 4 次调用保留，不重新建会话或丢弃整个短测。
校准工具的 GPU-first 对照也在两个阶段都先测 GPU。

长测使用包含端点的四分位距 / 中位数衡量波动，并比较前3、后3个正式样本的中位数变化 / 整段中位数。
两者均须 ≤ 0.15。一个孤立慢采样不会自动否决中位数，但持续漂移或大幅波动会令 `decision_valid=false`：
当次使用 CPU、保留 auto，不保存为 CPU 性能胜出。稳定长测最终仍按中位数比值 ≤ 0.8 选择 GPU；
有限采样不保证阈值附近的机器在不同运行中总选同一设备。

worker 报告 schema v5，`measurement` 保存完整自适应规则；`sampling` 保存实际采用的 1＋3 / 3＋7、
追加原因与最初采样；`decision_threshold` 保存本次使用的阈值。`cpu_elapsed` / `gpu_elapsed` 为最终中位数，
每端同时保留全部实际预热、计时、波动与漂移指标。每一次推理均检查输出及重复解码，两个后端解码必须一致。
阈值推导拒绝混合不同测量策略或决策阈值；同一自适应策略内的短测/长测可共同记录，持续不稳定的结果不能用于推导。

本机实测及 NHWC 缩小复现见 [自适应校准与 UHD 770 诊断](https://github.com/opendatalab/MinerU/blob/master/docs/archive/performance/onnx-adaptive-calibration-uhd770-validation.md)。
此前固定 3＋7 与整本测试见 [轮次和预打包报告](https://github.com/opendatalab/MinerU/blob/master/docs/archive/performance/onnx-i7-12700-nhwc-no-prepack-validation.md)。
UHD 770 关闭预打包仍存在内容错误及挂起，生产 WebGPU 布局和预打包参数未因本次校准改动而调整。
阈值在 `mineru.model.runtime.onnx_device` 中集中维护。
阈值按后端独立维护：`dml=0.8`、`webgpu=0.8`，即 GPU 推理耗时至少比 CPU 低 20%。
Linux 8060S 六图预检比值为 0.420、0.502、0.523，解码一致；目前没有跨硬件证据支持另设 WebGPU 数值。
原三机校准推导值为 0.69639683662382，保留为历史参考；已有 24 次记录按 0.8 判断仍得到相同选择。
详细数据见 [DML 三机校准报告](https://github.com/opendatalab/MinerU/blob/master/docs/archive/performance/onnx-selection-validation.md) 和 [Linux WebGPU 生产验证](https://github.com/opendatalab/MinerU/blob/master/docs/archive/performance/onnx-webgpu-validation.md)。

所有设备的校准子进程共用 15 秒时限，包含解释器启动、会话初始化和推理。下载、模型准备和设备发现不计入时限。
1–2 秒是小样本推理目标，选型仍只比较预热后的推理时间。总时限耗尽时本进程使用 CPU，保留 `auto`，不保存测速结论。
结果记录 backend、模型/输入校验值、ORT/EP 版本、参数、provider、初始化、预热和正式计时。
CPU/GPU 解码 token 必须一致，整会话回退 CPU 或计时无效都视为失败。

### Windows Intel DirectML 慢启动恢复 {#intel-dml-recovery}

仅当默认值或配置文件中的 `model.onnx_device=auto` 需要校准 Intel DirectML 且成功获取选型锁时启用。
未获取选型锁时仍可测速，跳过缓存维护。环境变量覆盖（包括
`MINERU_MODEL_ONNX_DEVICE=auto`）、显式或已保存的 `cpu/gpu`、独立测速工具均不触发缓存维护。

从开始创建 DML 会话起满 1 秒仍未完成时，MinerU 检查校准进程实际打开的 Intel 着色器缓存。
只有识别到唯一文件、大小至少 100 MiB 且本阶段读取量不低于该大小时，才中止本次校准。
工作进程退出后，以独占句柄复核文件标识、大小、修改时间和格式，原地改名为 `<原文件名>.mineru.bak`，
由驱动在下次使用时重建。不会覆盖已有备份。文件身份不明、被占用或已改变时保留原件。

中断后仅在剩余时间内重新校准一次，恢复 CPU 优先顺序，继续核对解码结果和采样稳定性。
两轮合计 15 秒，其中预留 0.5 秒收尾。备份失败也不延长时限。
共用该缓存的其他 Python 程序首次调用 GPU 时可能需要重新编译着色器。
如需恢复备份，请先退出使用该缓存的程序，将新生成的同名文件移到别处，再去掉备份名末尾的 `.mineru.bak`。

### 发布前校准

在 Ultra 5 / Arc 130T、i7-12700 / UHD 770、MAX395 / 8060S 上使用相同代码、权重、样本和 ORT：

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_onnx_selection devices
.\.venv\Scripts\python.exe -m scripts.benchmark_onnx_selection run --label ultra5 --luid <集显LUID> --output output/calibration-ultra5
```

另外两台使用 `--label i7` 和 `--label max395`。i7 必须在基准工具中明确选择 UHD 770，
应用的正常独显优先规则仍会选择 RTX 3060 Ti。输出目录必须不存在。

每台运行五个新进程，交替 CPU/GPU 先后顺序。汇总命令只接受完整且协议一致的三份报告：

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_onnx_selection derive <ultra5报告> <i7报告> <max395报告> --output output/threshold.json
```

取 Ultra 5 / MAX395 所有比值的最大值为 L，取 i7 最小比值与 1.0 的较小值为 U。
只有 L < U 才给出中点 `(L + U) / 2` 作为统计建议；当前发布值按用户要求采用 0.8，
不自动用统计建议覆盖正式常量。随后各平台以 `run --threshold <待验证值>` 和新目录运行三个
独立验证进程，要求 Ultra 5、MAX395 全部选 GPU，i7 全部选 CPU。没有有效区间或验证失败时不发布阈值。
阈值为 `None` 表示三机校准尚未完成；此时自动集显路径使用 CPU、保留 `auto`，显式 GPU 及独显仍可使用。

Linux 使用同一个工具（从项目根目录运行）：

```bash
.venv/bin/python -m scripts.benchmark_onnx_selection devices
.venv/bin/python -m scripts.benchmark_onnx_selection run --label linux-8060s --expect gpu --output output/webgpu-calibration
.venv/bin/python -m scripts.benchmark_onnx_selection run --label linux-8060s --threshold 0.8 --expect gpu --output output/webgpu-validation
```

第一条 run 启动 5 个新进程、交替 CPU/GPU 顺序；第二条启动 3 个独立验证进程。
Linux 标签可自定义，独立验证必须显式提供 `--expect cpu|gpu`；`--luid` 仅用于 DML。
WebGPU 推导新阈值需要至少三台不同标签机器的完整五进程报告，同时有 CPU/GPU 优胜组，
各组通过 `--expect` 按独立性能证据标记。不能混合 DML/WebGPU、EP 版本或 WebGPU 参数来推导阈值。
报告 schema v2 增加 backend/EP 字段；推导工具仍接受历史 v1 DML 报告。
WebGPU 阈值为 `None` 时，需要校准的 auto 路径保留 `auto` 并临时使用 CPU；显式 `gpu` 和确认的独显不受此限制。

## 安装 {#installation}

Windows x64 从 MinerU 4.5 和 DocVortex 0.9 起统一安装 `onnxruntime-windowsml>=1.30.1,<2`。
该发行包提供 CPU 和 DirectML。MinerU 仍按模型显式创建会话，检测优先走同卡 WebGPU，
不启用 Windows ML 的自动 EP 下载与调度。DocVortex 的 Magika 继续使用 CPU。
其余平台（包括 macOS）使用 `onnxruntime>=1.24.4,<2`。

各平台统一安装 `onnxruntime-ep-webgpu>=0.6.0,<1`，插件与已有的 ONNX Runtime 共用运行时。
实际安装取决于上游是否为目标系统提供 wheel。0.6.0 的 macOS 插件需要 Apple Silicon 和 macOS 14 或更新版本。
Linux 还需系统提供 `libvulkan.so.1` 和可用的 GPU Vulkan 驱动。使用 uv 管理环境：

```bash
.venv/bin/uv pip install --python .venv/bin/python -e .
.venv/bin/uv pip check --python .venv/bin/python
```

插件注册前，`ort.get_available_providers()` 不一定列出 WebGPU。Windows 上可查看 `ONNX session ready` 日志，
核对 `ocr_det`、`table_det` 和 `seal_det` 的首选 provider 是否为 `WebGpuExecutionProvider`。在使用 MPS 的 Mac 上，
可通过同一日志核对 `unet` 和 `lynxtsr_splitter`。

在 macOS 上，部分 ORT 和 WebGPU 插件版本会同时加载同名的 Objective-C 遥测类
（[上游问题 #34746](https://github.com/microsoft/onnxruntime/issues/34746)）。
MinerU 默认只在注册插件时过滤这两个库的 `MATStreamingSessionDelegate` 重名提示。
注册期间进程内的其他标准错误输出会延迟到注册结束后写回。若宿主在此期间启动继承标准错误的子进程，
子进程后续的日志可能无法显示。可在启动宿主前设置 `OBJC_DEBUG_DUPLICATE_CLASSES=YES` 停用过滤并查看原始输出。

在 Windows x64 上，若清理旧版 ONNX Runtime 后缺少 `onnxruntime` 模块文件，可强制重装
`onnxruntime-windowsml` 恢复。保留独立的 `onnxruntime-ep-webgpu` 插件。
安装后用 `import onnxruntime; print(onnxruntime.__version__, onnxruntime.get_available_providers())` 检查实际能力。

Windows x64 的 `onnxruntime-windowsml==1.30.1.202610302006` 在导入时可能输出
`Init provider bridge failed`。实测的 CPython 3.14 wheel 没有附带 `onnxruntime_providers_shared.dll`。
仅凭导入警告无法判断 GPU 是否生效。检查自动选卡日志和各模型的实际 provider，
并保留后续的插件注册、会话创建和推理错误。不要从其他 ORT 发行包复制 DLL。

文件识别使用 `mineru-magika>=1.0.3,<1.1.0`，Python 导入名仍为 `magika`，由 DocVortex 声明依赖。
迁移已有环境时须先卸载旧 `magika`，再安装新发行包，避免两个包覆盖同一模块。
不能把两个 Magika 发行包同时存在视为有效安装。

旧版 DirectML 发行包的历史实测结果见 [依赖验收报告](https://github.com/opendatalab/MinerU/blob/master/docs/archive/performance/onnx-dependency-validation.md)。
