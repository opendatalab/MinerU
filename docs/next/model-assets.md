# MinerU 4.5 模型资产

`mineru/model/registry.py` 定义仓库、必需文件和档位映射；`download.py` 负责显式下载、目录锁和完整性检查。
两个资源包常量为 `MINERU_4_MODELS_TORCH` 和 `MINERU_4_MODELS_ONNX`；
`small_model_repo()` 按小模型后端选择资源包，`vlm_model_repo()` 独立选择 VLM 权重。

| 小模型后端 | basic | standard |
|---|---|---|
| torch | MinerU-4.5_models_torch | Torch 资源包 + 所选 VLM 引擎的权重 |
| onnx | MinerU-4.5_models_onnx | ONNX 资源包 + 所选 VLM 引擎的权重 |

llama.cpp 选择 Q8_0 GGUF 和 mmproj；vLLM/lmdeploy/显式 MLX 选择原始 VLM 权重。
ARM Mac 默认 Torch MPS + llama；Linux/Windows 基础包默认 ONNX + llama，安装 full 且有加速器时默认 Torch + 平台引擎。
远程 VLM 不要求本地 VLM 权重。`full` 仅为安装 extra，不再是运行时后端名称。

两个小模型包均可从 Hugging Face 和 ModelScope 获取。两个平台的模型文件逐字节一致。

### 从 4 升级到 4.5

保留原来的 `model.base_dir`，运行 `mineru-kit models download --tier basic` 下载所选后端的 4.5 小模型包。
ONNX 约 433 MB，Torch 约 412 MB。4.5 独立安装，不读取或修改 4 代目录。首次推理按需下载请求的资源。
客户端下载后按内置清单校验大小和 SHA-256，逐个文件原子发布。中断后可续传，再次下载只补齐当前仓库缺失或损坏的文件。
已有早期 4.5 资源时，请补齐 `MFR/pp_formulanet_plus_m_lite/`。旧公式权重和派生缓存不会自动删除。
`model.source=local` 下的推理仅使用本版资源，缺失时会列出具体路径。

推理加载、托管服务预检和 `models show` 只检查已发布文件的类型和大小。怀疑文件内容损坏时，
用 `mineru-kit models verify` 只读校验仓库文件的 SHA-256，再用 `mineru-kit models download` 修复，必要时联网补齐。
两条命令都不检查本地派生缓存，派生缓存不影响仓库就绪状态。

## 下载与离线运行

```bash
export MINERU_MODEL_SMALL_BACKEND=onnx
export MINERU_MODEL_VLM_ENGINE=llama-cpp
export MINERU_MODEL_SOURCE=huggingface
mineru-kit models download --tier standard --small-backend onnx --vlm-engine llama-cpp --source huggingface
mineru-kit models verify --tier standard --small-backend onnx --vlm-engine llama-cpp

export MINERU_MODEL_SOURCE=local
mineru-kit parse input.pdf --tier basic -o output.md
```

`MINERU_MODEL_BASE_DIR` 可指定独立模型根目录。`--small-backend`、`--vlm-engine` 只覆盖当前模型管理命令；解析和服务运行时读取环境变量或配置文件。
Layout、正文/表格/印章文本检测、OCR 识别、公式主批次、UNet 和 LynxTSR 切分模型共享 [ONNX 设备选择](onnx-device.md#model-presets)。
`model.onnx_device=auto/cpu/gpu` 控制 ONNX 选型并保存设备偏好。
环境变量为 `MINERU_MODEL_ONNX_DEVICE`。自动模式复用六图 rec 校准与输出检查；Linux 还执行 Intel 架构策略。
公式尾批次按有效行解码，设备选择以日志中的实际 provider 为准。
CPU 算子线程读取 `MINERU_INTRA_OP_NUM_THREADS` 和 `MINERU_INTER_OP_NUM_THREADS`，默认 4/1。
在 Apple Silicon Mac 上，若表内 OCR 使用 Torch MPS，UNet 与 LynxTSR 切分默认优先使用 WebGPU，合并头用 CPU。
有至少 12 个可用 CPU 核心时，前两个模型的 CPU 算子默认使用 8/1，并关闭算子内线程空转，合并头仍用 4/1。
显式指定算子内线程数或设置有效的 `MINERU_INTRA_OP_NUM_THREADS` 可覆盖线程策略，不影响 WebGPU 选择。
llama.cpp 自动模式直接复用小模型后端的 CPU/GPU 结论：ONNX 使用进程快照中的 DirectML/WebGPU 具体选型，
Torch 使用已验证的加速器可用性。兼容独显优先和集显 OCR 校准由 ONNX 统一处理；不增加 VLM 测速。
MinerU 不再枚举 ggml、匹配跨后端身份、过滤显卡或重映射设备名；GPU 模式下由原生引擎选择具体显卡，
不要求与 ONNX 同卡。显式后端、GPU 层数、server 设备和投影参数优先，支持主模型 CPU、投影 GPU 的组合。
macOS 保持原生 Metal/CPU 路径。

Engine 和 `mineru-kit vlm-server` 的 llama 入口共用这套决策。仅自动 ONNX 路径在 Linux 选择 WebGPU，
且已有适配器信息明确属于 Intel legacy/Xe-LP/Xe-LPG 时，才补充 `GGML_VK_SERIALIZE_SUBMISSIONS=1`。
该规避沿用已验证的架构范围，未重新探测 llama 实际设备；Windows、其他架构、Torch 和手动选卡不自动补充。
手动使用受影响 Intel GPU 时须自行设置该变量。已有的显式环境值保持不变：原生开关检查变量是否存在，
设为 `0` 同样会开启，撤销须 `unset`。进程内初始化结束后恢复临时环境；变更已缓存的 Vulkan 环境须使用新进程。

server 的 `--offline` 同样约束 ONNX 校准模型读取，缺少本地模型时沿用 CPU 回退，不发起下载。
`hardware info` 保留独立 llama 诊断；诊断失败不会降低推荐档位或改变运行设备。
其他 VLM 引擎和远程 VLM 不使用 llama.cpp 的运行策略，也不会因自动档位推荐而触发 llama 探测。
详细规则见 [ONNX 设备选择](onnx-device.md#llama-auto-mode)。

## 资源结构

两个资源包均使用 `Layout/`、`OCR/paddleocr/`、`MFR/pp_formulanet_plus_m_lite/`、`Table/`。

- 所有本地版面检测统一使用 PP-DocLayoutV4。Torch 仓库的 `Layout/PP-DocLayoutV4/` 存放 `model.safetensors`、`config.json`、`preprocessor_config.json` 和 `inference.yml`。ONNX 仓库同路径存放 `inference.onnx` 与 `inference.yml`。两者均按四角外接矩形和双头阅读顺序解码，升级时旧版布局权重不会被列入下载清单。
- Torch 和 ONNX 的正文检测按设备选型加载 PP-OCRv6，CPU 使用 Tiny Det，GPU 使用 Small Det。表格方向判断和表内 OCR 始终使用 Small Det，文字识别统一使用 Small Rec。正文与表格共用 Small Det 权重文件，分别保留各自的检测参数。OCR 权重逐文件登记，已有目录也会检查新增的 Small Det。OCR TXT 字符表位于 `mineru/model/ocr/data/ppocrv6_dict.txt`，Torch/ONNX 共用。
- Seal：PP-OCRv4 mobile detector，使用多边形后处理、弯曲文字裁剪和共享 Small Rec。没有普通 OCR 替代 seal 的隐式降级。
- MFR 使用 PP-FormulaNet Plus-M Lite R4，共用预处理、tokenizer 和公式修复。ONNX 按原图面积排序，每批最多 8 张，输出按原顺序回填。
- Table 使用两仓库相同的 `Table/unet.onnx`、`Table/LynxTSR/eyes_splitter.onnx` 和 `Table/LynxTSR/head.onnx`。Basic 的表格方向判断、表内检测和结构模型补读使用同一份表格 OCR 实例。两路结构共享转正后的 Small Det 和 Small Rec 结果，按表线和文字归属选择结构。只有需要复核时才运行另一候选，选定后再拆分跨格文字和补读。Flash 的表格文字投影也使用 Small Det。
- Basic 使用 Torch MPS、Torch CUDA 或 ONNX CPU 做表内 OCR 时，以当前处理窗口内的待识别表格数安排推理。
  多张表按原顺序处理，上一张的结构识别可与下一张的 OCR 同时进行，即使它们位于不同页面。
  只有一张表时，若表线足以确定首选模型，就在 OCR 期间计算 UNet 单元格框或 LynxTSR 网格。
  需要文字数量才能选型时会等 OCR 完成。每个窗口最多使用一个结构工作线程，结束前完成回填并释放线程。
  表内 OCR 使用 DirectML 或 WebGPU 时保持串行。MPS OCR 可与 WebGPU 结构推理重叠，WebGPU 会话之间仍串行执行。

ONNX OCR YAML 保留上游配置，`MinerU` 字段另外记录运行时阈值、宽度边界和字典位置。表格检测采用 0.5 的框置信度阈值和 1.6 的扩张系数，关闭检测框合并。

## 可重复准备与验证

在安装了 Torch 扩展的开发环境中准备两套公式模型和 ONNX 仓库。

```bash
uv pip install --python .venv1/bin/python -e '.[torch]'
.venv1/bin/python -m scripts.prepare_onnx_models prepare --output-dir output/model-migration/models
.venv1/bin/python -m scripts.prepare_onnx_models verify \
  --repo-dir output/model-migration/models/MinerU-4.5_models_onnx
```

脚本使用固定源 revision；下载可利用 HF 缓存恢复。Seal 使用公开 `torch.onnx.export` API 导出 FP32、opset 17、动态 batch/高/宽概率图。
客户端以 `mineru/model/data/` 内置清单为准。准备脚本生成的 `manifest.json` 记录文件路径、大小和 SHA-256。准备脚本还会记录来源、ONNX 签名、工具版本和导出验证。权重和验证产物保存在忽略的 `output/` 目录中。

组件验证示例：

```bash
.venv1/bin/python -m scripts.validate_onnx_models table-ocr table.png \
  --output-dir output/model-migration/validation/table-ocr
.venv1/bin/python -m scripts.validate_onnx_models seal seal.png \
  --output-dir output/model-migration/validation/seal
.venv1/bin/python -m scripts.validate_onnx_models layout page1.png page2.png \
  --output-dir output/model-migration/validation/layout
.venv1/bin/python -m scripts.validate_onnx_models mfr formula1.png formula2.png \
  --output-dir output/model-migration/validation/mfr
```

使用独立 core 环境验证 light，而不是通过隐藏已安装的重依赖模拟：

```bash
uv venv output/model-migration/core-venv
uv pip install --python output/model-migration/core-venv/bin/python -e .
MINERU_INTRA_OP_NUM_THREADS=2 output/model-migration/core-venv/bin/python \
  -m scripts.validate_onnx_models parse input.pdf --small-backend onnx --tier basic \
  --rounds 2 --output-dir output/model-migration/validation/light-basic
```

验证报告分别保存初始化、首次/重复推理时间、进程峰值 RSS、结果包和叠图。公式逐项比较文本；版面检查页序、标签、几何和阅读顺序。

Seal 首先以 `rtol=1e-4, atol=1e-5` 比较概率图。若超限，报告保留失败标记并追加 Torch FP64 参考误差，
同时严格要求检测阈值掩码、多边形、裁剪图和最终文本一致；不会静默扩大概率图容差。完整验收结论应同时说明数值结果与语义结果。

发布按“本地验证 → HF 上传 → 新目录真实下载 → 本地来源解析”执行。ModelScope 镜像必须复制相同文件并核对哈希，不能指向旧模型仓库。

## 公式识别

`scripts.prepare_onnx_models` 按发布清单获取两个后端的轻量公式包，并验证 ONNX 图的接口和共享权重。

### Plus-M Lite R4 {#plus-m-lite}

两个小模型后端默认加载 R4。按十进制 MB 统计客户端实际下载的公式图、权重、配置和词表映射。
加载时会还原卷积通道，显存占用不会同比例缩小。

| 后端 | 早期 4.5 | R4 | 文件数 |
| --- | ---: | ---: | ---: |
| Torch | 619.71 MB | 170.27 MB | 4 |
| ONNX | 593.72 MB | 202.32 MB | 2 |

- Torch 加载 `PP-FormulaNet_plus-M.safetensors` 和独立的 `plus_m_draft.safetensors`。
- ONNX 只下载 `graphs.zip` 和 `weights.data`。图包收纳两张编码图、四张解码图、分词器配置和词表映射。
  加载时从压缩包读取所选图，ONNX Runtime 直接访问同目录的共享权重，无需解压到磁盘或生成 FP16 缓存。
  已有早期 R4 散件的用户也需要这两个文件。旧散件不再读取，升级时不会自动删除。
- Torch 的 `PP-FormulaNet_plus-M_inference.json` 和 `original_ids.npy` 仍作为独立文件发布。离线部署请完整复制对应后端的 R4 目录。
  客户端按随包清单验证下载，后续可用 `mineru-kit models verify` 复查。

生成在紧凑词表上进行，结束后通过 `original_ids.npy` 还原原 ID，再交给 50,000 项原分词器。
未保留的词条无法直接生成，含少见文字的公式可能改变含义。评估时应使用实际版面框和原始页图，
保留行间公式的灰点处理。核查所有发生变化的输出时需要对照原图，不能只看平均分。

### Plus-M 运行时解码 {#plus-m}

草稿头从 512 个候选中为后续 K 个位置提出建议，主模型在 25,600 项中并行验证每个位置。
只提交连续匹配的前缀和主模型给出的下一个词条。批形状和浮点舍入可能改变分数相近的候选顺序。
两端保留原有灰点处理、复读检测和 2,560 步上限。长公式另有连续 256 个 token 的纯 `\quad` 重复检查。
停止生成只能限制重复长度，无法修正已经误识别的前缀。

- Torch CPU 使用 FP32，MPS 和 CUDA 使用 FP16。四步头在 MPS 和 CPU 上采用快速验证，
  CUDA 上采用分组矩阵乘法的对齐验证，尽量复现单步结果。NVIDIA CUDA 使用 PyTorch 原生内存分配器时，
  可为 512 步解码段捕获 CUDA Graph。两个 Basic 窗口同时活跃时，新段跳过录图。
- ONNX 的 CPU 图使用 4 位舍入修正，在初始化时恢复 FP32 权重。解码器以相邻 FP16 值的间距为单位保存偏差。
  GPU 编码器保留零值符号位差异。CPU 解码按行退出，NVIDIA 解码在 GPU 上保留 KV。
  设备分配、草稿步数和跨批预取见 [ONNX 公式识别](onnx-device.md#plus-m-公式识别)。

## 其他 ONNX 模型的 batch 现状

- Layout 图和封装均支持真 batch；通过逐页框数量拆分合并输出，再独立执行过滤与阅读顺序处理。
- OCR det 按预处理后完全相同的尺寸分桶，桶满或处理尾批时一次调用 ORT；不补边，结果恢复原输入顺序。
- OCR rec 图和封装都支持真实批量，默认 batch=6，按宽高比排序并将同批文本行补齐到共同宽度。
  单批同步执行。CPU 多批识别时，每次调用最多使用两个工作线程，共享同一个 ONNX 会话，每轮最多提交四批。
  这两条线程独立于 ORT 算子线程设置。多个请求并发时，峰值内存可能增加。DirectML 和 WebGPU 仍串行执行推理。

小模型文件缺失或校验失败时，重新执行对应的下载命令即可补齐。

Layout 与 OCR det 保留现有批次参数，PDF 主流程当前上限分别为 2 和 16；OCR det 尺寸不匹配时自然形成不同的桶，实际批次可小于上限。
单图检测共用批处理路径；无效批次上限、Layout 数量数组异常或检测输出 batch 不匹配时明确报错。

真批处理验证：

```bash
MINERU_INTRA_OP_NUM_THREADS=2 MINERU_INTER_OP_NUM_THREADS=1 .venv1/bin/python \
  -m scripts.validate_detection_batching components --output-dir output/detection-batching/components
MINERU_INTRA_OP_NUM_THREADS=2 MINERU_INTER_OP_NUM_THREADS=1 .venv1/bin/python \
  -m scripts.validate_detection_batching parse demo/pdfs/demo1.pdf demo/pdfs/demo2.pdf \
  --output-dir output/detection-batching/parse
```

验证脚本记录实际 ORT 输入形状，比较逐图/合批结果，并输出检测叠图、真实解析结果、耗时及进程峰值 RSS。
