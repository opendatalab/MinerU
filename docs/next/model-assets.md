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

保留原来的 `model.base_dir`。显式下载和推理首次加载时，MinerU 先检查 4.5 目录，再从同一根目录下对应的
`MinerU-4_models_onnx` 或 `MinerU-4_models_torch` 复用文件，最后只下载仍然缺失的部分。
迁移或下载时，4.5 按客户端内置清单核对文件大小和 SHA-256，再将验证通过的文件独立写入新目录。原有目录、完成标记和旧版客户端不受影响。
从 4.4.6 完整缓存升级时，两个后端都需补齐 PP-DocLayoutV4、Small Det 和 LynxTSR。
Torch 还需下载印章检测权重 `seal_PP-OCRv4_det_infer.safetensors`，ONNX 继续复用 `seal_PP-OCRv4_det_infer.onnx`。
两个后端分别使用各自的公式配置。

在 `model.source=local` 下，推理也可以离线复用和派生，资源不足会列出具体缺口。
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

两个资源包均使用 `Layout/`、`OCR/paddleocr/`、`MFR/pp_formulanet_plus_m/`、`Table/`。

- 所有本地版面检测统一使用 PP-DocLayoutV4。Torch 仓库的 `Layout/PP-DocLayoutV4/` 存放 `model.safetensors`、`config.json`、`preprocessor_config.json` 和 `inference.yml`。ONNX 仓库同路径存放 `inference.onnx` 与 `inference.yml`。两者均按四角外接矩形和双头阅读顺序解码，升级时旧版布局权重不会被列入下载清单。
- Torch 和 ONNX 的正文检测按设备选型加载 PP-OCRv6，CPU 使用 Tiny Det，GPU 使用 Small Det。表格方向判断和表内 OCR 始终使用 Small Det，文字识别统一使用 Small Rec。正文与表格共用 Small Det 权重文件，分别保留各自的检测参数。OCR 权重逐文件登记，已有目录也会检查新增的 Small Det。OCR TXT 字符表位于 `mineru/model/ocr/data/ppocrv6_dict.txt`，Torch/ONNX 共用。
- Seal：PP-OCRv4 mobile detector，使用多边形后处理、弯曲文字裁剪和共享 Small Rec。没有普通 OCR 替代 seal 的隐式降级。
- MFR 使用 PP-FormulaNet Plus-M，共用预处理、tokenizer 和公式修复。ONNX 按原图面积排序，每批最多 8 张，输出按原顺序回填。
- Table 使用两仓库相同的 `Table/unet.onnx`、`Table/LynxTSR/eyes_splitter.onnx` 和 `Table/LynxTSR/head.onnx`。Basic 的表格方向判断、表内检测和结构模型补读使用同一份表格 OCR 实例。两路结构共享转正后的 Small Det 和 Small Rec 结果，按表线和文字归属选择结构。只有需要复核时才运行另一候选，选定后再拆分跨格文字和补读。Flash 的表格文字投影也使用 Small Det。
- Basic 使用 Torch MPS、Torch CUDA 或 ONNX CPU 做表内 OCR 时，以当前处理窗口内的待识别表格数安排推理。
  多张表按原顺序处理，上一张的结构识别可与下一张的 OCR 同时进行，即使它们位于不同页面。
  只有一张表时，若表线足以确定首选模型，就在 OCR 期间计算 UNet 单元格框或 LynxTSR 网格。
  需要文字数量才能选型时会等 OCR 完成。每个窗口最多使用一个结构工作线程，结束前完成回填并释放线程。
  表内 OCR 使用 DirectML 或 WebGPU 时保持串行。MPS OCR 可与 WebGPU 结构推理重叠，WebGPU 会话之间仍串行执行。

ONNX OCR YAML 保留上游配置，`MinerU` 字段另外记录运行时阈值、宽度边界和字典位置。表格检测采用 0.5 的框置信度阈值和 1.6 的扩张系数，关闭检测框合并。

## 可重复准备与验证

转换依赖只安装在开发环境，不属于 MinerU 的运行依赖：

```bash
uv pip install --python .venv1/bin/python 'onnx>=1.17,<2'
.venv1/bin/python -m scripts.prepare_onnx_models prepare --output-dir output/model-migration/models
.venv1/bin/python -m scripts.prepare_onnx_models verify \
  --repo-dir output/model-migration/models/MinerU-4.5_models_onnx
```

脚本使用固定源 revision；下载可利用 HF 缓存恢复。Seal 使用公开 `torch.onnx.export` API 导出 FP32、opset 17、动态 batch/高/宽概率图。
发布仓库的 `manifest.json` 记录文件路径、大小和 SHA-256。准备脚本还会记录来源、ONNX 签名、工具版本和导出验证。权重和验证产物保存在忽略的 `output/` 目录中。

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

## Plus-M PTH 到 ONNX 对照实验

`scripts.export_formula_onnx` 从当前 Torch 资源包的 PTH 导出 CPU FP32 模型：
先导出编码器和单 token KV 缓存解码步骤，再用 ONNX Loop 组成独立的 image → token IDs 模型。
导出保留动态 batch、动态序列长度和 EOS/PAD。4 代仓库保留在第 1536 步强制结束的历史单图，供旧版客户端和原图对照使用。
4.5 的准备脚本固定原始单图和词表版本，拆分后只发布 FP32 双图及词表配置。

```bash
.venv1/bin/python -m scripts.export_formula_onnx \
  --weights-dir output/model-migration/models/MinerU-4.5_models_torch/MFR/pp_formulanet_plus_m \
  --output-dir output/formula-onnx-comparison

.venv1/bin/python -m scripts.compare_formula_onnx \
  --reference output/model-migration/models/MinerU-4_models_onnx/MFR/pp_formulanet_plus_m/PP-FormulaNet_plus-M.onnx \
  --candidate output/formula-onnx-comparison/PP-FormulaNet_plus-M.from_torch.onnx \
  --config output/model-migration/models/MinerU-4.5_models_onnx/MFR/pp_formulanet_plus_m/PP-FormulaNet_plus-M_inference.yml \
  --weights-dir output/model-migration/models/MinerU-4.5_models_torch/MFR/pp_formulanet_plus_m \
  --inputs-json output/model-migration/formula-inputs.json \
  --output-dir output/formula-onnx-comparison
```

`--inputs-json` 接收公式图像路径的 JSON 数组。报告分别记录完整 token、LaTeX、原始权重按值匹配、
图节点/算子统计、编码器特征与前 16 步 logits 的三方数值对照，以及 batch=2 与逐项推理的结果。
权重匹配递归访问控制流子图，并考虑 Paddle/Torch Linear 权重的转置；未匹配项不能直接解释为权重不同。

`scripts.check_formula_generation_limit` 使用同样的 `--reference`、`--candidate` 和 `--output-dir` 参数，
在诊断副本中固定 argmax 为非 EOS token，保留原图的序列更新和停止逻辑，验证超长序列边界。

### Plus-M 轻量模型 {#plus-m-lite}

可单独替换公式识别权重。未指定轻量包时沿用发布版 4.5 模型。以下按十进制 MB 统计单个后端的
公式模型目录，包括权重、图、配置、词表映射及校验清单。加载时会还原卷积通道，显存占用不会同比例缩小。

| 后端 | 发布版 | 25,600 行轻量包 | 50,000 行对照包 |
| --- | ---: | ---: | ---: |
| Torch | 619.71 MB | 170.27 MB | 217.95 MB |
| ONNX | 593.72 MB | 204.26 MB | 266.57 MB |

有本地 4.5 权重时，可以在源码根目录离线导出。只需一种后端时，省略另一种后端的参数。
导出 Torch 权重需要安装 `mineru[torch]`。脚本按发布清单核对输入文件，不覆盖已有的目标子目录。

```bash
models="$HOME/.mineru/models"
python -m scripts.export_plus_m_lite \
  --torch "$models/MinerU-4.5_models_torch/MFR/pp_formulanet_plus_m" \
  --onnx "$models/MinerU-4.5_models_onnx/MFR/pp_formulanet_plus_m" \
  --output "$models/plus-m-lite"
export MINERU_MODEL_MFR_LITE_DIR="$models/plus-m-lite"
```

已有轻量包时可直接设置 `MINERU_MODEL_MFR_LITE_DIR` 或配置文件中的 `model.mfr_lite_dir`。
请指定含后端子目录的根目录，重启进程后生效。
只在创建公式模型时加载当前后端的包。其余小模型仍按原配置加载。取消该配置并重启即可恢复发布版。
需要完整词表做回归对照时，导出命令加 `--full-vocab` 并指定另一输出目录。不要混用两个版本的文件。

导出器默认读取源码中的 `scripts/data/plus_m_25600.hex`，同步裁剪输入嵌入和输出投影。
位图按原 ID 升序排列，每个字节从低位到高位对应八个 ID。19,903 个保留项来自公式语料、特殊标记、
字节和跨语言字符保护及中文题库的并集，其余 5,697 项按原输入嵌入的 L2 范数降序补齐，同分时原 ID 小的优先。
生成在紧凑词表上进行，结束后通过 `original_ids.npy` 还原原 ID，再交给 50,000 项原分词器。
未保留的词条无法直接生成，含少见文字的公式可能改变含义。评估时应使用实际版面框和原始页图，
保留行间公式的灰点处理。核查所有发生变化的输出时需要对照原图，不能只看平均分。

- Torch 读取 `torch/PP-FormulaNet_plus-M.safetensors`，在加载时还原卷积的全零通道。CPU 默认使用 FP32，MPS 和 CUDA 使用 FP16。
  导出 25,600 词表的 Torch 包时，脚本会从 `scripts/data/` 复制配套的 `plus_m_draft.safetensors`（2.19 MB）。
  草稿头为后续四个位置各预测一个候选，主模型一次验证五个位置，只提交连续匹配的前缀和主模型选出的下一个词条。
  MPS 和 CPU 自动使用快速版，其他 Torch 设备使用对齐版。对齐版对易受浮点误差影响的矩阵乘法分组，
  尽量复现单步解码。两种模式都可能因设备和计算形状不同而产生少量输出差异。
  旧版不含草稿头的包继续单步解码，重新导出到新目录即可启用草稿头。完整词表和自定义提示沿用原路径。
  NVIDIA CUDA 使用 PyTorch 原生内存分配器时，可为每个 512 步解码段捕获 CUDA Graph。
  两个 Basic 窗口同时活跃时，新段跳过录图，草稿验证仍使用对齐版。
- ONNX 读取 `onnx/` 下的编码器及解码器。常规图与 `*.fp16.onnx` 通过标准外部数据共享 `encoder.data`、`decoder.data`。
  半精度编码器额外保存零值符号位的差异，初始化时通过常量运算恢复卷积权重的原始位型，避免在 AMD 上改变识别结果。
  DirectML 和 WebGPU 直接加载半精度编码器。NVIDIA 使用 GPU 单步解码，Intel、AMD 采用 GPU 编码和 CPU 分段解码。
  CPU 图对保留的半精度矩阵和卷积核另存每个数值的 4 位舍入修正。轻量包的解码器以该权重附近的 FP16 数值间距为单位保存偏差，
  编码器和完整词表对照包使用相对误差。
  初始化时还原为 FP32 参与运算。舍入修正仍有误差，可能改变分数相近的候选次序。
  紧凑包在首段 512 步后，每个续写段的中点额外检查连续 256 个 token 的纯 `\quad` 重复。
  原段末周期检查、灰点处理和 2,560 步上限保持不变。
- 复制模型时保留整个后端子目录，包括 `*_inference.json`、`sha256.json` 和紧凑包的 `original_ids.npy`。
  运行时只需要轻量包里的公式模型文件。文件缺失或摘要不符会报错。
  清单用于发现文件混用和损坏，模型包应来自可信来源。

可用以下命令直接识别公式裁图。Torch 可选 `mps`、`cuda` 或 `torch-cpu`。
Windows ONNX 可分别选 `dml` 和 `webgpu`，`cpu` 可单独核验 ONNX CPU 路径。
命令接收未提亮的原始 RGB 裁图，核对实际执行设备，按输入顺序输出 JSON。

```bash
python -m scripts.predict_plus_m_lite --model-dir /path/to/plus-m-lite --device mps formula1.png formula2.png
```

### Plus-M 运行时分段解码 {#plus-m}

默认配置下，各平台的 ONNX 后端从 4.5 模型目录加载 `encoder.onnx` 和 `decoder.onnx`，合计约 564 MiB。
全新安装直接下载双图。旧单图 SHA-256 匹配时，客户端以随包模板和原文件中的权重分块还原缺失成员，
校验结果与公开文件一致后原子替换。无法识别的单图留在原处，缺失成员按模型源设置处理。

开发者更新模型时，用已验证的单图、双图目录和转换代码重新生成模板，并同步更新客户端的发布清单。

```bash
python -m scripts.prepare_mfr_templates \
  output/model-migration/models/MinerU-4_models_onnx/MFR/pp_formulanet_plus_m/PP-FormulaNet_plus-M.onnx \
  output/model-migration/models/MinerU-4.5_models_onnx/MFR/pp_formulanet_plus_m \
  mineru/model/data/plus_m.zip
```

选中 DirectML 或 WebGPU 后，客户端在模型根目录的 `.derived/mfr/` 下按转换版本和输入、输出摘要隔离缓存，
按需生成 `encoder.fp16.onnx`（约 140 MiB）。
[选中 NVIDIA 并满足设备绑定条件](onnx-device.md#model-presets)时，还会派生 `decoder.fp16.onnx`（约 142 MiB）。
生成时核对 FP32 输入和 FP16 输出的 SHA-256。后续加载已安装的发布模型时，按版本目录和模板推算的文件大小复用缓存，
缺失或长度不符时在本地重建。若怀疑同尺寸的派生文件损坏，可移除对应的 FP16 文件，下一次使用时会重新生成。保留 FP32 文件用于回退。
CPU 解码使用的缓存转型图在内存中创建。不同精度和设备的公式识别结果可能有差异。

对已验证的 Plus-M 单步解码图，CPU 解码器直接按四维张量计算注意力，省去每个 token
重复构造形状的操作。其他单步结构保留原有注意力计算。

ONNX 双图最多生成 2560 个 token。CPU 解码器每 512 步移除已结束行，GPU 解码器保持固定批宽并忽略已结束行。
Torch Plus-M 标准增量解码
使用相同上限，首段后的每个续写批最多 16 行。两者均从第 512 步起检查最近 256 个 token
是否按 1–32 步周期完全重复。ONNX 在段末检查，Torch 每 256 步检查。触发时只停止对应行，
已生成的重复前缀仍可能有误。自定义提示、非增量路径及 Plus-S 保留原有解码策略。

`scripts.benchmark_formula_onnx` 用 `--images-dir` 指定含 `manifest.json` 的公式样本目录，
用 `--reference`、`--candidate`、`--config`、`--output-dir` 指定两个模型、字典配置及输出目录。
它将原始 36 张和 demo1/demo2 的 117 张分开，按原图像素面积升序排列，测试真实 batch=1/2/4/8/16。
每个配置在独立 CPU ORT 进程中预热后测两轮，固定 intra-op=2、inter-op=1；配置间交替模型先后次序。
计时只包含 `session.run`，原始数据同时保存逐批耗时、EOS 截断后的 token、LaTeX 和进程峰值 RSS。
生产公式 CPU 封装采用 batch=8 上限；调用方请求更小批次时仍遵守其上限。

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
