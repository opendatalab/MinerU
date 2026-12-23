# Plus-M Lite 的 ONNX 草稿解码

一个本地包同时支持 ONNX CPU、DirectML 和 WebGPU。构图使用第四轮草稿头和配套的 25,600 词 Lite 教师模型。部署时使用 ONNX Runtime，无需读入 Torch 权重。原 Lite 包仍可按原路径加载。

## 导出与使用

从仓库根目录执行。仅导出时需要安装 `safetensors`。BASE 指向原始 Lite 包根目录，HEADS 目录中需要有 `v512k2.safetensors` 和 `v512k4.safetensors`。输出目录中不能已有 onnx 子目录。构图时会核验教师、映射和草稿头摘要。

```bash
.venv4/bin/python -m tools.mfr_onnx_draft.export_pack "$BASE/onnx" "$HEADS" ./models-draft
.venv4/bin/python -m scripts.predict_plus_m_lite --model-dir ./models-draft --device cpu formula.png
```

在 MinerU 中设置 `MINERU_MODEL_SMALL_BACKEND=onnx`，将 `MINERU_MODEL_MFR_LITE_DIR` 指向包含 onnx 子目录的根目录。原有进程设备选择仍然生效。需在新进程中加载模型。移除目录覆盖即可恢复默认模型。

| 已选设备 | 编码 | 解码 | 草稿步数 |
|---|---|---|---:|
| ONNX CPU | CPU | CPU | 2 |
| Intel DML / WebGPU | 对应 GPU | CPU | 2 |
| AMD DML / WebGPU | 对应 GPU | CPU | 4 |
| NVIDIA WebGPU | WebGPU | WebGPU | 2 |
| NVIDIA DML | DML | DML | 1 |

- CPU 解码默认最多四线程。Intel 和 AMD 的 DML、WebGPU 在解码使用四线程且有多批输入时，由调用线程同时预取下一批 GPU 编码，最多提前一批。编码调用与解码共享 CPU 资源，进程未绑定物理核。将 `MINERU_INTRA_OP_NUM_THREADS` 设为 1 至 3 或可用配额不足四线程时，草稿推理改为分时执行。
- 纯 CPU 始终分时编码和解码。Apple Silicon 的 CPU 编码并行处理单图，每路一个线程，调用者也计入预算。其他 CPU 使用批量编码。批宽上限为 8。
- Windows NVIDIA 自动模式优先同一张卡的 WebGPU，失败时用原始输入在同卡 DML 重试。显式 `--device dml` 和 `--device webgpu` 固定后端。草稿包已选 GPU 时禁止回退到 CPU 编码，GPU 不可用会抛出异常。Linux WebGPU 复用项目已有选卡条件，当前仅用 Windows 做过真机性能验证。
- CPU 按行更新 KV，缓存按需扩容，结束行退出当前批次。NVIDIA 将 KV 保留在设备上。两端都只接受与主模型连续一致的候选，再提交主模型给出的第一个修正词，逐词检查 EOS、循环和长度上限。512 项候选只限制草稿，主模型仍在 25,600 词表上选择。
- 四张解码图共享原来的 decoder.data 和新增的 draft.data。独立文件通过 sha256.json 逐项核对。完整包一起部署，不要混用旧图。

## 复测

RAW 指向 Basic 行间公式的 RGB 裁图目录，清单为含 name 和 raw 的 JSON 数组。raw 是 RGB 像素的 SHA256。每条命令使用独立进程，先预热 8 张，再从内存图片计时到最终 LaTeX。104 张分为 40、56、8 三组，128 张按 64、64 分组。输出 latex 按原顺序回填，tokens 按面积排序后的推理顺序记录至首个 EOS。

```bash
.venv4/bin/python -m tools.mfr_onnx_draft.benchmark . "$BASE" ./graphs "$RAW" crops104.json results/base.json cpu base
.venv4/bin/python -m tools.mfr_onnx_draft.benchmark . ./models-draft ./graphs "$RAW" crops104.json results/draft.json cpu auto
```

Windows 在交互桌面将 cpu 改为 dml 或 webgpu，NVIDIA 另加 `--gpu`。对 NVIDIA 的 dml 自动优选做同后端对照时加 `--force-ep`。测试会检查推理前后的实际会话后端。Linux 可指定 webgpu。导出命令的 `--k 2` 和 `--k 4` 仅用于生成早期 Loop 对照包，常规部署省略该选项。
