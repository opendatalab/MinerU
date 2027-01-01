# 昇腾 NPU 部署指南（MinerU 4.x）

MinerU 4.x 通过 PyTorch NPU（`torch_npu`）和 `vllm-ascend`（内置 `vllm-async-engine` 或独立 `mineru-kit vlm-server --engine vllm`）支持在华为昇腾 NPU 上部署。本文面向 **Atlas 800T A2（Ascend 910B）** 与 **Ascend 950PR（`Ascend950PR_9579`）** 环境。

MinerU `<4` 旧版（`mineru -p`）的昇腾历史指南见[旧平台适配（MinerU <4）](../usage/compatibility.md)。

## 已验证环境 {#environments}

| 硬件平台 | CANN 版本 | Python | PyTorch / `torch_npu` | vLLM / `vllm-ascend` | 参考仓库 |
|---|---|---|---|---|---|
| Ascend 910B（Atlas 800T A2） | CANN 9.2.1（`9.0.0` 系列镜像） | 3.12 | 2.9.0 / `2.9.0.post1` | `0.30.0` / `0.30.0` | [Ascend-SACT/MinerU4.x](https://gitcode.com/Ascend-SACT/MinerU4.x) |
| Ascend 950PR（`Ascend950PR_9579`） | CANN `9.0.0-beta.2` | 3.12 | `2.10.0` / `2.10.0.post7` | `0.30.0` / `0.30.0`（含 950PR 补丁） | [Jacoaaaa/MinerU4.x-Ascend950](https://gitcode.com/Jacoaaaa/MinerU4.x-Ascend950) |

## 环境变量配置 {#env}

启动 MinerU 前，先加载宿主机的 CANN 工具链与 ATB 环境变量：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 若环境包含 ATB，按需加载
if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then
  source /usr/local/Ascend/nnal/atb/set_env.sh
fi
```

配置 MinerU 与昇腾运行时环境变量：

```bash
# 显式指定使用 NPU（torch_npu 可用时 MinerU 也会自动识别）
export MINERU_DEVICE_MODE=npu
# 可见 NPU 卡号
export ASCEND_RT_VISIBLE_DEVICES=0
# 国内网络建议指定从 ModelScope 下载模型
export MINERU_MODEL_SOURCE=modelscope
# 当设备为 npu 时，MinerU 会在导入 vLLM 前自动默认设为 spawn；
# 若其他外部模块更早导入 vLLM，请提前手动导出
export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

!!! note "NPU 下的自动 `spawn` 多进程保护"
    MinerU 在创建 vLLM 引擎前会通过 `torch_npu` 探测设备。若此后 vLLM 默认以 `fork` 方式拉起 `EngineCore` 子进程，会导致 CANN/NPU 上下文重初始化失败。当激活设备为 `npu`（包括 `npu` 或 `npu:<id>`）且用户未显式设置该变量时，MinerU 现会自动将 `VLLM_WORKER_MULTIPROC_METHOD` 默认设为 `spawn`。

## 设备检查与模型准备 {#prepare}

检查 NPU 设备识别状态并按目标档位下载、校验模型文件：

```bash
mineru-kit hardware info --json
mineru-kit models download --tier standard --vlm-engine vllm
mineru-kit models verify --tier standard --vlm-engine vllm
```

离线部署前的模型就绪状态验证见[模型下载与配置](../usage/model_source.md)。

## 启动 MinerU 4.x 服务 {#services}

### 异步 Tasks API（内置 vLLM 引擎） {#api-server}

```bash
mineru-kit api-server \
  --host 0.0.0.0 \
  --port 8000 \
  --tier standard \
  --preload-models
```

如需对外提供同步附件接口，可在 API 服务前端配套启动 `mineru-kit file-parse-server`。

### 独立 VLM 服务 + Tasks API {#vlm-server}

将 VLM 服务独立进程运行，便于按卡显存与芯片特性透传 vLLM 参数（例如 Ascend 950PR 上需开启 `--enforce-eager`）：

```bash
# 终端 1：启动独立 VLM 服务
mineru-kit vlm-server \
  --engine vllm \
  --host 127.0.0.1 \
  --port 30000 \
  --enforce-eager \
  --gpu-memory-utilization 0.5

# 终端 2：启动连接远端 VLM 的 Tasks API 服务
mineru-kit api-server \
  --host 0.0.0.0 \
  --port 8000 \
  --tier standard \
  --vlm-server-url http://127.0.0.1:30000
```

启动后通过 `/v1/health` 与 `/v1/tiers` 确认服务就绪，并参考[第一次 HTTP 请求](../usage/http_api.md)提交测试文档。多卡调度可配合 [Router 部署](router.md) 与 `ASCEND_RT_VISIBLE_DEVICES` 使用。

## Ascend 950PR 兼容说明 {#ascend-950pr}

上游 `vllm-ascend==0.30.0` 主要面向 Ascend 910B/910C 与 CANN 9.2.1。在 **Ascend 950PR（`Ascend950PR_9579`）+ CANN `9.0.0-beta.2`** 环境中运行，除 MinerU 自身 `spawn` 环境保护外，还需在推理运行层补齐以下外部兼容件：

1. **CANN 符号兼容垫片（`libcann_compat.so`）**：通过 `LD_PRELOAD` 预加载轻量 C 垫片，为 `vllm_ascend._C` 与 ACL 扩展提供 CANN `9.0.0-beta.2` 下缺失或存在签名差异的 `aclnn*` 及 HAL 查询符号。
2. **`fla_npu` 轻量桩模块**：`vllm-ascend` 在 `patch_triton` 初始化阶段会无条件导入 `fla_npu.ops.ascendc`，即使运行非 FLA 架构的 `MinerU2.5-Pro-2605-1.2B` 也会触发 `ModuleNotFoundError: No module named 'fla_npu'`，需提供轻量占位模块。
3. **`vllm-ascend 0.30.0` 950PR 运行时补丁**：
   - 适配 `Ascend950PR` SoC 识别与 ACL 显存查询，强制使用 Eager 模式（`enforce_eager`）并关闭不兼容的 NZ 权重要求；
   - 在缺乏对应 950PR `aclnn`/融合算子的路径上回退至 PyTorch 原生 `scaled_dot_product_attention`（SDPA）；
   - 对可选的 Triton `causal_conv1d_update` 补丁增加安全保护。

完整可复现的 C 垫片源码、`fla_npu` 桩模块、`vllm-ascend==0.30.0` 最小化补丁集、启动脚本与基准测试工具已整理至 [Jacoaaaa/MinerU4.x-Ascend950](https://gitcode.com/Jacoaaaa/MinerU4.x-Ascend950)。

### Ascend 950PR 实测参考数据 {#benchmark}

基于单卡 `Ascend950PR_9579`（123.16 GiB HBM），使用 `mineru==4.2.3`（`--tier standard`，嵌入式默认 `gpu_memory_utilization=0.1` 分配 8.71 GiB KV cache）解析 OmniDocBench 94 页中文扫描教材的实测结果：

| 运行模式 / 并发数 | 墙钟总耗时 | 吞吐（页/秒） | 结果状态 |
|---|---:|---:|---|
| 单任务（`standard`） | 44.07 s | 2.13（解析 stage `0.453 s/页`） | 成功（`replacement_chars=0`） |
| 并发 C=2（`--concurrency 8`） | 76.8 s（2 任务合计） | 2.45 | 2/2 全部成功，0 失败 |
| 并发 C=4（`--concurrency 8`） | 130.0 s（4 任务合计） | 2.89 | 4/4 全部成功，0 失败 |
| 并发 C=8（`--concurrency 8`） | 216.3 s（8 任务合计） | 3.48 | 8/8 全部成功，0 失败 |

纯图像扫描件建议使用 `--tier standard` 及以上档位；在大显存 NPU 上通过独立 `vlm-server` 适当提高 `--gpu-memory-utilization` 有助于进一步提升高并发吞吐。
