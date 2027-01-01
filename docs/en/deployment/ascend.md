# Ascend NPU Deployment (MinerU 4.x)

MinerU 4.x supports Huawei Ascend NPUs through PyTorch NPU (`torch_npu`) and `vllm-ascend` (`vllm-async-engine` or standalone `mineru-kit vlm-server --engine vllm`). This guide covers MinerU 4.x deployment on **Atlas 800T A2 (Ascend 910B)** and **Ascend 950PR** (`Ascend950PR_9579`).

For MinerU `<4` legacy NPU images (`mineru -p`), see [Legacy Platform Adaptations (MinerU <4)](../usage/compatibility.md).

## Verified environments {#environments}

| Platform | CANN | Python | PyTorch / `torch_npu` | vLLM / `vllm-ascend` | Reference |
|---|---|---|---|---|---|
| Ascend 910B (Atlas 800T A2) | CANN 9.2.1 (`9.0.0` series) | 3.12 | 2.9.0 / `2.9.0.post1` | `0.30.0` / `0.30.0` | [Ascend-SACT/MinerU4.x](https://gitcode.com/Ascend-SACT/MinerU4.x) |
| Ascend 950PR (`Ascend950PR_9579`) | CANN `9.0.0-beta.2` | 3.12 | `2.10.0` / `2.10.0.post7` | `0.30.0` / `0.30.0` (patched) | [Jacoaaaa/MinerU4.x-Ascend950](https://gitcode.com/Jacoaaaa/MinerU4.x-Ascend950) |

## Environment variables {#env}

Load your host CANN toolkit and ATB environment before starting MinerU:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Load ATB when installed in the container or host
if [ -f /usr/local/Ascend/nnal/atb/set_env.sh ]; then
  source /usr/local/Ascend/nnal/atb/set_env.sh
fi
```

Configure MinerU and Ascend runtime variables:

```bash
# Force NPU device selection (MinerU also auto-detects torch_npu when available)
export MINERU_DEVICE_MODE=npu
# Visible NPU devices
export ASCEND_RT_VISIBLE_DEVICES=0
# Recommended in mainland China networks
export MINERU_MODEL_SOURCE=modelscope
# Automatically defaulted to "spawn" on NPU before MinerU imports vLLM;
# export explicitly if another component imports vLLM earlier
export VLLM_WORKER_MULTIPROC_METHOD=spawn
```

!!! note "Automatic `spawn` initialization on NPU"
    MinerU inspects the accelerator via `torch_npu` before creating the vLLM engine. If vLLM forks `EngineCore` child processes afterward, CANN/NPU re-initialization fails. MinerU automatically defaults `VLLM_WORKER_MULTIPROC_METHOD=spawn` whenever the active device is `npu` (`npu` or `npu:<id>`) unless you already set a value explicitly.

## Check devices and prepare models {#prepare}

Verify NPU visibility and download/verify models for the target tier:

```bash
mineru-kit hardware info --json
mineru-kit models download --tier standard --vlm-engine vllm
mineru-kit models verify --tier standard --vlm-engine vllm
```

To inspect model readiness before starting offline services, refer to [Models and Configuration](../usage/model_source.md).

## Start MinerU 4.x services {#services}

### Asynchronous Tasks API (embedded vLLM engine) {#api-server}

```bash
mineru-kit api-server \
  --host 0.0.0.0 \
  --port 8000 \
  --tier standard \
  --preload-models
```

To wrap asynchronous Tasks in a synchronous attachment endpoint, run `mineru-kit file-parse-server` in front of the API server.

### Standalone VLM server + API server {#vlm-server}

Separating the VLM server lets you pass explicit vLLM engine flags (such as `--gpu-memory-utilization` or `--enforce-eager` on Ascend 950PR):

```bash
# Terminal 1: standalone VLM server
mineru-kit vlm-server \
  --engine vllm \
  --host 127.0.0.1 \
  --port 30000 \
  --enforce-eager \
  --gpu-memory-utilization 0.5

# Terminal 2: Tasks API connected to the VLM server
mineru-kit api-server \
  --host 0.0.0.0 \
  --port 8000 \
  --tier standard \
  --vlm-server-url http://127.0.0.1:30000
```

Verify service readiness via `/v1/health` and `/v1/tiers`, then submit a request following [First HTTP Request](../usage/http_api.md). Multi-card deployments can use [Router Deployment](router.md) or `ASCEND_RT_VISIBLE_DEVICES`.

## Ascend 950PR compatibility notes {#ascend-950pr}

`vllm-ascend==0.30.0` targets Ascend 910B/910C and CANN 9.2.1 upstream. Running it on **Ascend 950PR (`Ascend950PR_9579`)** with **CANN `9.0.0-beta.2`** requires external runtime compatibility shims outside MinerU:

1. **CANN symbol compatibility shim (`libcann_compat.so`)**: `LD_PRELOAD` a C shim providing backward-compatible `aclnn*` and HAL (`halGetDeviceInfo` / `drvGetDevInfo`) symbols expected by `vllm_ascend._C` and ACL extensions on CANN `9.0.0-beta.2`.
2. **`fla_npu` lightweight stub**: `vllm-ascend` unconditionally imports `fla_npu.ops.ascendc` during `patch_triton` startup even for non-FLA models such as MinerU 2.5 Pro 1.2B.
3. **`vllm-ascend 0.30.0` 950PR runtime patches**:
   - Recognize `Ascend950PR` in SoC detection, use ACL runtime device memory queries, and force eager execution (`enforce_eager`) without NZ weight format on unsupported ops.
   - Route `torch_npu.npu_fusion_attention` and fused attention/KV paths to pure PyTorch (`scaled_dot_product_attention` / SDPA) fallbacks when 950PR kernels are absent.
   - Guard optional Triton kernels (`causal_conv1d_update`) during engine initialization.

The tested C shim, `fla_npu` stub, minimal patches for `vllm-ascend==0.30.0`, startup scripts, and benchmark tools are available at [Jacoaaaa/MinerU4.x-Ascend950](https://gitcode.com/Jacoaaaa/MinerU4.x-Ascend950).

### Verified Ascend 950PR reference throughput {#benchmark}

Measured on a single `Ascend950PR_9579` card (123.16 GiB HBM) running `mineru==4.2.3` (`--tier standard`, default embedded `gpu_memory_utilization=0.1` allocating 8.71 GiB KV cache) on a 94-page scanned Chinese textbook from OmniDocBench:

| Mode / Concurrency | Wall time | Throughput (pages/s) | Outcome |
|---|---:|---:|---|
| Single task (`standard`) | 44.07 s | 2.13 (`0.453 s/page` parse stage) | Completed (`replacement_chars=0`) |
| Concurrent C=2 (`--concurrency 8`) | 76.8 s (2 tasks total) | 2.45 | 2/2 completed, 0 failures |
| Concurrent C=4 (`--concurrency 8`) | 130.0 s (4 tasks total) | 2.89 | 4/4 completed, 0 failures |
| Concurrent C=8 (`--concurrency 8`) | 216.3 s (8 tasks total) | 3.48 | 8/8 completed, 0 failures |

For scanned PDFs, use `--tier standard` (or higher) rather than `flash` / `basic`. On large-HBM NPU cards, serving VLM separately with a higher `--gpu-memory-utilization` leaves headroom for higher concurrency.
