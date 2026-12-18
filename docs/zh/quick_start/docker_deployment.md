# Docker 部署（MinerU 4.x / NVIDIA）

通用 Docker 面向 Linux NVIDIA 环境（Windows 使用 WSL2）。Apple Silicon 使用 macOS 原生安装；此 Docker 流程不提供 MPS 加速。非 NVIDIA 设备的 Docker 部署方案待更新，期间可参考[旧平台指南](../usage/compatibility.md)，其专用 Docker 保持 `mineru<4`。

## 构建镜像

在包含本次 4.x Dockerfile 的仓库根目录执行：

```bash
docker build -t mineru:4 -f docker/china/Dockerfile .
```

国内和国际 Dockerfile 均使用 vLLM 0.35.0 基础镜像，内含 Python 3.14 和 CUDA 13.2.1。请确认宿主机的 NVIDIA 驱动支持该运行时。构建时安装 `mineru[torch,webui]>=4.0,<5`，预装 WebUI 并复用镜像自带的 vLLM。

仍需 CUDA 12.9 的旧环境可参考 [MinerU 4.4.6 的 Dockerfile](https://github.com/opendatalab/MinerU/blob/mineru-4.4.6-released/docker/china/Dockerfile)，选用 `v0.29.0-cu129` 并将安装版本固定为 `mineru[torch]==4.4.6`。

构建时明确下载 Torch 小模型和 vLLM 原始权重，运行时也固定 `MINERU_MODEL_SMALL_BACKEND=torch`、`MINERU_MODEL_VLM_ENGINE=vllm`。这允许无 GPU 构建机准备正确的权重，实际推理仍需要匹配的 GPU。国内 Dockerfile 使用 ModelScope，国际版本使用 Hugging Face。

### 镜像版本来源与确认

镜像从包索引安装区间 `mineru[torch,webui]>=4.0,<5`，**不会**安装作为构建上下文的仓库源码；区间安装不随镜像 tag 锁定。即使从开发分支或打过补丁的 checkout 构建，得到的仍是包索引版本镜像；之后用同一 tag 重建也可能装到其他 4.x 版本。两条路径对应不同需求：

| 路径 | 版本来源 | 适用场景 |
| --- | --- | --- |
| 正式版镜像（`docker/global/Dockerfile`、`docker/china/Dockerfile`） | 包索引区间 `mineru[torch,webui]>=4.0,<5` | 生产部署 |
| 源码调试容器（正式版镜像 + 挂载 checkout） | 你的工作副本 / 提交 | 验证开发分支、调试、复现补丁 |

先构建区间版本镜像，再读取实际安装版本并添加相应 tag。镜像 tag 本身不固定 pip 的依赖选择：

```bash
docker build -t mineru:4 -f docker/china/Dockerfile .
MINERU_IMAGE_VERSION=$(docker run --rm mineru:4 python3 -c 'from mineru.version import __version__; print(__version__)')
docker tag mineru:4 "mineru:${MINERU_IMAGE_VERSION}"
```

需要固定 MinerU 版本时，在所用 Dockerfile 的安装行将 `mineru[torch,webui]>=4.0,<5` 改为经过验证的精确版本，然后重新构建并核对安装版本。完整可复现构建还需要固定基础镜像 digest 和依赖解析结果。

要测试特定源码版本，先构建正式版镜像，再在**源码调试容器**内安装 checkout。它依赖宿主机挂载，不可分发：

```bash
docker run --gpus all --shm-size 32g --ipc=host -it \
  -v "$PWD":/src mineru:4 /bin/bash -c \
  "python3 -m pip install -e '/src[torch,webui]' -e /src/webui && mineru-kit parse /src/document.pdf -o /src/document.md"
```

可分发的源码镜像应在构建时复制源码；tag 记录提交 SHA：

```dockerfile
FROM mineru:4
COPY . /src
RUN python3 -m pip install "/src[torch,webui]" /src/webui
```

替换安装包为其他源码版本后，重新确认镜像内预下载的模型是否仍满足要求：`mineru-kit models verify --tier standard --small-backend torch --vlm-engine vllm` 在模型文件不完整时以非零退出码失败。`verify` 是文件检查，不是推理验收。

## 交互式容器

```bash
docker run --gpus all --shm-size 32g --ipc=host \
  -p 7860:7860 -p 8000:8000 -p 8002:8002 -p 30000:30000 \
  -it mineru:4 /bin/bash
```

容器内启动 WebUI：

```bash
mineru-kit webui --server-name 0.0.0.0 --server-port 7860
```

## Docker Compose

以下命令使用同一仓库中的 Compose 配置和本地构建的 `mineru:4`。按需要选择一个服务 profile；同时启动多个模型服务时需规划显存和 GPU 分配。

```bash
docker compose -f docker/compose.yaml --profile webui up -d
docker compose -f docker/compose.yaml --profile api up -d
docker compose -f docker/compose.yaml --profile router up -d
docker compose -f docker/compose.yaml --profile openai-server up -d
```

| Profile | 地址 / 健康检查 | 用途 |
| --- | --- | --- |
| `webui` | `http://127.0.0.1:7860` | 文档解析界面，服务名 `mineru-webui` |
| `api` | `http://127.0.0.1:8000/v1/health` | V1 文档解析 API |
| `router` | `http://127.0.0.1:8002/v1/health` | 多服务 / 多 GPU V1 入口 |
| `openai-server` | `http://127.0.0.1:30000/health` | OpenAI 兼容 VLM 推理，不是文档解析 API |

检查配置与日志：

```bash
docker compose -f docker/compose.yaml --profile webui config
docker compose -f docker/compose.yaml logs mineru-webui
```

从旧 Compose 升级时，将 `gradio` profile 改为 `webui`，服务名改为 `mineru-webui`。容器挂载目录、GPU `device_ids` 和端口按部署环境调整。更多接口用法见[SDK 与 API](../usage/sdk_api.md)。
