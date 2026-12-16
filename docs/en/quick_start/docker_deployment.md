# Docker Deployment (MinerU 4.x / NVIDIA)

The general Docker setup targets Linux with NVIDIA GPUs (WSL2 on Windows). Install directly on macOS for Apple Silicon; this Docker workflow does not provide MPS acceleration. Docker deployment for non-NVIDIA devices is pending an update; see the [legacy guides](../usage/compatibility.md) in the meantime — their dedicated Dockerfiles stay on `mineru<4`.

## Build the image

Run from a repository root containing the 4.x Dockerfile:

```bash
docker build -t mineru:4 -f docker/global/Dockerfile .
```

Both Dockerfiles use the vLLM 0.35.0 base image with Python 3.14 and CUDA 13.2.1. Check that the host NVIDIA driver supports this runtime. The build installs `mineru[torch,webui]>=4.0,<5` to include the WebUI and reuses the bundled vLLM.

For legacy deployments that still require CUDA 12.9, use the [MinerU 4.4.6 Dockerfile](https://github.com/opendatalab/MinerU/blob/mineru-4.4.6-released/docker/global/Dockerfile), select `v0.29.0-cu129`, and pin the package to `mineru[torch]==4.4.6`.

Build-time downloads explicitly select Torch small models and original vLLM weights. Runtime selection is also fixed with `MINERU_MODEL_SMALL_BACKEND=torch` and `MINERU_MODEL_VLM_ENGINE=vllm`. A build machine without a GPU can therefore prepare the correct weights, while inference still requires matching GPU hardware. The China Dockerfile uses ModelScope; the global version uses Hugging Face.

### Image provenance and version checks

The image installs the package-index range `mineru[torch,webui]>=4.0,<5`; it does **not** install the repository checkout used as the build context, and a version-range install is not locked by the image tag. Building from a development branch or patched checkout still produces a package-index image, and rebuilding the same tag later may install a different 4.x. Two paths cover the different needs:

| Path | Version source | Use it for |
| --- | --- | --- |
| Release image (`docker/global/Dockerfile`, `docker/china/Dockerfile`) | Package-index range `mineru[torch,webui]>=4.0,<5` | Production deployments |
| Source-debug container (release image + mounted checkout) | Your working copy / commit | Verifying a development branch, debugging, reproducing a patch |

Build the range-based image, read the installed version, and add a matching tag. An image tag does not pin pip dependency resolution:

```bash
docker build -t mineru:4 -f docker/global/Dockerfile .
MINERU_IMAGE_VERSION=$(docker run --rm mineru:4 python3 -c 'from mineru.version import __version__; print(__version__)')
docker tag mineru:4 "mineru:${MINERU_IMAGE_VERSION}"
```

To pin MinerU, change `mineru[torch,webui]>=4.0,<5` in the selected Dockerfile to an exact validated version, then rebuild and verify the installed version. Fully reproducible builds also require a pinned base-image digest and dependency resolution.

To test a specific source revision, build the release image once, then install your checkout inside a **source-debug container**. It depends on the host mount and is not distributable:

```bash
docker run --gpus all --shm-size 32g --ipc=host -it \
  -v "$PWD":/src mineru:4 /bin/bash -c \
  "python3 -m pip install -e '/src[torch,webui]' -e /src/webui && mineru-kit parse /src/document.pdf -o /src/document.md"
```

A distributable source image instead copies the source at build time; keep the commit SHA in the tag:

```dockerfile
FROM mineru:4
COPY . /src
RUN python3 -m pip install "/src[torch,webui]" /src/webui
```

After replacing the installed package with a different source revision, re-check that the image's pre-downloaded models still satisfy it: `mineru-kit models verify --tier standard --small-backend torch --vlm-engine vllm` exits non-zero when model files are incomplete. `verify` is a file check, not an inference acceptance test.

## Interactive container

```bash
docker run --gpus all --shm-size 32g --ipc=host \
  -p 7860:7860 -p 8000:8000 -p 8002:8002 -p 30000:30000 \
  -it mineru:4 /bin/bash
```

Start the WebUI inside the container:

```bash
mineru-kit webui --server-name 0.0.0.0 --server-port 7860
```

## Docker Compose

These commands use the Compose configuration in the same checkout and the locally built `mineru:4` image. Choose a service profile as needed; running multiple model services together requires planning GPU and memory allocation.

```bash
docker compose -f docker/compose.yaml --profile webui up -d
docker compose -f docker/compose.yaml --profile api up -d
docker compose -f docker/compose.yaml --profile router up -d
docker compose -f docker/compose.yaml --profile openai-server up -d
```

| Profile | Address / health check | Purpose |
| --- | --- | --- |
| `webui` | `http://127.0.0.1:7860` | Document UI; service name `mineru-webui` |
| `api` | `http://127.0.0.1:8000/v1/health` | V1 document parsing API |
| `router` | `http://127.0.0.1:8002/v1/health` | Multi-service / multi-GPU V1 entrypoint |
| `openai-server` | `http://127.0.0.1:30000/health` | OpenAI-compatible VLM inference, not the parsing API |

Inspect configuration and logs:

```bash
docker compose -f docker/compose.yaml --profile webui config
docker compose -f docker/compose.yaml logs mineru-webui
```

When upgrading from the old Compose file, change the `gradio` profile to `webui` and the service name to `mineru-webui`. Adjust mounts, GPU `device_ids`, and ports for your deployment. See [SDK and API](../usage/sdk_api.md).
