# The image's CUDA architecture list starts at 7.5 on amd64 and 8.0 on arm64 (https://developer.nvidia.com/cuda-gpus).
# The base image includes Python 3.14, CUDA 13.2.1 and libgl1 for OpenCV.
FROM docker.m.daocloud.io/vllm/vllm-openai:v0.35.0

# Install MinerU 4 with Torch and WebUI; reuse vLLM from the base image.
RUN python3 -m pip install -U 'mineru[torch,webui]>=4.0,<5' -i https://mirrors.aliyun.com/pypi/simple --break-system-packages && \
    python3 -m pip cache purge

# Keep build-time model downloads and runtime selection aligned, including builds without a GPU.
ENV MINERU_MODEL_SMALL_BACKEND=torch \
    MINERU_MODEL_VLM_ENGINE=vllm

# Download the Torch bundle and original VLM weights.
RUN /bin/bash -c "mineru-kit models download --tier standard --small-backend torch --vlm-engine vllm -s modelscope"

# Set the entry point to activate the virtual environment and run the command line tool
ENTRYPOINT ["/bin/bash", "-c", "export MINERU_MODEL_SOURCE=local && exec \"$@\"", "--"]
