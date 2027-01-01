# Copyright (c) Opendatalab. All rights reserved.
import json
import os
from importlib import metadata
from typing import Any, Literal

from loguru import logger
from packaging import version

from ..runtime.device import get_device
from ..runtime.memory import get_vram
from ..runtime.platform import is_linux_environment, is_windows_environment


def ensure_vllm_transformers_compatibility() -> None:
    """仅通过发行包元数据检查兼容性，在启动引擎前拒绝已知不兼容的版本组合。"""
    installed_versions: dict[str, version.Version] = {}
    for package in ("vllm", "transformers"):
        try:
            installed_version = metadata.version(package)
        except metadata.PackageNotFoundError as exc:
            message = (
                f"Cannot start vLLM: version metadata for '{package}' was not found. "
                f"Install or reinstall '{package}' in the same Python environment."
            )
            logger.error(message)
            raise RuntimeError(message) from exc
        try:
            installed_versions[package] = version.Version(installed_version)
        except version.InvalidVersion as exc:
            message = (
                f"Cannot start vLLM: invalid version metadata for '{package}': {installed_version!r}. "
                f"Install or reinstall '{package}' with valid version metadata in the same Python environment."
            )
            logger.error(message)
            raise RuntimeError(message) from exc

    if installed_versions["vllm"] < version.Version("0.29.0") and installed_versions["transformers"] >= version.Version(
        "5.23.0"
    ):
        message = (
            f"Cannot start vLLM: vllm=={installed_versions['vllm']} is incompatible with "
            f"transformers=={installed_versions['transformers']}. "
            "On Linux, install mineru[full] to upgrade vLLM and Transformers together."
        )
        logger.error(message)
        raise RuntimeError(message)


def enable_custom_logits_processors() -> bool:
    import torch
    from vllm import __version__ as vllm_version  # type: ignore

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        # 正确计算Compute Capability
        compute_capability = f"{major}.{minor}"
    elif hasattr(torch, "npu") and torch.npu.is_available():  # type: ignore
        compute_capability = "8.0"
    elif hasattr(torch, "gcu") and torch.gcu.is_available():  # type: ignore
        compute_capability = "8.0"
    elif hasattr(torch, "musa") and torch.musa.is_available():  # type: ignore
        compute_capability = "8.0"
    elif hasattr(torch, "mlu") and torch.mlu.is_available():  # type: ignore
        compute_capability = "8.0"
    elif hasattr(torch, "sdaa") and torch.sdaa.is_available():  # type: ignore
        compute_capability = "8.0"
    else:
        logger.info("CUDA not available, disabling custom_logits_processors")
        return False

    # 安全地处理环境变量
    vllm_use_v1_str = os.getenv("VLLM_USE_V1", "1")
    if vllm_use_v1_str.isdigit():
        vllm_use_v1 = int(vllm_use_v1_str)
    else:
        vllm_use_v1 = 1

    if vllm_use_v1 == 0:
        logger.info("VLLM_USE_V1 is set to 0, disabling custom_logits_processors")
        return False
    elif version.parse(vllm_version) < version.parse("0.10.1"):
        logger.info(f"vllm version: {vllm_version} < 0.10.1, disable custom_logits_processors")
        return False
    elif version.parse(compute_capability) < version.parse("8.0"):
        if version.parse(vllm_version) >= version.parse("0.10.2"):
            logger.info(
                f"compute_capability: {compute_capability} < 8.0, but vllm version: {vllm_version} >= 0.10.2,"
                " enable custom_logits_processors"
            )
            return True
        else:
            logger.info(
                f"compute_capability: {compute_capability} < 8.0 and vllm version: {vllm_version} < 0.10.2,"
                " disable custom_logits_processors"
            )
            return False
    else:
        logger.info(
            f"compute_capability: {compute_capability} >= 8.0 and vllm version: {vllm_version} >= 0.10.1,"
            " enable custom_logits_processors"
        )
        return True


def set_lmdeploy_backend(device_type: str) -> str:
    if device_type.lower() in ["ascend", "maca", "camb"]:
        lmdeploy_backend = "pytorch"
    elif device_type.lower() in ["cuda"]:
        import torch

        if not torch.cuda.is_available():
            raise ValueError("CUDA is not available.")
        if is_windows_environment():
            lmdeploy_backend = "turbomind"
        elif is_linux_environment():
            major, minor = torch.cuda.get_device_capability()
            compute_capability = f"{major}.{minor}"
            if version.parse(compute_capability) >= version.parse("8.0"):
                lmdeploy_backend = "pytorch"
            else:
                lmdeploy_backend = "turbomind"
        else:
            raise ValueError("Unsupported operating system.")
    else:
        raise ValueError(f"Unsupported lmdeploy device type: {device_type}")
    return lmdeploy_backend


def set_default_gpu_memory_utilization(backend: Literal["vllm", "lmdeploy"] = "vllm") -> float:
    device = get_device()
    gpu_memory = get_vram(device)
    if gpu_memory > 8:
        # >8GB 显存统一按 6GB 预算分配，并对大卡设 0.1 下限，避免 KV cache 预算过小
        min_memory = 6
        default_gpu_memory_utilization = max(round(min_memory / gpu_memory, 2), 0.1)
    else:
        min_memory = 4
        if backend == "vllm":
            from vllm import __version__ as vllm_version  # type: ignore

            if version.parse(vllm_version) >= version.parse("0.11.0"):
                min_memory = 6
        default_gpu_memory_utilization = round(min_memory / gpu_memory, 2)

    logger.debug(f"gpu_memory: {gpu_memory} GB, default_gpu_memory_utilization: {default_gpu_memory_utilization}")
    return default_gpu_memory_utilization


def set_default_batch_size() -> int:
    try:
        device = get_device()
        gpu_memory = get_vram(device)

        if gpu_memory >= 16:
            batch_size = 8
        elif gpu_memory >= 8:
            batch_size = 4
        else:
            batch_size = 1
        logger.info(f"gpu_memory: {gpu_memory} GB, batch_size: {batch_size}")

    except Exception as e:
        logger.warning(f"Error determining VRAM: {e}, using default batch_ratio: 1")
        batch_size = 1
    return batch_size


def _get_device_config(device_type: str) -> dict[str, Any] | None:
    """获取不同设备类型的配置参数"""

    # 各设备类型的配置定义
    DEVICE_CONFIGS = {
        # "musa": {
        #     "compilation_config_dict": {
        #         "cudagraph_capture_sizes": [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 24, 28, 30],
        #         "simple_cuda_graph": True
        #     },
        #     "block_size": 32,
        # },
        "corex": {
            "compilation_config_dict": {
                "cudagraph_mode": "FULL_DECODE_ONLY",
                "mode": 0,
            },
        },
        "kxpu": {
            "compilation_config_dict": {
                "splitting_ops": [
                    "vllm.unified_attention",
                    "vllm.unified_attention_with_output",
                    "vllm.unified_attention_with_output_kunlun",
                    "vllm.mamba_mixer2",
                    "vllm.mamba_mixer",
                    "vllm.short_conv",
                    "vllm.linear_attention",
                    "vllm.plamo2_mamba_mixer",
                    "vllm.gdn_attention",
                    "vllm.sparse_attn_indexer",
                ]
            },
            "block_size": 128,
            "dtype": "float16",
            "distributed_executor_backend": "mp",
            "enable_chunked_prefill": False,
            "enable_prefix_caching": False,
        },
    }

    return DEVICE_CONFIGS.get(device_type.lower())


def _check_server_arg_exists(args: list[str], arg_name: str) -> bool:
    """检查命令行参数列表中是否已存在指定参数"""
    return any(arg == f"--{arg_name}" or arg.startswith(f"--{arg_name}=") for arg in args)


def _add_server_arg_if_missing(args: list[str], arg_name: str, value: str) -> None:
    """如果参数不存在，则添加到命令行参数列表"""
    if not _check_server_arg_exists(args, arg_name):
        args.extend([f"--{arg_name}", value])


def _add_server_flag_if_missing(args: list[str], flag_name: str) -> None:
    """如果 flag 不存在，则添加到命令行参数列表"""
    if not _check_server_arg_exists(args, flag_name):
        args.append(f"--{flag_name}")


def _add_engine_kwarg_if_missing(kwargs: dict[str, Any], key: str, value: object) -> None:
    """如果参数不存在，则添加到 kwargs 字典"""
    if key not in kwargs:
        kwargs[key] = value


def mod_kwargs_by_device_type(kwargs_or_args: dict[str, Any] | list[str], vllm_mode: str) -> dict[str, Any] | list[str]:
    """根据设备类型修改 vllm 配置参数

    Args:
        kwargs_or_args: 配置参数，server 模式为 list，engine 模式为 dict
        vllm_mode: vllm 运行模式 ("server", "sync_engine", "async_engine")

    Returns:
        修改后的配置参数
    """
    device_type = os.getenv("MINERU_VLLM_DEVICE", "")
    config = _get_device_config(device_type)

    if config is None:
        return kwargs_or_args

    if vllm_mode == "server":
        _apply_server_config(kwargs_or_args, config)
    else:
        _apply_engine_config(kwargs_or_args, config, vllm_mode)

    return kwargs_or_args


def _apply_server_config(args: list[str], config: dict[str, Any]) -> None:
    """应用 server 模式的配置"""
    for key, value in config.items():
        if key == "compilation_config_dict":
            _add_server_arg_if_missing(args, "compilation-config", json.dumps(value, separators=(",", ":")))
        else:
            # 转换 key 格式: block_size -> block-size
            arg_name = key.replace("_", "-")
            if arg_name in {"enable-chunked-prefill", "enable-prefix-caching"} and value is False:
                _add_server_flag_if_missing(args, f"no-{arg_name}")
                continue
            _add_server_arg_if_missing(args, arg_name, str(value))


def _apply_engine_config(kwargs: dict[str, Any], config: dict[str, Any], vllm_mode: str) -> None:
    """应用 engine 模式的配置"""
    try:
        from vllm.config import CompilationConfig  # type: ignore
    except ImportError:
        raise ImportError("Please install vllm to use the vllm-async-engine backend.")

    for key, value in config.items():
        if key == "compilation_config_dict":
            if vllm_mode == "sync_engine":
                compilation_config = value
            elif vllm_mode == "async_engine":
                compilation_config = CompilationConfig(**value)
            else:
                continue
            _add_engine_kwarg_if_missing(kwargs, "compilation_config", compilation_config)
        else:
            _add_engine_kwarg_if_missing(kwargs, key, value)


def configure_vllm_runtime_env(device: str | None = None) -> None:
    """在导入和启动 vLLM 前按设备设置必要的进程环境变量。"""
    if os.getenv("OMP_NUM_THREADS") is None:
        os.environ["OMP_NUM_THREADS"] = "1"

    resolved_device = get_device() if device is None else device
    device_family = resolved_device.strip().lower().partition(":")[0]
    if device_family == "npu" and os.getenv("VLLM_WORKER_MULTIPROC_METHOD") is None:
        # NPU 设备探测/初始化后使用 fork 会导致 vLLM EngineCore 子进程失败，默认切换为 spawn。
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
