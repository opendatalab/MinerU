# Copyright (c) Opendatalab. All rights reserved.
"""可选的 MLX-VLM 8-bit 量化缓存与批次策略（全惰性依赖）。"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import tempfile
from functools import partial
from pathlib import Path
from typing import Any

from filelock import FileLock
from loguru import logger

MLX_QUANTIZE_FORMAT = "mlx-vlm-q8-v1"
MLX_QUANTIZE_DEFAULT_BITS = 8
MLX_QUANTIZE_GROUP_SIZE = 64
MLX_QUANTIZE_DEFAULT_BATCH_SIZE = 32
MLX_QUANTIZE_BITS_ENV = "MINERU_MLX_QUANTIZE_BITS"
MLX_BATCH_SIZE_ENV = "MINERU_MLX_BATCH_SIZE"

_DISABLE_QUANTIZE_VALUES = frozenset({"none", "0", "off", "false", "bf16", "fp16"})
_MANIFEST_FILENAME = ".mineru_mlx_manifest.json"
_SAMPLE_BYTES = 65536


def resolve_mlx_quantize_bits() -> int | None:
    """解析 MLX 量化位数配置；默认 8-bit，显式禁用或非法值时保守回退原精度。"""
    raw = os.getenv(MLX_QUANTIZE_BITS_ENV, "").strip().lower()
    if not raw or raw in {"auto", str(MLX_QUANTIZE_DEFAULT_BITS)}:
        return MLX_QUANTIZE_DEFAULT_BITS
    if raw in _DISABLE_QUANTIZE_VALUES:
        return None
    logger.warning(
        "Unsupported {}={!r} (supported: 8, none); falling back to unquantized MLX weights.",
        MLX_QUANTIZE_BITS_ENV,
        raw,
    )
    return None


def resolve_mlx_batch_size(*, quantized: bool, requested: int | None = 0) -> int:
    """解析 mlx-engine 批次上限：显式调用参数优先，其次环境变量，8-bit 默认 32。"""
    if requested is not None and requested > 0:
        return requested
    raw = os.getenv(MLX_BATCH_SIZE_ENV, "").strip()
    if raw:
        try:
            configured = int(raw)
        except ValueError:
            configured = 0
        if configured > 0:
            return configured
        logger.warning("Invalid {}={!r}; ignoring override.", MLX_BATCH_SIZE_ENV, raw)
    return MLX_QUANTIZE_DEFAULT_BATCH_SIZE if quantized else 0


def mlx_quant_predicate(path: str, module: Any, *, group_size: int = MLX_QUANTIZE_GROUP_SIZE) -> bool:
    """同时量化语言与视觉塔中可量化且维度对齐的 Linear/Embedding，保留 Conv 与 Norm。"""
    del path
    if not hasattr(module, "to_quantized"):
        return False
    class_name = type(module).__name__.lower()
    if "conv" in class_name or "norm" in class_name:
        return False
    weight = getattr(module, "weight", None)
    shape = getattr(weight, "shape", None)
    if not shape or len(shape) < 2 or not isinstance(shape[-1], int) or shape[-1] <= 0:
        return False
    return shape[-1] % group_size == 0


def _iter_safetensors_files(model_dir: Path) -> list[Path]:
    """按文件名排序列出有效权重文件，忽略隐藏文件和临时文件。"""
    return sorted(
        path
        for path in model_dir.glob("*.safetensors")
        if path.is_file() and not path.name.startswith(".") and not path.name.startswith("._")
    )


def _read_config_json(model_dir: Path) -> dict[str, Any] | None:
    """读取模型目录中的 config.json，损坏或缺失时返回 None。"""
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        return None
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _is_already_quantized(config: dict[str, Any]) -> bool:
    """判断模型配置是否已包含量化元信息，避免重复量化用户自定义模型。"""
    return bool(config.get("quantization") or config.get("quantization_config"))


def _hash_safetensors_file(hasher: "hashlib._Hash", weight_path: Path) -> None:
    """结合文件长度、safetensors 头与首尾抽样生成快速稳定的内容摘要。"""
    size = weight_path.stat().st_size
    hasher.update(weight_path.name.encode("utf-8"))
    hasher.update(struct.pack("<Q", size))
    with weight_path.open("rb") as handle:
        if size <= _SAMPLE_BYTES * 2:
            hasher.update(handle.read())
            return
        header_len_bytes = handle.read(8)
        hasher.update(header_len_bytes)
        if len(header_len_bytes) == 8:
            (header_len,) = struct.unpack("<Q", header_len_bytes)
            # 限制单文件头读取上限，避免异常损坏文件占用过大内存。
            if 0 < header_len <= min(size - 8, 64 * 1024 * 1024):
                hasher.update(handle.read(header_len))
        hasher.update(handle.read(_SAMPLE_BYTES))
        handle.seek(max(0, size - _SAMPLE_BYTES))
        hasher.update(handle.read(_SAMPLE_BYTES))


def _source_fingerprint(source_dir: Path, weight_files: list[Path]) -> str:
    """基于 config.json 与全部 safetensors 文件摘要生成内容寻址键。"""
    hasher = hashlib.sha256()
    hasher.update(MLX_QUANTIZE_FORMAT.encode("utf-8"))
    hasher.update((source_dir / "config.json").read_bytes())
    for weight_path in weight_files:
        _hash_safetensors_file(hasher, weight_path)
    return hasher.hexdigest()


def _is_valid_cached_model(
    target_dir: Path,
    *,
    source_sha: str,
    bits: int,
    group_size: int,
) -> bool:
    """校验派生 8-bit 目录的清单、量化配置与权重文件大小是否完整一致。"""
    manifest_path = target_dir / _MANIFEST_FILENAME
    if not target_dir.is_dir() or not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if (
        not isinstance(manifest, dict)
        or manifest.get("format") != MLX_QUANTIZE_FORMAT
        or manifest.get("source_sha256") != source_sha
        or manifest.get("bits") != bits
        or manifest.get("group_size") != group_size
    ):
        return False
    weights = manifest.get("weights")
    if not isinstance(weights, list) or not weights:
        return False
    for entry in weights:
        if not isinstance(entry, dict):
            return False
        name = entry.get("name")
        expected_size = entry.get("size")
        if not isinstance(name, str) or Path(name).name != name or not isinstance(expected_size, int) or expected_size <= 0:
            return False
        weight_path = target_dir / name
        if not weight_path.is_file() or weight_path.stat().st_size != expected_size:
            return False
    config = _read_config_json(target_dir)
    if config is None:
        return False
    quant = config.get("quantization") or config.get("quantization_config")
    return isinstance(quant, dict) and quant.get("bits") == bits and quant.get("group_size") == group_size


def _write_manifest(target_dir: Path, *, source_sha: str, bits: int, group_size: int) -> None:
    """写出并落盘派生目录校验清单。"""
    weight_files = _iter_safetensors_files(target_dir)
    if not weight_files:
        raise RuntimeError(f"Quantized MLX output contains no safetensors weights: {target_dir}")
    config = _read_config_json(target_dir)
    if config is None or not _is_already_quantized(config):
        raise RuntimeError(f"Quantized MLX output is missing quantization config: {target_dir}")
    payload = {
        "format": MLX_QUANTIZE_FORMAT,
        "source_sha256": source_sha,
        "bits": bits,
        "group_size": group_size,
        "weights": [{"name": path.name, "size": path.stat().st_size} for path in weight_files],
    }
    manifest_path = target_dir / _MANIFEST_FILENAME
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())


def _quantize_to_directory(source_dir: Path, staging_dir: Path, *, bits: int, group_size: int) -> None:
    """惰性调用 mlx_vlm.convert 将本地模型量化到临时目录。"""
    from mineru_vl_utils.mlx_compat import prepare_mlx_model_path
    from mlx_vlm.convert import convert

    with prepare_mlx_model_path(source_dir) as prepared_source:
        convert(
            hf_path=str(prepared_source),
            mlx_path=str(staging_dir),
            quantize=True,
            q_group_size=group_size,
            q_bits=bits,
            q_mode="affine",
            trust_remote_code=True,
            quant_predicate=partial(mlx_quant_predicate, group_size=group_size),
        )


def resolve_mlx_model_path(
    model_path: str | Path,
    *,
    cache_dir: Path | None = None,
    bits: int | None = None,
    group_size: int = MLX_QUANTIZE_GROUP_SIZE,
) -> tuple[str, bool]:
    """按需将本地未量化 MLX 模型转换为内容寻址 8-bit 缓存；禁用或不可用时回退原路径。

    Returns:
        (resolved_path, is_quantized): 实际加载路径及模型是否处于量化状态。
    """
    raw_path = str(model_path)
    source_dir = Path(model_path).expanduser()
    config = _read_config_json(source_dir)
    if config is None:
        return raw_path, False
    if _is_already_quantized(config):
        return str(source_dir.resolve()), True

    effective_bits = resolve_mlx_quantize_bits() if bits is None else bits
    if effective_bits is None:
        return raw_path, False

    weight_files = _iter_safetensors_files(source_dir)
    if not weight_files:
        return raw_path, False

    resolved_source = source_dir.resolve()
    try:
        source_sha = _source_fingerprint(resolved_source, weight_files)
        if cache_dir is None:
            from ...config import ensure_mineru_home_for_path, get_config

            cache_dir = Path(get_config().model.base_dir).expanduser() / ".derived" / "mlx"
            ensure_mineru_home_for_path(cache_dir)

        cache_key = f"{MLX_QUANTIZE_FORMAT}-b{effective_bits}-g{group_size}-{source_sha[:24]}"
        target_dir = cache_dir / cache_key
        if _is_valid_cached_model(target_dir, source_sha=source_sha, bits=effective_bits, group_size=group_size):
            return str(target_dir), True

        cache_dir.mkdir(parents=True, exist_ok=True)
        lock_path = cache_dir / f"{cache_key}.lock"
        with FileLock(str(lock_path), timeout=300):
            if _is_valid_cached_model(target_dir, source_sha=source_sha, bits=effective_bits, group_size=group_size):
                return str(target_dir), True

            staging_dir: Path | None = Path(tempfile.mkdtemp(dir=cache_dir, prefix=f".{cache_key}."))
            stale_dir: Path | None = None
            try:
                logger.info(
                    "Building derived {}-bit MLX-VLM cache (group_size={}) at {} ...",
                    effective_bits,
                    group_size,
                    target_dir,
                )
                _quantize_to_directory(resolved_source, staging_dir, bits=effective_bits, group_size=group_size)
                _write_manifest(staging_dir, source_sha=source_sha, bits=effective_bits, group_size=group_size)
                if target_dir.exists():
                    stale_dir = cache_dir / f".stale-{cache_key}-{os.getpid()}-{id(staging_dir)}"
                    target_dir.rename(stale_dir)
                try:
                    staging_dir.rename(target_dir)
                    staging_dir = None
                except BaseException:
                    if stale_dir is not None and stale_dir.exists() and not target_dir.exists():
                        stale_dir.rename(target_dir)
                    raise
            finally:
                if staging_dir is not None:
                    shutil.rmtree(staging_dir, ignore_errors=True)
                if stale_dir is not None:
                    shutil.rmtree(stale_dir, ignore_errors=True)
    except ImportError as exc:
        logger.debug("mlx_vlm quantization unavailable ({}); using unquantized MLX model.", exc)
        return raw_path, False
    except Exception as exc:
        logger.warning("Failed to prepare derived MLX quantized cache ({}); falling back to BF16.", exc)
        return raw_path, False

    return str(target_dir), True


__all__ = [
    "MLX_BATCH_SIZE_ENV",
    "MLX_QUANTIZE_BITS_ENV",
    "MLX_QUANTIZE_DEFAULT_BATCH_SIZE",
    "MLX_QUANTIZE_DEFAULT_BITS",
    "MLX_QUANTIZE_FORMAT",
    "MLX_QUANTIZE_GROUP_SIZE",
    "mlx_quant_predicate",
    "resolve_mlx_batch_size",
    "resolve_mlx_model_path",
    "resolve_mlx_quantize_bits",
]
