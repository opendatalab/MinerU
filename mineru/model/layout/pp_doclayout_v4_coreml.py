# Copyright (c) Opendatalab. All rights reserved.
"""Apple Silicon Core ML (Dual ANE) 加速 PP-DocLayoutV4 Backbone + HybridEncoder。

严格惰性导入 ``coremltools`` 与 ``torch``：未安装 ``coremltools``、非 macOS arm64
或显式禁用 ``MINERU_COREML_ANE_LAYOUT=0`` 时零副作用回退原生 PyTorch 路径。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import threading
from typing import TYPE_CHECKING, Any

from filelock import FileLock
from loguru import logger

if TYPE_CHECKING:
    import numpy as np
    import torch

COREML_LAYOUT_FORMAT = "pp-doclayout-v4-enc-ane-v1"
COREML_LAYOUT_ENUMERATED_BATCHES: tuple[int, ...] = (1, 2, 4, 8)
_OUTPUT_NAMES: tuple[str, str, str] = ("fpn_p3", "fpn_p4", "fpn_p5")
_ENV_FLAG = "MINERU_COREML_ANE_LAYOUT"
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


@dataclass(frozen=True)
class CoreMLLayoutArtifact:
    """已校验的 Core ML 派生包标识，不持有原生句柄。"""

    path: str
    cache_key: str
    imgsz: tuple[int, int]
    batches: tuple[int, ...]


def is_coremltools_available() -> bool:
    """无副作用探测当前环境是否已安装 ``coremltools``。"""
    return importlib.util.find_spec("coremltools") is not None


def coreml_ane_layout_enabled(device: str) -> bool:
    """按平台、设备、环境变量与依赖可用性决定是否启用 Core ML ANE Layout 编码器。"""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    if str(device).partition(":")[0] != "mps":
        return False
    raw = os.getenv(_ENV_FLAG, "auto").strip().lower()
    if raw in _FALSE_VALUES:
        return False
    if raw in _TRUE_VALUES:
        return True
    if raw not in {"", "auto"}:
        logger.warning("Invalid {}={!r}, using auto", _ENV_FLAG, raw)
    return is_coremltools_available()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_layout_cache_key(
    model_dir: Path,
    imgsz: tuple[int, int],
    *,
    batches: tuple[int, ...] = COREML_LAYOUT_ENUMERATED_BATCHES,
    coremltools_version: str = "",
) -> str:
    """基于模型权重与配置内容计算稳定的派生缓存键。"""
    digest = hashlib.sha256()
    digest.update(COREML_LAYOUT_FORMAT.encode("utf-8"))
    digest.update(f"|{imgsz[0]}x{imgsz[1]}|{','.join(map(str, batches))}|{coremltools_version}".encode("utf-8"))
    files = sorted(
        p
        for p in model_dir.iterdir()
        if p.is_file() and (p.name == "config.json" or p.name.endswith(".safetensors"))
    )
    if not files:
        raise FileNotFoundError(f"No config.json or safetensors weights found in {model_dir}")
    for file_path in files:
        digest.update(f"|{file_path.name}:{_sha256_file(file_path)}".encode("utf-8"))
    return digest.hexdigest()


def fuse_pp_doclayout_v4_encoder(det_model: Any, imgsz: tuple[int, int] = (800, 800)) -> dict[str, int]:
    """在 FP32 评估模式下复用共享融合逻辑，并应用 Core ML 导出所需的池化与位置编码适配。"""
    import torch
    import torch.nn as nn

    from .pp_doclayout_v4 import _fuse_layout_conv_and_repvgg

    class _CachedPosEmbed(nn.Module):
        def __init__(self, pos_embed: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("pos_embed", pos_embed)

        def forward(self, width: int, height: int, device: Any = None, dtype: Any = None) -> torch.Tensor:
            return self.pos_embed

    model = det_model.model

    # 800x800 下 stem 池化输入为 401x401，ceil_mode=False 与 True 比特级等价且可走 ANE。
    if hasattr(model.backbone.model, "embedder") and hasattr(model.backbone.model.embedder, "pool"):
        model.backbone.model.embedder.pool.ceil_mode = False

    counts = {"frozen_bn": 0, "conv_norm_bn": 0, "proj_bn": 0, "repvgg": 0}
    for sub in (model.backbone.model, model.encoder_input_proj, model.encoder):
        for key, value in _fuse_layout_conv_and_repvgg(sub, strict=True).items():
            counts[key] += value
    # 导出路径仅保留扁平 Conv2d，避免 Core ML 导出出现冗余 Sequential/Identity 包装。
    for idx, seq in enumerate(model.encoder_input_proj):
        if (
            isinstance(seq, nn.Sequential)
            and len(seq) == 2
            and isinstance(seq[0], nn.Conv2d)
            and isinstance(seq[1], nn.Identity)
        ):
            model.encoder_input_proj[idx] = seq[0]

    # 缓存固定分辨率下的 2D 正弦位置编码，避免 Core ML MIL 前端转换 int32 x fp32 outer 报错。
    if hasattr(model.encoder, "aifi"):
        grid_w = imgsz[0] // 32
        grid_h = imgsz[1] // 32
        for aifi_layer in model.encoder.aifi:
            pos = aifi_layer.position_embedding(
                width=grid_w,
                height=grid_h,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            aifi_layer.position_embedding = _CachedPosEmbed(pos.detach().clone())

    return counts


def _export_coreml_package(
    det_model: Any,
    output_path: Path,
    imgsz: tuple[int, int],
    batches: tuple[int, ...],
) -> None:
    import coremltools as ct
    import torch
    import torch.nn as nn

    class _LayoutEncoderExport(nn.Module):
        def __init__(self, model: Any) -> None:
            super().__init__()
            self.backbone = model.model.backbone.model
            self.encoder_input_proj = model.model.encoder_input_proj
            self.encoder = model.model.encoder

        def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            features = self.backbone(pixel_values).feature_maps
            proj_feats = [self.encoder_input_proj[i](feat) for i, feat in enumerate(features)]
            enc_out = self.encoder(proj_feats).last_hidden_state
            return enc_out[0], enc_out[1], enc_out[2]

    # 在 CPU 独立副本上融合与导出，不干扰调用方模型状态。
    cpu_copy = copy.deepcopy(det_model).to("cpu", dtype=torch.float32).eval()
    fuse_pp_doclayout_v4_encoder(cpu_copy, imgsz=imgsz)
    wrapper = _LayoutEncoderExport(cpu_copy).eval()

    width, height = imgsz
    example_b = 2 if 2 in batches else batches[0]
    batch_dim = torch.export.Dim("batch", min=min(batches), max=max(batches))
    with torch.no_grad():
        exported = torch.export.export(
            wrapper,
            (torch.randn(example_b, 3, height, width),),
            dynamic_shapes={"pixel_values": {0: batch_dim}},
        ).run_decompositions({})

    shapes = [(b, 3, height, width) for b in batches]
    mlmodel = ct.convert(
        exported,
        inputs=[ct.TensorType(name="pixel_values", shape=ct.EnumeratedShapes(shapes))],
        outputs=[ct.TensorType(name=name) for name in _OUTPUT_NAMES],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
        minimum_deployment_target=ct.target.iOS18,
    )
    mlmodel.save(str(output_path))


def prepare_layout_coreml_encoder(
    model_dir: str | Path,
    det_model: Any | None = None,
    imgsz: tuple[int, int] = (800, 800),
    *,
    cache_dir: Path | None = None,
    batches: tuple[int, ...] = COREML_LAYOUT_ENUMERATED_BATCHES,
) -> CoreMLLayoutArtifact:
    """原子化准备并缓存内容寻址的 Core ML ANE Layout 编码器 `.mlpackage`。"""
    import coremltools as ct

    from ...config import ensure_mineru_home_for_path, get_config

    src_dir = Path(model_dir).expanduser().resolve()
    if imgsz[0] % 32 != 0 or imgsz[1] % 32 != 0:
        raise ValueError(f"Core ML ANE Layout requires imgsz divisible by 32, got {imgsz}")

    if cache_dir is None:
        cache_dir = Path(get_config().model.base_dir).expanduser() / ".derived" / "coreml"
        ensure_mineru_home_for_path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    ct_ver = str(getattr(ct, "__version__", ""))
    cache_key = compute_layout_cache_key(src_dir, imgsz, batches=batches, coremltools_version=ct_ver)
    stem = f"{COREML_LAYOUT_FORMAT}-{cache_key[:24]}"
    target_pkg = cache_dir / f"{stem}.mlpackage"
    manifest_path = cache_dir / f"{stem}.json"
    lock_path = cache_dir / f"{stem}.lock"

    def _manifest_valid() -> bool:
        try:
            info = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (
            info.get("format") == COREML_LAYOUT_FORMAT
            and info.get("cache_key") == cache_key
            and tuple(info.get("imgsz", ())) == imgsz
            and tuple(info.get("batches", ())) == batches
            and target_pkg.is_dir()
            and (target_pkg / "Manifest.json").is_file()
        )

    with FileLock(str(lock_path), timeout=120):
        if _manifest_valid():
            return CoreMLLayoutArtifact(str(target_pkg), cache_key, imgsz, batches)

        if det_model is None:
            raise ValueError("det_model is required to export an uncached Core ML Layout encoder")

        for stale in cache_dir.glob(f".{stem}.*"):
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)

        tmp_dir = Path(tempfile.mkdtemp(dir=cache_dir, prefix=f".{stem}."))
        tmp_pkg = tmp_dir / "model.mlpackage"
        try:
            logger.info("Exporting PP-DocLayoutV4 Backbone+Encoder to Core ML ANE cache: {}", target_pkg.name)
            _export_coreml_package(det_model, tmp_pkg, imgsz, batches)
            manifest_path.unlink(missing_ok=True)
            if target_pkg.exists():
                shutil.rmtree(target_pkg, ignore_errors=True)
            os.replace(tmp_pkg, target_pkg)
            _atomic_write_bytes(
                manifest_path,
                json.dumps(
                    {
                        "format": COREML_LAYOUT_FORMAT,
                        "cache_key": cache_key,
                        "imgsz": list(imgsz),
                        "batches": list(batches),
                        "coremltools_version": ct_ver,
                    }
                ).encode("utf-8"),
            )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return CoreMLLayoutArtifact(str(target_pkg), cache_key, imgsz, batches)


def strip_unused_encoder_modules(det_model: Any) -> None:
    """在 Core ML ANE 编码器就绪后释放 PyTorch 端未使用的 Backbone/Encoder 权重并融合 Decoder 输入投影。"""
    import torch.nn as nn

    model = det_model.model
    for idx, seq in enumerate(model.decoder_input_proj):
        if (
            isinstance(seq, nn.Sequential)
            and len(seq) == 2
            and isinstance(seq[0], nn.Conv2d)
            and isinstance(seq[1], nn.BatchNorm2d)
        ):
            model.decoder_input_proj[idx] = nn.utils.fuse_conv_bn_eval(seq[0], seq[1])
    model.backbone = None
    model.encoder_input_proj = None
    model.encoder = None


def run_layout_decoder_tail(
    det_model: Any,
    encoder_outputs: tuple[np.ndarray, np.ndarray, np.ndarray],
    device: str | torch.device,
    *,
    include_warp: bool = True,
) -> Any:
    """以 FP32 在目标设备上执行 PP-DocLayoutV4 6 层 Decoder 与顺序头。"""
    import torch
    from transformers.models.pp_doclayout_v4.modeling_pp_doclayout_v4 import (
        PPDocLayoutV4ForObjectDetectionOutput,
    )

    model = det_model.model
    target_device = torch.device(device)
    enc_tensors = [
        torch.from_numpy(arr).to(device=target_device, dtype=torch.float32) for arr in encoder_outputs
    ]
    sources = [model.decoder_input_proj[level](source) for level, source in enumerate(enc_tensors)]

    source_flatten = []
    spatial_shapes_list: list[tuple[int, int]] = []
    spatial_shapes = torch.empty((len(sources), 2), device=target_device, dtype=torch.long)
    for level, source in enumerate(sources):
        height, width = source.shape[-2:]
        spatial_shapes[level, 0] = height
        spatial_shapes[level, 1] = width
        spatial_shapes_list.append((height, width))
        source_flatten.append(source.flatten(2).transpose(1, 2))
    source_flatten_tensor = torch.cat(source_flatten, 1)
    level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))

    dtype = source_flatten_tensor.dtype
    if model.config.anchor_image_size is None:
        anchors, valid_mask = model.generate_anchors(tuple(spatial_shapes_list), device=target_device, dtype=dtype)
    else:
        anchors = model.anchors.to(target_device, dtype)
        valid_mask = model.valid_mask.to(target_device, dtype)

    memory = valid_mask.to(dtype) * source_flatten_tensor
    output_memory = model.enc_output(memory)
    enc_outputs_class = model.enc_score_head(output_memory)
    enc_outputs_coord_logits = model.enc_bbox_head(output_memory) + anchors

    _, topk_ind = torch.topk(enc_outputs_class.max(-1).values, model.config.num_queries, dim=1)
    reference_points_unact = enc_outputs_coord_logits.gather(
        dim=1, index=topk_ind.unsqueeze(-1).repeat(1, 1, enc_outputs_coord_logits.shape[-1])
    )
    target = output_memory.gather(dim=1, index=topk_ind.unsqueeze(-1).repeat(1, 1, output_memory.shape[-1])).detach()
    init_reference_points = reference_points_unact.detach()

    decoder_outputs = model.decoder(
        inputs_embeds=target,
        encoder_hidden_states=source_flatten_tensor,
        reference_points=init_reference_points,
        spatial_shapes=spatial_shapes,
        spatial_shapes_list=spatial_shapes_list,
        level_start_index=level_start_index,
    )

    warp_params = None
    if include_warp and model.deform_head is not None:
        warp_params = model.deform_head(enc_tensors[model.config.deform_level].detach())

    return PPDocLayoutV4ForObjectDetectionOutput(
        warp_params=warp_params,
        logits=decoder_outputs.logits,
        pred_boxes=decoder_outputs.intermediate_reference_points[:, -1],
        relative_order_logits=decoder_outputs.relative_order_logits,
        successor_order_logits=decoder_outputs.successor_order_logits,
    )


class CoreMLLayoutEncoderRunner:
    """封装 Core ML ``CPU_AND_NE`` Layout 编码器推理，按枚举批大小零填充拆分。"""

    def __init__(self, artifact: CoreMLLayoutArtifact) -> None:
        import coremltools as ct

        self.artifact = artifact
        self.batches_desc = tuple(sorted(artifact.batches, reverse=True))
        self._lock = threading.RLock()
        self.mlmodel = ct.models.MLModel(artifact.path, compute_units=ct.ComputeUnit.CPU_AND_NE)

    def predict(self, pixel_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """对 ``[B, 3, H, W]`` float32 输入执行 ANE 推理并返回三级 FPN 特征。"""
        import numpy as np

        batch = int(pixel_values.shape[0])
        if batch <= 0:
            raise ValueError("pixel_values batch size must be positive")
        with self._lock:
            if batch in self.artifact.batches:
                out = self.mlmodel.predict({"pixel_values": np.ascontiguousarray(pixel_values, dtype=np.float32)})
                return (
                    np.asarray(out[_OUTPUT_NAMES[0]], dtype=np.float32),
                    np.asarray(out[_OUTPUT_NAMES[1]], dtype=np.float32),
                    np.asarray(out[_OUTPUT_NAMES[2]], dtype=np.float32),
                )

            p3_parts: list[np.ndarray] = []
            p4_parts: list[np.ndarray] = []
            p5_parts: list[np.ndarray] = []
            offset = 0
            for size in self.batches_desc:
                while batch - offset >= size:
                    chunk = np.ascontiguousarray(pixel_values[offset : offset + size], dtype=np.float32)
                    out = self.mlmodel.predict({"pixel_values": chunk})
                    p3_parts.append(np.asarray(out[_OUTPUT_NAMES[0]], dtype=np.float32))
                    p4_parts.append(np.asarray(out[_OUTPUT_NAMES[1]], dtype=np.float32))
                    p5_parts.append(np.asarray(out[_OUTPUT_NAMES[2]], dtype=np.float32))
                    offset += size
            if offset != batch:
                raise ValueError(f"Batch size {batch} cannot be decomposed into {self.artifact.batches}")
            return (
                np.concatenate(p3_parts, axis=0),
                np.concatenate(p4_parts, axis=0),
                np.concatenate(p5_parts, axis=0),
            )


__all__ = [
    "COREML_LAYOUT_ENUMERATED_BATCHES",
    "COREML_LAYOUT_FORMAT",
    "CoreMLLayoutArtifact",
    "CoreMLLayoutEncoderRunner",
    "compute_layout_cache_key",
    "coreml_ane_layout_enabled",
    "fuse_pp_doclayout_v4_encoder",
    "is_coremltools_available",
    "prepare_layout_coreml_encoder",
    "run_layout_decoder_tail",
    "strip_unused_encoder_modules",
]
