# Copyright (c) Opendatalab. All rights reserved.
"""复用 Transformers 的官方 PP-DocLayoutV4，保留 MinerU 的预处理和版面后处理。"""

import argparse
import contextvars
from contextlib import closing
from contextvars import ContextVar
import json
import sys
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from loguru import logger
from torch import nn
from PIL import Image
from tqdm import tqdm
from transformers import PPDocLayoutV4ForObjectDetection

from ..ocr.batching import prepare_batches
from ..runtime.execution import basic_model_lock
from .pp_doclayout_v4_base import (
    DEFAULT_CLASS_THRESHOLDS,
    DEFAULT_IMAGE_SIZE,
    DEFAULT_RESCALE_FACTOR,
    PP_DOCLAYOUT_V4_LABELS,
    LayoutPagePrediction,
    PPDocLayoutV4PostProcessor,
    load_preprocess_config,
    preprocess_layout_image,
)
from .pp_doclayout_v4_coreml import (
    CoreMLLayoutEncoderRunner,
    coreml_ane_layout_enabled,
    prepare_layout_coreml_encoder,
    run_layout_decoder_tail,
    strip_unused_encoder_modules,
)
from .reading_order import decode_layout

_MPS_SAFETENSORS_INIT_LOCK = Lock()
_SKIP_DEFORM_HEAD: ContextVar[bool] = ContextVar("mineru_layout_skip_deform_head", default=False)


def _is_eval_batch_norm(module: nn.Module) -> bool:
    """识别普通 BatchNorm2d 与 Transformers 的冻结 BatchNorm 变体。"""
    if isinstance(module, nn.BatchNorm2d):
        return True
    return all(
        isinstance(getattr(module, attr, None), torch.Tensor)
        for attr in ("weight", "bias", "running_mean", "running_var")
    ) and "BatchNorm" in type(module).__name__


def _fuse_conv_and_bn(conv: nn.Conv2d, bn: nn.Module, default_eps: float = 1e-5) -> nn.Conv2d | None:
    """在 FP32 中把卷积与推理态批归一化精确折算为带偏置卷积，数值异常时返回 None 保持原结构。"""
    weight = conv.weight.detach().float()
    bias = (
        conv.bias.detach().float()
        if conv.bias is not None
        else torch.zeros(conv.out_channels, dtype=torch.float32, device=weight.device)
    )
    bn_weight = bn.weight.detach().float()
    bn_bias = bn.bias.detach().float()
    running_mean = bn.running_mean.detach().float()
    running_var = bn.running_var.detach().float()
    eps = float(getattr(bn, "eps", default_eps))
    scale = bn_weight * torch.rsqrt(running_var + eps)
    fused_weight = weight * scale.reshape(-1, 1, 1, 1)
    fused_bias = (bias - running_mean) * scale + bn_bias
    if not (torch.isfinite(fused_weight).all() and torch.isfinite(fused_bias).all()):
        return None
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=True,
        padding_mode=conv.padding_mode,
    ).to(device=conv.weight.device, dtype=conv.weight.dtype)
    with torch.no_grad():
        fused.weight.copy_(fused_weight.to(conv.weight.dtype))
        fused.bias.copy_(fused_bias.to(conv.weight.dtype))
    return fused


class _FusedRepVggBlock(nn.Module):
    """将 RepVGG 的 3×3 与 1×1 并行分支等价折算为单层 3×3 卷积。"""

    def __init__(self, conv3: nn.Conv2d, conv1: nn.Conv2d, activation: nn.Module) -> None:
        super().__init__()
        fused = nn.Conv2d(
            conv3.in_channels,
            conv3.out_channels,
            kernel_size=conv3.kernel_size,
            stride=conv3.stride,
            padding=conv3.padding,
            dilation=conv3.dilation,
            groups=conv3.groups,
            bias=True,
            padding_mode=conv3.padding_mode,
        ).to(device=conv3.weight.device, dtype=conv3.weight.dtype)
        with torch.no_grad():
            weight = conv3.weight.detach().float().clone()
            weight[:, :, 1:2, 1:2].add_(conv1.weight.detach().float())
            bias3 = (
                conv3.bias.detach().float()
                if conv3.bias is not None
                else torch.zeros(conv3.out_channels, device=weight.device)
            )
            bias1 = (
                conv1.bias.detach().float()
                if conv1.bias is not None
                else torch.zeros(conv1.out_channels, device=weight.device)
            )
            fused.weight.copy_(weight.to(conv3.weight.dtype))
            fused.bias.copy_((bias3 + bias1).to(conv3.weight.dtype))
        self.conv = fused
        self.activation = activation

    def forward(self, hidden_state: torch.Tensor) -> torch.Tensor:
        """执行合并后的 3×3 卷积与原激活函数。"""
        return self.activation(self.conv(hidden_state))


class _OptionalDeformHead(nn.Module):
    """在不需页面矫正参数的 TXT 路径中按上下文跳过几何头前向。"""

    def __init__(self, head: nn.Module) -> None:
        super().__init__()
        self.head = head

    def forward(self, features: torch.Tensor) -> torch.Tensor | None:
        """TXT 批量预测跳过矫正头，带几何预测路径保持原始输出。"""
        if _SKIP_DEFORM_HEAD.get():
            return None
        return self.head(features)


def _cast_outputs_to_fp32(obj: Any) -> Any:
    """将半精度子模块返回张量递归提升回 FP32，供后续 FP32 解码器与检测头使用。"""
    if torch.is_tensor(obj):
        return obj.float() if obj.is_floating_point() and obj.dtype != torch.float32 else obj
    if isinstance(obj, tuple):
        return tuple(_cast_outputs_to_fp32(item) for item in obj)
    if isinstance(obj, list):
        return [_cast_outputs_to_fp32(item) for item in obj]
    if isinstance(obj, dict):
        for key, value in list(obj.items()):
            obj[key] = _cast_outputs_to_fp32(value)
        return obj
    return obj


class _MpsFp16Submodule(nn.Module):
    """仅在 MPS 上对指定子模块（主干与编码器）启用 FP16 自动混合精度，并在边界恢复 FP32。"""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        """在 MPS 上以 FP16 执行卷积/编码前向，输出转回 FP32 以保持解码框坐标稳定。"""
        with torch.autocast(device_type="mps", dtype=torch.float16):
            outputs = self.module(*args, **kwargs)
        return _cast_outputs_to_fp32(outputs)


def _fuse_layout_conv_and_repvgg(root: nn.Module, *, strict: bool = False) -> dict[str, int]:
    """在 FP32 中原地融合 Conv+BN/FrozenBN 与 RepVGG 分支，供 PyTorch 与 Core ML 导出复用。"""
    counts = {"frozen_bn": 0, "conv_norm_bn": 0, "proj_bn": 0, "repvgg": 0}
    if not isinstance(root, nn.Module):
        return counts
    for module in root.modules():
        conv = getattr(module, "convolution", None)
        norm = getattr(module, "normalization", None)
        if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.Module) and _is_eval_batch_norm(norm):
            fused_conv = _fuse_conv_and_bn(conv, norm)
            if fused_conv is None:
                if strict:
                    raise ValueError("Non-finite weights encountered while fusing PPDocLayoutV4 BatchNorm")
                continue
            module.convolution = fused_conv
            module.normalization = nn.Identity()
            if "Frozen" in type(norm).__name__:
                counts["frozen_bn"] += 1
            else:
                counts["conv_norm_bn"] += 1
            continue
        conv = getattr(module, "conv", None)
        norm = getattr(module, "norm", None)
        if isinstance(conv, nn.Conv2d) and isinstance(norm, nn.Module) and _is_eval_batch_norm(norm):
            fused_conv = _fuse_conv_and_bn(conv, norm)
            if fused_conv is None:
                if strict:
                    raise ValueError("Non-finite weights encountered while fusing PPDocLayoutV4 BatchNorm")
                continue
            module.conv = fused_conv
            module.norm = nn.Identity()
            counts["conv_norm_bn"] += 1
            continue
        if isinstance(module, nn.Sequential) and len(module) == 2:
            if isinstance(module[0], nn.Conv2d) and _is_eval_batch_norm(module[1]):
                fused_conv = _fuse_conv_and_bn(module[0], module[1])
                if fused_conv is None:
                    if strict:
                        raise ValueError("Non-finite weights encountered while fusing PPDocLayoutV4 Sequential BatchNorm")
                    continue
                module[0] = fused_conv
                module[1] = nn.Identity()
                counts["proj_bn"] += 1

    for name, module in list(root.named_modules()):
        if type(module).__name__ != "PPDocLayoutV4RepVggBlock":
            continue
        conv1_layer = getattr(module, "conv1", None)
        conv2_layer = getattr(module, "conv2", None)
        c3 = getattr(conv1_layer, "conv", None)
        c1 = getattr(conv2_layer, "conv", None)
        n3 = getattr(conv1_layer, "norm", None)
        n1 = getattr(conv2_layer, "norm", None)
        a3 = getattr(conv1_layer, "activation", None)
        a1 = getattr(conv2_layer, "activation", None)
        activation = getattr(module, "activation", None)
        if (
            isinstance(c3, nn.Conv2d)
            and isinstance(c1, nn.Conv2d)
            and isinstance(n3, nn.Identity)
            and isinstance(n1, nn.Identity)
            and isinstance(a3, nn.Identity)
            and isinstance(a1, nn.Identity)
            and isinstance(activation, nn.Module)
            and c3.kernel_size == (3, 3)
            and c1.kernel_size == (1, 1)
            and c3.stride == c1.stride == (1, 1)
            and c3.padding == (1, 1)
            and c1.padding == (0, 0)
            and c3.groups == c1.groups
            and c3.in_channels == c1.in_channels
            and c3.out_channels == c1.out_channels
        ):
            root.set_submodule(name, _FusedRepVggBlock(c3, c1, activation))
            counts["repvgg"] += 1
    return counts


def _fuse_layout_model(model: nn.Module, *, enable_mps_fp16_encoder: bool = False) -> None:
    """对评估态 PP-DocLayoutV4 执行精确 Conv+BN 融合、RepVGG 重参数化、可选几何头与 MPS 编码器半精度包装。"""
    if not isinstance(model, nn.Module):
        return
    _fuse_layout_conv_and_repvgg(model, strict=False)
    inner = getattr(model, "model", None)
    deform_head = getattr(inner, "deform_head", None)
    if isinstance(deform_head, nn.Module) and not isinstance(deform_head, _OptionalDeformHead):
        inner.deform_head = _OptionalDeformHead(deform_head)
    if enable_mps_fp16_encoder and inner is not None:
        for attr in ("backbone", "encoder"):
            sub = getattr(inner, attr, None)
            if isinstance(sub, nn.Module) and not isinstance(sub, _MpsFp16Submodule):
                setattr(inner, attr, _MpsFp16Submodule(sub))


def _warm_mps_safetensors(model_dir: str) -> None:
    """在并行加载前只读取一个权重元素，初始化 safetensors 首次访问 MPS 所需的状态。"""
    if sys.platform != "darwin":
        return

    import safetensors

    # 多个线程同时首次读取 MPS 权重时，DLPack 探测可能导致 OnceLock 与 GIL 死锁（safetensors/safetensors#1051）。
    if not safetensors.__version__.startswith("0.8."):
        return
    directory = Path(model_dir)
    checkpoint = directory / "model.safetensors"
    if not checkpoint.is_file():
        checkpoint = next(iter(sorted(directory.glob("model-*-of-*.safetensors"))), None)
        if checkpoint is None:
            return
    with (
        _MPS_SAFETENSORS_INIT_LOCK,
        safetensors.safe_open(checkpoint, framework="pt", device="mps", backend="pread") as weights,
    ):
        for key in weights.keys():
            view = weights.get_slice(key)
            shape = view.get_shape()
            if view.get_dtype() == "F32" and shape and all(shape):
                view[tuple(slice(0, 1) for _ in shape)]
                break


class PPDocLayoutV4LayoutModel(PPDocLayoutV4PostProcessor):
    _manages_basic_lock = True
    _ane_encoder: Optional[CoreMLLayoutEncoderRunner] = None

    def __init__(
        self,
        weight: str,
        device: Optional[str] = "cuda",
        imgsz: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
        use_paddlex_filter_boxes: bool = True,
    ) -> None:
        """加载模型及其阅读顺序配置，最终输出另按共享准入阈值筛选。"""
        self.device = device or "cpu"
        self.use_paddlex_filter_boxes = use_paddlex_filter_boxes
        self.model_dir = weight
        self.preprocess_config = load_preprocess_config(self.model_dir)
        size = self.preprocess_config.get("size", {})
        self.imgsz = (
            int(size.get("width", imgsz[0])),
            int(size.get("height", imgsz[1])),
        )
        self.rescale_factor = float(self.preprocess_config.get("rescale_factor", DEFAULT_RESCALE_FACTOR))
        self._ane_encoder = None

        use_coreml = (
            coreml_ane_layout_enabled(self.device)
            and self.imgsz[0] % 32 == 0
            and self.imgsz[1] % 32 == 0
        )
        if use_coreml:
            self.model = PPDocLayoutV4ForObjectDetection.from_pretrained(
                self.model_dir,
                device_map={"": "cpu"},
                dtype=torch.float32,
                local_files_only=True,
                use_safetensors=True,
                use_kernels=False,
            ).eval()
            try:
                artifact = prepare_layout_coreml_encoder(self.model_dir, self.model, imgsz=self.imgsz)
                runner = CoreMLLayoutEncoderRunner(artifact)
                # 执行一次 batch=1 空输入自检，确保导出包可在当前系统与 ANE 上实际推理，否则回退 PyTorch。
                runner.predict(np.zeros((1, 3, self.imgsz[1], self.imgsz[0]), dtype=np.float32))
                self._ane_encoder = runner
            except Exception as exc:
                logger.warning("Core ML ANE Layout encoder unavailable, falling back to PyTorch {}: {}", self.device, exc)
                self._ane_encoder = None
            if self._ane_encoder is not None:
                strip_unused_encoder_modules(self.model)
                logger.info(
                    "PP-DocLayoutV4 Core ML ANE encoder enabled (cache={}, decoder={})",
                    Path(self._ane_encoder.artifact.path).name,
                    self.device,
                )
            self.model.to(self.device)
        else:
            if torch.device(self.device).type == "mps":
                _warm_mps_safetensors(self.model_dir)
            self.model = PPDocLayoutV4ForObjectDetection.from_pretrained(
                self.model_dir,
                device_map={"": self.device},
                dtype=torch.float32,
                local_files_only=True,
                use_safetensors=True,
                use_kernels=False,
            ).eval()
        self.config = self.model.config
        if [self.config.id2label[i] for i in range(len(self.config.id2label))] != list(PP_DOCLAYOUT_V4_LABELS):
            raise ValueError("Unexpected PP-DocLayoutV4 label mapping")
        # ANE 启用时 PyTorch 编码器已剥离，仅保留 FP32 解码器；未启用或回退时在 MPS 启用编码器 FP16。
        _fuse_layout_model(
            self.model,
            enable_mps_fp16_encoder=(self._ane_encoder is None and torch.device(self.device).type == "mps"),
        )

    def _preprocess_single_image(self, image: Union[np.ndarray, Image.Image]) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """复用共享布局预处理，将 CHW 像素作为 Torch 张量返回。"""
        pixels, original_size = preprocess_layout_image(image, self.imgsz, self.rescale_factor)
        return torch.from_numpy(pixels), original_size

    @staticmethod
    def _extract_detection_arrays(
        outputs: Any, target_sizes: Sequence[Tuple[int, int]]
    ) -> Tuple[List[np.ndarray], Optional[np.ndarray]]:
        """在设备端完成筛选与角点换算并回读到主机数组。"""
        logits = outputs.logits.float()
        pred = outputs.pred_boxes.float()
        batch, queries, classes = logits.shape
        if batch != len(target_sizes) or pred.shape != (batch, queries, 10):
            raise ValueError("PP-DocLayoutV4 output geometry does not match input")
        scores, idx = torch.topk(logits.sigmoid().flatten(1), queries, dim=-1)
        labels = idx % classes
        ids = idx // classes
        xy = pred[..., None, :2] + (pred[..., 2:].reshape(batch, queries, 4, 2) - 0.5)
        xy = xy.gather(1, ids[..., None, None].expand(-1, -1, 4, 2))
        xy = xy * xy.new_tensor([(width, height) for height, width in target_sizes])[:, None, None, :]
        tensors = (
            labels,
            scores,
            xy,
            ids,
            outputs.relative_order_logits.float(),
            outputs.successor_order_logits.float(),
        )
        arrays = [value.detach().cpu().numpy() for value in tensors]
        raw_warp = getattr(outputs, "warp_params", None)
        warp = None
        if raw_warp is not None:
            warp = raw_warp.detach().float().cpu().numpy()
            if warp.shape != (batch, 5):
                raise ValueError("Invalid PP-DocLayoutV4 warp_params")
        return arrays, warp

    @staticmethod
    def _decode_detection_arrays(
        arrays: Sequence[np.ndarray], warp: Optional[np.ndarray]
    ) -> list[dict[str, np.ndarray]]:
        """在主机端逐页解码阅读顺序和检测框，不占用设备执行锁。"""
        predictions = [
            decode_layout(*page, DEFAULT_CLASS_THRESHOLDS, retain_candidates=warp is not None)
            for page in zip(*arrays, strict=True)
        ]
        if warp is not None:
            for page, prediction in enumerate(predictions):
                prediction["warp_params"] = warp[page]
        return predictions

    @staticmethod
    def _post_process_object_detection(outputs: Any, target_sizes: Sequence[Tuple[int, int]]) -> list[dict[str, np.ndarray]]:
        """V4 输出归一化中心与四个角点偏移，按查询编号关联两个顺序头。"""
        arrays, warp = PPDocLayoutV4LayoutModel._extract_detection_arrays(outputs, target_sizes)
        return PPDocLayoutV4LayoutModel._decode_detection_arrays(arrays, warp)

    def predict(
        self,
        image: Union[np.ndarray, Image.Image],
        use_paddlex_filter_boxes: Optional[bool] = None,
    ) -> List[Dict]:
        """通过相同批处理路径推理单页。"""
        return self.batch_predict(
            [image],
            batch_size=1,
            use_paddlex_filter_boxes=use_paddlex_filter_boxes,
        )[0]

    def batch_predict(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        batch_size: int = 1,
        use_paddlex_filter_boxes: Optional[bool] = None,
    ) -> List[List[Dict]]:
        """保持批量接口只返回后处理后的版面框，跳过未使用的页面矫正头。"""
        if self._ane_encoder is not None:
            return [
                page.boxes
                for page in self._batch_predict_coreml(
                    images,
                    batch_size=batch_size,
                    use_paddlex_filter_boxes=use_paddlex_filter_boxes,
                    include_warp=False,
                )
            ]
        token = _SKIP_DEFORM_HEAD.set(True)
        try:
            return [page.boxes for page in self.batch_predict_with_geometry(images, batch_size, use_paddlex_filter_boxes)]
        finally:
            _SKIP_DEFORM_HEAD.reset(token)

    def _batch_predict_coreml(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        *,
        batch_size: int,
        use_paddlex_filter_boxes: Optional[bool],
        include_warp: bool,
    ) -> List[LayoutPagePrediction]:
        """以独立 ANE 线程预取 PIL 缩放与 Backbone+Encoder，与主线程 MPS FP32 Decoder 流水重叠。"""
        if len(images) == 0:
            return []
        assert self._ane_encoder is not None
        ane_encoder = self._ane_encoder
        use_filter = self.use_paddlex_filter_boxes if use_paddlex_filter_boxes is None else use_paddlex_filter_boxes
        chunks = [images[start : start + batch_size] for start in range(0, len(images), batch_size)]
        caller_ctx = contextvars.copy_context()

        def _prepare_and_encode(
            batch_images: List[Union[np.ndarray, Image.Image]],
        ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], list[tuple[int, int]]]:
            pixel_list: list[np.ndarray] = []
            target_sizes: list[tuple[int, int]] = []
            for image in batch_images:
                pixels, original_size = preprocess_layout_image(image, self.imgsz, self.rescale_factor)
                pixel_list.append(pixels)
                target_sizes.append(original_size)
            batch_np = np.stack(pixel_list, axis=0)
            with basic_model_lock("ane_layout"):
                enc_outputs = ane_encoder.predict(batch_np)
            return enc_outputs, target_sizes

        def _prepare_in_context(
            batch_images: List[Union[np.ndarray, Image.Image]],
        ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], list[tuple[int, int]]]:
            return caller_ctx.copy().run(_prepare_and_encode, batch_images)

        custom_postprocess = "_post_process_object_detection" in self.__dict__ or (
            type(self)._post_process_object_detection is not PPDocLayoutV4LayoutModel._post_process_object_detection
        )
        results: List[LayoutPagePrediction] = []
        with torch.inference_mode(), tqdm(total=len(images), desc="Layout Predict") as pbar:
            with closing(prepare_batches(chunks, _prepare_in_context, prefetch=len(chunks) >= 2)) as prepared:
                for enc_outputs, target_sizes in prepared:
                    if custom_postprocess:
                        with basic_model_lock("layout"):
                            outputs = run_layout_decoder_tail(
                                self.model,
                                enc_outputs,
                                self.device,
                                include_warp=include_warp,
                            )
                            predictions = self._post_process_object_detection(outputs, target_sizes)
                    else:
                        with basic_model_lock("layout"):
                            outputs = run_layout_decoder_tail(
                                self.model,
                                enc_outputs,
                                self.device,
                                include_warp=include_warp,
                            )
                            arrays, warp = self._extract_detection_arrays(outputs, target_sizes)
                        predictions = self._decode_detection_arrays(arrays, warp)
                    for prediction, image_size in zip(predictions, target_sizes, strict=True):
                        results.append(
                            self._build_page_prediction(prediction, image_size, use_paddlex_filter_boxes=use_filter)
                        )
                    pbar.update(len(target_sizes))
        return results

    def batch_predict_with_geometry(
        self,
        images: List[Union[np.ndarray, Image.Image]],
        batch_size: int = 1,
        use_paddlex_filter_boxes: Optional[bool] = None,
    ) -> List[LayoutPagePrediction]:
        """按调用方批大小推理页面，预取下一批图像并在设备锁外完成解码。"""
        if self._ane_encoder is not None:
            return self._batch_predict_coreml(
                images,
                batch_size=batch_size,
                use_paddlex_filter_boxes=use_paddlex_filter_boxes,
                include_warp=True,
            )
        if len(images) == 0:
            return []

        batch_size = max(1, int(batch_size))
        use_filter = self.use_paddlex_filter_boxes if use_paddlex_filter_boxes is None else use_paddlex_filter_boxes
        device_type = torch.device(self.device).type
        prefetch = device_type in {"cuda", "mps"}
        groups = [images[start : start + batch_size] for start in range(0, len(images), batch_size)]

        def prepare(
            batch_images: List[Union[np.ndarray, Image.Image]],
        ) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
            """在 CPU 线程完成缩放归一化并拼成整批张量。"""
            pixel_values_list = []
            target_sizes = []
            for image in batch_images:
                pixel_values, target_size = self._preprocess_single_image(image)
                pixel_values_list.append(pixel_values)
                target_sizes.append(target_size)
            return torch.stack(pixel_values_list, dim=0), target_sizes

        custom_postprocess = "_post_process_object_detection" in self.__dict__ or (
            type(self)._post_process_object_detection is not PPDocLayoutV4LayoutModel._post_process_object_detection
        )
        results: List[LayoutPagePrediction] = []
        with torch.inference_mode(), tqdm(total=len(images), desc="Layout Predict") as pbar:
            with closing(prepare_batches(groups, prepare, prefetch=prefetch)) as prepared:
                for batch_tensor, target_sizes in prepared:
                    if custom_postprocess:
                        with basic_model_lock("layout"):
                            outputs = self.model(pixel_values=batch_tensor.to(self.device, non_blocking=prefetch))
                            predictions = self._post_process_object_detection(outputs, target_sizes)
                    else:
                        with basic_model_lock("layout"):
                            outputs = self.model(pixel_values=batch_tensor.to(self.device, non_blocking=prefetch))
                            arrays, warp = self._extract_detection_arrays(outputs, target_sizes)
                        predictions = self._decode_detection_arrays(arrays, warp)
                    for prediction, image_size in zip(predictions, target_sizes, strict=True):
                        results.append(
                            self._build_page_prediction(prediction, image_size, use_paddlex_filter_boxes=use_filter)
                        )
                    pbar.update(len(target_sizes))
        return results


__all__ = ["PPDocLayoutV4LayoutModel"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PP-DocLayoutV4 local inference smoke test")
    parser.add_argument("image", nargs="?", help="Path to an input image. If omitted, only model loading is tested.")
    parser.add_argument("--model", default=None, help="Model name or path.")
    parser.add_argument("--device", default=None, help="Runtime device, e.g. cpu/mps/cuda.")
    parser.add_argument("--output", default=None, help="Optional path to save the visualization image.")
    parser.add_argument("--no-show", action="store_true", help="Do not open the visualization window.")
    args = parser.parse_args()

    if args.device is None:
        from ..runtime.device import get_device

        args.device = get_device()

    if args.model is None:
        from ..registry import MINERU_4_MODELS_TORCH

        args.model = str(MINERU_4_MODELS_TORCH.pp_doclayout_v4.ensure())

    model = PPDocLayoutV4LayoutModel(
        weight=args.model,
        device=args.device,
    )
    print(f"model loaded on {model.device}")

    if args.image:
        with Image.open(args.image) as img:
            results = model.predict(img)
            print(json.dumps(results, ensure_ascii=False, indent=2))
            vis_img = model.visualize(img, results)
            if args.output:
                vis_img.save(args.output)
            if not args.no_show:
                vis_img.show()
