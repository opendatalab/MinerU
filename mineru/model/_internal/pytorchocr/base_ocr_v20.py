# Copyright (c) Opendatalab. All rights reserved.
import os
from pathlib import Path
from typing import Any

import torch

from .modeling.architectures.base_model import BaseModel


# OCR rec/cls 推理精度开关：auto 表示 CPU 使用 fp32，非 CPU 自动使用 fp16；det 固定使用 fp32。
OCR_INFERENCE_PRECISION = "auto"


class BaseOCRV20:
    def __init__(self, config: dict[str, Any], **kwargs: object) -> None:
        self.config = config
        self.build_net(**kwargs)
        self.ocr_inference_dtype = torch.float32
        self.net.eval()

    def build_net(self, **kwargs: object) -> None:
        self.net = BaseModel(self.config, **kwargs)

    def _resolve_inference_dtype(self, device: str | torch.device, precision_override: str | None = None) -> torch.dtype:
        """根据实例级覆盖、全局常量和设备类型解析 OCR 网络推理精度。"""
        precision = (
            OCR_INFERENCE_PRECISION
            if precision_override is None
            else precision_override
        ).lower()
        device_name = str(device).lower()
        is_cpu = device_name.startswith("cpu")

        if precision not in {"auto", "fp32", "fp16"}:
            raise ValueError(
                "OCR_INFERENCE_PRECISION must be one of: auto, fp32, fp16"
            )
        if precision == "fp32" or is_cpu:
            return torch.float32
        return torch.float16

    def _apply_inference_precision(self, device: str | torch.device, precision_override: str | None = None) -> None:
        """将 OCR 网络移动到目标设备，并按实例级覆盖或默认规则设置精度。"""
        self.net.to(device)
        self.ocr_inference_dtype = self._resolve_inference_dtype(
            device,
            precision_override=precision_override,
        )
        if self.ocr_inference_dtype == torch.float16:
            self.net.to(dtype=torch.float16)

    def _to_inference_dtype(self, tensor: torch.Tensor) -> torch.Tensor:
        """将浮点输入 tensor 转为 OCR 推理精度，整型/布尔辅助输入保持原 dtype。"""
        if torch.is_tensor(tensor) and torch.is_floating_point(tensor):
            inference_dtype = getattr(self, "ocr_inference_dtype", torch.float32)
            return tensor.to(dtype=inference_dtype)
        return tensor

    @staticmethod
    def _load_weight_file(weights_path: str | Path) -> dict[str, torch.Tensor]:
        """仅接受 safetensors 格式的 OCR 权重，统一加载到 CPU。"""
        if Path(weights_path).suffix.lower() != ".safetensors":
            raise ValueError(f"OCR weights must use the .safetensors extension: {weights_path}")

        from safetensors.torch import load_file

        return load_file(str(weights_path), device="cpu")

    @staticmethod
    def _normalize_ppocrv6_state_dict(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """去掉 PP-OCRv6 的外层 `model.` 前缀，无前缀的印章权重直接复用。"""
        if not any(key.startswith("model.") for key in weights):
            return weights
        return {key.removeprefix("model."): value for key, value in weights.items()}

    def read_pytorch_weights(self, weights_path: str | Path) -> dict[str, torch.Tensor]:
        """读取 OCR safetensors 权重并归一化参数名。"""
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"OCR weights not found: {weights_path}")
        weights = self._load_weight_file(weights_path)
        return self._normalize_ppocrv6_state_dict(weights)

    def get_out_channels(self, weights: dict[str, torch.Tensor]) -> int:
        """从权重结构推断识别输出通道数。"""
        if "head.head.weight" in weights:
            # PP-OCRv6 safetensors 的识别分类层固定命名为 head.head。
            return weights["head.head.weight"].shape[0]
        if list(weights.keys())[-1].endswith('.weight') and len(list(weights.values())[-1].shape) == 2:
            out_channels = list(weights.values())[-1].numpy().shape[1]
        else:
            out_channels = list(weights.values())[-1].numpy().shape[0]
        return out_channels

    def load_state_dict(self, weights: dict[str, torch.Tensor]) -> None:
        self.net.load_state_dict(weights)
        # print('weights is loaded.')

    def load_pytorch_weights(self, weights_path: str | Path) -> None:
        """将归一化后的 safetensors 权重载入 OCR 网络。"""
        self.net.load_state_dict(self.read_pytorch_weights(weights_path))
        # print('model is loaded: {}'.format(weights_path))

    def inference(self, inputs: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        with torch.inference_mode():
            infer = self.net(inputs)
        return infer
