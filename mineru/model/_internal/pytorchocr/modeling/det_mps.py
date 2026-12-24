# Copyright (c) Opendatalab. All rights reserved.
"""PP-OCRv6 检测器的 FP32 MPS 推理卷积。裁剪尺寸频繁变化，避免为每个形状重新编译 MPSGraph。"""

from functools import cache
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .backbones.rec_lcnetv4 import PPLCNetV4ConvLayer, PPLCNetV4LargeStem
from .heads.det_db_head import PPOCRV6DBConvBatchnormLayer

__all__ = ["prepare_mps_detector"]


@cache
def _kernels() -> Any:
    """首次推理才编译 Metal 源码，后续各层、批次和裁剪尺寸共享同一份内核。"""
    path = Path(__file__).resolve().parents[1] / "utils" / "resources" / "ppocrv6_det.metal"
    return torch.mps.compile_shader(path.read_text(encoding="utf-8"))


def _supported(conv: nn.Conv2d | nn.ConvTranspose2d) -> bool:
    """只转换 v6 中已验证的卷积布局，其他层保留原始 Torch 实现。"""
    if conv.dilation != (1, 1) or conv.padding_mode != "zeros":
        return False
    if isinstance(conv, nn.ConvTranspose2d):
        return conv.groups == 1 and conv.kernel_size == conv.stride == (2, 2) and conv.padding == conv.output_padding == (0, 0)
    if isinstance(conv.padding, str) or any(a != b for a, b in (conv.kernel_size, conv.stride, conv.padding)):
        return False
    return conv.groups == 1 or conv.groups == conv.in_channels == conv.out_channels


class _StemPad(nn.Module):
    """仅用于检测器 stem 的右侧和底部补零。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """用切片拷贝保留非对称边界，避免不同尺寸各自创建 pad 计算图。"""
        batch, channels, height, width = x.shape
        padded = x.new_zeros((batch, channels, height + 1, width + 1))
        padded[..., :-1, :-1].copy_(x)
        return padded


class _StemPool(nn.Module):
    """仅用于检测器 stem 中步长为 1 的 2×2 最大池化。"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """分两次取相邻最大值，复用逐元素内核，避免逐尺寸构造池化图。"""
        horizontal = torch.maximum(x[..., :-1], x[..., 1:])
        return torch.maximum(horizontal[..., :-1, :], horizontal[..., 1:, :])


class _MPSConv(nn.Module):
    """用 NCHW 连续张量执行普通、逐通道及无重叠的 2 倍上采样卷积。"""

    def __init__(self, conv: nn.Conv2d | nn.ConvTranspose2d) -> None:
        """将普通卷积的四个输出通道或转置卷积的四个输出像素打包成一个 float4。"""
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.upsample = isinstance(conv, nn.ConvTranspose2d)
        self.depthwise = conv.groups > 1
        self.kernel = conv.kernel_size[0]
        self.stride = conv.stride[0]
        self.padding = conv.padding[0]
        self.pointwise = (
            not self.depthwise and self.kernel == self.stride == 1 and self.padding == 0 and self.out_channels % 4 == 0
        )
        weight = conv.weight.detach()
        bias = conv.bias.detach() if conv.bias is not None else weight.new_zeros(self.out_channels)
        if self.upsample:
            weight = weight.permute(1, 0, 2, 3)
            bias = bias.repeat_interleave(4)
        elif not self.depthwise:
            # small 的 SE 有 6 个输出通道。仅对权重补齐，输出张量仍保留原通道数。
            if extra := -self.out_channels % 4:
                weight = nn.functional.pad(weight, (0, 0, 0, 0, 0, 0, 0, extra))
                bias = nn.functional.pad(bias, (0, extra))
            weight = weight.unflatten(0, (-1, 4)).permute(0, 3, 4, 2, 1)
        self.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
        self.bias = nn.Parameter(bias.contiguous(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """按实际尺寸派发计算，空间边界由内核处理，不扩展图片或构造 im2col 临时矩阵。"""
        batch, channels, height, width = x.shape
        if channels != self.in_channels or not (x.dtype == self.weight.dtype == self.bias.dtype == torch.float32):
            raise ValueError("PP-OCRv6 MPS convolution requires FP32 input and weights with matching channels")
        k, stride, pad = self.kernel, self.stride, self.padding
        if self.upsample:
            # kernel = stride = 2，每个输入位置独立生成一个 2×2 区域。
            k, stride, pad = 1, 1, 0
        rows = (height + 2 * pad - k) // stride + 1
        cols = (width + 2 * pad - k) // stride + 1
        scale = 2 if self.upsample else 1
        output = x.new_empty((batch, self.out_channels, rows * scale, cols * scale))
        groups = self.out_channels if self.depthwise or self.upsample else (self.out_channels + 3) // 4
        # 通道平面和起始地址都能按 float4 对齐时才走向量内核。
        if self.pointwise and rows * cols % 4 == 0 and x.storage_offset() % 4 == 0:
            kernel = _kernels().pointwise
            threads = (rows * cols // 4, batch * groups)
            group_size = (32, 4)
        else:
            kernel = _kernels().depthwise if self.depthwise else _kernels().convolution
            threads = (cols, rows, batch * groups)
            group_size = (16, 4, 2)
        kernel(
            x.contiguous(),
            self.weight,
            self.bias,
            output,
            (height, width, channels, self.out_channels, k, stride, pad, int(self.upsample)),
            arg_casts="int32",
            threads=threads,
            group_size=group_size,
        )
        return output


def prepare_mps_detector(net: nn.Module) -> None:
    """仅对加载完权重的 v6 检测网络融合推理态 BN，并替换受支持的卷积。"""
    for layer in net.modules():
        if isinstance(layer, PPLCNetV4LargeStem):
            layer.pad = _StemPad()
            layer.pool = _StemPool()
        elif isinstance(layer, PPLCNetV4ConvLayer):
            layer.convolution = nn.utils.fuse_conv_bn_eval(layer.convolution, layer.normalization)
            layer.normalization = nn.Identity()
        elif isinstance(layer, PPOCRV6DBConvBatchnormLayer):
            transpose = isinstance(layer.convolution, nn.ConvTranspose2d)
            layer.convolution = nn.utils.fuse_conv_bn_eval(layer.convolution, layer.norm, transpose=transpose)
            layer.norm = nn.Identity()
    for name, layer in list(net.named_modules()):
        if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)) and _supported(layer):
            net.set_submodule(name, _MPSConv(layer))
    net.eval()
