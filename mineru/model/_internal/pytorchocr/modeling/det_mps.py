# Copyright (c) Opendatalab. All rights reserved.
"""PP-OCRv6 检测器的 MPS 推理卷积（支持 FP32 与融合后 FP16+FP32 累加），避免按动态形状重建 MPSGraph。"""

from functools import cache
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .backbones.rec_lcnetv4 import PPLCNetV4ConvLayer, PPLCNetV4LargeStem
from .heads.det_db_head import PPOCRV6DBConvBatchnormLayer

__all__ = ["can_use_mps_det_fp16", "normalize_hwc_u8_to_chw_f16", "prepare_mps_detector"]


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
        self._is_1x1 = (
            not self.depthwise and not self.upsample and self.kernel == self.stride == 1 and self.padding == 0
        )
        self.pointwise = self._is_1x1 and self.out_channels % 4 == 0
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

    def _forward_fp16(self, x: torch.Tensor, rows: int, cols: int, output: torch.Tensor) -> torch.Tensor:
        """执行 FP16 存储、FP32 累加的 Metal 分块卷积内核，免除动态形状 MPSGraph 编译。"""
        batch, channels, height, width = x.shape
        k, stride, pad = (1, 1, 0) if self.upsample else (self.kernel, self.stride, self.padding)
        groups = self.out_channels if self.depthwise or self.upsample else (self.out_channels + 3) // 4
        xc = x.contiguous()
        kernels = _kernels()
        if self._is_1x1:
            # pointwise 变体用 params[7] 传递 batch，按 batch*plane 合并打包以充分利用 SE 1×1 与小特征图。
            params = (height, width, channels, self.out_channels, 1, 1, 0, batch)
            ty = (self.out_channels + 31) // 32
            if (rows * cols) % 4 == 0 and xc.storage_offset() % 4 == 0:
                plane4 = (rows * cols) // 4
                tx = (batch * plane4 + 7) // 8
                kernels.pointwise_f16_simd32x32_vec4(
                    xc,
                    self.weight,
                    self.bias,
                    output,
                    params,
                    arg_casts="int32",
                    threads=(tx * 128, ty),
                    group_size=(128, 1),
                )
            else:
                tx = (batch * rows * cols + 31) // 32
                kernels.pointwise_f16_simd32x32_any(
                    xc,
                    self.weight,
                    self.bias,
                    output,
                    params,
                    arg_casts="int32",
                    threads=(tx * 128, ty),
                    group_size=(128, 1),
                )
            return output
        if self.depthwise:
            params = (height, width, channels, self.out_channels, k, stride, pad, 0)
            if k == 3 and stride == 1 and pad == 1:
                tx = (cols + 15) // 16
                ty = (rows + 7) // 8
                kernels.depthwise_f16_k3s1_tg(
                    xc,
                    self.weight,
                    self.bias,
                    output,
                    params,
                    arg_casts="int32",
                    threads=(tx * 16, ty * 8, batch * groups),
                    group_size=(16, 8, 1),
                )
            elif k == 7 and stride == 1 and pad == 3:
                tx = (cols + 15) // 16
                ty = (rows + 7) // 8
                kernels.depthwise_f16_k7s1_tg(
                    xc,
                    self.weight,
                    self.bias,
                    output,
                    params,
                    arg_casts="int32",
                    threads=(tx * 16, ty * 8, batch * groups),
                    group_size=(16, 8, 1),
                )
            else:
                tx = (cols + 3) // 4
                kernels.depthwise_f16_x4(
                    xc,
                    self.weight,
                    self.bias,
                    output,
                    params,
                    arg_casts="int32",
                    threads=(tx, rows, batch * groups),
                    group_size=(16, 4, 2),
                )
            return output
        if self.upsample:
            params = (height, width, channels, self.out_channels, 1, 1, 0, 1)
            tx = (cols + 3) // 4
            kernels.upsample_f16_x4(
                xc,
                self.weight,
                self.bias,
                output,
                params,
                arg_casts="int32",
                threads=(tx, rows, batch * groups),
                group_size=(16, 4, 2),
            )
            return output
        if channels >= 12:
            params = (height, width, channels, self.out_channels, k, stride, pad, batch)
            tx = (batch * rows * cols + 31) // 32
            ty = (self.out_channels + 31) // 32
            kernels.conv_f16_simd32x32(
                xc,
                self.weight,
                self.bias,
                output,
                params,
                arg_casts="int32",
                threads=(tx * 128, ty),
                group_size=(128, 1),
            )
            return output
        params = (height, width, channels, self.out_channels, k, stride, pad, 0)
        tx = (cols + 3) // 4
        kernels.conv_f16_x4(
            xc,
            self.weight,
            self.bias,
            output,
            params,
            arg_casts="int32",
            threads=(tx, rows, batch * groups),
            group_size=(16, 4, 2),
        )
        return output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """按实际尺寸派发计算，空间边界由内核处理，不扩展图片或构造 im2col 临时矩阵。"""
        batch, channels, height, width = x.shape
        if channels != self.in_channels or not (
            x.dtype == self.weight.dtype == self.bias.dtype
            and x.dtype in (torch.float32, torch.float16)
        ):
            raise ValueError("PP-OCRv6 MPS convolution requires matching FP32 or FP16 input, weights and channels")
        k, stride, pad = self.kernel, self.stride, self.padding
        if self.upsample:
            # kernel = stride = 2，每个输入位置独立生成一个 2×2 区域。
            k, stride, pad = 1, 1, 0
        rows = (height + 2 * pad - k) // stride + 1
        cols = (width + 2 * pad - k) // stride + 1
        scale = 2 if self.upsample else 1
        output = x.new_empty((batch, self.out_channels, rows * scale, cols * scale))
        if batch == 0 or rows == 0 or cols == 0:
            return output
        if x.dtype == torch.float16:
            return self._forward_fp16(x, rows, cols, output)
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


def normalize_hwc_u8_to_chw_f16(u8_hwc: torch.Tensor, norm_params: torch.Tensor) -> torch.Tensor:
    """在 MPS 上将连续 HWC uint8 批输入直接归一化为 CHW FP16 张量。"""
    if u8_hwc.ndim != 4 or u8_hwc.shape[-1] != 3 or u8_hwc.dtype != torch.uint8:
        raise ValueError(f"Expected (B, H, W, 3) uint8 input, got {tuple(u8_hwc.shape)} {u8_hwc.dtype}")
    batch, height, width, _ = u8_hwc.shape
    output = torch.empty((batch, 3, height, width), device=u8_hwc.device, dtype=torch.float16)
    plane = height * width
    if batch == 0 or plane == 0:
        return output
    _kernels().normalize_hwc_u8_to_chw_f16(
        u8_hwc.contiguous(),
        norm_params,
        output,
        (batch, height, width),
        arg_casts="int32",
        threads=(plane, batch),
        group_size=(min(256, plane), 1),
    )
    return output


def can_use_mps_det_fp16(net: nn.Module, *, max_abs_value: float = 1024.0) -> bool:
    """仅在检测器已完成 BN 融合并转为 _MPSConv 且全部浮点权重/缓冲均在安全范围内时允许启用 FP16。"""
    has_mps_conv = False
    for module in net.modules():
        if isinstance(module, nn.BatchNorm2d):
            return False
        if isinstance(module, _MPSConv):
            has_mps_conv = True
    if not has_mps_conv:
        return False
    for tensor in (*net.parameters(), *net.buffers()):
        if not tensor.is_floating_point() or tensor.numel() == 0:
            continue
        if not torch.isfinite(tensor).all():
            return False
        if float(tensor.detach().abs().max().item()) > max_abs_value:
            return False
    return True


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
