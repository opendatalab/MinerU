# Copyright (c) Opendatalab. All rights reserved.
"""PP-HGNetV2 公式编码器的推理态融合与零通道物理裁剪。"""

from __future__ import annotations

import torch
from torch import nn

from .rec_pphgnetv2 import ConvBNAct, HGV2_Block, LightConvBNAct, PPHGNetV2_B6_Formula, StemBlock

__all__ = ["optimize_pphgnetv2_formula_eval", "run_mps_bucketed"]


def run_mps_bucketed(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """在 MPS 上固定使用 {16, 32} 编码批宽，避免为各论文偶发尾批重复编译 174 层 MPSGraph。"""
    batch = x.shape[0]
    if batch == 0 or batch == 16 or batch == 32:
        return module(x)
    if batch < 32:
        target = 16 if batch <= 16 else 32
        padded = x.new_zeros((target, *x.shape[1:]))
        padded[:batch].copy_(x)
        return module(padded)[:batch]
    parts = [module(x[start : start + 32]) for start in range(0, (batch // 32) * 32, 32)]
    rem = batch % 32
    if rem:
        parts.append(run_mps_bucketed(module, x[batch - rem :]))
    return torch.cat(parts, dim=0)


def _fuse_conv_bn_fp32(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d | None:
    """在 FP32 中精确融合推理态 Conv2d 与 BatchNorm2d，异常数值时回退原层。"""
    conv_f32 = nn.Conv2d(
        in_channels=conv.in_channels,
        out_channels=conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=conv.groups,
        bias=conv.bias is not None,
        padding_mode=conv.padding_mode,
    )
    conv_f32.weight.data.copy_(conv.weight.detach().float())
    if conv.bias is not None and conv_f32.bias is not None:
        conv_f32.bias.data.copy_(conv.bias.detach().float())
    conv_f32.eval()

    bn_f32 = nn.BatchNorm2d(bn.num_features, eps=bn.eps, momentum=bn.momentum, affine=bn.affine)
    if bn.affine:
        bn_f32.weight.data.copy_(bn.weight.detach().float())
        bn_f32.bias.data.copy_(bn.bias.detach().float())
    assert bn.running_mean is not None and bn.running_var is not None
    assert bn_f32.running_mean is not None and bn_f32.running_var is not None
    bn_f32.running_mean.copy_(bn.running_mean.detach().float())
    bn_f32.running_var.copy_(bn.running_var.detach().float())
    bn_f32.eval()

    with torch.no_grad():
        fused = nn.utils.fuse_conv_bn_eval(conv_f32, bn_f32)
        if not (torch.isfinite(fused.weight).all() and (fused.bias is None or torch.isfinite(fused.bias).all())):
            return None
        if float(fused.weight.abs().max()) >= 32768.0 or (
            fused.bias is not None and float(fused.bias.abs().max()) >= 32768.0
        ):
            return None
    return fused.eval()


def _shrink_conv(
    conv: nn.Conv2d,
    in_idx: torch.Tensor | None = None,
    out_idx: torch.Tensor | None = None,
) -> nn.Conv2d:
    """按有效输入与输出通道索引构建物理收缩后的标准或逐通道 Conv2d。"""
    weight = conv.weight.detach()
    bias = conv.bias.detach() if conv.bias is not None else None
    is_depthwise = conv.groups == conv.in_channels == conv.out_channels and conv.groups > 1

    if is_depthwise:
        idx = out_idx if out_idx is not None else in_idx
        if idx is not None:
            weight = weight.index_select(0, idx)
            if bias is not None:
                bias = bias.index_select(0, idx)
        channels = weight.shape[0]
        groups = channels
        in_channels = channels
        out_channels = channels
    else:
        if conv.groups != 1:
            raise ValueError(f"Unsupported grouped conv pruning with groups={conv.groups}")
        if in_idx is not None:
            weight = weight.index_select(1, in_idx)
        if out_idx is not None:
            weight = weight.index_select(0, out_idx)
            if bias is not None:
                bias = bias.index_select(0, out_idx)
        out_channels, in_channels = weight.shape[0], weight.shape[1]
        groups = 1

    shrunk = nn.Conv2d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        dilation=conv.dilation,
        groups=groups,
        bias=bias is not None,
        padding_mode=conv.padding_mode,
        device=weight.device,
        dtype=weight.dtype,
    )
    with torch.no_grad():
        shrunk.weight.copy_(weight.contiguous())
        if bias is not None and shrunk.bias is not None:
            shrunk.bias.copy_(bias.contiguous())
    return shrunk.eval()


def _active_relu_indices(conv: nn.Conv2d) -> torch.Tensor:
    """返回经过 ReLU 后不恒为零的输出通道索引；全死时保留原通道避免空卷积。"""
    w_zero = conv.weight.detach().abs().amax(dim=(1, 2, 3)) == 0
    if conv.bias is not None:
        dead = w_zero & (conv.bias.detach() <= 0)
    else:
        dead = w_zero
    live = (~dead).nonzero(as_tuple=False).flatten()
    if live.numel() == 0:
        return torch.arange(conv.out_channels, device=conv.weight.device, dtype=torch.long)
    return live


def _can_fuse_conv_bn_act(layer: ConvBNAct) -> bool:
    """仅融合标准或逐通道、无 LAB 仿射的推理态 ConvBNAct。"""
    return (
        isinstance(layer, ConvBNAct)
        and isinstance(layer.conv, nn.Conv2d)
        and isinstance(layer.bn, nn.BatchNorm2d)
        and not layer.use_lab
        and (layer.conv.groups == 1 or layer.conv.groups == layer.conv.in_channels == layer.conv.out_channels)
    )


def _optimize_stem(stem: StemBlock) -> None:
    """融合 StemBlock 的五层 Conv-BN，并沿活跃通道收缩内部宽度，保持出口通道数不变。"""
    names = ("stem1", "stem2a", "stem2b", "stem3", "stem4")
    layers = [getattr(stem, name) for name in names]
    if not all(_can_fuse_conv_bn_act(layer) for layer in layers):
        return
    # 先验证全部五层均可安全融合，避免中途失败留下半裁剪状态。
    fused_all = [_fuse_conv_bn_fp32(layer.conv, layer.bn) for layer in layers]
    if any(fused is None for fused in fused_all):
        return
    f1, f2a, f2b, f3, f4 = (fused for fused in fused_all if fused is not None)

    def _apply(
        layer: ConvBNAct,
        fused: nn.Conv2d,
        in_idx: torch.Tensor | None = None,
        *,
        prune_out: bool = False,
    ) -> torch.Tensor:
        out_idx: torch.Tensor | None = None
        if prune_out and layer.use_act and isinstance(layer.act, nn.ReLU):
            candidate = _active_relu_indices(fused)
            if candidate.numel() < fused.out_channels:
                out_idx = candidate
        if in_idx is not None or out_idx is not None:
            fused = _shrink_conv(fused, in_idx=in_idx, out_idx=out_idx)
        layer.conv = fused
        layer.bn = nn.Identity()
        if out_idx is not None:
            return out_idx
        return torch.arange(fused.out_channels, device=fused.weight.device, dtype=torch.long)

    orig_stem1_out = f1.out_channels
    live1 = _apply(stem.stem1, f1, prune_out=True)
    in1 = live1 if live1.numel() < orig_stem1_out else None

    orig_2a_out = f2a.out_channels
    live2a = _apply(stem.stem2a, f2a, in_idx=in1, prune_out=True)
    in2a = live2a if live2a.numel() < orig_2a_out else None

    orig_2b_out = f2b.out_channels
    live2b = _apply(stem.stem2b, f2b, in_idx=in2a, prune_out=True)

    cat_idx = torch.cat((live1, live2b + orig_stem1_out))
    in3 = cat_idx if cat_idx.numel() < (orig_stem1_out + orig_2b_out) else None
    orig_3_out = f3.out_channels
    live3 = _apply(stem.stem3, f3, in_idx=in3, prune_out=True)
    in4 = live3 if live3.numel() < orig_3_out else None
    _apply(stem.stem4, f4, in_idx=in4, prune_out=False)


def _optimize_hgv2_block(
    block: HGV2_Block,
    in_idx: torch.Tensor | None = None,
    out_idx: torch.Tensor | None = None,
) -> bool:
    """融合 HGV2_Block 内部全部 Conv-BN 并收缩零输出通道，保持外部通道契约一致。"""
    if not (_can_fuse_conv_bn_act(block.aggregation_squeeze_conv) and _can_fuse_conv_bn_act(block.aggregation_excitation_conv)):
        return False
    for layer in block.layers:
        if isinstance(layer, LightConvBNAct):
            if not (_can_fuse_conv_bn_act(layer.conv1) and _can_fuse_conv_bn_act(layer.conv2)):
                return False
        elif not _can_fuse_conv_bn_act(layer):
            return False

    # 先验证全部层均可安全融合，避免中途失败导致通道维度不一致。
    fused_layers: list[tuple[nn.Conv2d, ...]] = []
    for layer in block.layers:
        if isinstance(layer, LightConvBNAct):
            f1 = _fuse_conv_bn_fp32(layer.conv1.conv, layer.conv1.bn)
            f2 = _fuse_conv_bn_fp32(layer.conv2.conv, layer.conv2.bn)
            if f1 is None or f2 is None:
                return False
            fused_layers.append((f1, f2))
        else:
            f = _fuse_conv_bn_fp32(layer.conv, layer.bn)
            if f is None:
                return False
            fused_layers.append((f,))
    fused_sq = _fuse_conv_bn_fp32(block.aggregation_squeeze_conv.conv, block.aggregation_squeeze_conv.bn)
    fused_ex = _fuse_conv_bn_fp32(block.aggregation_excitation_conv.conv, block.aggregation_excitation_conv.bn)
    if fused_sq is None or fused_ex is None:
        return False

    first_conv = fused_layers[0][0]
    block_in_ch = first_conv.in_channels
    device = first_conv.weight.device
    first_in = in_idx if in_idx is not None else torch.arange(block_in_ch, device=device, dtype=torch.long)
    cat_parts: list[torch.Tensor] = [first_in]
    offset = block_in_ch
    prev_idx: torch.Tensor | None = in_idx

    for layer, fused_tuple in zip(block.layers, fused_layers, strict=True):
        if isinstance(layer, LightConvBNAct):
            f1, f2 = fused_tuple
            orig_out = f2.out_channels
            live = _active_relu_indices(f2) if layer.conv2.use_act and isinstance(layer.conv2.act, nn.ReLU) else None
            layer_out = live if (live is not None and live.numel() < orig_out) else None
            layer.conv1.conv = (
                _shrink_conv(f1, in_idx=prev_idx, out_idx=layer_out) if (prev_idx is not None or layer_out is not None) else f1
            )
            layer.conv1.bn = nn.Identity()
            layer.conv2.conv = _shrink_conv(f2, out_idx=layer_out) if layer_out is not None else f2
            layer.conv2.bn = nn.Identity()
        else:
            (f,) = fused_tuple
            orig_out = f.out_channels
            live = _active_relu_indices(f) if layer.use_act and isinstance(layer.act, nn.ReLU) else None
            layer_out = live if (live is not None and live.numel() < orig_out) else None
            layer.conv = (
                _shrink_conv(f, in_idx=prev_idx, out_idx=layer_out) if (prev_idx is not None or layer_out is not None) else f
            )
            layer.bn = nn.Identity()
        active = layer_out if layer_out is not None else torch.arange(orig_out, device=device, dtype=torch.long)
        cat_parts.append(active + offset)
        offset += orig_out
        prev_idx = layer_out

    cat_idx = torch.cat(cat_parts)
    in_sq = cat_idx if cat_idx.numel() < fused_sq.in_channels else None
    sq_live = (
        _active_relu_indices(fused_sq)
        if block.aggregation_squeeze_conv.use_act and isinstance(block.aggregation_squeeze_conv.act, nn.ReLU)
        else None
    )
    sq_out = sq_live if (sq_live is not None and sq_live.numel() < fused_sq.out_channels) else None
    block.aggregation_squeeze_conv.conv = (
        _shrink_conv(fused_sq, in_idx=in_sq, out_idx=sq_out) if (in_sq is not None or sq_out is not None) else fused_sq
    )
    block.aggregation_squeeze_conv.bn = nn.Identity()

    block.aggregation_excitation_conv.conv = (
        _shrink_conv(fused_ex, in_idx=sq_out, out_idx=out_idx) if (sq_out is not None or out_idx is not None) else fused_ex
    )
    block.aggregation_excitation_conv.bn = nn.Identity()
    return True


def _block_is_fusable(block: nn.Module) -> bool:
    """检查 HGV2_Block 内所有 Conv-BN 层均可安全在 FP32 融合。"""
    if not isinstance(block, HGV2_Block):
        return False
    if not (
        _can_fuse_conv_bn_act(block.aggregation_squeeze_conv)
        and _can_fuse_conv_bn_act(block.aggregation_excitation_conv)
    ):
        return False
    for layer in block.layers:
        if isinstance(layer, LightConvBNAct):
            if not (_can_fuse_conv_bn_act(layer.conv1) and _can_fuse_conv_bn_act(layer.conv2)):
                return False
            if (
                _fuse_conv_bn_fp32(layer.conv1.conv, layer.conv1.bn) is None
                or _fuse_conv_bn_fp32(layer.conv2.conv, layer.conv2.bn) is None
            ):
                return False
        else:
            if not _can_fuse_conv_bn_act(layer) or _fuse_conv_bn_fp32(layer.conv, layer.bn) is None:
                return False
    return (
        _fuse_conv_bn_fp32(block.aggregation_squeeze_conv.conv, block.aggregation_squeeze_conv.bn) is not None
        and _fuse_conv_bn_fp32(block.aggregation_excitation_conv.conv, block.aggregation_excitation_conv.bn) is not None
    )


def _stage_active_out_indices(stage: nn.Module, next_stage: nn.Module | None) -> torch.Tensor | None:
    """仅当阶段内全部块及下阶段入口均可安全融合，且下采样死通道偏置严格为零时，收缩阶段并集宽度。"""
    union: torch.Tensor | None = None
    for block in stage.blocks:
        if not _block_is_fusable(block):
            return None
        ex = block.aggregation_excitation_conv
        if not (ex.use_act and isinstance(ex.act, nn.ReLU)):
            return None
        fused = _fuse_conv_bn_fp32(ex.conv, ex.bn)
        if fused is None:
            return None
        live = _active_relu_indices(fused)
        mask = torch.zeros(fused.out_channels, dtype=torch.bool, device=fused.weight.device)
        mask[live] = True
        union = mask if union is None else (union | mask)
    if union is None or bool(union.all()):
        return None
    if next_stage is not None:
        # 下阶段首个块必须能同步收缩输入通道，否则保持本阶段出口满宽。
        if not getattr(next_stage, "blocks", None) or not _block_is_fusable(next_stage.blocks[0]):
            return None
        # 下一阶段若有无 ReLU 的 depthwise downsample，只有其偏置也为零的通道才可跳过。
        if getattr(next_stage, "is_downsample", False) and hasattr(next_stage, "downsample"):
            ds = next_stage.downsample
            if not _can_fuse_conv_bn_act(ds):
                return None
            fused_ds = _fuse_conv_bn_fp32(ds.conv, ds.bn)
            if fused_ds is None:
                return None
            if fused_ds.bias is not None:
                union = union | (fused_ds.bias.detach() != 0)
            if bool(union.all()):
                return None
    indices = union.nonzero(as_tuple=False).flatten()
    return indices if indices.numel() > 0 else None


def optimize_pphgnetv2_formula_eval(backbone: nn.Module) -> None:
    """对推理态 PPHGNetV2_B6_Formula 执行死层清理、Conv-BN 融合和精确零通道物理裁剪。"""
    if not isinstance(backbone, PPHGNetV2_B6_Formula):
        return
    backbone.eval()
    net = backbone.pphgnet_b6
    if not net.det and not net.text_rec:
        if hasattr(net, "last_conv"):
            net.last_conv = None
        if hasattr(net, "fc"):
            net.fc = None
        net.use_last_conv = False

    _optimize_stem(net.stem)
    prev_stage_idx: torch.Tensor | None = None
    last_stage_index = len(net.stages) - 1
    for stage_idx, stage in enumerate(net.stages):
        next_stage = net.stages[stage_idx + 1] if stage_idx < last_stage_index else None
        # 末阶段保持完整 2048 出口宽度，确保编码器对外输出张量形状与未裁剪版本完全一致。
        stage_out_idx = None if stage_idx == last_stage_index else _stage_active_out_indices(stage, next_stage)
        if getattr(stage, "is_downsample", False) and hasattr(stage, "downsample"):
            ds = stage.downsample
            if _can_fuse_conv_bn_act(ds):
                fused_ds = _fuse_conv_bn_fp32(ds.conv, ds.bn)
                if fused_ds is not None:
                    ds.conv = _shrink_conv(fused_ds, out_idx=prev_stage_idx) if prev_stage_idx is not None else fused_ds
                    ds.bn = nn.Identity()
                else:
                    prev_stage_idx = None
            else:
                prev_stage_idx = None
        block_in_idx = prev_stage_idx
        for block in stage.blocks:
            if isinstance(block, HGV2_Block):
                _optimize_hgv2_block(block, in_idx=block_in_idx, out_idx=stage_out_idx)
                block_in_idx = stage_out_idx
        prev_stage_idx = stage_out_idx
