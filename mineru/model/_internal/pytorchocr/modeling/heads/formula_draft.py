# Copyright (c) Opendatalab. All rights reserved.
"""Plus-M Lite 四步草稿解码。草稿只提供候选，提交结果由主模型在完整紧凑词表上决定。"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
from torch import nn

from .formula_cuda_graph import StaticDecodeSegment
from .generation_cache import GrowingLayerCache

if TYPE_CHECKING:
    from .rec_ppformulanet_head import PPFormulaNet_Head

_PROPOSALS = 4
_Packed = tuple[torch.Tensor, torch.Tensor]


def draft_mode(device_type: str) -> Literal["fast", "aligned"]:
    """按实际 Torch 设备选择验证方式，录图能力不影响数值策略。"""
    return "fast" if device_type in {"mps", "cpu"} else "aligned"


class FormulaDraft(nn.Module):
    """第四轮草稿头，使用主模型最后一个确认位置的隐藏状态和选中词条。"""

    def __init__(self, path: Path) -> None:
        """随主模型迁移浮点参数，索引表始终使用整数。"""
        from safetensors.torch import load_file

        super().__init__()
        with torch.device("meta"):
            self.draft_token = nn.Embedding(513, 64)
            self.draft_net = nn.Sequential(nn.Linear(576, 384), nn.GELU(approximate="tanh"), nn.Linear(384, 512 * _PROPOSALS))
            self.register_buffer("mapping", torch.empty(25600, dtype=torch.long))
            self.register_buffer("rev", torch.empty(512, dtype=torch.long))
        weights = load_file(path)
        weights["mapping"] = weights["mapping"].long()
        weights["rev"] = weights["rev"].long()
        self.load_state_dict(weights, assign=True)

    @property
    def mode(self) -> Literal["fast", "aligned"]:
        """跟随权重所在设备，包含带卡号的 CUDA 和其他加速卡。"""
        return draft_mode(self.mapping.device.type)

    def forward(self, hidden: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        """将四组 512 个候选中的最优项映射回 25,600 词表。"""
        embedding = self.draft_token(self.mapping[token[:, 0]])
        scores = self.draft_net(torch.cat((hidden, embedding), dim=1))
        return self.rev[scores.view(len(token), _PROPOSALS, -1).argmax(-1)]


def _grouped(proj: nn.Linear, x: torch.Tensor, size: int) -> torch.Tensor:
    """只对行分组，保留单步投影的输入维度和并列分数的选择顺序。"""
    flat = x.flatten(0, 1)
    count = (len(flat) + size - 1) // size
    if count == 1:
        return proj(x)
    out = x.new_empty((len(flat), proj.out_features))
    for src, dst in zip(flat.chunk(count), out.chunk(count), strict=True):
        if proj.bias is None:
            torch.mm(src, proj.weight.T, out=dst)
        else:
            torch.addmm(proj.bias, src, proj.weight.T, out=dst)
    return out.view(*x.shape[:2], -1)


def _pack_qkv(attn: nn.Module) -> _Packed:
    """合并自注意力的只读投影，避免在每一轮验证时重新拼接。"""
    ops = (attn.q_proj, attn.k_proj, attn.v_proj)
    return torch.cat([op.weight for op in ops]), torch.cat([op.bias for op in ops])


def _attention(
    attn: nn.Module, x: torch.Tensor, cache: GrowingLayerCache, mask: torch.Tensor | None, packed: _Packed | None
) -> torch.Tensor:
    """单行保留逐位置向量投影，大批合并自注意力 QKV，交叉注意力复用原投影。"""
    batch = len(x)
    if packed is not None:
        q, k, v = F.linear(x, *packed).chunk(3, dim=-1)
        k, v = cache.append(attn._shape(k, -1, batch), attn._shape(v, -1, batch))
    else:
        q = _grouped(attn.q_proj, x, 1)
        if mask is None:
            k, v = cache[-2:]
        else:
            k = attn._shape(_grouped(attn.k_proj, x, 1), -1, batch)
            v = attn._shape(_grouped(attn.v_proj, x, 1), -1, batch)
            k, v = cache.append(k, v)
    q = attn._shape(q * attn.scaling, -1, batch)
    result = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0).transpose(1, 2).reshape_as(x)
    return _grouped(attn.out_proj, result, 1) if batch == 1 else attn.out_proj(result)


def _aligned_layer(
    layer: nn.Module,
    x: torch.Tensor,
    cache: GrowingLayerCache,
    mask: torch.Tensor,
    projected: torch.Tensor,
    packed: _Packed | None,
) -> torch.Tensor:
    """按原始批量限制敏感投影的行数，避免五位置并行跨过单步的小矩阵计算区间。"""
    batch = len(x)
    h = layer.self_attn_layer_norm(x)
    if batch == 1 or packed is not None:
        x = x + _attention(layer.self_attn, h, cache, mask, packed)
    else:
        x = x + layer.self_attn(h, attention_mask=mask, past_key_value=cache)[0]
    h = layer.encoder_attn_layer_norm(x)
    if batch == 1:
        x = x + _attention(layer.encoder_attn, h, cache, None, None)
    else:
        x = x + layer.encoder_attn(h, key_value_states=projected, past_key_value=cache[-2:])[0]
    h = layer.final_layer_norm(x)
    if batch > 16:
        return x + layer.fc2(layer.activation_fn(layer.fc1(h)))
    h = layer.activation_fn(_grouped(layer.fc1, h, 1 if batch == 1 else 16))
    return x + _grouped(layer.fc2, h, batch if batch < 3 else 16)


class DraftDecodeSegment(StaticDecodeSegment):
    """每行独立确认候选，段末由原有生成循环选择续写行。"""

    width = 1 + _PROPOSALS
    # 到达检查点的行仍随其他行执行，保留一块按八列对齐的无效写入空间。
    padding = 8

    def __init__(
        self,
        head: PPFormulaNet_Head,
        projected: torch.Tensor,
        tokens: torch.Tensor,
        cache: Sequence[GrowingLayerCache],
        start: int,
        end: int,
        sequence: torch.Tensor,
    ) -> None:
        """仅持有当前子批的可写状态，跨段保留最后一个已确认词条及其四个候选。"""
        super().__init__(head, projected, tokens, cache, start, end)
        self.sequence = sequence
        self.steps = torch.arange(self.width, device=tokens.device)[None, :]
        self.columns = torch.arange(self.mask.shape[-1], device=tokens.device)
        self.limit = tokens.new_full((1,), end)
        self.aligned = head.draft.mode == "aligned"
        self.packed = None
        if self.aligned and len(tokens) * self.width > 16:
            self.packed = [_pack_qkv(layer.self_attn) for layer in head.decoder.model.decoder.layers]

    def capture(self) -> torch.cuda.CUDAGraph:
        """录图预热会推进多行各自的草稿，正式回放前恢复当前段的初始输入。"""
        initial = self.sequence.clone()
        graph = super().capture()
        self.sequence.copy_(initial)
        self.tokens[:, self.start + 1 :].fill_(self.head.pad_token_id)
        return graph

    def _verify(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """快速版直接复用主模型层，对齐版只对需要控制矩阵形状的批次分组。"""
        decoder = self.head.decoder.model.decoder
        for i, (layer, cache) in enumerate(zip(decoder.layers, self.layers, strict=True)):
            if self.aligned and (len(x) < 3 or self.packed is not None):
                packed = self.packed[i] if self.packed is not None else None
                x = _aligned_layer(layer, x, cache, self.mask, self.projected, packed)
            else:
                x = layer(
                    x, attention_mask=self.mask, encoder_hidden_states=self.projected, past_key_value=cache, use_cache=True
                )[0]
        x = decoder.layer_norm(x)
        proj = self.head.decoder.lm_head
        scores = _grouped(proj, x, 1) if self.aligned and len(x) == 1 else proj(x)
        return x, scores.argmax(-1)

    def step(self) -> None:
        """只提交连续匹配的前缀和主模型给出的首个纠正值，不能跨越 EOS 或检查点。"""
        d = self.head.decoder.model.decoder
        self.indices.copy_(self.position + self.steps)
        pos = d.embed_positions.weight[self.indices.clamp_max(self.head.max_seq_len - 1) + d.embed_positions.offset]
        x = d.layernorm_embedding(d.embed_tokens(self.sequence) * d.embed_scale + pos)
        self.mask.zero_().masked_fill_(self.columns > self.indices[:, None, :, None], -torch.inf)
        hidden, ids = self._verify(x)
        match = (ids[:, :-1] == self.sequence[:, 1:]) & (ids[:, :-1] != self.head.eos_token_id) & (self.position > 0)
        count = 1 + match.long().cumprod(1).sum(1, keepdim=True)
        count = torch.where(self.finished > self.end, torch.minimum(count, self.limit - self.position), 0)
        last = (count - 1).clamp_min(0)
        accepted = ids.gather(1, last)
        self.tokens.scatter_(1, self.indices + 1, torch.where(self.steps < count, ids, self.head.pad_token_id))
        self.position.add_(count)
        eos = (accepted == self.head.eos_token_id) & (count > 0)
        self.finished.copy_(torch.where(eos, self.position, self.finished))
        final = hidden.gather(1, last[:, :, None].expand(-1, 1, hidden.shape[-1])).squeeze(1)
        guesses = self.head.draft(final, accepted)
        self.sequence.copy_(torch.where(count > 0, torch.cat((accepted, guesses), dim=1), self.sequence))

    def advance(self, checkpoint: int, graph: torch.cuda.CUDAGraph | None) -> None:
        """每轮至少前进一位，CPU 每轮检查，其他设备每八轮同步检查各行进度。"""
        self.limit.fill_(checkpoint)
        run = graph.replay if graph is not None else self.step
        interval = 1 if self.tokens.device.type == "cpu" else 8
        for _ in range(0, checkpoint - self.start, interval):
            for _ in range(interval):
                run()
            if ((self.position >= checkpoint) | (self.finished <= self.end)).all().item():
                return
        raise RuntimeError("Plus-M Lite draft verification did not reach its checkpoint")
