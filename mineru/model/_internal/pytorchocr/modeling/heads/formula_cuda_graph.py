"""Plus-M Lite 单步与草稿验证共用的固定缓存和 CUDA Graph。每段持有自己的计算图和状态，同一回放流只复用临时内存池。"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

import torch

from .generation_cache import GrowingLayerCache

if TYPE_CHECKING:
    from .rec_ppformulanet_head import PPFormulaNet_Head

_CAPTURE_LOCK = threading.Lock()


@lru_cache(maxsize=8)
def _warmup_stream(device: torch.device) -> torch.cuda.Stream:
    """同一张卡复用旁流，避免为每次录图建立新的 cuBLAS 工作区。"""
    return torch.cuda.Stream(device=device)


class _StaticCache(GrowingLayerCache):
    """用设备端位置更新固定地址的 KV，未写入的列由掩码隔离。"""

    def append(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """单步共享列号，草稿验证按各行实际进度覆盖未采纳的候选。"""
        if self.buffers.ndim == 1:
            self[0].index_copy_(2, self.buffers, key)
            self[1].index_copy_(2, self.buffers, value)
        else:
            index = self.buffers[:, None, :, None].expand_as(key)
            self[0].scatter_(2, index, key)
            self[1].scatter_(2, index, value)
        return self[0], self[1]


class StaticDecodeSegment(ABC):
    """固定当前段的批次和缓存地址，缩批仍交给原生成循环。"""

    width = 1
    padding = 0

    def __init__(
        self,
        head: PPFormulaNet_Head,
        projected: torch.Tensor,
        tokens: torch.Tensor,
        cache: Sequence[GrowingLayerCache],
        start: int,
        end: int,
    ) -> None:
        """首段计算一次交叉注意力投影，续写时直接沿用筛选后的 KV。"""
        self.head = head
        self.projected = projected
        self.tokens = tokens
        batch = len(tokens)
        self.position = tokens.new_full((1,) if self.width == 1 else (batch, 1), start)
        self.indices = self.position if self.width == 1 else tokens.new_empty((batch, self.width))
        self.finished = tokens.new_full((len(tokens), 1), end + 1)
        self.start = start
        self.end = end
        self.layers = []
        capacity = (end if not start else head.max_seq_len) + self.padding
        self.mask = projected.new_full((1 if self.width == 1 else batch, 1, self.width, capacity), -torch.inf)
        self.mask[..., :start].zero_()
        for layer, prior in zip(head.decoder.model.decoder.layers, cache, strict=True):
            if start:
                key, value = prior.buffers
                # select_rows 的尾部由 empty 分配，即使掩码为负无穷也不能让 NaN 进入注意力。
                key[:, :, start:].zero_()
                value[:, :, start:].zero_()
                cross_k, cross_v = prior[2:]
            else:
                shape = (*prior[0].shape[:2], capacity, prior[0].shape[-1])
                key, value = projected.new_zeros(shape), projected.new_zeros(shape)
                attn = layer.encoder_attn
                cross_k = attn._shape(attn.k_proj(projected), -1, len(tokens))
                cross_v = attn._shape(attn.v_proj(projected), -1, len(tokens))
            self.layers.append(_StaticCache((key, value, cross_k, cross_v), self.indices))

    @abstractmethod
    def step(self) -> None:
        """推进一次单步生成或一轮多位置验证。"""

    def capture(self) -> torch.cuda.CUDAGraph:
        """旁流预热并捕获，回放仍使用调用流。预热的三个位置由正式回放覆盖。"""
        device = self.tokens.device
        with _CAPTURE_LOCK, torch.cuda.device(device):
            caller = torch.cuda.current_stream()
            # 只在同一调用流上按捕获顺序复用内存池，跨流仍使用独立池。
            workspace = getattr(self.head, "_cuda_graph_workspace", None)
            pool = workspace[1].pool() if workspace is not None and workspace[0] == caller else None
            side = _warmup_stream(device)
            side.wait_stream(caller)
            with torch.cuda.stream(side):
                try:
                    for _ in range(3):
                        self.step()
                    side.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin(pool=pool, capture_error_mode="thread_local")
                    try:
                        self.step()
                    finally:
                        graph.capture_end()
                    # 首张图随模型保活，避免相邻两段录图之间主机池引用归零。
                    if workspace is None:
                        self.head._cuda_graph_workspace = (caller, graph)
                finally:
                    caller.wait_stream(side)
        self.position.fill_(self.start)
        self.finished.fill_(self.end + 1)
        self.mask[..., self.start :].fill_(-torch.inf)
        return graph

    def prefix(self) -> list[GrowingLayerCache]:
        """向原有缩批逻辑仅暴露有效前缀，保留续写缓冲的所有权。"""
        return [GrowingLayerCache((k[:, :, : self.end], v[:, :, : self.end], ck, cv), (k, v)) for k, v, ck, cv in self.layers]


class CudaDecodeSegment(StaticDecodeSegment):
    """单步贪心解码只需要一个全批共享的写入位置。"""

    def step(self) -> None:
        """只捕获单步贪心推理，位置、填充和首个 EOS 全在设备端更新。"""
        decoder = self.head.decoder.model.decoder
        ids = self.tokens.index_select(1, self.position)
        pos = decoder.embed_positions.weight.index_select(0, self.position + decoder.embed_positions.offset)
        hidden = decoder.layernorm_embedding(decoder.embed_tokens(ids) * decoder.embed_scale + pos)
        self.mask.index_fill_(3, self.position, 0)
        for layer, state in zip(decoder.layers, self.layers, strict=True):
            hidden = layer(
                hidden, attention_mask=self.mask, encoder_hidden_states=self.projected, past_key_value=state, use_cache=True
            )[0]
        selected = self.head.decoder.lm_head(decoder.layer_norm(hidden)).argmax(-1)
        selected = torch.where(self.finished > self.end, selected, self.head.pad_token_id)
        self.position.add_(1)
        self.tokens.index_copy_(1, self.position, selected)
        self.finished.copy_(torch.where(selected == self.head.eos_token_id, self.position, self.finished))
