"""在 CPU 核验固定地址解码语义，并在具备 CUDA 时执行真实录图。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")


def _encoder(states: torch.Tensor) -> Any:
    """构造同时支持键与属性访问的原生编码器输出。"""
    from mineru.model._internal.pytorchocr.modeling.heads.rec_unimernet_head import BaseModelOutputWithPastAndCrossAttentions

    return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=states)


def _model(device: str) -> Any:
    """构造足够小的真实解码层，保留位置编码、跨注意力与缓存。"""
    from mineru.model._internal.pytorchocr.modeling.heads.rec_ppformulanet_head import PPFormulaNet_Head

    head = PPFormulaNet_Head(
        max_new_tokens=1024,
        decoder_layers=1,
        encoder_hidden_size=32,
        decoder_hidden_size=32,
        decoder_ffn_dim=64,
        vocab_size=64,
    )
    head.set_fast_attention()
    return head.to(device).eval()


@torch.inference_mode()
def test_static_cache_preserves_prefix_and_masks_future() -> None:
    """逐步对照原有增量实现，缩批时核对 KV 与首个 EOS 后的填充。"""
    from mineru.model._internal.pytorchocr.modeling.heads.formula_cuda_graph import CudaDecodeSegment
    from mineru.model._internal.pytorchocr.modeling.heads.generation_cache import GrowingLayerCache

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        head = _model("cpu")
        states = torch.randn(3, 5, 32)
    tokens = torch.ones((3, 1025), dtype=torch.long)
    tokens[:, 0] = 0
    empty = states.new_empty((3, 16, 0, 2))
    cache = [GrowingLayerCache((empty,) * 4)]
    first = CudaDecodeSegment(head, states, tokens, cache, 0, 4)
    expected = tokens.clone()
    _, ref, _ = head._decode_segment(_encoder(states), states, expected, cache, 0, 4, True)
    for _ in range(4):
        first.step()
    assert torch.equal(tokens, expected)
    ordered = torch.tensor([2, 0])
    next_cache = first.prefix()[0].select_rows(ordered, capacity=1024)
    for actual, source in zip(next_cache, ref[0], strict=True):
        torch.testing.assert_close(actual, source.index_select(0, ordered))
    for tensor in next_cache.buffers:
        tensor[:, :, 4:].fill_(float("nan"))
    tail_tokens = tokens[ordered]
    tail = CudaDecodeSegment(head, states[ordered], tail_tokens, [next_cache], 4, 8)
    assert tail.mask[..., :4].eq(0).all()
    assert tail.mask[..., 4:].isneginf().all()
    tail.finished[0] = 4
    tail.step()
    assert tail_tokens[0, 5] == head.pad_token_id
    assert tail.finished[0] == 4
    assert all(torch.isfinite(t).all() for t in next_cache.buffers)
    assert tail.position.item() == 5


def test_concurrent_windows_exclude_graph_capture() -> None:
    """第二个窗口活跃时保留普通生成，退出后允许重新捕获。"""
    import threading

    from mineru.model.runtime import execution

    state = SimpleNamespace(lock=threading.Condition(), active=[object(), object()])
    token = execution._basic_slot.set(state)
    try:
        with execution.cuda_graph_capture_slot() as allowed:
            assert not allowed
        state.active.pop()
        with execution.cuda_graph_capture_slot() as allowed:
            assert allowed
    finally:
        execution._basic_slot.reset(token)
    with execution.cuda_graph_capture_slot() as allowed:
        assert allowed


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.cuda, reason="需要 NVIDIA CUDA")
@torch.inference_mode()
def test_cuda_graph_real_capture_and_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """连续录制不同批量的图，核对提前结束结果和首图内存池的复用。"""
    from mineru.model._internal.pytorchocr.modeling.heads.formula_cuda_graph import CudaDecodeSegment

    if torch.cuda.get_allocator_backend() != "native":
        pytest.skip("需要原生缓存分配器")
    pools = []
    capture = CudaDecodeSegment.capture

    def record_pool(segment: CudaDecodeSegment) -> torch.cuda.CUDAGraph:
        """只记录实际池编号，避免测试持有图对象而掩盖引用归零的问题。"""
        graph = capture(segment)
        pools.append(graph.pool())
        return graph

    monkeypatch.setattr(CudaDecodeSegment, "capture", record_pool)
    head = _model("cuda").half()
    # 固定为首步 EOS，覆盖预热阶段已完成的行在回放前重置。
    head.decoder.lm_head = torch.nn.Linear(32, 64, device="cuda", dtype=torch.float16)
    head.decoder.lm_head.weight.zero_()
    head.decoder.lm_head.bias.zero_()
    head.decoder.lm_head.bias[2] = 1
    for batch in (3, 1, 3):
        inputs = _encoder(torch.randn(batch, 5, 32, device="cuda", dtype=torch.float16))
        head.use_cuda_graph = False
        ref = head.generate_export(inputs, {})
        head.use_cuda_graph = True
        output = head.generate_export(inputs, {})
        assert torch.equal(ref, output)
        assert output.tolist() == [[0, 2]] * batch
    assert pools == [head._cuda_graph_workspace[1].pool()] * 3
