"""用可控 token 序列验证 Torch 公式解码的真实分组、缓存和回填协议。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")


def _decode(plan: torch.Tensor, *, parallel: bool = False) -> tuple[torch.Tensor, list, list]:
    """仅替换每轮的 logits 计算，保留模型配置、生成循环和真实 KV 缓存。"""
    from mineru.model._internal.pytorchocr.modeling.heads.rec_ppformulanet_head import PPFormulaNet_Head

    calls = []
    capacities = []
    step = 3 if parallel else 1

    class PlannedHead(PPFormulaNet_Head):
        """按视觉特征中的行号指定 token，并在每次续写时核对历史上下文。"""

        def generate_single_iter(
            self,
            decoder_input_ids: torch.Tensor,
            projected_encoder_hidden_states: torch.Tensor,
            past_key_values: tuple,
            **kwargs: Any,
        ) -> SimpleNamespace:
            """校验跨段传入的最后一个 token、self KV 和 cross KV 对应同一行。"""
            layer = past_key_values[0]
            pos = layer[0].shape[2]
            rows = projected_encoder_hidden_states[:, 0, 0].long()
            if pos % 512 == 0:
                calls.append((pos, rows.tolist()))
                if pos:
                    assert torch.equal(decoder_input_ids, plan[rows, pos - step : pos])
                    assert torch.equal(layer[0][:, 0, 0, 0], rows)
                    assert torch.equal(layer[1][:, 0, -1, 0], rows + pos)
                    assert torch.equal(layer[2][:, 0, 0, 0], rows + 100)
                    assert torch.equal(layer[3][:, 0, 0, 0], rows + 200)
                    capacities.append(layer.buffers[0].shape[2])
            key = rows.float().view(-1, 1, 1, 1).expand(-1, 16, step, 1)
            if parallel:
                cache = (torch.cat([layer[0], key], dim=2),) + layer[1:]
            else:
                cross = layer[2:] if pos else (key + 100, key + 200)
                cache = layer.append(key, key + pos + 1) + cross
            logits = torch.nn.functional.one_hot(plan[rows, pos : pos + step], num_classes=48).float()
            return SimpleNamespace(logits=logits, past_key_values=(cache,))

    # 只需要配置和生成方法，避免在 CPU 上初始化大模型权重。
    with torch.device("meta"):
        head = PlannedHead(
            max_new_tokens=plan.shape[1],
            decoder_layers=1,
            encoder_hidden_size=16,
            decoder_hidden_size=16,
            decoder_ffn_dim=32,
            use_parallel=parallel,
            parallel_step=step,
        )
    head.to_empty(device="cpu")
    head.use_growing_cache = not parallel
    states = torch.arange(len(plan)).float().reshape(-1, 1, 1).expand(-1, 1, 16)
    output = head.generate_export({"last_hidden_state": states}, {})
    return output, calls, capacities


def _plan(count: int, length: int = 2560) -> torch.Tensor:
    """每行使用不同的 37 步周期，区分回填行号并避开短周期检测。"""
    return 3 + (torch.arange(count)[:, None] + torch.arange(length)) % 37


def test_staged_decode_preserves_history_and_order() -> None:
    """混合自然结束、跨段边界、强制结束和两个子批，最长行位于第一个子批。"""
    ends = [1, 2560, 512, 513, 1024, 1025, 1536, 1537, 2048, 2049, 2559] + [600] * 9 + [777]
    plan = _plan(len(ends))
    expected = torch.ones((len(ends), 2561), dtype=torch.long)
    expected[:, 0] = 0
    for row, end in enumerate(ends):
        if end < 2560:
            plan[row, end - 1] = 2
        expected[row, 1:end] = plan[row, : end - 1]
        expected[row, end] = 2
    output, calls, capacities = _decode(plan)
    assert torch.equal(output, expected)
    assert calls == [
        (0, list(range(21))),
        (512, [1, *range(3, 18)]),
        (1024, [1, 5, 6, 7, 8, 9, 10]),
        (1536, [1, 7, 8, 9, 10]),
        (2048, [1, 9, 10]),
        (512, [18, 19, 20]),
    ]
    assert capacities == [2560] * 5


def test_staged_decode_stops_only_exact_repetitions() -> None:
    """终止持续重复的单行，保留有细微差异的推导、自然 EOS 和不同相位的循环。"""
    plan = _plan(4)
    plan[0] = 3 + torch.arange(2560) % 6
    plan[1, 512:] = 5
    plan[2, 256:512] = plan[0, 256:512]
    plan[2, 465] = 44
    plan[2, 812] = 2
    plan[3, 511] = 2
    output, calls, _ = _decode(plan)
    assert output.shape == (4, 814)
    assert calls == [(0, [0, 1, 2, 3]), (512, [1, 2])]
    for i, end in enumerate([512, 768, 813, 512]):
        assert torch.equal(output[i, 1:end], plan[i, : end - 1])
        assert output[i, end] == 2
        assert (output[i, end + 1 :] == 1).all()


def test_staged_decode_uses_configured_limit_for_partial_segment() -> None:
    """末段不足 512 步时仍以配置为准，单行续写无需重复移动缓存。"""
    plan = _plan(1, 1547)
    output, calls, capacities = _decode(plan)
    assert [pos for pos, _ in calls] == [0, 512, 1024, 1536]
    assert capacities == [1547] * 3
    assert torch.equal(output[0, 1:-1], plan[0, :-1])
    assert output[0, -1] == 2


def test_tail_cache_owns_prefix_and_reuses_storage() -> None:
    """多个子批共用原始前缀，缩批不得覆盖其他子批，子批内部复用 K/V 容量。"""
    from mineru.model._internal.pytorchocr.modeling.heads.generation_cache import GrowingLayerCache

    with torch.inference_mode():
        key = torch.arange(12).view(3, 1, 4, 1)
        layer = GrowingLayerCache((key, key + 10, key + 20, key + 30))
        tail = layer.select_rows(torch.tensor([0, 2]), capacity=10)
        keep = tail.select_rows(torch.tensor([1]))
        for before, after in zip(tail.buffers, keep.buffers, strict=True):
            assert before.data_ptr() == after.data_ptr()
        for i, state in enumerate(keep):
            assert torch.equal(state, key[2:] + 10 * i)
        assert torch.equal(layer[0], torch.arange(12).view(3, 1, 4, 1))


@pytest.mark.parametrize("end", [1, 511, 512, 513, 1024, 1536, 2048])
def test_staged_decode_trims_at_last_eos(end: int) -> None:
    """整批恰好在段末完成时不再续写，长度以真实 EOS 为准。"""
    plan = _plan(1)
    plan[0, end - 1] = 2
    output, calls, _ = _decode(plan)
    assert output.shape == (1, end + 1)
    assert torch.equal(output[0, 1:], plan[0, :end])
    assert [pos for pos, _ in calls] == list(range(0, end, 512))


def test_parallel_formula_keeps_group_eos() -> None:
    """Plus-S 仍按原有并行组生成，保持首组、PAD 和不同位置的 EOS。"""
    plan = _plan(2, 1024)
    plan[0, 0:3] = 2
    plan[1, 516:519] = 2
    output, calls, _ = _decode(plan, parallel=True)
    assert calls == [(0, [0, 1])]
    assert output.shape == (2, 522)
    assert (output[:, :3] == 0).all()
    assert (output[0, 3:6] == 2).all()
    assert (output[0, 6:] == 1).all()
    assert torch.equal(output[1, 3:], plan[1, :519])
