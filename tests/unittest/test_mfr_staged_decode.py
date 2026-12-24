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


def test_staged_decode_keeps_original_short_period_guard() -> None:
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


def test_staged_decode_retires_repeated_phrases_per_row() -> None:
    """局部循环先结束，回到旧片段的行在下一个检查点退出，另一行继续正常续写。"""
    plan = _plan(3)
    steps = torch.arange(256)
    varied = 3 + (steps // 17 + steps % 17) % 37
    phrase = varied[:24].repeat(11)[:256]
    plan[0, :256] = phrase
    plan[0, 178] = 46
    plan[0, 256:512] = varied
    # 连续两段各有自己的内容，第三段开始原样复读第一段，两段之间共享一个长片段。
    first = torch.arange(64) % 37 + 3
    second = first.clone()
    second[28:52] += 5
    plan[1, :768] = torch.cat((first.repeat(4), second.repeat(4), first.repeat(4)))
    plan[2, 1108] = 2
    output, calls, _ = _decode(plan)
    assert calls == [(0, [0, 1, 2]), (512, [1, 2]), (1024, [2])]
    assert output.shape == (3, 1110)
    for row, end in enumerate([512, 768, 1109]):
        assert torch.equal(output[row, 1:end], plan[row, : end - 1])
        assert output[row, end] == 2
        assert (output[row, end + 1 :] == 1).all()


def test_staged_decode_keeps_progressing_rows() -> None:
    """矩阵行结构相近但内容有变化，切换到全新片段或遇到结束标记时也不应判成循环。"""
    from mineru.model._internal.pytorchocr.modeling.heads.rec_ppformulanet_head import _repeating_rows

    row = (torch.arange(64) % 37 + 3).repeat(12)
    changed = row.clone()
    changed[534:554] += 5
    unrelated = row.clone()
    unrelated[512:] = torch.arange(256) % 6 + 3
    unrelated[600] = 47
    eos = row.clone()
    eos[512:] = 4
    eos[600] = 2
    pad = eos.clone()
    pad[600] = 1
    assert _repeating_rows(torch.stack([row, changed, unrelated, eos, pad]), 2, 1) == []


def test_repeated_matrix_cells_keep_advancing() -> None:
    """回放 Plus-M 词表中的单位阵和右下角逐项变化的矩阵，避免因结构相似丢掉末行。"""
    from mineru.model._internal.pytorchocr.modeling.heads.rec_ppformulanet_head import _repeating_rows

    for n in (12, 16):
        for varied in (False, True):
            # 词表将四个连续的 c 编为一个 token，数字逐位编码。只需构造完整检查点之前的前缀。
            ids = [82, 2722, 113, 2502, 115, 113] + [19321] * (n // 4) + [115]
            for i in range(n):
                for j in range(n):
                    if i or j:
                        ids.extend([243, 28 if j else 1900, 243])
                    value = i + j if varied and min(i, j) >= n // 2 else int(i == j)
                    ids.extend(38 + int(digit) for digit in str(value))
            for end in range(512, len(ids), 256):
                history = torch.tensor([ids[max(0, end - 1024) : end]])
                assert _repeating_rows(history, 2, 1) == []


def test_long_cycle_requires_a_sustained_change_after_the_prefix() -> None:
    """复现先正常推导后进入 88 步周期的情况，排除仍有新内容和已经结束的行。"""
    from mineru.model._internal.pytorchocr.modeling.heads.rec_ppformulanet_head import _repeating_rows

    row = torch.cat((torch.arange(256) + 300, torch.arange(512) % 88 + 50))
    progressing = row.clone()
    progressing[-20] = 700
    eos = row.clone()
    eos[-1] = 2
    assert _repeating_rows(torch.stack([row, progressing, eos]), 2, 1) == [0]


@pytest.mark.parametrize("period", [129, 143, 155, 191])
def test_longer_cycle_requires_four_copies_and_a_distinct_prefix(period: int) -> None:
    """长分式需完整复写四次，保护少一个词、整窗同周期和仍在分列的公式。"""
    from mineru.model._internal.pytorchocr.modeling.heads.rec_ppformulanet_head import _repeating_rows

    repeated = (torch.arange(768) % period) + 50
    row = repeated.clone()
    row[: -4 * period] = 300
    shorter = row.clone()
    shorter[-4 * period] = 300
    matrix = row.clone()
    matrix[matrix == row[-1]] = 28
    assert _repeating_rows(torch.stack([row, shorter, repeated, matrix]), 2, 1) == [0]


def test_staged_decode_catches_long_cycle_between_checkpoints() -> None:
    """第 769 步才凑满四次，下一检查点仍能看见复读开始前的内容。"""
    plan = _plan(1)
    cycle = torch.randint(3, 28, (155,), generator=torch.Generator().manual_seed(7))
    plan[0, 149:] = cycle.repeat(16)[: 2560 - 149]
    output, _, _ = _decode(plan)
    assert torch.equal(output[0, 1:1024], plan[0, :1023])
    assert output[0, 1024] == 2


@pytest.mark.parametrize(
    "order",
    [
        [0, 1, 2, 0, 0, 1, 2, 1, 1, 1, 1, 1],
        [0, 1, 2, 0, 1, 3, 2, 0, 0, 2, 3, 1, 2, 0, 1, 3],
        [0, 1, 2, 0, 1, 3, 2, 0, 0, 2, 3, 1, 1, 1, 1, 1],
    ],
)
def test_replayed_block_requires_no_new_phrases(order: list[int]) -> None:
    """轮换变量导致周期不固定；即使尾段完全相同，也要保护仍有新项的推导和矩阵。"""
    from mineru.model.mfr.utils import has_repeating_tail

    row = [token for term in order for token in [*range(50, 113), 120 + term]]
    assert has_repeating_tail(row)
    changed = row.copy()
    changed[520], changed[521] = changed[521], changed[520]
    assert not has_repeating_tail(changed)
    assert not has_repeating_tail([28 if token == 64 else token for token in row])
    assert not has_repeating_tail(row[:-1])


def test_repeated_environment_requires_unclosed_commands() -> None:
    """大量环境开始标记未闭合才停止，保护配对环境、普通词元和仍在分列的矩阵。"""
    from mineru.model.mfr.utils import has_repeating_tail

    row = [t for i in range(24) for t in [82, 2601, 113, 2395, 115, 300 + i % 16, *range(130, 156)]]
    assert has_repeating_tail(row)
    assert not has_repeating_tail([83 if t == 82 else t for t in row])
    assert not has_repeating_tail([28 if t == 130 else t for t in row])
    row[1::64] = [492] * 12
    assert not has_repeating_tail(row)


def test_overlapping_period_at_checkpoint() -> None:
    """长积分在检查点差两个词元才循环四次，已有整段可作证据，但出现新项时不能中断。"""
    from mineru.model.mfr.utils import has_repeating_tail

    period = list(range(100, 250))
    row = period + list(range(500, 776)) + (period * 4)[:-2]
    assert has_repeating_tail(row)
    row[630] = row[22]
    assert not has_repeating_tail(row)


def test_matrix_loop_requires_repeated_equations() -> None:
    """只识别带等号的整段环境复现，分列或裸控制词本身不能绕过矩阵保护。"""
    from mineru.model.mfr.utils import has_repeating_tail

    order = [0, 1, 2, 0, 1, 3, 2, 0, 0, 2, 3, 1, 1, 1, 1, 1]
    block = [82, 2601, 113, 2395, 115, 28, 82, 492, 113, 2395, 115, 51, *range(300, 351)]
    row = [token for term in order for token in [*block, 400 + term]]
    assert has_repeating_tail(row)
    assert not has_repeating_tail([52 if t == 51 else t for t in row])
    assert not has_repeating_tail([80 if t == 82 else t for t in row])


def test_dense_tail_preserves_sparse_matrix_and_new_terms() -> None:
    """相同片段间夹杂少量变化时识别复读，保留稀疏矩阵的分列和新增项。"""
    from mineru.model.mfr.utils import has_repeating_tail

    prefix = list(range(30, 94)) * 8
    tail = [token for i in range(16) for token in [*range(30, 38), *range(32, 39), 39 + i % 3]]
    assert has_repeating_tail(prefix + tail)
    assert not has_repeating_tail(prefix + tail[:-1] + [100])
    matrix = [28 if value == 30 else value for value in prefix + tail]
    assert not has_repeating_tail(matrix)


def test_dense_tail_keeps_increasing_subscripts() -> None:
    """回放 R4 的 x_17 + ... + x_52，固定模板频繁出现，但下标仍逐项递增。"""
    from mineru.model.mfr.utils import has_repeating_tail

    terms = []
    for i in range(17, 54):
        terms.extend([758, 243, 85, 243, 113, 243, 38 + i // 10, 38 + i % 10, 243, 115, 243, 33])
    row = list(range(100, 434)) + terms
    assert not has_repeating_tail(row[:768])
