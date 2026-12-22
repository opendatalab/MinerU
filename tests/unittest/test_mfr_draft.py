"""核对 Plus-M Lite 草稿头的设备策略、逐行确认和长序列边界。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")


@pytest.mark.parametrize("device", ["cpu", "mps", "cuda", "xpu", "npu", "gcu", "mlu", "musa", "sdaa", "privateuseone"])
def test_draft_mode(device: str) -> None:
    """所有 Torch 设备都能选路，不以能否录制 CUDA Graph 为条件。"""
    from mineru.model._internal.pytorchocr.modeling.heads.formula_draft import draft_mode

    assert draft_mode(device) == ("fast" if device in ("cpu", "mps") else "aligned")


@torch.inference_mode()
def test_frozen_draft_and_teacher(tmp_path: Path) -> None:
    """用真实草稿权重验证导出摘要、索引和 CPU 浮点类型，拒绝带草稿的错配包。"""
    pytest.importorskip("safetensors")
    from mineru.model._internal.pytorchocr.modeling.heads.formula_draft import FormulaDraft
    from mineru.model._mfr_templates import digest
    from mineru.model.mfr.plus_m_lite import DRAFT_FILE, load_plus_m_lite, validate_draft

    file = Path(__file__).resolve().parents[2] / "scripts" / "data" / DRAFT_FILE
    checks = {
        "PP-FormulaNet_plus-M.safetensors": "dab6f2b433a6288a8961f4e51b5a4c9eca75ce761727cd5d1556081d89b7ccf8",
        "PP-FormulaNet_plus-M_inference.json": "abbfa10f81f12305dda7c51a84e618571347043ef926586e38fcc4703b05cfdb",
        "original_ids.npy": "2876bd8e458e778dd5a789a650e3a20ea5bdaadb1568ef062ed9a9ca3d25b7fc",
        DRAFT_FILE: digest(file),
    }
    validate_draft(checks)
    draft = FormulaDraft(file).float().eval()
    assert draft.mapping.dtype == draft.rev.dtype == torch.long
    guesses = draft(torch.zeros(3, 512), torch.tensor([[0], [2], [25599]]))
    assert guesses.shape == (3, 4) and torch.isin(guesses, draft.rev).all()
    folder = tmp_path / "torch"
    folder.mkdir()
    for key in ("original_ids.npy", DRAFT_FILE, "PP-FormulaNet_plus-M.safetensors"):
        (folder / "sha256.json").write_text(json.dumps({**checks, key: "bad"}))
        with pytest.raises(ValueError, match="draft head or teacher"):
            load_plus_m_lite(str(tmp_path), "torch")


class _Proposals(torch.nn.Module):
    """按 37 个 token 的周期提出草稿，用于构造命中、拒绝和不同的行进度。"""

    def __init__(self, mode: str) -> None:
        """指定验证方式，以便在 CPU 上执行两条真实计算路径。"""
        super().__init__()
        self.mode = mode

    def forward(self, hidden: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        """不依赖主模型将要输出的内容，按当前已确认的词条推算未来四位。"""
        return (token - 3 + torch.arange(1, 5, device=token.device)) % 37 + 3


def _head(limit: int) -> Any:
    """构建包含真实交叉注意力和位置编码的小模型。"""
    from mineru.model._internal.pytorchocr.modeling.heads.rec_ppformulanet_head import PPFormulaNet_Head

    # 跳过父类构造时会被替换的大解码器，只初始化最终使用的小网络。
    with torch.device("meta"):
        head = PPFormulaNet_Head(
            max_new_tokens=limit,
            decoder_layers=1,
            encoder_hidden_size=32,
            decoder_hidden_size=32,
            decoder_ffn_dim=64,
            vocab_size=64,
        )
    head.to_empty(device="cpu")
    for name, param in head.named_parameters():
        if param.ndim > 1:
            torch.nn.init.normal_(param, std=0.1)
        else:
            torch.nn.init.constant_(param, 0.0 if name.endswith("bias") else 1.0)
    head.set_fast_attention()
    return head.eval()


@pytest.mark.parametrize("batch", [1, 2, 3, 4, 16, 17])
@torch.inference_mode()
def test_draft_matches_single_step(batch: int) -> None:
    """覆盖向量、双行、合并 QKV 和前馈分组边界，错误草稿不能影响因果前缀。"""
    from mineru.model._internal.pytorchocr.modeling.heads.rec_unimernet_head import BaseModelOutputWithPastAndCrossAttentions

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(47)
        head = _head(19)
        inputs = BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=torch.randn(batch, 5, 32))
    expected = head.generate_export(inputs, {})
    for mode in ("fast", "aligned"):
        head.draft = _Proposals(mode)
        assert torch.equal(head.generate_export(inputs, {}), expected)


@torch.inference_mode()
def test_draft_without_capture_when_windows_overlap() -> None:
    """即使申请录图，窗口重叠时也必须能直接执行对齐验证，普通单步仍交还增量路径。"""
    import threading
    from types import SimpleNamespace

    from mineru.model._internal.pytorchocr.modeling.heads.formula_draft import DraftDecodeSegment
    from mineru.model._internal.pytorchocr.modeling.heads.generation_cache import GrowingLayerCache
    from mineru.model.runtime import execution

    head = _head(13)
    head.draft = _Proposals("aligned")
    states = torch.zeros(4, 5, 32)
    tokens = torch.ones(4, 14 + DraftDecodeSegment.padding, dtype=torch.long)
    tokens[:, 0] = 0
    cache = [GrowingLayerCache((states.new_empty(4, 16, 0, 2),) * 4)]
    sequence = tokens.new_zeros((4, DraftDecodeSegment.width))
    slot = execution._basic_slot.set(SimpleNamespace(lock=threading.Condition(), active=[object(), object()]))
    try:
        assert head._decode_static_segment(states, tokens, cache, 0, 13, None, True) is None
        result = head._decode_static_segment(states, tokens, cache, 0, 13, sequence, True)
    finally:
        execution._basic_slot.reset(slot)
    assert result is not None and result[2] is None
    assert (tokens == head.eos_token_id).sum(dim=1).tolist() == [1] * 4
    assert not hasattr(head, "_cuda_graph_workspace")


@torch.inference_mode()
def test_draft_staggered_rows_and_checkpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    """同时保留部分命中、复读、自然 EOS、缩批、超过 16 行的续写及长度上限。"""
    from mineru.model._internal.pytorchocr.modeling.heads.formula_draft import DraftDecodeSegment

    head = _head(2560)
    head.draft = _Proposals("fast")
    ends = [1, 512, 768, 513, 1024, 1025, 1537, 2560, 2559] + [602] * 12
    plan = 3 + (torch.arange(len(ends))[:, None] + torch.arange(2568)) % 37
    plan[1, :512] = 4
    plan[2, 512:768] = 5
    plan[4, 3:1024:4] = 49
    expected = torch.ones(len(ends), 2561, dtype=torch.long)
    expected[:, 0] = 0
    for i, end in enumerate(ends):
        if i not in (1, 2) and end < 2560:
            plan[i, end - 1] = 2
        expected[i, 1:end] = plan[i, : end - 1]
        expected[i, end] = 2
    progress = []

    def verify(segment: DraftDecodeSegment, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """给真实的逐行提交循环提供可控决策，核查各行的最后确认词条随缩批正确传递。"""
        rows = segment.projected[:, 0, 0].long()
        prev = (segment.position[:, 0] - 1).clamp_min(0)
        if segment.start:
            assert torch.equal(segment.sequence[:, 0], plan[rows, prev])
        progress.append((segment.start, len(rows), int(segment.position.max())))
        return hidden, plan[rows[:, None], segment.indices]

    monkeypatch.setattr(DraftDecodeSegment, "_verify", verify)
    states = torch.arange(len(ends)).float().view(-1, 1, 1).expand(-1, 1, 32)
    actual = head.generate_export({"last_hidden_state": states}, {})
    assert torch.equal(actual, expected)
    assert (512, 16, 512) in progress and (512, 3, 512) in progress
    assert (1024, 4, 1029) in progress
