"""核验 Plus-M 编码器物理零通道裁剪与 Conv-BN 融合、分块 KV 缓存及提前行压缩的数值与语义等价性。"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")


def _zero_channels(conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d, indices: list[int], *, pos_bias: bool = False) -> None:
    """将指定输出通道权重置零，并按需构造 ReLU 后恒为零或恒为正的 BN 参数。"""
    with torch.no_grad():
        conv.weight[indices] = 0.0
        bn.running_mean[indices] = 0.0
        bn.running_var[indices] = 1.0
        bn.weight[indices] = 1.0
        bn.bias[indices] = 0.5 if pos_bias else -0.25


def _mini_hgnet_backbone() -> Any:
    """构建覆盖 stem、标准块、轻量块和跨阶段下采样的紧凑 PPHGNetV2_B6_Formula 实例。"""
    from mineru.model._internal.pytorchocr.modeling.backbones.rec_pphgnetv2 import PPHGNetV2, PPHGNetV2_B6_Formula

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        backbone = PPHGNetV2_B6_Formula.__new__(PPHGNetV2_B6_Formula)
        torch.nn.Module.__init__(backbone)
        backbone.in_channels = 3
        backbone.out_channels = 32
        stage_config = {
            "stage1": [8, 8, 12, 2, False, False, 3, 2, 2],
            "stage2": [12, 8, 16, 2, True, False, 3, 2, 2],
            "stage3": [16, 8, 24, 2, True, True, 5, 2, 2],
            "stage4": [24, 12, 32, 2, True, True, 5, 2, 2],
        }
        backbone.pphgnet_b6 = PPHGNetV2(
            stem_channels=[3, 8, 8],
            class_num=16,
            stage_config=stage_config,
            use_lab=False,
        )
        for m in backbone.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                torch.nn.init.normal_(m.running_mean, std=0.2)
                torch.nn.init.uniform_(m.running_var, 0.5, 2.0)
                torch.nn.init.uniform_(m.weight, 0.5, 1.5)
                torch.nn.init.normal_(m.bias, std=0.2)

        # 构造 stem、标准层、轻量层与跨块阶段并集的精确零通道，以及一处正偏置保护通道。
        stem = backbone.pphgnet_b6.stem
        _zero_channels(stem.stem1.conv, stem.stem1.bn, [0, 3, 7])
        _zero_channels(stem.stem2a.conv, stem.stem2a.bn, [1, 2])
        _zero_channels(stem.stem3.conv, stem.stem3.bn, [2, 5])
        # 在 stem1.conv 额外保留一个零权重但正偏置的通道，验证不得被误裁。
        _zero_channels(stem.stem1.conv, stem.stem1.bn, [1], pos_bias=True)

        # stage1 两块共有死通道 [0, 5]，stage2.downsample 对应通道偏置也为 0 -> 验证阶段并集收缩；
        # 通道 [2] 仅 stage1 死而 downsample 偏置非零 -> 验证安全保留不误裁。
        for block in backbone.pphgnet_b6.stages[0].blocks:
            _zero_channels(block.layers[0].conv, block.layers[0].bn, [1, 4, 6])
            _zero_channels(block.layers[1].conv, block.layers[1].bn, [0, 2])
            _zero_channels(block.aggregation_squeeze_conv.conv, block.aggregation_squeeze_conv.bn, [1, 3])
            _zero_channels(block.aggregation_excitation_conv.conv, block.aggregation_excitation_conv.bn, [0, 2, 5])
        with torch.no_grad():
            ds_bn = backbone.pphgnet_b6.stages[1].downsample.bn
            ds_bn.running_mean[[0, 5]] = 0.0
            ds_bn.bias[[0, 5]] = 0.0
            ds_bn.bias[2] = 0.35

        # stage3 轻量块：conv1+conv2 成对置零，且保留一处 conv2 非零通道验证安全不误裁。
        for block in backbone.pphgnet_b6.stages[2].blocks:
            _zero_channels(block.layers[0].conv1.conv, block.layers[0].conv1.bn, [0, 2, 5])
            _zero_channels(block.layers[0].conv2.conv, block.layers[0].conv2.bn, [0, 2, 5])
            _zero_channels(block.layers[1].conv2.conv, block.layers[1].conv2.bn, [1, 3])
            _zero_channels(block.aggregation_squeeze_conv.conv, block.aggregation_squeeze_conv.bn, [0, 4])
            _zero_channels(block.aggregation_excitation_conv.conv, block.aggregation_excitation_conv.bn, [2, 7, 11])

        # stage4 末阶段即使有死输出通道，也应保留对外 32 出口宽度不变。
        for block in backbone.pphgnet_b6.stages[3].blocks:
            _zero_channels(block.layers[0].conv2.conv, block.layers[0].conv2.bn, [0, 1, 2, 3])
            _zero_channels(block.aggregation_excitation_conv.conv, block.aggregation_excitation_conv.bn, [0, 1])

    return backbone.eval()


@torch.inference_mode()
def test_pphgnetv2_eval_prune_and_fusion_matches_dense() -> None:
    """物理裁剪与 Conv-BN 融合后输出形状和数值与稠密基线精确一致，且死层与死通道被移除。"""
    from mineru.model._internal.pytorchocr.modeling.backbones.pphgnetv2_eval import optimize_pphgnetv2_formula_eval

    dense = _mini_hgnet_backbone()
    optimized = copy.deepcopy(dense)
    optimize_pphgnetv2_formula_eval(optimized)

    assert optimized.pphgnet_b6.last_conv is None
    assert optimized.pphgnet_b6.fc is None
    # stem1 原 8 通道，3 个死通道被裁，1 个正偏置零权重通道必须保留 -> 5 通道。
    assert optimized.pphgnet_b6.stem.stem1.conv.out_channels == 5
    # stage1 并集 12 - 2 = 10 通道，stage2 downsample 同步收缩到 10 通道。
    assert optimized.pphgnet_b6.stages[1].downsample.conv.in_channels == 10
    assert optimized.pphgnet_b6.stages[1].downsample.conv.groups == 10
    # stage4 保持外部出口宽度 32 不变。
    assert optimized.pphgnet_b6.stages[3].blocks[-1].aggregation_excitation_conv.conv.out_channels == 32
    assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in optimized.modules())

    dense_params = sum(p.numel() for p in dense.parameters())
    opt_params = sum(p.numel() for p in optimized.parameters())
    assert opt_params < dense_params

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(99)
        x = torch.randn(2, 1, 64, 64)
    ref = dense(x)["last_hidden_state"]
    actual = optimized(x)["last_hidden_state"]
    assert actual.shape == ref.shape
    torch.testing.assert_close(actual, ref, rtol=1e-4, atol=1e-4)


    # 再次调用保持幂等，输出不变。
    optimize_pphgnetv2_formula_eval(optimized)
    actual_again = optimized(x)["last_hidden_state"]
    torch.testing.assert_close(actual_again, ref, rtol=1e-4, atol=1e-4)


@torch.inference_mode()
def test_pphgnetv2_eval_skips_overflow_bn_safely() -> None:
    """BN 参数产生非有限或超范围融合权重时跳过对应块并保护上游出口宽度，不产生 NaN 或通道错配。"""
    from mineru.model._internal.pytorchocr.modeling.backbones.pphgnetv2_eval import optimize_pphgnetv2_formula_eval

    dense = _mini_hgnet_backbone()
    # 将 stem2a、stage1 首块及 stage4 首块的运行方差置极小并放大权重，验证原子回退与跨阶段宽度保护。
    with torch.no_grad():
        dense.pphgnet_b6.stem.stem2a.bn.weight.fill_(1e5)
        dense.pphgnet_b6.stem.stem2a.bn.running_var.fill_(1e-8)
        dense.pphgnet_b6.stages[0].blocks[0].layers[0].bn.weight.fill_(1e5)
        dense.pphgnet_b6.stages[0].blocks[0].layers[0].bn.running_var.fill_(1e-8)
        dense.pphgnet_b6.stages[3].blocks[0].layers[0].conv2.bn.weight.fill_(1e5)
        dense.pphgnet_b6.stages[3].blocks[0].layers[0].conv2.bn.running_var.fill_(1e-8)
    optimized = copy.deepcopy(dense)
    optimize_pphgnetv2_formula_eval(optimized)

    assert isinstance(optimized.pphgnet_b6.stem.stem1.bn, torch.nn.BatchNorm2d)
    assert isinstance(optimized.pphgnet_b6.stages[0].blocks[0].layers[0].bn, torch.nn.BatchNorm2d)
    assert isinstance(optimized.pphgnet_b6.stages[3].blocks[0].layers[0].conv2.bn, torch.nn.BatchNorm2d)
    # stage3 因 stage4 首块无法收缩输入而保持完整 24 通道出口。
    assert optimized.pphgnet_b6.stages[2].blocks[-1].aggregation_excitation_conv.conv.out_channels == 24
    x = torch.randn(1, 1, 64, 64)
    ref = dense(x)["last_hidden_state"]
    actual = optimized(x)["last_hidden_state"]
    torch.testing.assert_close(actual, ref, rtol=1e-3, atol=1e-3)


class _CycleProposals(torch.nn.Module):
    """可控四步草稿头，模拟不同命中率与行进度。"""

    def __init__(self, mode: str = "fast") -> None:
        super().__init__()
        self.mode = mode

    def forward(self, hidden: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        return (token - 3 + torch.arange(1, 5, device=token.device)) % 37 + 3


def _small_head(limit: int) -> Any:
    """构造带真实多头自注意力、交叉注意力和 SDPA 的轻量解码头。"""
    from mineru.model._internal.pytorchocr.modeling.heads.rec_ppformulanet_head import PPFormulaNet_Head

    with torch.device("meta"):
        head = PPFormulaNet_Head(
            max_new_tokens=limit,
            decoder_layers=2,
            encoder_hidden_size=32,
            decoder_hidden_size=32,
            decoder_ffn_dim=64,
            vocab_size=64,
        )
    head.to_empty(device="cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        for name, param in head.named_parameters():
            if param.ndim > 1:
                torch.nn.init.normal_(param, std=0.08)
            else:
                torch.nn.init.constant_(param, 0.0 if name.endswith("bias") else 1.0)
    head.set_fast_attention()
    head.draft = _CycleProposals("fast")
    return head.eval()


@pytest.mark.parametrize("batch", [1, 4, 9])
@torch.inference_mode()
def test_dynamic_kv_and_packed_qkv_matches_single_step_and_static(batch: int) -> None:
    """分块 KV、合并 QKV 和提前行压缩在随机模型上与单步及固定缓存解码逐位一致。"""
    from mineru.model._internal.pytorchocr.modeling.heads.formula_draft import DraftDecodeSegment
    from mineru.model._internal.pytorchocr.modeling.heads.generation_cache import GrowingLayerCache
    from mineru.model._internal.pytorchocr.modeling.heads.rec_unimernet_head import BaseModelOutputWithPastAndCrossAttentions

    head = _small_head(96)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7 + batch)
        states = torch.randn(batch, 6, 32)
    enc = BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=states)

    # 无草稿单步基线
    draft = head.draft
    head.draft = None
    expected = head.generate_export(enc, {})
    head.draft = draft

    # 默认启用分块 KV + 合并 QKV 的快速草稿路径
    actual = head.generate_export(enc, {})
    assert torch.equal(actual, expected)

    # 直接对照 DraftDecodeSegment(dynamic_kv=False) 与 dynamic_kv=True
    tokens_static = torch.ones((batch, 97 + DraftDecodeSegment.padding), dtype=torch.long)
    tokens_static[:, 0] = 0
    seq_static = torch.zeros((batch, DraftDecodeSegment.width), dtype=torch.long)
    empty = states.new_empty((batch, 16, 0, 2))
    cache = [GrowingLayerCache((empty,) * 4) for _ in range(2)]
    seg_static = DraftDecodeSegment(head, states, tokens_static, cache, 0, 96, seq_static, dynamic_kv=False)
    seg_static.advance(96, None)

    tokens_dyn = torch.ones_like(tokens_static)
    tokens_dyn[:, 0] = 0
    seq_dyn = torch.zeros_like(seq_static)
    seg_dyn = DraftDecodeSegment(head, states, tokens_dyn, cache, 0, 96, seq_dyn, dynamic_kv=True)
    seg_dyn.advance(96, None)
    seg_dyn.sync_to_parent()
    assert torch.equal(tokens_dyn[:, :97], tokens_static[:, :97])


@torch.inference_mode()
def test_early_row_compaction_across_short_medium_and_long_tail(monkeypatch: pytest.MonkeyPatch) -> None:
    """混合短公式、分块扩容边界与跨 512/1024 长尾，验证提前压缩和前缀还原完全一致。"""
    from mineru.model._internal.pytorchocr.modeling.heads.formula_draft import DraftDecodeSegment

    head = _small_head(1536)
    ends = [3, 5, 8, 12, 18, 31, 32, 33, 64, 65, 130, 512, 513, 520, 560, 600, 1025, 1210]
    plan = 3 + (torch.arange(len(ends))[:, None] + torch.arange(1544)) % 37
    expected = torch.ones((len(ends), 1211), dtype=torch.long)
    expected[:, 0] = 0
    for i, end in enumerate(ends):
        plan[i, end - 1] = 2
        expected[i, 1:end] = plan[i, : end - 1]
        expected[i, end] = 2

    observed_widths: list[int] = []
    observed_kv_caps: list[int] = []

    def fake_verify(segment: DraftDecodeSegment, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rows = segment.projected[:, 0, 0].long()
        observed_widths.append(len(rows))
        observed_kv_caps.append(segment._kv_cap)
        return hidden, plan[rows[:, None], segment.indices]

    monkeypatch.setattr(DraftDecodeSegment, "_verify", fake_verify)
    states = torch.arange(len(ends)).float().view(-1, 1, 1).expand(-1, 4, 32)
    actual = head.generate_export({"last_hidden_state": states}, {})

    assert torch.equal(actual, expected)
    # 确认首段从 64 容量起步并动态扩容，且中途实际向固定批桶发生行压缩。
    assert 64 in observed_kv_caps
    assert min(observed_widths) < len(ends)
    assert any(w in (1, 4, 8) for w in observed_widths)


@torch.inference_mode()
def test_finished_high_pos_row_retains_safe_kv_capacity_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    """高位置已结束行滞留同批时，KV 扩容上界仍覆盖全部行，避免 scatter 越界。"""
    from mineru.model._internal.pytorchocr.modeling.heads.formula_draft import DraftDecodeSegment

    head = _small_head(128)
    # 批宽 4（与压缩桶 4 对齐，不会剔除已结束行）：
    # 行 0 每轮全命中（+5）并在 pos=63 结束；行 1..3 每轮错配（+1）持续推进到 pos=70。
    ends = [63, 70, 70, 70]
    plan = torch.full((4, 140), 9, dtype=torch.long)
    # 行 0 匹配 _CycleProposals 的周期序列 (token - 3 + [1..4]) % 37 + 3 -> 快速冲到 63 并结束。
    tok = 3
    for idx in range(62):
        plan[0, idx] = tok
        tok = (tok - 3 + 1) % 37 + 3
    plan[0, 62] = 2
    for row in (1, 2, 3):
        plan[row, 69] = 2

    expected = torch.ones((4, 71), dtype=torch.long)
    expected[:, 0] = 0
    for i, end in enumerate(ends):
        expected[i, 1:end] = plan[i, : end - 1]
        expected[i, end] = 2

    def fake_verify(segment: DraftDecodeSegment, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # 校验每步的 scatter 索引严格落在当前 KV 容量以内。
        assert int(segment.indices.max().item()) < segment._kv_cap
        rows = segment.projected[:, 0, 0].long()
        return hidden, plan[rows[:, None], segment.indices]

    monkeypatch.setattr(DraftDecodeSegment, "_verify", fake_verify)
    states = torch.arange(4).float().view(-1, 1, 1).expand(-1, 4, 32)
    actual = head.generate_export({"last_hidden_state": states}, {})
    assert torch.equal(actual, expected)


def test_formula_batch_predict_prefetch_matches_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证多批 CPU 预取与同步路径输出顺序、结果完全一致，并覆盖空输入边界。"""
    from mineru.model.mfr.pp_formulanet import predict_formula
    from mineru.model.mfr.pp_formulanet.predict_formula import FormulaRecognizer

    rec = FormulaRecognizer.__new__(FormulaRecognizer)
    rec.device = torch.device("cpu")
    rec.ocr_inference_dtype = torch.float32
    rec.pre_tfs = {
        "UniMERNetImgDecode": lambda imgs: imgs,
        "UniMERNetTestTransform": lambda imgs: imgs,
        "LatexImageFormat": lambda imgs: [np.ones((1, 1, 16, 16), dtype=np.float32) * float(img.shape[0]) for img in imgs],
        "ToBatch": lambda imgs: [np.concatenate(imgs, axis=0)],
    }
    rec.net = lambda batch: torch.tensor([[int(round(v.item()))] for v in batch[:, 0, 0, 0]], dtype=torch.long)
    rec.post_op = lambda preds: [f"h={int(row[0])}" for row in preds]

    assert rec.batch_predict([], [], batch_size=2) == []

    page = np.full((200, 200, 3), 255, dtype=np.uint8)
    mfd_res = [{"label": "inline_formula", "bbox": [0, 0, 20, 10 + i * 5]} for i in range(6)]
    out_sync = rec.batch_predict([mfd_res], [page], batch_size=2)

    orig_prepare = predict_formula.prepare_batches
    prefetch_flags: list[bool] = []

    def _force_prefetch(batches: Any, prepare: Any, *, prefetch: bool) -> Any:
        prefetch_flags.append(True)
        return orig_prepare(batches, prepare, prefetch=True)

    monkeypatch.setattr(predict_formula, "prepare_batches", _force_prefetch)
    out_prefetch = rec.batch_predict([mfd_res], [page], batch_size=2)
    assert prefetch_flags == [True]
    assert [x["latex"] for x in out_prefetch[0]] == [x["latex"] for x in out_sync[0]]
    assert [x["latex"] for x in out_prefetch[0]] == [f"h={10 + i * 5}" for i in range(6)]


@pytest.mark.parametrize("batch", [0, 1, 2, 3, 5, 7, 11, 15, 16, 17, 23, 28, 32, 37])
@torch.inference_mode()
def test_run_mps_bucketed_only_submits_power_of_two_batches(batch: int) -> None:
    """任意尾批均规整为 {16, 32} 批宽提交（空批直通），且输出与直接推理逐位一致。"""
    from mineru.model._internal.pytorchocr.modeling.backbones.pphgnetv2_eval import run_mps_bucketed

    seen_batches: list[int] = []
    conv = torch.nn.Conv2d(3, 4, kernel_size=3, padding=1).eval()

    class _Recorder(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            seen_batches.append(x.shape[0])
            return conv(x)

    x = torch.randn(batch, 3, 8, 8)
    actual = run_mps_bucketed(_Recorder(), x)
    expected = conv(x)
    assert all(b in (0, 16, 32) for b in seen_batches)
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
