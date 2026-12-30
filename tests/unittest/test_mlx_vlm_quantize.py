# Copyright (c) Opendatalab. All rights reserved.
"""可选 MLX-VLM 8-bit 量化缓存、谓词选择与引擎/服务端接线测试。"""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest.mock import Mock

import pytest

from mineru.kit.vlm_server import mlx_vlm_server
from mineru.model.vlm import mlx_quantize, runtime as vlm_runtime


def _make_fake_model_dir(root: Path, *, payload: bytes = b"fake-bf16-weights", quantized: bool = False) -> Path:
    """构造最小本地模型目录（config.json + safetensors），不依赖真实权重。"""
    root.mkdir(parents=True, exist_ok=True)
    cfg: dict[str, Any] = {
        "model_type": "qwen2_vl",
        "dtype": "bfloat16",
        "text_config": {"tie_word_embeddings": True, "max_position_embeddings": 8192},
    }
    if quantized:
        cfg["quantization"] = {"bits": 8, "group_size": 64, "mode": "affine"}
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (root / "model.safetensors").write_bytes(payload)
    return root


def _install_fake_mlx_convert(
    monkeypatch: pytest.MonkeyPatch,
    *,
    calls: list[dict[str, Any]],
    side_effect: Exception | None = None,
) -> None:
    """注入伪造的 mlx_vlm.convert 与 mlx_compat，避免在无 MLX 环境中触发真实转换。"""
    from mineru_vl_utils import mlx_compat

    @contextmanager
    def fake_prepare(model: str | Path) -> Iterator[Path]:
        yield Path(model)

    def fake_convert(**kwargs: Any) -> None:
        calls.append(kwargs)
        if side_effect is not None:
            raise side_effect
        out_dir = Path(kwargs["mlx_path"])
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg = json.loads((Path(kwargs["hf_path"]) / "config.json").read_text(encoding="utf-8"))
        cfg["quantization"] = {
            "bits": kwargs["q_bits"],
            "group_size": kwargs["q_group_size"],
            "mode": kwargs["q_mode"],
        }
        (out_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        (out_dir / "model.safetensors").write_bytes(b"fake-q8-weights-123456")

    monkeypatch.setattr(mlx_compat, "prepare_mlx_model_path", fake_prepare)
    monkeypatch.setitem(sys.modules, "mlx_vlm", SimpleNamespace(convert=SimpleNamespace(convert=fake_convert)))
    monkeypatch.setitem(sys.modules, "mlx_vlm.convert", SimpleNamespace(convert=fake_convert))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, 8),
        ("", 8),
        ("auto", 8),
        ("8", 8),
        ("none", None),
        ("NONE", None),
        ("0", None),
        ("off", None),
        ("false", None),
        ("bf16", None),
        ("4", None),
        ("invalid", None),
    ],
)
def test_resolve_mlx_quantize_bits_policy(monkeypatch: pytest.MonkeyPatch, raw: str | None, expected: int | None) -> None:
    """环境变量默认 8-bit，显式关闭和未支持位数均保守回退 None。"""
    if raw is None:
        monkeypatch.delenv(mlx_quantize.MLX_QUANTIZE_BITS_ENV, raising=False)
    else:
        monkeypatch.setenv(mlx_quantize.MLX_QUANTIZE_BITS_ENV, raw)
    assert mlx_quantize.resolve_mlx_quantize_bits() == expected


def test_resolve_mlx_batch_size_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    """mlx-engine 批次大小按 显式参数 > 环境变量 > 8-bit 默认 32 / BF16 默认 0 生效。"""
    monkeypatch.delenv(mlx_quantize.MLX_BATCH_SIZE_ENV, raising=False)
    assert mlx_quantize.resolve_mlx_batch_size(quantized=True) == 32
    assert mlx_quantize.resolve_mlx_batch_size(quantized=False) == 0
    assert mlx_quantize.resolve_mlx_batch_size(quantized=True, requested=12) == 12

    monkeypatch.setenv(mlx_quantize.MLX_BATCH_SIZE_ENV, "16")
    assert mlx_quantize.resolve_mlx_batch_size(quantized=True) == 16
    assert mlx_quantize.resolve_mlx_batch_size(quantized=False) == 16
    assert mlx_quantize.resolve_mlx_batch_size(quantized=True, requested=4) == 4

    monkeypatch.setenv(mlx_quantize.MLX_BATCH_SIZE_ENV, "bad")
    assert mlx_quantize.resolve_mlx_batch_size(quantized=True) == 32


def test_mlx_quant_predicate_selects_llm_and_vision_linear_skips_conv_and_norm() -> None:
    """谓词同时覆盖语言与视觉 Linear/Embedding，跳过 Conv、Norm 及未对齐维度。"""

    class Linear:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.weight = SimpleNamespace(shape=shape)

        def to_quantized(self) -> None:
            pass

    class Embedding:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.weight = SimpleNamespace(shape=shape)

        def to_quantized(self) -> None:
            pass

    class Conv3d:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.weight = SimpleNamespace(shape=shape)

        def to_quantized(self) -> None:
            pass

    class RMSNorm:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.weight = SimpleNamespace(shape=shape)

    class LayerNorm:
        def __init__(self, shape: tuple[int, ...]) -> None:
            self.weight = SimpleNamespace(shape=shape)

        def to_quantized(self) -> None:
            pass

    assert mlx_quantize.mlx_quant_predicate("language_model.layers.0.self_attn.q_proj", Linear((896, 896))) is True
    assert mlx_quantize.mlx_quant_predicate("vision_tower.blocks.0.attn.qkv", Linear((3840, 1280))) is True
    assert mlx_quantize.mlx_quant_predicate("language_model.embed_tokens", Embedding((151936, 896))) is True
    assert mlx_quantize.mlx_quant_predicate("vision_tower.patch_embed.proj", Conv3d((1280, 2, 14, 14, 64))) is False
    assert mlx_quantize.mlx_quant_predicate("language_model.norm", RMSNorm((896,))) is False
    assert mlx_quantize.mlx_quant_predicate("vision_tower.norm", LayerNorm((1280, 1280))) is False
    assert mlx_quantize.mlx_quant_predicate("vision_tower.unaligned", Linear((128, 100))) is False
    assert mlx_quantize.mlx_quant_predicate("one_dim", Linear((128,))) is False


def test_cache_key_atomic_build_hit_and_corrupt_rebuild(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """派生 8-bit 缓存具备内容寻址、原子替换、热命中与损坏自动重建能力。"""
    monkeypatch.delenv(mlx_quantize.MLX_QUANTIZE_BITS_ENV, raising=False)
    source_dir = _make_fake_model_dir(tmp_path / "src_model", payload=b"bf16-payload-v1")
    cache_dir = tmp_path / ".derived" / "mlx"
    calls: list[dict[str, Any]] = []
    _install_fake_mlx_convert(monkeypatch, calls=calls)

    resolved_1, quantized_1 = mlx_quantize.resolve_mlx_model_path(source_dir, cache_dir=cache_dir)
    assert quantized_1 is True
    assert Path(resolved_1).parent == cache_dir
    assert len(calls) == 1
    assert calls[0]["quantize"] is True and calls[0]["q_bits"] == 8 and calls[0]["q_group_size"] == 64
    assert callable(calls[0]["quant_predicate"])
    # 原子替换后不应遗留临时目录。
    assert not [p for p in cache_dir.iterdir() if p.is_dir() and p.name.startswith(".")]

    # 二次调用直接命中缓存，不再触发量化。
    resolved_2, quantized_2 = mlx_quantize.resolve_mlx_model_path(source_dir, cache_dir=cache_dir)
    assert (resolved_2, quantized_2) == (resolved_1, True)
    assert len(calls) == 1

    # 权重被截断时自动识别损坏并原子重建。
    (Path(resolved_1) / "model.safetensors").write_bytes(b"short")
    resolved_3, quantized_3 = mlx_quantize.resolve_mlx_model_path(source_dir, cache_dir=cache_dir)
    assert (resolved_3, quantized_3) == (resolved_1, True)
    assert len(calls) == 2
    assert (Path(resolved_3) / "model.safetensors").read_bytes() == b"fake-q8-weights-123456"
    assert not [p for p in cache_dir.iterdir() if p.is_dir() and p.name.startswith(".")]

    # 清单损坏同样触发重建。
    (Path(resolved_1) / ".mineru_mlx_manifest.json").write_text("{bad json", encoding="utf-8")
    resolved_4, quantized_4 = mlx_quantize.resolve_mlx_model_path(source_dir, cache_dir=cache_dir)
    assert (resolved_4, quantized_4) == (resolved_1, True)
    assert len(calls) == 3

    # 源权重内容变化时生成新的内容寻址缓存目录。
    (source_dir / "model.safetensors").write_bytes(b"bf16-payload-v2")
    resolved_5, quantized_5 = mlx_quantize.resolve_mlx_model_path(source_dir, cache_dir=cache_dir)
    assert quantized_5 is True and resolved_5 != resolved_1
    assert len(calls) == 4


def test_opt_out_prequantized_nonlocal_and_missing_mlx_fallback(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """显式禁用、已量化模型、非本地路径以及缺少 mlx_vlm 或转换异常均安全回退。"""
    cache_dir = tmp_path / ".derived" / "mlx"
    bf16_dir = _make_fake_model_dir(tmp_path / "bf16_model")
    pre_q8_dir = _make_fake_model_dir(tmp_path / "pre_q8_model", quantized=True)

    # 1. 显式禁用
    monkeypatch.setenv(mlx_quantize.MLX_QUANTIZE_BITS_ENV, "none")
    assert mlx_quantize.resolve_mlx_model_path(bf16_dir, cache_dir=cache_dir) == (str(bf16_dir), False)
    assert not cache_dir.exists()

    # 2. 已量化本地目录跳过重复量化，但保留 quantized=True
    monkeypatch.delenv(mlx_quantize.MLX_QUANTIZE_BITS_ENV, raising=False)
    assert mlx_quantize.resolve_mlx_model_path(pre_q8_dir, cache_dir=cache_dir) == (str(pre_q8_dir.resolve()), True)
    assert not cache_dir.exists()

    # 3. 远端仓库名或不存在路径直接透传
    assert mlx_quantize.resolve_mlx_model_path("org/remote-model", cache_dir=cache_dir) == ("org/remote-model", False)
    assert mlx_quantize.resolve_mlx_model_path("/nonexistent/default", cache_dir=cache_dir) == ("/nonexistent/default", False)

    # 4. mlx_vlm 缺失时静默回退原路径并清理临时目录
    monkeypatch.setitem(sys.modules, "mlx_vlm", None)
    monkeypatch.setitem(sys.modules, "mlx_vlm.convert", None)
    assert mlx_quantize.resolve_mlx_model_path(bf16_dir, cache_dir=cache_dir) == (str(bf16_dir), False)
    assert not [p for p in cache_dir.iterdir() if p.is_dir() and p.name.startswith(".")]

    # 5. 量化运行异常（含 RuntimeError / TypeError / AssertionError）时回退 BF16 且不残留脏目录
    for err in (RuntimeError("boom"), TypeError("bad arg"), AssertionError("shape")):
        calls: list[dict[str, Any]] = []
        _install_fake_mlx_convert(monkeypatch, calls=calls, side_effect=err)
        assert mlx_quantize.resolve_mlx_model_path(bf16_dir, cache_dir=cache_dir) == (str(bf16_dir), False)
        assert len(calls) == 1
        assert not [p for p in cache_dir.iterdir() if p.is_dir() and p.name.startswith(".")]


def test_runtime_mlx_engine_wires_quantized_path_and_batch_size(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """mlx-engine 接线按量化状态提升默认 batch_size 到 32，并尊重显式覆盖与禁用项。"""
    from mineru_vl_utils import mlx_compat

    singleton = vlm_runtime.ModelSingleton()
    monkeypatch.setattr(singleton, "_models", {})
    monkeypatch.setattr(singleton, "_closing", {})
    monkeypatch.setattr(singleton, "_initializing", {})
    monkeypatch.setattr(vlm_runtime, "is_mac_os_version_supported", lambda _ver: True)

    loaded: list[str] = []
    client_calls: list[dict[str, Any]] = []

    def fake_load(path: str) -> tuple[object, object]:
        loaded.append(path)
        return object(), object()

    class _FakeClient:
        def __init__(self, **kwargs: Any) -> None:
            client_calls.append(kwargs)
            self.client = SimpleNamespace(health_probe_mode="none", probe_health=None, aio_probe_health=None)

    monkeypatch.setattr(mlx_compat, "load_mlx_model", fake_load)
    monkeypatch.setattr(vlm_runtime, "MinerUClient", _FakeClient)

    bf16_dir = _make_fake_model_dir(tmp_path / "bf16")
    q8_dir = tmp_path / "derived_q8"
    q8_dir.mkdir()
    monkeypatch.delenv(mlx_quantize.MLX_BATCH_SIZE_ENV, raising=False)

    # 8-bit 生效 -> 加载派生路径且默认 batch_size=32
    monkeypatch.delenv(mlx_quantize.MLX_QUANTIZE_BITS_ENV, raising=False)
    monkeypatch.setattr(mlx_quantize, "resolve_mlx_model_path", lambda _p: (str(q8_dir), True))
    h1 = singleton.get_model("mlx-engine", str(bf16_dir), None)
    assert loaded[-1] == str(q8_dir)
    assert client_calls[-1]["batch_size"] == 32

    # 显式 batch_size 覆盖默认值
    h2 = singleton.get_model("mlx-engine", str(bf16_dir), None, batch_size=12)
    assert h2 is not h1
    assert client_calls[-1]["batch_size"] == 12

    # 显式禁用量化 -> 独立缓存键，回退 BF16 路径且 batch_size=0
    monkeypatch.setenv(mlx_quantize.MLX_QUANTIZE_BITS_ENV, "none")
    monkeypatch.setattr(mlx_quantize, "resolve_mlx_model_path", lambda _p: (str(bf16_dir), False))
    h3 = singleton.get_model("mlx-engine", str(bf16_dir), None)
    assert h3 is not h1
    assert loaded[-1] == str(bf16_dir)
    assert client_calls[-1]["batch_size"] == 0

    # 派生 8-bit 加载异常时自动回退原 BF16 路径并恢复默认 batch_size=0
    monkeypatch.setattr(singleton, "_models", {})
    monkeypatch.delenv(mlx_quantize.MLX_QUANTIZE_BITS_ENV, raising=False)
    monkeypatch.setattr(mlx_quantize, "resolve_mlx_model_path", lambda _p: (str(q8_dir), True))

    def fail_derived_load(path: str) -> tuple[object, object]:
        loaded.append(path)
        if path == str(q8_dir):
            raise RuntimeError("corrupt derived weights")
        return object(), object()

    monkeypatch.setattr(mlx_compat, "load_mlx_model", fail_derived_load)
    singleton.get_model("mlx-engine", str(bf16_dir), None)
    assert loaded[-2:] == [str(q8_dir), str(bf16_dir)]
    assert client_calls[-1]["batch_size"] == 0


def test_mlx_vlm_server_wires_quantized_local_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """mlx_vlm_server 对未量化本地模型启用派生 8-bit 缓存，并尊重预量化模型与禁用配置。"""
    from mineru_vl_utils import mlx_compat

    bf16_dir = _make_fake_model_dir(tmp_path / "server_bf16")
    pre_q8_dir = _make_fake_model_dir(tmp_path / "server_pre_q8", quantized=True)
    cache_dir = tmp_path / ".derived" / "mlx"
    calls: list[dict[str, Any]] = []
    _install_fake_mlx_convert(monkeypatch, calls=calls)

    # 让 resolve_mlx_model_path 默认写入测试 cache_dir
    orig_resolve = mlx_quantize.resolve_mlx_model_path
    monkeypatch.setattr(
        mlx_quantize,
        "resolve_mlx_model_path",
        lambda path, **kw: orig_resolve(path, cache_dir=cache_dir, **kw),
    )

    seen_models: list[str] = []

    @contextmanager
    def record_prepare(model: str) -> Iterator[Path]:
        seen_models.append(str(model))
        yield Path(model)

    monkeypatch.setattr(mlx_compat, "prepare_mlx_model_path", record_prepare)
    monkeypatch.setattr(mlx_vlm_server, "_run_native", Mock())
    monkeypatch.setattr(mlx_vlm_server, "MINERU_2_5_PRO_2605_1_2B", SimpleNamespace(ensure=lambda: bf16_dir))

    # 默认模型 -> 自动生成并使用 8-bit 派生目录
    monkeypatch.delenv(mlx_quantize.MLX_QUANTIZE_BITS_ENV, raising=False)
    mlx_vlm_server.main(args=[], prog_name="test", standalone_mode=False)
    assert Path(seen_models[-1]).parent == cache_dir and len(calls) == 1

    # 显式传入已量化模型 -> 不再转换，直接使用原路径
    mlx_vlm_server.main(args=["--model", str(pre_q8_dir)], prog_name="test", standalone_mode=False)
    assert seen_models[-1] == str(pre_q8_dir.resolve()) and len(calls) == 1

    # 显式禁用量化 -> 使用原 BF16 目录
    monkeypatch.setenv(mlx_quantize.MLX_QUANTIZE_BITS_ENV, "none")
    mlx_vlm_server.main(args=[], prog_name="test", standalone_mode=False)
    assert seen_models[-1] == str(bf16_dir) and len(calls) == 1


def test_resolve_mlx_model_path_falls_back_on_readonly_cache_or_lock_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """只读缓存目录（mkdir 失败）或 FileLock 超时异常均优雅回退原 BF16 路径。"""
    src = _make_fake_model_dir(tmp_path / "bf16_ro")
    monkeypatch.delenv(mlx_quantize.MLX_QUANTIZE_BITS_ENV, raising=False)

    # 1. mkdir 报 PermissionError（只读 MINERU_HOME）
    blocked_parent = tmp_path / "readonly_parent"
    blocked_parent.write_text("file-not-dir", encoding="utf-8")
    resolved, quantized = mlx_quantize.resolve_mlx_model_path(src, cache_dir=blocked_parent / "mlx")
    assert resolved == str(src) and quantized is False

    # 2. FileLock 获取失败（如超时）
    class _FailingLock:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def __enter__(self) -> Any:
            raise TimeoutError("lock timeout")

        def __exit__(self, *_a: Any) -> None:
            pass

    monkeypatch.setattr(mlx_quantize, "FileLock", _FailingLock)
    resolved_lock, quantized_lock = mlx_quantize.resolve_mlx_model_path(src, cache_dir=tmp_path / "cache_lock")
    assert resolved_lock == str(src) and quantized_lock is False
