# Copyright (c) Opendatalab. All rights reserved.
"""Unit tests for optional Core ML ANE PP-DocLayoutV4 encoder support."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
import copy
import json
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from mineru.model.layout import pp_doclayout_v4_coreml as coreml_mod
from mineru.model.runtime import execution
from mineru.model.runtime.device_types import RuntimeDevice, TorchDeviceSelection


def test_coreml_helper_import_has_no_heavy_side_effects() -> None:
    """Importing pp_doclayout_v4_coreml must not eagerly import coremltools, torch, or transformers."""
    code = (
        "import sys; "
        "import mineru.model.layout.pp_doclayout_v4_coreml; "
        "loaded = [m for m in ('coremltools', 'torch', 'transformers') if m in sys.modules]; "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    ("plat", "arch", "device", "env_val", "has_ct", "expected"),
    [
        ("linux", "x86_64", "mps", "auto", True, False),
        ("darwin", "x86_64", "mps", "auto", True, False),
        ("darwin", "arm64", "cpu", "auto", True, False),
        ("darwin", "arm64", "cuda:0", "auto", True, False),
        ("darwin", "arm64", "mps", "auto", False, False),
        ("darwin", "arm64", "mps", "auto", True, True),
        ("darwin", "arm64", "mps:0", "auto", True, True),
        ("darwin", "arm64", "mps", "0", True, False),
        ("darwin", "arm64", "mps", "false", True, False),
        ("darwin", "arm64", "mps", "1", False, True),
        ("darwin", "arm64", "mps", "invalid_val", True, True),
        ("darwin", "arm64", "mps", "invalid_val", False, False),
    ],
)
def test_coreml_ane_layout_enabled_policy(
    monkeypatch: pytest.MonkeyPatch,
    plat: str,
    arch: str,
    device: str,
    env_val: str,
    has_ct: bool,
    expected: bool,
) -> None:
    monkeypatch.setattr(coreml_mod.sys, "platform", plat)
    monkeypatch.setattr(coreml_mod.platform, "machine", lambda: arch)
    monkeypatch.setattr(coreml_mod, "is_coremltools_available", lambda: has_ct)
    monkeypatch.setenv("MINERU_COREML_ANE_LAYOUT", env_val)
    assert coreml_mod.coreml_ane_layout_enabled(device) is expected


def test_ane_layout_lock_is_isolated_from_mps_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Holding the shared MPS lock ('formula') must not block acquiring 'ane_layout'."""
    decision = RuntimeDevice(TorchDeviceSelection(device="mps", reason="torch_accelerator"))
    monkeypatch.setattr("mineru.model.runtime.window_memory.has_window_headroom", lambda *_args, **_kwargs: True)
    monkeypatch.setattr("mineru.model.runtime.cpu_threads.prepare_torch_thread", lambda: None)

    mps_held = threading.Event()
    ane_entered = threading.Event()
    release_mps = threading.Event()
    errors: list[BaseException] = []

    def _mps_worker() -> None:
        stop = threading.Event()
        try:
            with execution.basic_window_slot(decision, stop, 1024) as admitted:
                assert admitted
                with execution.basic_model_lock("formula"):
                    mps_held.set()
                    assert release_mps.wait(timeout=3.0)
        except BaseException as exc:
            errors.append(exc)

    def _ane_worker() -> None:
        stop = threading.Event()
        try:
            assert mps_held.wait(timeout=3.0)
            with execution.basic_window_slot(decision, stop, 1024) as admitted:
                assert admitted
                with execution.basic_model_lock("ane_layout"):
                    ane_entered.set()
                    release_mps.set()
        except BaseException as exc:
            errors.append(exc)
            release_mps.set()

    t1 = threading.Thread(target=_mps_worker)
    t2 = threading.Thread(target=_ane_worker)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not errors
    assert ane_entered.is_set()


def test_cache_key_and_atomic_cache_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "pp_doclayout_v4"}', encoding="utf-8")
    (model_dir / "model.safetensors").write_bytes(b"fake-weights-v1")

    k1 = coreml_mod.compute_layout_cache_key(model_dir, (800, 800), coremltools_version="9.0")
    k2 = coreml_mod.compute_layout_cache_key(model_dir, (800, 800), coremltools_version="9.0")
    k3 = coreml_mod.compute_layout_cache_key(model_dir, (640, 640), coremltools_version="9.0")
    assert k1 == k2
    assert k1 != k3

    fake_ct = SimpleNamespace(__version__="9.0")
    monkeypatch.setitem(sys.modules, "coremltools", fake_ct)

    export_calls = 0

    def _fake_export(_det_model: Any, output_path: Path, _imgsz: tuple[int, int], _batches: tuple[int, ...]) -> None:
        nonlocal export_calls
        export_calls += 1
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / "Manifest.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(coreml_mod, "_export_coreml_package", _fake_export)
    cache_dir = tmp_path / "derived"

    art1 = coreml_mod.prepare_layout_coreml_encoder(model_dir, det_model=object(), cache_dir=cache_dir)
    assert export_calls == 1
    assert Path(art1.path).is_dir()

    # Cache hit must not re-export even when det_model=None
    art2 = coreml_mod.prepare_layout_coreml_encoder(model_dir, det_model=None, cache_dir=cache_dir)
    assert export_calls == 1
    assert art2 == art1

    # Modifying weights invalidates cache key and triggers fresh export
    (model_dir / "model.safetensors").write_bytes(b"fake-weights-v2")
    art3 = coreml_mod.prepare_layout_coreml_encoder(model_dir, det_model=object(), cache_dir=cache_dir)
    assert export_calls == 2
    assert art3.cache_key != art1.cache_key

    # Corrupting manifest forces clean atomic rebuild
    manifest = Path(art3.path).with_suffix(".json")
    manifest.write_text("{corrupt", encoding="utf-8")
    art4 = coreml_mod.prepare_layout_coreml_encoder(model_dir, det_model=object(), cache_dir=cache_dir)
    assert export_calls == 3
    assert json.loads(manifest.read_text(encoding="utf-8"))["cache_key"] == art4.cache_key

    with pytest.raises(ValueError, match="divisible by 32"):
        coreml_mod.prepare_layout_coreml_encoder(model_dir, det_model=object(), imgsz=(801, 800), cache_dir=cache_dir)


def test_coreml_runner_batch_decomposition(monkeypatch: pytest.MonkeyPatch) -> None:
    seen_batches: list[int] = []

    class _FakeMLModel:
        def __init__(self, _path: str, compute_units: Any = None) -> None:
            self.compute_units = compute_units

        def predict(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            arr = inputs["pixel_values"]
            b = int(arr.shape[0])
            seen_batches.append(b)
            # Tag each sample with its mean pixel value so concatenation order is verified
            vals = arr[:, 0, 0, 0].reshape(b, 1, 1, 1)
            return {
                "fpn_p3": np.broadcast_to(vals, (b, 4, 4, 4)).copy(),
                "fpn_p4": np.broadcast_to(vals * 2.0, (b, 4, 2, 2)).copy(),
                "fpn_p5": np.broadcast_to(vals * 3.0, (b, 4, 1, 1)).copy(),
            }

    fake_ct = SimpleNamespace(
        ComputeUnit=SimpleNamespace(CPU_AND_NE="CPU_AND_NE"),
        models=SimpleNamespace(MLModel=_FakeMLModel),
    )
    monkeypatch.setitem(sys.modules, "coremltools", fake_ct)

    artifact = coreml_mod.CoreMLLayoutArtifact("/tmp/fake.mlpackage", "abc", (800, 800), (1, 2, 4, 8))
    runner = coreml_mod.CoreMLLayoutEncoderRunner(artifact)

    cases = [
        (1, [1]),
        (2, [2]),
        (3, [2, 1]),
        (5, [4, 1]),
        (7, [4, 2, 1]),
        (11, [8, 2, 1]),
        (16, [8, 8]),
    ]
    for total_b, expected_chunks in cases:
        seen_batches.clear()
        x = np.arange(total_b, dtype=np.float32).reshape(total_b, 1, 1, 1) * np.ones((1, 3, 4, 4), dtype=np.float32)
        p3, p4, p5 = runner.predict(x)
        assert seen_batches == expected_chunks
        assert p3.shape == (total_b, 4, 4, 4)
        np.testing.assert_allclose(p3[:, 0, 0, 0], np.arange(total_b, dtype=np.float32))
        np.testing.assert_allclose(p4[:, 0, 0, 0], np.arange(total_b, dtype=np.float32) * 2.0)
        np.testing.assert_allclose(p5[:, 0, 0, 0], np.arange(total_b, dtype=np.float32) * 3.0)


@pytest.mark.torch
@pytest.mark.parametrize(
    "exc",
    [
        ImportError("no coremltools"),
        TypeError("protobuf descriptor mismatch"),
        AssertionError("unsupported MIL op"),
        KeyError("missing frontend op"),
        AttributeError("torch export attr missing"),
    ],
)
def test_layout_model_falls_back_gracefully_when_coreml_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    import torch
    from mineru.model.layout import pp_doclayout_v4 as v4_mod
    from mineru.model.layout.pp_doclayout_v4_base import PP_DOCLAYOUT_V4_LABELS

    moved_to: list[str] = []
    stripped = False

    class _FakeDetModel:
        config = SimpleNamespace(id2label=dict(enumerate(PP_DOCLAYOUT_V4_LABELS)))

        def eval(self) -> "_FakeDetModel":
            return self

        def to(self, device: Any) -> "_FakeDetModel":
            moved_to.append(str(device))
            return self

    def _raise_prepare(*_args: Any, **_kwargs: Any) -> Any:
        raise exc

    def _mark_stripped(_model: Any) -> None:
        nonlocal stripped
        stripped = True

    monkeypatch.setattr(v4_mod, "coreml_ane_layout_enabled", lambda _dev: True)
    monkeypatch.setattr(
        v4_mod.PPDocLayoutV4ForObjectDetection,
        "from_pretrained",
        classmethod(lambda cls, *_args, **_kwargs: _FakeDetModel()),
    )
    monkeypatch.setattr(v4_mod, "prepare_layout_coreml_encoder", _raise_prepare)
    monkeypatch.setattr(v4_mod, "strip_unused_encoder_modules", _mark_stripped)
    monkeypatch.setattr(v4_mod, "load_preprocess_config", lambda _d: {"size": {"width": 800, "height": 800}})

    model = v4_mod.PPDocLayoutV4LayoutModel(str(tmp_path), device="cpu")
    assert model._ane_encoder is None
    assert model._manages_basic_lock is True
    assert stripped is False
    assert moved_to == ["cpu"]
    assert isinstance(torch.tensor(0), torch.Tensor)


@pytest.mark.torch
def test_layout_model_falls_back_when_coreml_smoke_predict_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mineru.model.layout import pp_doclayout_v4 as v4_mod
    from mineru.model.layout.pp_doclayout_v4_base import PP_DOCLAYOUT_V4_LABELS

    moved_to: list[str] = []
    stripped = False
    smoke_shapes: list[tuple[int, ...]] = []

    class _FakeDetModel:
        config = SimpleNamespace(id2label=dict(enumerate(PP_DOCLAYOUT_V4_LABELS)))

        def eval(self) -> "_FakeDetModel":
            return self

        def to(self, device: Any) -> "_FakeDetModel":
            moved_to.append(str(device))
            return self

    class _FailingRunner:
        def __init__(self, artifact: Any) -> None:
            self.artifact = artifact

        def predict(self, pixel_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            smoke_shapes.append(tuple(pixel_values.shape))
            raise RuntimeError("ANE runtime predict failed")

    def _mark_stripped(_model: Any) -> None:
        nonlocal stripped
        stripped = True

    monkeypatch.setattr(v4_mod, "coreml_ane_layout_enabled", lambda _dev: True)
    monkeypatch.setattr(
        v4_mod.PPDocLayoutV4ForObjectDetection,
        "from_pretrained",
        classmethod(lambda cls, *_args, **_kwargs: _FakeDetModel()),
    )
    monkeypatch.setattr(
        v4_mod,
        "prepare_layout_coreml_encoder",
        lambda *_a, **_kw: coreml_mod.CoreMLLayoutArtifact("/tmp/fake.mlpackage", "abc", (800, 800), (1, 2, 4, 8)),
    )
    monkeypatch.setattr(v4_mod, "CoreMLLayoutEncoderRunner", _FailingRunner)
    monkeypatch.setattr(v4_mod, "strip_unused_encoder_modules", _mark_stripped)
    monkeypatch.setattr(v4_mod, "load_preprocess_config", lambda _d: {"size": {"width": 800, "height": 800}})

    model = v4_mod.PPDocLayoutV4LayoutModel(str(tmp_path), device="cpu")
    assert smoke_shapes == [(1, 3, 800, 800)]
    assert model._ane_encoder is None
    assert model._manages_basic_lock is True
    assert stripped is False
    assert moved_to == ["cpu"]


@pytest.mark.torch
def test_pipelined_coreml_batch_predict_propagates_locks_and_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mineru.model.layout import pp_doclayout_v4 as v4_mod
    from mineru.model.layout.pp_doclayout_v4_base import LayoutPagePrediction

    events: list[tuple[str, Any]] = []

    class _FakeRunner:
        def predict(self, pixel_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            b = pixel_values.shape[0]
            events.append(("ane", b))
            z = np.zeros((b, 2, 2, 2), dtype=np.float32)
            return z, z, z

    def _fake_lock(group: str) -> AbstractContextManager[None]:
        @contextmanager
        def _cm() -> Iterator[None]:
            events.append(("lock", group))
            yield

        return _cm()

    monkeypatch.setattr(v4_mod, "basic_model_lock", _fake_lock)
    monkeypatch.setattr(
        v4_mod,
        "preprocess_layout_image",
        lambda img, imgsz, _scale: (np.full((3, 8, 8), float(img), dtype=np.float32), (100, 100 + int(img))),
    )
    warp_flags: list[bool] = []
    monkeypatch.setattr(
        v4_mod,
        "run_layout_decoder_tail",
        lambda _m, enc, _dev, *, include_warp: (warp_flags.append(include_warp) or SimpleNamespace(b=enc[0].shape[0])),
    )

    inst = object.__new__(v4_mod.PPDocLayoutV4LayoutModel)
    inst.device = "cpu"
    inst.imgsz = (800, 800)
    inst.rescale_factor = 1.0 / 255.0
    inst.use_paddlex_filter_boxes = True
    inst.model = object()
    inst._ane_encoder = _FakeRunner()
    inst._post_process_object_detection = lambda out, sizes: [{"w": s[1]} for s in sizes]
    inst._build_page_prediction = lambda pred, sz, use_paddlex_filter_boxes=True: LayoutPagePrediction(
        boxes=[{"w": pred["w"]}],
        image_size=sz,
        raw_prediction=pred,
        warp_params=None,
    )

    # Empty input
    assert inst.batch_predict([], batch_size=2) == []

    # batch_predict (txt mode -> include_warp=False)
    out_txt = inst.batch_predict([1, 2, 3, 4, 5], batch_size=2)
    assert out_txt == [[{"w": 101}], [{"w": 102}], [{"w": 103}], [{"w": 104}], [{"w": 105}]]
    assert warp_flags == [False, False, False]
    assert ("lock", "ane_layout") in events
    assert ("lock", "layout") in events

    # batch_predict_with_geometry (ocr mode -> include_warp=True)
    warp_flags.clear()
    out_ocr = inst.batch_predict_with_geometry([10, 20], batch_size=2)
    assert [p.boxes for p in out_ocr] == [[{"w": 110}], [{"w": 120}]]
    assert warp_flags == [True]


@pytest.mark.torch
def test_fusion_equivalence_synthetic_pp_doclayout_v4() -> None:
    """Verify FrozenBN, ConvNorm BN, encoder_input_proj BN, and RepVGG fusion exactness in FP32."""
    import torch
    from transformers.models.pp_doclayout_v4.configuration_pp_doclayout_v4 import PPDocLayoutV4Config
    from transformers.models.pp_doclayout_v4.modeling_pp_doclayout_v4 import PPDocLayoutV4ForObjectDetection

    torch.manual_seed(0)
    cfg = PPDocLayoutV4Config(
        backbone_config={
            "model_type": "hgnet_v2",
            "hidden_sizes": [16, 32, 64, 128],
            "stem_channels": [3, 8, 8],
            "stage_in_channels": [8, 16, 32, 64],
            "stage_mid_channels": [8, 16, 32, 32],
            "stage_out_channels": [16, 32, 64, 128],
            "stage_num_blocks": [1, 1, 1, 1],
            "stage_downsample": [False, True, True, True],
            "stage_light_block": [False, False, True, True],
            "stage_kernel_size": [3, 3, 5, 5],
            "stage_numb_of_layers": [1, 1, 1, 1],
            "out_indices": [2, 3, 4],
            "out_features": ["stage2", "stage3", "stage4"],
        },
        encoder_in_channels=[32, 64, 128],
        encoder_hidden_dim=32,
        encoder_ffn_dim=64,
        encoder_attention_heads=4,
        encoder_layers=1,
        decoder_in_channels=[32, 32, 32],
        hidden_size=32,
        decoder_layers=1,
        decoder_attention_heads=4,
        decoder_ffn_dim=64,
        global_pointer_head_size=16,
        num_queries=10,
        id2label={i: f"c{i}" for i in range(5)},
        label2id={f"c{i}": i for i in range(5)},
        deform_pred=True,
        deform_conv_width=16,
        eval_size=None,
    )
    orig = PPDocLayoutV4ForObjectDetection(cfg).eval()
    # Populate non-trivial running stats & weights so FrozenBN and BN fusion are exercised.
    for mod in orig.modules():
        if hasattr(mod, "running_mean") and mod.running_mean is not None:
            mod.running_mean.copy_(torch.randn_like(mod.running_mean) * 0.2)
            mod.running_var.copy_(torch.rand_like(mod.running_var) + 0.5)
        if hasattr(mod, "weight") and mod.weight is not None and mod.weight.ndim == 1:
            mod.weight.data.copy_(torch.rand_like(mod.weight) + 0.5)
        if hasattr(mod, "bias") and mod.bias is not None and mod.bias.ndim == 1:
            mod.bias.data.copy_(torch.randn_like(mod.bias) * 0.1)

    fused = copy.deepcopy(orig).eval()
    counts = coreml_mod.fuse_pp_doclayout_v4_encoder(fused, imgsz=(256, 256))
    assert counts["frozen_bn"] > 0
    assert counts["conv_norm_bn"] > 0
    assert counts["proj_bn"] == 3
    assert counts["repvgg"] > 0

    with torch.no_grad():
        x = torch.randn(2, 3, 256, 256)
        f_orig = orig.model.backbone.model(x).feature_maps
        p_orig = [orig.model.encoder_input_proj[i](t) for i, t in enumerate(f_orig)]
        e_orig = orig.model.encoder(p_orig).last_hidden_state

        f_fused = fused.model.backbone.model(x).feature_maps
        p_fused = [fused.model.encoder_input_proj[i](t) for i, t in enumerate(f_fused)]
        e_fused = fused.model.encoder(p_fused).last_hidden_state

        for a, b in zip(e_orig, e_fused, strict=True):
            assert float((a - b).abs().max()) < 1e-4

        # Verify run_layout_decoder_tail matches full model forward on identical encoder features
        full_out = orig(pixel_values=x)
        tail_exact = coreml_mod.run_layout_decoder_tail(
            orig,
            tuple(t.numpy() for t in e_orig),
            device="cpu",
            include_warp=True,
        )
        assert float((full_out.logits - tail_exact.logits).abs().max()) < 1e-6
        assert float((full_out.pred_boxes - tail_exact.pred_boxes).abs().max()) < 1e-6
        assert float((full_out.relative_order_logits - tail_exact.relative_order_logits).abs().max()) < 1e-6
        assert float((full_out.successor_order_logits - tail_exact.successor_order_logits).abs().max()) < 1e-6
        assert full_out.warp_params is not None and tail_exact.warp_params is not None
        assert float((full_out.warp_params - tail_exact.warp_params).abs().max()) < 1e-6

        # Verify strip_unused_encoder_modules preserves decoder_input_proj numerics and drops encoder
        proj_orig = [orig.model.decoder_input_proj[i](t) for i, t in enumerate(e_orig)]
        coreml_mod.strip_unused_encoder_modules(fused)
        assert fused.model.backbone is None
        assert fused.model.encoder is None
        assert fused.model.encoder_input_proj is None
        proj_fused = [fused.model.decoder_input_proj[i](t) for i, t in enumerate(e_orig)]
        for a, b in zip(proj_orig, proj_fused, strict=True):
            assert float((a - b).abs().max()) < 1e-5

        # Verify include_warp=False skips deform_head while preserving detection outputs
        tail_with_warp = coreml_mod.run_layout_decoder_tail(
            fused,
            tuple(t.numpy() for t in e_fused),
            device="cpu",
            include_warp=True,
        )
        tail_no_warp = coreml_mod.run_layout_decoder_tail(
            fused,
            tuple(t.numpy() for t in e_fused),
            device="cpu",
            include_warp=False,
        )
        assert tail_with_warp.warp_params is not None
        assert tail_no_warp.warp_params is None
        assert float((tail_with_warp.logits - tail_no_warp.logits).abs().max()) == 0.0
        assert float((tail_with_warp.pred_boxes - tail_no_warp.pred_boxes).abs().max()) == 0.0
