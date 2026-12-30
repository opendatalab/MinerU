"""验证 Apple Silicon 视觉模型融合、Metal FP16 检测内核、异步管线与零多余拷贝优化。"""

# ruff: noqa: E402
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

pytestmark = pytest.mark.torch
torch = pytest.importorskip("torch")

from mineru.backend.analysis.pdf.formulas import _apply_medium_formula_number_ocr
from mineru.backend.analysis.pdf.images import crop_img
from mineru.backend.analysis.pdf.ocr import _collect_ocr_det_crops
from mineru.model._internal.pytorchocr.data.imaug.operators import NormalizeImage
from mineru.model._internal.pytorchocr.modeling.backbones.rec_lcnetv4 import PPLCNetV4ConvLayer, PPLCNetV4LargeStem
from mineru.model._internal.pytorchocr.modeling.det_mps import (
    _MPSConv,
    can_use_mps_det_fp16,
    normalize_hwc_u8_to_chw_f16,
    prepare_mps_detector,
)
from mineru.model._internal.pytorchocr.modeling.heads.det_db_head import PPOCRV6DBConvBatchnormLayer
from mineru.model._internal.pytorchocr.modeling.necks.rnn import LightSVTRConvLayer
from mineru.model.layout.pp_doclayout_v4 import (
    PPDocLayoutV4LayoutModel,
    _FusedRepVggBlock,
    _MpsFp16Submodule,
    _OptionalDeformHead,
    _SKIP_DEFORM_HEAD,
    _cast_outputs_to_fp32,
    _fuse_layout_model,
)
from mineru.model.ocr.image import (
    get_rotate_crop_image_for_text_rec,
    mask_formula_regions_for_ocr_det,
    rgb_to_bgr,
)
from mineru.types import RAW_FORMULA_NUMBER


class _SyntheticFrozenBatchNorm2d(torch.nn.Module):
    """模拟 Transformers 冻结批归一化模块。"""

    def __init__(self, channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.register_buffer("weight", torch.empty(channels).uniform_(0.5, 1.5))
        self.register_buffer("bias", torch.empty(channels).normal_(0.0, 0.2))
        self.register_buffer("running_mean", torch.empty(channels).normal_(0.0, 0.5))
        self.register_buffer("running_var", torch.empty(channels).uniform_(0.2, 2.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.weight * torch.rsqrt(self.running_var + self.eps)
        return x * scale.reshape(1, -1, 1, 1) + (self.bias - self.running_mean * scale).reshape(1, -1, 1, 1)


class _ConvNormAct(torch.nn.Module):
    """模拟 PP-DocLayoutV4 中的 Conv+BN 子层。"""

    def __init__(self, in_ch: int, out_ch: int, k: int, pad: int) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(in_ch, out_ch, k, padding=pad, bias=False)
        self.norm = torch.nn.BatchNorm2d(out_ch)
        self.activation = torch.nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.norm(self.conv(x)))


class PPDocLayoutV4RepVggBlock(torch.nn.Module):
    """模拟 PP-DocLayoutV4RepVggBlock 的 3×3 + 1×1 双分支结构。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = _ConvNormAct(channels, channels, 3, 1)
        self.conv2 = _ConvNormAct(channels, channels, 1, 0)
        self.activation = torch.nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.conv1(x) + self.conv2(x))


class _SyntheticLayoutInner(torch.nn.Module):
    """模拟含冻结 BN、RepVGG 块、backbone/encoder 和 deform_head 的布局主干。"""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, 3, padding=1, bias=False),
            _SyntheticFrozenBatchNorm2d(8),
        )
        self.encoder = PPDocLayoutV4RepVggBlock(8)
        self.deform_head = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(8, 5))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        feat = self.encoder(self.backbone(x))
        return feat, self.deform_head(feat)


class _SyntheticLayoutWrapper(torch.nn.Module):
    """包裹内部布局模型以匹配 Transformers 外层 `.model` 结构。"""

    def __init__(self) -> None:
        super().__init__()
        self.model = _SyntheticLayoutInner()


def test_layout_fusion_repvgg_and_optional_deform_head() -> None:
    """验证布局 FrozenBN/BN 融合、RepVGG 重参数化精度等价以及几何头上下文跳过。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        reference = _SyntheticLayoutWrapper().eval()
        for mod in reference.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.normal_()
                mod.running_var.uniform_(0.2, 2.0)
        fused = deepcopy(reference)
        _fuse_layout_model(fused, enable_mps_fp16_encoder=False)

        assert isinstance(fused.model.encoder, _FusedRepVggBlock)
        assert isinstance(fused.model.deform_head, _OptionalDeformHead)
        assert not isinstance(fused.model.backbone, _MpsFp16Submodule)
        assert not any(isinstance(m, (torch.nn.BatchNorm2d, _SyntheticFrozenBatchNorm2d)) for m in fused.modules())

        x = torch.randn(2, 3, 12, 16)
        with torch.inference_mode():
            ref_feat, ref_warp = reference.model(x)
            fused_feat, fused_warp = fused.model(x)
            torch.testing.assert_close(fused_feat, ref_feat, rtol=1e-5, atol=1e-5)
            assert fused_warp is not None
            torch.testing.assert_close(fused_warp, ref_warp, rtol=1e-5, atol=1e-5)

            token = _SKIP_DEFORM_HEAD.set(True)
            try:
                skip_feat, skip_warp = fused.model(x)
            finally:
                _SKIP_DEFORM_HEAD.reset(token)
            torch.testing.assert_close(skip_feat, ref_feat, rtol=1e-5, atol=1e-5)
            assert skip_warp is None

        # 验证启用 MPS 编码器半精度时仅包装 backbone 与 encoder，且输出提升工具支持嵌套容器。
        mps_wrapped = deepcopy(reference)
        _fuse_layout_model(mps_wrapped, enable_mps_fp16_encoder=True)
        assert isinstance(mps_wrapped.model.backbone, _MpsFp16Submodule)
        assert isinstance(mps_wrapped.model.encoder, _MpsFp16Submodule)
        assert isinstance(mps_wrapped.model.encoder.module, _FusedRepVggBlock)

        mixed = {
            "a": torch.ones(2, dtype=torch.float16),
            "b": (torch.ones(1, dtype=torch.bfloat16), torch.ones(1, dtype=torch.int64)),
            "c": [torch.ones(1, dtype=torch.float16)],
        }
        casted = _cast_outputs_to_fp32(mixed)
        assert casted["a"].dtype == torch.float32
        assert casted["b"][0].dtype == torch.float32
        assert casted["b"][1].dtype == torch.int64
        assert casted["c"][0].dtype == torch.float32

        # 非有限 BN 统计值必须保持未融合。
        bad = deepcopy(reference)
        bad.model.backbone[1].running_var.fill_(float("nan"))
        _fuse_layout_model(bad, enable_mps_fp16_encoder=False)
        assert isinstance(bad.model.backbone[1], _SyntheticFrozenBatchNorm2d)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_layout_postprocess_casts_low_precision_outputs(dtype: torch.dtype) -> None:
    """验证半精度（FP16/BF16）布局输出在转 numpy 前先提升为 FP32。"""
    outputs = SimpleNamespace(
        logits=torch.zeros((1, 4, 25), dtype=dtype),
        pred_boxes=torch.full((1, 4, 10), 0.5, dtype=dtype),
        relative_order_logits=torch.zeros((1, 4, 4), dtype=dtype),
        successor_order_logits=torch.zeros((1, 4, 4), dtype=dtype),
        warp_params=torch.zeros((1, 5), dtype=dtype),
    )
    preds = PPDocLayoutV4LayoutModel._post_process_object_detection(outputs, [(100, 80)])
    assert len(preds) == 1
    assert preds[0]["warp_params"].dtype == np.float32


def test_can_use_mps_det_fp16_safety_guards() -> None:
    """验证仅完成 BN 融合且参数数值在安全范围内的 _MPSConv 检测器允许启用 FP16。"""
    net_unfused = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 1), torch.nn.BatchNorm2d(8)).eval()
    assert not can_use_mps_det_fp16(net_unfused)

    net_no_mps = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 1)).eval()
    assert not can_use_mps_det_fp16(net_no_mps)

    stem = PPLCNetV4LargeStem([3, 16, 32]).eval()
    net_safe = torch.nn.ModuleList([stem]).eval()
    prepare_mps_detector(net_safe)
    assert can_use_mps_det_fp16(net_safe)

    # 超出阈值的大权重必须回退 FP32。
    first_mps = next(m for m in net_safe.modules() if isinstance(m, _MPSConv))
    with torch.no_grad():
        first_mps.weight.fill_(2048.0)
    assert not can_use_mps_det_fp16(net_safe)

    with torch.no_grad():
        first_mps.weight.fill_(float("nan"))
    assert not can_use_mps_det_fp16(net_safe)


def test_rec_ppocrv6_conv_bn_fusion_matches_reference() -> None:
    """验证 PPLCNetV4ConvLayer 与 LightSVTRConvLayer 融合 BN 后的数值等价性。"""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        lc = PPLCNetV4ConvLayer(8, 16, kernel_size=3, stride=1).eval()
        svtr = LightSVTRConvLayer(16, 16, kernel_size=(3, 3)).eval()
        for mod in (lc, svtr):
            mod.normalization.running_mean.normal_()
            mod.normalization.running_var.uniform_(0.2, 2.0)
        net_ref = torch.nn.Sequential(lc, svtr).eval()
        net_fused = deepcopy(net_ref)
        for mod in net_fused.modules():
            if isinstance(mod, (PPLCNetV4ConvLayer, LightSVTRConvLayer)) and isinstance(
                mod.normalization, torch.nn.BatchNorm2d
            ):
                mod.convolution = torch.nn.utils.fuse_conv_bn_eval(mod.convolution, mod.normalization)
                mod.normalization = torch.nn.Identity()
        assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in net_fused.modules())
        x = torch.randn(2, 8, 12, 24)
        with torch.inference_mode():
            torch.testing.assert_close(net_fused(x), net_ref(x), rtol=1e-5, atol=1e-5)


def test_mask_in_place_and_single_alloc_det_crop_match_reference() -> None:
    """验证公式遮罩原地模式与一步 BGR 裁片与原始两步拷贝逐像素一致。"""
    rng = np.random.default_rng(19)
    rgb_page = rng.integers(0, 256, size=(200, 180, 3), dtype=np.uint8)
    mask_boxes = [{"bbox": [60, 60, 90, 80]}]

    base = rgb_to_bgr(rgb_page[:80, :80])
    out_copy = mask_formula_regions_for_ocr_det(base, mask_boxes, in_place=False)
    assert not np.array_equal(base[60:80, 60:80], out_copy[60:80, 60:80])
    base_mut = base.copy()
    out_inplace = mask_formula_regions_for_ocr_det(base_mut, mask_boxes, in_place=True)
    assert out_inplace is base_mut
    np.testing.assert_array_equal(out_inplace, out_copy)

    block = {"type": "text", "bbox": [0.1, 0.2, 0.6, 0.7]}
    _, crops = _collect_ocr_det_crops([rgb_page], [[block]], [[]], {"text"}, need_rec_img=False)
    assert len(crops) == 1

    # 对比原 crop_img + rgb_to_bgr 路径。
    h, w = rgb_page.shape[:2]
    px_block = {"bbox": [int(0.1 * w), int(0.2 * h), int(0.6 * w), int(0.7 * h)]}
    ref_crop, ref_useful = crop_img(px_block, rgb_page, crop_paste_x=50, crop_paste_y=50)
    ref_bgr = rgb_to_bgr(ref_crop)
    np.testing.assert_array_equal(crops[0].bgr_image, ref_bgr)
    assert crops[0].useful_list == ref_useful


def test_formula_number_ocr_skips_empty_pages_and_matches_crop() -> None:
    """验证公式编号 OCR 跳过无编号页且裁图与整页 rgb_to_bgr + 旋转裁图一致。"""
    rng = np.random.default_rng(29)
    empty_page = rng.integers(0, 256, size=(120, 100, 3), dtype=np.uint8)
    page_with_num = rng.integers(0, 256, size=(120, 100, 3), dtype=np.uint8)
    # 同时覆盖横向与竖长公式编号框。
    horiz_box = [0.6, 0.2, 0.9, 0.35]
    vert_box = [0.1, 0.1, 0.2, 0.6]
    model_list = [
        [{"type": "text", "bbox": [0.1, 0.1, 0.5, 0.5]}],
        [
            {"type": RAW_FORMULA_NUMBER, "bbox": horiz_box},
            {"type": RAW_FORMULA_NUMBER, "bbox": vert_box},
        ],
    ]
    captured_crops: list[np.ndarray] = []

    class _FakeOcr:
        def ocr(self, crops: list[np.ndarray], **_kwargs: object) -> tuple[list[tuple[str, float]]]:
            captured_crops.extend(crops)
            return ([("(1)", 0.99), ("(2)", 0.98)],)

    ctx = SimpleNamespace(ocr_model=_FakeOcr())
    _apply_medium_formula_number_ocr(ctx, model_list, [empty_page, page_with_num])

    assert len(captured_crops) == 2
    assert model_list[1][0]["content"] == "(1)"
    assert model_list[1][1]["content"] == "(2)"

    # 对比原全页 rgb_to_bgr + get_rotate_crop_image_for_text_rec 结果。
    full_bgr = rgb_to_bgr(page_with_num)
    for box, actual in zip((horiz_box, vert_box), captured_crops, strict=True):
        x0, y0, x1, y1 = int(box[0] * 100), int(box[1] * 120), int(box[2] * 100), int(box[3] * 120)
        quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
        expected = get_rotate_crop_image_for_text_rec(full_bgr, quad)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="需要真实 Apple GPU")
def test_mps_det_fp16_kernels_and_u8_normalize_match_fp32() -> None:
    """在真实 MPS 上覆盖全部 FP16 Metal 分支（simd pointwise/any/conv、TG dw 3×3/7×7、dw x4、upsample、u8 归一化）。"""
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(31)
        reference = torch.nn.ModuleList(
            [
                PPLCNetV4LargeStem([3, 16, 24]),
                torch.nn.Conv2d(24, 6, 1),
                torch.nn.Conv2d(32, 64, 1, bias=False),
                torch.nn.Conv2d(48, 24, 3, stride=2, padding=1),
                torch.nn.Conv2d(96, 24, 3, stride=1, padding=1),
                torch.nn.Conv2d(24, 12, 2, stride=1, padding=0),
                torch.nn.Conv2d(48, 48, 3, stride=1, padding=1, groups=48),
                torch.nn.Conv2d(48, 48, 3, stride=2, padding=1, groups=48),
                torch.nn.Conv2d(64, 64, 5, stride=1, padding=2, groups=64),
                torch.nn.Conv2d(96, 96, 7, stride=1, padding=3, groups=96),
                PPOCRV6DBConvBatchnormLayer(24, 24, 2, stride=2, convolution_transpose=True),
                torch.nn.ConvTranspose2d(24, 1, 2, stride=2),
            ]
        ).eval()
        for layer in reference.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.running_mean.normal_()
                layer.running_var.uniform_(0.2, 2.0)

        optimized = deepcopy(reference)
        prepare_mps_detector(optimized)
        assert can_use_mps_det_fp16(optimized)
        optimized.to(device="mps:0", dtype=torch.float16)

        in_channels = (3, 24, 32, 48, 96, 24, 48, 48, 64, 96, 24, 24)
        for batch, height, width in ((2, 17, 35), (3, 16, 16), (2, 2, 2)):
            for ch, orig, conv in zip(in_channels, reference, optimized, strict=True):
                x_fp32 = torch.randn(batch, ch, height, width)
                expected = orig(x_fp32)
                actual = conv(x_fp32.to(device="mps", dtype=torch.float16))
                assert actual.dtype == torch.float16 and actual.device.type == "mps"
                torch.testing.assert_close(actual.float().cpu(), expected, rtol=2e-2, atol=2e-2)

        # 覆盖 SE 1×1 与未对齐 storage_offset 切片路径。
        se_ref = torch.nn.Conv2d(24, 6, 1).eval()
        se_mps = _MPSConv(se_ref).to(device="mps", dtype=torch.float16)
        x_se = torch.randn(4, 24, 1, 1)
        se_actual = se_mps(x_se.to("mps", dtype=torch.float16)).float().cpu()
        torch.testing.assert_close(se_actual, se_ref(x_se), rtol=2e-2, atol=2e-2)

        pw_ref = torch.nn.Conv2d(12, 20, 1).eval()
        pw_mps = _MPSConv(pw_ref).to(device="mps", dtype=torch.float16)
        unaligned = torch.randn(12 * 8 + 1, dtype=torch.float16, device="mps")[1:].view(1, 12, 2, 4)
        torch.testing.assert_close(pw_mps(unaligned).float().cpu(), pw_ref(unaligned.float().cpu()), rtol=2e-2, atol=2e-2)

        # 覆盖 Metal uint8 -> FP16 CHW 归一化内核。
        norm = NormalizeImage(order="hwc")
        rng = np.random.default_rng(37)
        u8_batch = rng.integers(0, 256, size=(2, 33, 47, 3), dtype=np.uint8)
        expected_chw = np.stack([norm.to_chw(im) for im in u8_batch], axis=0)
        params = torch.tensor(
            [*norm.scale.reshape(3).tolist(), *norm.mean.reshape(3).tolist()],
            device="mps",
            dtype=torch.float32,
        )
        actual_f16 = normalize_hwc_u8_to_chw_f16(torch.from_numpy(u8_batch).to("mps"), params)
        assert actual_f16.dtype == torch.float16 and actual_f16.shape == (2, 3, 33, 47)
        torch.testing.assert_close(actual_f16.float().cpu(), torch.from_numpy(expected_chw), rtol=2e-3, atol=3e-3)


def test_detector_deferred_pipeline_and_readonly_u8_input(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证异步多桶回读管线（超过 max_in_flight=3 桶）与单图结果一致，并兼容只读 uint8 数组。"""
    from unittest.mock import Mock

    from mineru.model._internal.pytorchocr import base_ocr_v20
    from mineru.model._internal.pytorchocr.infer import pytorchocr_utility
    from mineru.model._internal.pytorchocr.infer.predict_det import TextDetector

    class _DummyDetNet(torch.nn.Module):
        def __init__(self, _cfg: dict[str, object], **_kw: object) -> None:
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def to(self, device: object = None, *, dtype: torch.dtype | None = None) -> "_DummyDetNet":
            return super().to(dtype=dtype) if dtype is not None else self

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            # 返回高于阈值的常量概率图以便 DBPostProcess 产出稳定检测框。
            b, _, h, w = x.shape
            return {"maps": torch.full((b, 1, h, w), 0.9, dtype=torch.float32)}

    monkeypatch.setattr(base_ocr_v20, "BaseModel", _DummyDetNet)
    monkeypatch.setattr(pytorchocr_utility, "get_arch_config", Mock(return_value={}))
    monkeypatch.setattr(base_ocr_v20.BaseOCRV20, "load_pytorch_weights", Mock())
    args = pytorchocr_utility.init_args().parse_args([])
    args.device = "cpu"
    detector = TextDetector(args)

    # 构造 5 个不同尺寸桶（> max_in_flight=3），覆盖异步排队与尾部排空路径。
    shapes = [(32, 64), (64, 64), (32, 96), (64, 96), (96, 64), (32, 64)]
    images = [np.full((h, w, 3), 200, dtype=np.uint8) for h, w in shapes]
    singles = [detector(im)[0] for im in images]

    # 模拟加速器 prefetch=True 且仍运行在 CPU 张量上，验证异步管线逻辑与顺序回填。
    monkeypatch.setattr(detector, "device", "cuda:0")
    monkeypatch.setattr(
        detector,
        "_run_det_forward",
        lambda arr, *, non_blocking=False: detector.net(torch.from_numpy(arr)),
    )
    batched = detector.batch_predict(images, max_batch_size=1)
    for single, (boxes, _elapsed) in zip(singles, batched, strict=True):
        np.testing.assert_array_equal(single, boxes)

    # 验证只读 uint8 图像进入 MPS u8 快速缩放路径时不触发写权限异常。
    detector._mps_u8_norm_params = torch.zeros(6, dtype=torch.float32)
    ro_img = np.full((50, 70, 3), 128, dtype=np.uint8)
    ro_img.setflags(write=False)
    resized_u8, shape, ori_shape = detector._preprocess_det_image(ro_img)
    assert resized_u8.dtype == np.uint8 and resized_u8.shape == (64, 64, 3)
    assert ori_shape == (50, 70, 3)
    assert tuple(shape[:2]) == (50.0, 70.0)


@pytest.mark.accelerator
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="需要真实 Apple GPU")
def test_mps_detector_deferred_pipeline_keeps_host_buffers_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    """在真实 MPS 上验证多桶 non_blocking 管线持续保活 batch_tensor 直至回读，且异常退出先同步再释放。"""
    import gc
    from unittest.mock import Mock

    from mineru.model._internal.pytorchocr import base_ocr_v20
    from mineru.model._internal.pytorchocr.infer import pytorchocr_utility
    from mineru.model._internal.pytorchocr.infer.predict_det import TextDetector

    class _MpsSignalDetNet(torch.nn.Module):
        """使用真实 _MPSConv 将输入亮暗空间结构映射为概率图，暴露任何宿主输入内存破坏。"""

        def __init__(self, _cfg: dict[str, object], **_kw: object) -> None:
            super().__init__()
            conv = torch.nn.Conv2d(3, 1, 1, bias=True)
            with torch.no_grad():
                conv.weight.fill_(1.0)
                conv.bias.fill_(0.0)
            self.conv = conv

        def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
            # 将通道均值经 sigmoid 映射到 [0, 1]，只在亮块区域超过 DB 阈值。
            return {"maps": torch.sigmoid(self.conv(x))}

    monkeypatch.setattr(base_ocr_v20, "BaseModel", _MpsSignalDetNet)
    monkeypatch.setattr(pytorchocr_utility, "get_arch_config", Mock(return_value={"Head": {"mode": "ppocrv6"}}))
    monkeypatch.setattr(base_ocr_v20.BaseOCRV20, "load_pytorch_weights", Mock())
    args = pytorchocr_utility.init_args().parse_args([])
    args.device = "mps"
    detector = TextDetector(args)
    assert detector.ocr_inference_dtype == torch.float16
    assert detector._mps_u8_norm_params is not None

    # 构造 6 个不同尺寸、亮块位置各异的大图桶（> max_in_flight=3），覆盖跨桶重绑定与内存回收压力。
    shapes = [(160, 224), (192, 256), (224, 192), (160, 288), (256, 224), (192, 320)]
    images: list[np.ndarray] = []
    for idx, (h, w) in enumerate(shapes):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        y0, x0 = 24 + idx * 12, 24 + idx * 16
        img[y0 : y0 + 48, x0 : x0 + 64] = 255
        images.append(img)

    singles = [detector(im)[0] for im in images]
    assert all(len(boxes) > 0 for boxes in singles)

    orig_forward = detector._run_det_forward

    def _forward_with_host_churn(batch_tensor: np.ndarray, *, non_blocking: bool = False) -> object:
        outputs = orig_forward(batch_tensor, non_blocking=non_blocking)
        # 模拟后续迭代分配并覆盖大量临时宿主内存，验证已入队桶的 batch_tensor 未被提前释放。
        _churn = np.full_like(batch_tensor, 0)
        del _churn
        gc.collect()
        return outputs

    monkeypatch.setattr(detector, "_run_det_forward", _forward_with_host_churn)
    batched = detector.batch_predict(images, max_batch_size=1)
    for single, (boxes, _elapsed) in zip(singles, batched, strict=True):
        np.testing.assert_array_equal(single, boxes)

    # 验证中途异常时 finally 先同步 MPS 再清空 pending。
    sync_calls = 0
    orig_sync = torch.mps.synchronize

    def _counted_sync() -> None:
        nonlocal sync_calls
        sync_calls += 1
        orig_sync()

    monkeypatch.setattr(torch.mps, "synchronize", _counted_sync)
    call_idx = 0

    def _fail_on_third(batch_tensor: np.ndarray, *, non_blocking: bool = False) -> object:
        nonlocal call_idx
        call_idx += 1
        if call_idx == 3:
            raise RuntimeError("injected-mid-pipeline-error")
        return orig_forward(batch_tensor, non_blocking=non_blocking)

    monkeypatch.setattr(detector, "_run_det_forward", _fail_on_third)
    with pytest.raises(RuntimeError, match="injected-mid-pipeline-error"):
        detector.batch_predict(images, max_batch_size=1)
    assert sync_calls >= 1
