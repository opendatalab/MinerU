"""核对表格 OCR 资源、方向分类、结构识别与正文的缓存边界。"""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from mineru.model import download, registry
from mineru.model.ocr import pp_ocr_v6_onnx
from mineru.model.runtime import hybrid
from mineru.model.runtime.contracts import AtomicModelName
from mineru.model.runtime.device_state import model_device_scope
from mineru.model.runtime.device_types import OnnxSelection, RuntimeDevice
from mineru.model.runtime.webgpu import WebGPUDevice


@pytest.mark.parametrize("accelerated", [False, True])
def test_orientation_and_structure_share_small_det(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, accelerated: bool) -> None:
    """走真实原子模型创建与缓存，仅替换需读取权重的底层会话。"""
    from mineru.model.table.rec.lynxtsr import main as lynx
    from mineru.model.table.rec.unet_table import main as wired

    repo = registry.MINERU_4_MODELS_ONNX
    monkeypatch.setattr(download.get_config().model, "base_dir", str(tmp_path))
    monkeypatch.setattr(download.ModelPath, "ensure", download.ModelPath.local_path)
    monkeypatch.setattr(hybrid.AtomModelSingleton, "_models", {})
    monkeypatch.setattr(hybrid.HybridLocalModelContext, "get_layout_model", Mock())
    monkeypatch.setattr(lynx, "table_ort_session", Mock())
    monkeypatch.setattr(wired, "TSRUnet", Mock())
    detector = Mock(side_effect=[object(), object(), object()])
    monkeypatch.setattr(pp_ocr_v6_onnx, "TextDetectorONNX", detector)
    monkeypatch.setattr(pp_ocr_v6_onnx, "TextRecognizerONNX", Mock())
    selection = OnnxSelection("gpu", WebGPUDevice(0x8086, 0x7D51), backend="webgpu") if accelerated else OnnxSelection()
    with model_device_scope(RuntimeDevice(selection)):
        ctx = hybrid.HybridLocalModelContext(small_backend="onnx", device="cpu")
    body_path = repo.table_det.local_path() if accelerated else repo.ocr_det.local_path()
    assert detector.call_count == 1
    assert detector.call_args.kwargs["model_path"] == str(body_path)
    assert detector.call_args.kwargs["model_kind"] == "ocr_det"
    assert detector.call_args.kwargs["unclip_ratio"] == 1.5
    assert ctx.ocr_model.enable_merge_det_boxes
    orientation = ctx.table_orientation_cls_model
    assert orientation.ocr_engine is ctx.table_ocr_model
    assert ctx.wired_table_model.ocr_engine is ctx.lynx_table_model.ocr_engine is ctx.table_ocr_model
    assert not ctx.table_ocr_model.enable_merge_det_boxes
    assert ctx.ocr_model is not ctx.table_ocr_model
    assert detector.call_count == 2
    args = detector.call_args.kwargs
    assert args["model_path"] == str(repo.table_det.local_path())
    assert args["model_kind"] == "table_det"
    assert (args["box_thresh"], args["unclip_ratio"]) == (0.5, 1.6)
    # 即使正文调用者传入相同 DB 参数，缓存也不能跨用途复用检测器。
    text = ctx.get_ocr_model(det_db_box_thresh=0.5, det_db_unclip_ratio=1.6, enable_merge_det_boxes=False)
    assert text is not ctx.table_ocr_model
    assert detector.call_args.kwargs["model_path"] == str(body_path)
    assert detector.call_args.kwargs["model_kind"] == "ocr_det"


@pytest.mark.torch
def test_torch_table_ocr_weight_selection(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Torch 表格初始化只取 Small Det 和 Small Rec，正文与印章保持各自权重。"""
    pytest.importorskip("torch")
    from mineru.model.ocr import pytorch_paddle
    from mineru.model.runtime import cpu_threads

    repo = registry.MINERU_4_MODELS_TORCH
    monkeypatch.setattr(download.get_config().model, "base_dir", str(tmp_path))
    monkeypatch.setattr(cpu_threads, "initialize_torch_threads", Mock())
    names = []

    def ensure(path: download.ModelPath) -> Path:
        """记录精确下载路径，仅允许访问 Torch 仓库。"""
        assert path.repo is repo
        names.append(path.name)
        return path.local_path()

    monkeypatch.setattr(download.ModelPath, "ensure", ensure)
    build = Mock(return_value=None)
    monkeypatch.setattr(pytorch_paddle.TextSystem, "__init__", build)
    table = hybrid.atom_model_init(AtomicModelName.TableOCR, small_backend="torch", device="cpu")
    assert names == ["table_det", "ocr_rec"]
    assert not table.enable_merge_det_boxes
    args = build.call_args.args[0]
    assert args.det_model_path == str(repo.table_det.local_path())
    assert (args.det_db_box_thresh, args.det_db_unclip_ratio) == (0.5, 1.6)
    for device, lang, detector in (
        ("cpu", "ch", "ocr_det"),
        ("cuda:0", "ch", "table_det"),
        ("mps", "ch", "table_det"),
        ("cpu", "seal", "seal_det"),
        ("cuda:0", "seal", "seal_det"),
    ):
        names.clear()
        hybrid.atom_model_init(AtomicModelName.OCR, small_backend="torch", device=device, lang=lang)
        assert names == [detector, "ocr_rec"]


@pytest.mark.usefixtures("tiny_model_release")
def test_old_ocr_directory_does_not_cover_missing_small_det(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """旧 OCR 目录即便已有完备标记，也必须单独确认新增的 Small Det 文件。"""
    repo = registry.MINERU_4_MODELS_TORCH
    monkeypatch.setattr(download.get_config().model, "base_dir", str(tmp_path))
    root = repo.ocr_det.local_path().parent
    root.mkdir(parents=True)
    files = {}
    for item in (repo.ocr_det, repo.ocr_rec, repo.seal_det):
        item.local_path().write_bytes(b"x")
        files[item.local_path().name] = 1
    (root / download.MODEL_COMPLETE_MARKER).write_text(json.dumps({"version": 1, "files": files}))
    assert download.model_path_exists(repo.ocr_det)
    assert repo.table_det.relative_path in download.verify_model_repo(repo).missing_paths
    repo.table_det.local_path().write_bytes(b"x")
    assert download.model_path_exists(repo.table_det)
