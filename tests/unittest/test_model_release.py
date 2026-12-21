"""4.5 发行清单、旧目录复用和单图迁移的端到端约束。"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from mineru.model import _release, download, registry
from mineru.model._mfr_templates import GraphTemplate
from mineru.model.runtime import hybrid

ONNX = registry.MINERU_4_MODELS_ONNX
TORCH = registry.MINERU_4_MODELS_TORCH


@pytest.mark.parametrize("repo", [ONNX, TORCH])
def test_release_covers_exact_registry(repo: download.ModelRepo) -> None:
    """两个后端的发布清单不遗漏注册资源，也不附带客户端用不到的权重。"""
    assert _release.requested_files(repo.name, list(repo.paths.values())) == _release.manifest(repo.name)
    assert repo.legacy_name not in registry.model_repo_names()
    assert all(repo_id.endswith("/" + repo.name) for repo_id in repo.repos.values())
    for stage in ("encoder", "decoder"):
        name = f"{stage}.onnx"
        fp32 = GraphTemplate.load(name)
        fp16 = GraphTemplate.load(f"{stage}.fp16.onnx")
        assert fp32.source == "PP-FormulaNet_plus-M.onnx"
        assert fp32.target_sha == fp16.source_sha == _release.manifest(ONNX.name)[f"MFR/pp_formulanet_plus_m/{name}"][1]
        assert not fp32.fp16 and fp16.fp16 and fp16.source == name


@pytest.fixture
def legacy_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_model_release: None) -> Path:
    """以包含两个权重段的微型旧图驱动真实文件锁、跨目录迁移及摘要校验。"""
    monkeypatch.setattr(download.get_config().model, "base_dir", str(tmp_path))
    monkeypatch.setattr(download.get_config().model, "source", "local")
    source = tmp_path / ONNX.legacy_name / "MFR/pp_formulanet_plus_m/PP-FormulaNet_plus-M.onnx"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"x-x")
    source.with_name(ONNX.pp_formulanet_plus_m_config.local_path().name).write_bytes(b"x")
    checksum = hashlib.sha256(b"x-x").hexdigest()

    def template(name: str) -> GraphTemplate:
        """两个模板复用同一份输入中的不同区间。"""
        offset = {"encoder.onnx": 0, "decoder.onnx": 2}[name]
        return GraphTemplate(source.name, checksum, hashlib.sha256(b"x").hexdigest(), False, [(0, offset, 1)], b"")

    monkeypatch.setattr(GraphTemplate, "load", staticmethod(template))
    return source


def test_legacy_formula_migrates_once_and_repairs_one_member(legacy_pair: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """只读检查不触发迁移，生产入口并发离线加载双图，损坏时只修复对应成员。"""
    from mineru.model.mfr import pp_formulanet_plus_m_onnx as mfr

    assert not download.verify_model_repo(ONNX).ready
    assert not ONNX.local_dir().exists()
    monkeypatch.setattr(download, "resolve_model_source", Mock(side_effect=AssertionError("unexpected network probe")))
    constructor = Mock()
    monkeypatch.setattr(mfr, "PPFormulaNetPlusMONNX", constructor)
    encoder = ONNX.pp_formulanet_plus_m_encoder.local_path()
    decoder = ONNX.pp_formulanet_plus_m_decoder.local_path()
    config = ONNX.pp_formulanet_plus_m_config.local_path()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(
            pool.map(
                lambda _: hybrid._create_atom_model(hybrid.AtomicModelName.MFR, small_backend="onnx", device="cpu"), range(3)
            )
        )
    assert constructor.call_count == 3
    constructor.assert_called_with(model_path=str(encoder), decoder_path=str(decoder), config_path=str(config), device="cpu")
    assert encoder.read_bytes() == decoder.read_bytes() == config.read_bytes() == b"x"
    assert not config.samefile(legacy_pair.with_name(config.name))
    unchanged = encoder.stat().st_mtime_ns
    decoder.write_bytes(b"")
    assert not download.model_path_exists(ONNX.pp_formulanet_plus_m_decoder)
    ONNX.pp_formulanet_plus_m_decoder.ensure()
    assert decoder.read_bytes() == b"x" and encoder.stat().st_mtime_ns == unchanged
    assert legacy_pair.read_bytes() == b"x-x" and not (ONNX.local_dir().parent / ".derived").exists()


def test_release_reuse_skips_hash_and_explicit_download_repairs(legacy_pair: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """启动预检和首次加载只查大小，显式校验与修复能识别同尺寸损坏。"""
    from typer.testing import CliRunner

    from mineru.doclib import server
    from mineru.kit.main import app

    for name in _release.manifest(ONNX.name):
        path = ONNX.local_dir() / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    decoder = ONNX.pp_formulanet_plus_m_decoder
    decoder.local_path().write_bytes(b"!")
    runner = CliRunner()
    monkeypatch.setattr(server, "model_repos_for_tier", Mock(return_value=[ONNX]))
    with monkeypatch.context() as ctx:
        ctx.setattr(_release, "digest", Mock(side_effect=AssertionError("缓存命中不应读取权重")))
        server._ensure_managed_parse_server_models_ready("basic", "tier")
        assert ONNX.ensure() == ONNX.local_dir()
        assert download.model_path_exists(decoder) and decoder.ensure() == decoder.local_path()
        assert f"{ONNX.name}: ready" in runner.invoke(app, ["models", "show"]).output
    damaged = runner.invoke(app, ["models", "verify", ONNX.name])
    assert damaged.exit_code == 1 and decoder.relative_path in damaged.output
    download.download_model_repo(ONNX)
    assert download.verify_model_repo(ONNX, verify_hash=True).ready
    assert legacy_pair.read_bytes() == b"x-x"


def test_unknown_monolith_only_fetches_missing_release_file(legacy_pair: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """拒绝按文件名猜测单图版本，且下载失败或摘要不符时不覆盖原文件。"""
    legacy_pair.write_bytes(b"y-y")
    encoder = ONNX.pp_formulanet_plus_m_encoder
    with pytest.raises(FileNotFoundError, match="encoder.onnx"):
        encoder.ensure(source="local")
    existing = encoder.local_path()
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_bytes(b"!")
    payload = b"?"

    def fetch(source: str, repo: download.ModelRepo, patterns: list[str], *, local_dir: Path) -> dict[str, int]:
        """模拟新仓库中单个文件的独立下载并保留校验前的磁盘状态。"""
        assert source == "huggingface" and repo is ONNX and patterns == [encoder.relative_path]
        assert existing.read_bytes() == b"!"
        target = local_dir / encoder.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return {encoder.relative_path: 1}

    monkeypatch.setattr(download, "_snapshot_download", fetch)
    with pytest.raises(ValueError, match="encoder.onnx"):
        download.download_model_files(ONNX, [encoder], source="huggingface")
    assert existing.read_bytes() == b"!"
    payload = b"x"
    download.download_model_files(ONNX, [encoder], source="huggingface")
    assert encoder.ensure(source="local").read_bytes() == payload
    assert legacy_pair.read_bytes() == b"y-y"


@pytest.mark.parametrize("repo", [ONNX, TORCH])
def test_legacy_bundle_only_downloads_new_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_pair: Path, repo: download.ModelRepo
) -> None:
    """从 4.4.6 升级时只下载新增资源，印章检测仅 Torch 需重新下载。"""
    files = _release.manifest(repo.name)
    extra = [name for name in files if name.startswith(("Layout/", "Table/LynxTSR/")) or "_small_det_" in name]
    if repo is TORCH:
        extra.append(repo.seal_det.relative_path)
        legacy_seal = tmp_path / repo.legacy_name / "OCR/paddleocr/seal_PP-OCRv4_det_infer.pth"
        legacy_seal.parent.mkdir(parents=True, exist_ok=True)
        legacy_seal.write_bytes(b"x")
    for name in files:
        if name in extra or (repo is ONNX and name.startswith("MFR/")):
            continue
        path = tmp_path / repo.legacy_name / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    def fetch(source: str, model_repo: download.ModelRepo, patterns: list[str], *, local_dir: Path) -> dict[str, int]:
        """校验实际请求集合并模拟 ModelScope 响应。"""
        assert source == "modelscope" and model_repo is repo and sorted(patterns) == sorted(extra)
        for name in patterns:
            path = local_dir / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        return dict.fromkeys(patterns, 1)

    snapshot = Mock(side_effect=fetch)
    monkeypatch.setattr(download, "_snapshot_download", snapshot)
    download.download_model_repo(repo, source="modelscope", local_as_auto=True)
    assert download.verify_model_repo(repo).ready
    download.download_model_repo(repo, source="modelscope", local_as_auto=True)
    snapshot.assert_called_once()


def test_interrupted_download_reuses_only_checked_files(legacy_pair: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """中断后的完整文件可离线接管，同大小损坏的暂存文件必须重新获取。"""
    paths = [ONNX.ocr_det, ONNX.table_det]

    def interrupt(source: str, repo: download.ModelRepo, patterns: list[str], *, local_dir: Path) -> None:
        """在两个文件落盘后模拟网络中断。"""
        for name, data in zip(patterns, (b"x", b"?"), strict=True):
            candidate = local_dir / name
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(data)
        raise ConnectionError("interrupted")

    monkeypatch.setattr(download, "_snapshot_download", interrupt)
    with pytest.raises(ConnectionError, match="interrupted"):
        download.download_model_files(ONNX, paths, source="modelscope")
    assert not ONNX.local_dir().exists()
    with pytest.raises(FileNotFoundError, match="small_det_infer.onnx"):
        download.download_model_files(ONNX, paths, source="local")
    assert ONNX.ocr_det.local_path().read_bytes() == b"x"
    assert not ONNX.table_det.local_path().exists()


def test_managed_server_migrates_before_reporting_missing_models(legacy_pair: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """托管服务的本地预检能迁移旧模型，且只报告迁移后仍然缺失的文件。"""
    from mineru.doclib import server
    from mineru.errors import InvalidRequestError

    monkeypatch.setattr(server, "model_repos_for_tier", Mock(return_value=[ONNX]))
    monkeypatch.setattr(download, "resolve_model_source", Mock(side_effect=AssertionError("unexpected network probe")))
    with pytest.raises(InvalidRequestError) as error:
        server._ensure_managed_parse_server_models_ready("basic", "tier")
    assert "encoder.onnx" not in str(error.value)
    assert ONNX.table_det.relative_path in str(error.value)
    for name in download.verify_model_repo(ONNX).missing_paths:
        source = ONNX.local_dir().parent / ONNX.legacy_name / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"x")
    server._ensure_managed_parse_server_models_ready("basic", "tier")
    assert download.verify_model_repo(ONNX).ready
