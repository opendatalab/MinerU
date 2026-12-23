"""4.5 发行清单、独立下载和公式包升级的端到端约束。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest

from mineru.model import _release, download, registry
from mineru.model.mfr import plus_m_lite
from mineru.model.runtime import hybrid

ONNX = registry.MINERU_4_MODELS_ONNX
TORCH = registry.MINERU_4_MODELS_TORCH


@pytest.mark.parametrize("repo", [ONNX, TORCH])
def test_release_covers_exact_registry(repo: download.ModelRepo) -> None:
    """两个后端的发布清单不遗漏注册资源，也不附带客户端用不到的权重。"""
    assert _release.requested_files(repo.name, list(repo.paths.values())) == _release.manifest(repo.name)
    assert repo.has_release_manifest
    assert all(repo_id.endswith("/" + repo.name) for repo_id in repo.repos.values())
    folder = repo.pp_formulanet_plus_m
    assert folder.relative_path == "MFR/pp_formulanet_plus_m_lite"
    specs = _release.requested_files(repo.name, [folder.relative_path])
    checks = {Path(name).name: sha for name, (_, sha) in specs.items()}
    if repo is ONNX:
        assert checks.keys() == {"graphs.zip", "weights.data"}
    else:
        assert checks.keys() == {
            "PP-FormulaNet_plus-M.safetensors",
            "PP-FormulaNet_plus-M_inference.json",
            "original_ids.npy",
            plus_m_lite.DRAFT_FILE,
        }
        assert checks[plus_m_lite.DRAFT_FILE] == plus_m_lite._DRAFT_SHA


@pytest.fixture
def legacy_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_model_release: None) -> Path:
    """在隔离的模型根目录中保留旧单图。"""
    monkeypatch.setattr(download.get_config().model, "base_dir", str(tmp_path))
    monkeypatch.setattr(download.get_config().model, "source", "local")
    source = tmp_path / "MinerU-4_models_onnx" / "MFR/pp_formulanet_plus_m/PP-FormulaNet_plus-M.onnx"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"x-x")
    return source


@pytest.mark.parametrize("backend", ["onnx", pytest.param("torch", marks=pytest.mark.torch)])
def test_r4_uses_one_directory_and_repairs_one_member(backend: str, legacy_pair: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """原子模型并发加载只下载一次，离线时准确报缺件，联网后只修复对应成员。"""
    repo = registry.small_model_repo(backend)
    folder = repo.pp_formulanet_plus_m
    old = repo.local_dir() / "MFR/pp_formulanet_plus_m"
    old.mkdir(parents=True)
    for name in ("encoder.onnx", "decoder.onnx", "PP-FormulaNet_plus-M.pth"):
        (old / name).write_bytes(b"x")
    assert not download.model_path_exists(folder)
    with pytest.raises(FileNotFoundError, match="pp_formulanet_plus_m_lite"):
        folder.ensure(source="local")
    assert not folder.local_path().exists()
    requests = []

    def fetch(source: str, model_repo: download.ModelRepo, patterns: list[str], *, local_dir: Path) -> dict[str, int]:
        """仅写入本次目录请求包含的文件。"""
        assert source == "huggingface" and model_repo is repo
        requests.append(set(patterns))
        for name in patterns:
            target = local_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"x")
        return dict.fromkeys(patterns, 1)

    loader = Mock()
    monkeypatch.setattr(download, "_snapshot_download", fetch)
    monkeypatch.setattr(download.get_config().model, "source", "huggingface")
    monkeypatch.setattr(plus_m_lite, "load_plus_m_lite", loader)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(
            pool.map(
                lambda _: hybrid._create_atom_model(hybrid.AtomicModelName.MFR, small_backend=backend, device="cpu"), range(3)
            )
        )
    assert requests == [set(_release.requested_files(repo.name, [folder.relative_path]))]
    assert loader.call_count == 3
    loader.assert_called_with(folder.local_path(), backend, "cpu")
    member = folder.path("weights.data" if backend == "onnx" else plus_m_lite.DRAFT_FILE)
    member.local_path().unlink()
    with pytest.raises(FileNotFoundError, match=member.relative_path):
        folder.ensure(source="local")
    folder.ensure()
    assert len(requests) == 2 and requests[-1] == {member.relative_path}
    assert member.local_path().read_bytes() == b"x"
    assert legacy_pair.read_bytes() == b"x-x" and (old / "encoder.onnx").read_bytes() == b"x"
    assert not (repo.local_dir().parent / ".derived").exists()


def test_release_reuse_skips_hash_and_explicit_download_repairs(legacy_pair: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """启动预检和首次加载只查大小，显式校验与修复能识别同尺寸损坏。"""
    from typer.testing import CliRunner

    from mineru.doclib import server
    from mineru.kit.main import app

    for name in _release.manifest(ONNX.name):
        path = ONNX.local_dir() / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    decoder = ONNX.pp_formulanet_plus_m.path("graphs.zip")
    candidate = ONNX.local_dir().parent / ".downloads" / ONNX.local_name / decoder.relative_path
    candidate.parent.mkdir(parents=True)
    candidate.write_bytes(b"x")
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
    weights = ONNX.pp_formulanet_plus_m.path("weights.data")
    with pytest.raises(FileNotFoundError, match="weights.data"):
        weights.ensure(source="local")
    existing = weights.local_path()
    existing.parent.mkdir(parents=True, exist_ok=True)
    existing.write_bytes(b"!")
    payload = b"?"

    def fetch(source: str, repo: download.ModelRepo, patterns: list[str], *, local_dir: Path) -> dict[str, int]:
        """模拟新仓库中单个文件的独立下载并保留校验前的磁盘状态。"""
        assert source == "huggingface" and repo is ONNX and patterns == [weights.relative_path]
        assert existing.read_bytes() == b"!"
        target = local_dir / weights.relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        return {weights.relative_path: 1}

    monkeypatch.setattr(download, "_snapshot_download", fetch)
    with pytest.raises(ValueError, match="weights.data"):
        download.download_model_files(ONNX, [weights], source="huggingface")
    assert existing.read_bytes() == b"!"
    payload = b"x"
    download.download_model_files(ONNX, [weights], source="huggingface")
    assert weights.ensure(source="local").read_bytes() == payload
    assert legacy_pair.read_bytes() == b"y-y"


@pytest.mark.parametrize("repo", [ONNX, TORCH])
def test_fresh_release_ignores_even_identical_legacy_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy_pair: Path, repo: download.ModelRepo
) -> None:
    """旧目录即使具备所有同名同摘要文件，离线也报缺失，首次联网按清单独立下载。"""
    files = _release.manifest(repo.name)
    legacy = tmp_path / repo.name.replace("4.5_", "4_")
    for name in files:
        path = legacy / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="missing or invalid"):
        repo.ensure(source="local")
    assert not repo.local_dir().exists()

    def fetch(source: str, model_repo: download.ModelRepo, patterns: list[str], *, local_dir: Path) -> dict[str, int]:
        """校验实际请求集合并模拟 ModelScope 响应。"""
        assert source == "modelscope" and model_repo is repo and sorted(patterns) == sorted(files)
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


def test_managed_server_preflight_ignores_legacy_models(legacy_pair: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """托管服务仅检查本版本文件，不在预检时下载或写入。"""
    from mineru.doclib import server
    from mineru.errors import InvalidRequestError

    monkeypatch.setattr(server, "model_repos_for_tier", Mock(return_value=[ONNX]))
    monkeypatch.setattr(download, "resolve_model_source", Mock(side_effect=AssertionError("unexpected network probe")))
    with pytest.raises(InvalidRequestError) as error:
        server._ensure_managed_parse_server_models_ready("basic", "tier")
    assert "weights.data" in str(error.value)
    assert ONNX.table_det.relative_path in str(error.value)
    for name in download.verify_model_repo(ONNX).missing_paths:
        source = ONNX.local_dir().parent / "MinerU-4_models_onnx" / name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b"x")
    monkeypatch.setattr(download.ModelRepo, "ensure", Mock(side_effect=AssertionError("预检不应写入模型")))
    with pytest.raises(InvalidRequestError, match="weights.data"):
        server._ensure_managed_parse_server_models_ready("basic", "tier")
    assert not ONNX.local_dir().exists()
