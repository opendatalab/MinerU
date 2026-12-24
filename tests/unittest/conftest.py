"""Unit tests must not benchmark real GPUs or persist choices in the developer's config."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """在收集模块及缓存配置之前，为每个并行进程隔离 MinerU 和 Gradio 的默认目录。"""
    if worker := os.environ.get("PYTEST_XDIST_WORKER"):
        temp = tempfile.TemporaryDirectory(prefix=f"mineru-{worker}-", ignore_cleanup_errors=True)
        config.add_cleanup(temp.cleanup)
        patch = pytest.MonkeyPatch()
        config.add_cleanup(patch.undo)
        patch.setenv("MINERU_HOME", str(Path(temp.name) / ".mineru"))
        patch.setenv("GRADIO_TEMP_DIR", str(Path(temp.name) / "gradio"))


@pytest.fixture
def direct_worker_concurrency() -> int:
    """真实 HTTP 服务默认使用一个直连 API 执行槽，容量测试按用例覆盖。"""
    return 1


@pytest.fixture(autouse=True)
def isolate_onnx_device_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离进程设备快照和 ONNX 偏好，策略测试显式注入独立配置与探测替身。"""
    from mineru.config import get_config
    from mineru.model.runtime import device_state

    monkeypatch.setattr(get_config().model, "onnx_device", "cpu")
    monkeypatch.setattr(device_state, "_states", {})


@pytest.fixture
def tiny_model_release(monkeypatch: pytest.MonkeyPatch) -> None:
    """保留发布清单的完整路径，只把测试模型内容替换为单字节样本。"""
    import hashlib

    from mineru.model import _release

    manifest = _release.manifest

    def tiny_manifest(name: str) -> dict[str, _release.FileSpec]:
        """以真实摘要验证小样本，仍可检测缺失、截断及同大小篡改。"""
        return dict.fromkeys(manifest(name), (1, hashlib.sha256(b"x").hexdigest()))

    monkeypatch.setattr(_release, "manifest", tiny_manifest)
