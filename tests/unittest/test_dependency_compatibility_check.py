"""验证解析成功不能绕过发布包的 Python 和二进制支持声明。"""

import json
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet

from scripts.check_transformers5_dependencies import (
    check_backend_dependencies,
    is_expected_transformers_conflict,
    verify_wheels,
)


@pytest.mark.parametrize(
    ("transformers_version", "platform", "package", "extra", "expected"),
    [
        ("5.10.1", "linux", "mineru", "full", True),
        ("5.10.1", "linux", "mineru", "all", True),
        ("5.10.1", "linux", "mineru", "base", False),
        ("5.10.1", "linux", "mineru", "torch", True),
        ("5.10.1", "linux", "mineru-vl-utils", "vllm", False),
        ("5.14.0", "linux", "mineru", "full", True),
        ("5.25.1", "linux", "mineru", "full", False),
        (None, "linux", "mineru", "full", False),
        ("5.10.1", "windows", "mineru", "full", True),
        ("5.10.1", "macos", "mineru-vl-utils", "mlx", True),
    ],
)
def test_expected_transformers_conflict(
    transformers_version: str | None, platform: str, package: str, extra: str, expected: bool
) -> None:
    """验证只有指定版本、平台和包扩展的组合会被标记为预期冲突。"""
    assert is_expected_transformers_conflict(transformers_version, platform, package, extra) is expected


def test_docvortex_excludes_legacy_windows_runtime() -> None:
    """要求支持 Middle JSON 2.1 和 Word 批注的 DocVortex。"""
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    dependencies = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]
    (docvortex,) = (req for req in map(Requirement, dependencies) if req.name == "docvortex")
    assert docvortex.marker is None
    assert "0.8.13" not in docvortex.specifier
    assert "0.9.0" not in docvortex.specifier
    assert "0.9.1" not in docvortex.specifier
    assert "0.9.2" not in docvortex.specifier
    assert "0.9.3" not in docvortex.specifier
    assert "0.9.4" not in docvortex.specifier
    assert "0.9.5" not in docvortex.specifier
    assert "0.9.6" not in docvortex.specifier
    assert "0.10.0" not in docvortex.specifier
    assert "0.10.1" in docvortex.specifier
    assert "0.11.0" not in docvortex.specifier


def test_webgpu_dependency_is_shared_by_all_platforms() -> None:
    """所有平台使用同一份 WebGPU 插件依赖，运行时再判断实际可用性。"""
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    dependencies = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]
    requirements = map(Requirement, dependencies)
    (plugin,) = (req for req in requirements if req.name == "onnxruntime-ep-webgpu")
    assert plugin.marker is None
    assert plugin.specifier == SpecifierSet(">=0.6.0,<1")


@pytest.mark.parametrize(
    ("platform", "machine", "runtime"),
    [
        ("darwin", "arm64", "onnxruntime"),
        ("linux", "x86_64", "onnxruntime"),
        ("linux", "aarch64", "onnxruntime"),
        ("win32", "AMD64", "onnxruntime-windowsml"),
        ("win32", "ARM64", "onnxruntime"),
    ],
)
def test_onnx_runtime_by_platform(platform: str, machine: str, runtime: str) -> None:
    """每个平台只安装一个 ORT 发行包，Windows x64 使用含 DML 的 Windows ML 版本。"""
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    dependencies = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["dependencies"]
    environment = {"sys_platform": platform, "platform_machine": machine}
    active = [
        (req.name, req.specifier)
        for req in map(Requirement, dependencies)
        if req.name.startswith("onnxruntime")
        and req.name != "onnxruntime-ep-webgpu"
        and (req.marker is None or req.marker.evaluate(environment))
    ]
    minimum = "1.30.1" if runtime == "onnxruntime-windowsml" else "1.24.4"
    assert active == [(runtime, SpecifierSet(f">={minimum},<2"))]


@pytest.mark.parametrize(
    ("platform", "machine", "minimum"),
    [
        ("darwin", "arm64", "2.14.0"),
        ("darwin", "x86_64", "2.7.0"),
        ("linux", "x86_64", "2.7.0"),
        ("linux", "aarch64", "2.7.0"),
        ("win32", "AMD64", "2.7.0"),
        ("win32", "ARM64", "2.7.0"),
    ],
)
def test_torch_version_by_platform(platform: str, machine: str, minimum: str) -> None:
    """每个平台只匹配一条 Torch 约束，仅 macOS arm64 提高下限。"""
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    extras = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    environment = {"sys_platform": platform, "platform_machine": machine, "extra": "torch"}
    active = [
        req.specifier
        for req in map(Requirement, extras["torch"])
        if req.name == "torch" and (req.marker is None or req.marker.evaluate(environment))
    ]
    assert active == [SpecifierSet(f">={minimum},<3")]


def test_linux_vllm_matches_docker_images() -> None:
    """国内外镜像应使用同一版 vLLM，且与 Linux full 的依赖范围一致。"""
    root = Path(__file__).resolve().parents[2]
    extras = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    vllm = next(req for req in map(Requirement, extras["full"]) if req.name == "vllm")
    assert vllm.marker is not None and vllm.marker.evaluate({"sys_platform": "linux"})
    assert vllm.specifier == SpecifierSet(">=0.35.0,<0.36.0")
    for region in ("global", "china"):
        dockerfile = (root / "docker" / region / "Dockerfile").read_text(encoding="utf-8")
        image = next(line for line in dockerfile.splitlines() if line.startswith("FROM "))
        assert image.endswith("vllm/vllm-openai:v0.35.0")


@pytest.mark.parametrize("platform", ["windows", "linux", "macos-intel"])
def test_runtime_and_magika_distribution_identity(platform: str) -> None:
    """求解成功后仍拒绝共享模块的发行包冲突及旧 Magika 依赖。"""
    runtime = "onnxruntime-windowsml" if platform == "windows" else "onnxruntime"
    selected = {runtime, "onnxruntime-ep-webgpu", "mineru-llama-cpp", "mineru-magika"}
    assert check_backend_dependencies(selected, "mineru", "base", platform) == []
    assert check_backend_dependencies(selected | {"mineru-webui"}, "mineru", "base", platform)
    assert check_backend_dependencies(selected, "mineru", "webui", platform)
    assert check_backend_dependencies(selected | {"gradio", "mineru-webui"}, "mineru", "webui", platform) == []
    for other_runtime in {"onnxruntime", "onnxruntime-windowsml", "onnxruntime-directml", "onnxruntime-gpu"} - {runtime}:
        assert check_backend_dependencies(selected | {other_runtime}, "mineru", "base", platform)
    assert check_backend_dependencies(selected | {"magika"}, "mineru", "base", platform)
    assert check_backend_dependencies(selected - {"mineru-magika"}, "mineru", "base", platform)
    assert check_backend_dependencies(selected - {"onnxruntime-ep-webgpu"}, "mineru", "base", platform)


def test_python_metadata_is_checked_without_binary_wheel_option(tmp_path: Path) -> None:
    """模拟求解器放过旧包的情况，即使不查 wheel 也必须拒绝超出声明的 Python。"""
    metadata = {"info": {"requires_python": ">=3.10,<3.14"}, "urls": [{"filename": "sample-1.0-py3-none-any.whl"}]}
    (tmp_path / "sample-1.0.json").write_text(json.dumps(metadata))
    errors = verify_wheels("sample==1.0", "linux", "3.14", tmp_path, check_wheels=False)
    assert len(errors) == 1
    assert "Python 3.14 excluded" in errors[0]


def test_binary_wheel_check_uses_target_python_and_platform(tmp_path: Path) -> None:
    """其他平台的旧 ABI wheel 不能冒充目标环境的可安装发行文件。"""
    metadata = {"info": {"requires_python": ">=3.10"}, "urls": [{"filename": "sample-1.0-cp313-cp313-win_amd64.whl"}]}
    (tmp_path / "sample-1.0.json").write_text(json.dumps(metadata))
    assert not verify_wheels("sample==1.0", "linux", "3.14", tmp_path, check_wheels=False)
    errors = verify_wheels("sample==1.0", "linux", "3.14", tmp_path, check_wheels=True)
    assert len(errors) == 1
    assert "no wheel for linux Python 3.14" in errors[0]
