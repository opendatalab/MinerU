"""用真实 Git 差异和模拟 wheel 验证 CI 分流及发布身份，不依赖 MinerU 运行时。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml
from packaging.version import Version

from scripts.ci.changes import changed_paths, classify_paths
from scripts.ci.check_release import source_version, verify_wheels

ROOT = Path(__file__).resolve().parents[2]


def git(root: Path, *args: str) -> str:
    """只在测试临时仓库执行 Git，避免触碰开发者的分支和暂存区。"""
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """建立独立仓库，允许测试真实提交差异、标签校验和工作区漂移。"""
    git(tmp_path, "init", "--initial-branch=main")
    git(tmp_path, "config", "user.name", "CI tests")
    git(tmp_path, "config", "user.email", "ci@example.invalid")
    (tmp_path / "mineru").mkdir()
    (tmp_path / "mineru/version.py").write_text('__version__ = "4.0.12"\n', encoding="utf-8")
    project = tmp_path / "pyproject.toml"
    metadata = (
        '[project]\nname="mineru"\nrequires-python=">=3.11,<3.15"\nclassifiers=["Programming Language :: Python :: 3.11"]\n'
    )
    project.write_text(
        metadata + '[project.optional-dependencies]\nwebui=["mineru-webui==4.0.12"]\nall=["mineru[full,webui]"]\n',
        encoding="utf-8",
    )
    (tmp_path / "webui").mkdir()
    (tmp_path / "webui/pyproject.toml").write_text(
        metadata.replace('name="mineru"', 'name="mineru-webui"') + 'version="4.0.12"\ndependencies=["mineru==4.0.12"]\n',
        encoding="utf-8",
    )
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "initial")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("paths", "code", "docs", "issue_templates"),
    [
        (["docs/next/api/tasks.md"], False, True, False),
        (["docs/requirements.txt"], False, True, False),
        (["docs/images/example.png"], False, True, False),
        (["README_zh-CN.md"], False, True, False),
        (["mkdocs.yml"], False, True, False),
        (["mineru/parser/base.py"], True, False, False),
        (["scripts/http_task_example.py"], True, False, False),
        (["scripts/ci/changes.py"], True, True, False),
        ([".github/workflows/cli.yml"], True, False, False),
        ([".github/workflows/python-package.yml"], True, False, False),
        (["docs/index.md", "mineru/config.py"], True, True, False),
        ([".github/ISSUE_TEMPLATE/bug_report.yml"], False, False, True),
        ([".github/ISSUE_TEMPLATE/bug_report_zh.yml", ".github/ISSUE_TEMPLATE/config.yml"], False, False, True),
        (["scripts/sync_issue_template_version.py"], False, False, True),
        (["tests/ci/test_issue_template_release_sync.py"], False, False, True),
        ([".github/ISSUE_TEMPLATE/bug_report.yml", "mineru/config.py"], True, False, True),
        ([".github/ISSUE_TEMPLATE/bug_report.yml", "docs/index.md"], False, True, True),
        ([".github/ISSUE_TEMPLATE/bug_report.yml", ".github/workflows/cli.yml"], True, False, True),
        ([], False, False, False),
    ],
)
def test_change_classification(paths: list[str], code: bool, docs: bool, issue_templates: bool) -> None:
    """真实产品、文档资源和公共分流脚本分别触发所需检查。"""
    assert classify_paths(paths) == {"code": code, "docs": docs, "issue_templates": issue_templates}


def test_rename_out_of_code_is_not_misclassified_as_docs_only(repository: Path) -> None:
    """移动源码到文档目录仍包含原路径删除，不能绕过代码测试。"""
    base = git(repository, "rev-parse", "HEAD")
    (repository / "docs").mkdir()
    git(repository, "mv", "mineru/version.py", "docs/version.md")
    git(repository, "commit", "-m", "move")
    head = git(repository, "rev-parse", "HEAD")
    paths = changed_paths("pull_request", {"pull_request": {"base": {"sha": base}}}, head)
    assert paths == ["docs/version.md", "mineru/version.py"]
    assert classify_paths(paths) == {"code": True, "docs": True, "issue_templates": False}


@pytest.mark.parametrize("event", [{"before": "0" * 40}, {"ref": "refs/tags/mineru-4.0.12-released"}])
def test_first_push_and_release_run_every_check(event: dict[str, str]) -> None:
    """没有可信差异基点的新分支和 release 必须完整验证。"""
    assert changed_paths("push", event, "1" * 40) is None
    assert changed_paths("workflow_dispatch", {}, "1" * 40) is None


def test_changes_script_writes_outputs_for_docs_only_push(repository: Path, tmp_path: Path) -> None:
    """执行真实 CLI 并检查 Actions 输出，验证 push 的多提交差异入口。"""
    base = git(repository, "rev-parse", "HEAD")
    (repository / "README.md").write_text("docs", encoding="utf-8")
    git(repository, "add", ".")
    git(repository, "commit", "-m", "docs")
    payload = tmp_path / "event.json"
    payload.write_text(json.dumps({"before": base, "ref": "refs/heads/main"}), encoding="utf-8")
    output = tmp_path / "outputs"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/ci/changes.py")],
        check=True,
        env={
            **os.environ,
            "GITHUB_EVENT_NAME": "push",
            "GITHUB_EVENT_PATH": str(payload),
            "GITHUB_SHA": git(repository, "rev-parse", "HEAD"),
            "GITHUB_OUTPUT": str(output),
        },
    )
    assert output.read_text() == "code=false\ndocs=true\nissue_templates=false\n"


@pytest.mark.parametrize("tag", ["mineru-4.0.13-released", "mineru-4.0.11-released", "v4.0.12", "mineru-bad-released"])
def test_release_rejects_mismatched_tag_without_rewriting_source(repository: Path, tag: str) -> None:
    """不同版本及非法标签必须失败，不能通过改源码或回退版本掩盖错误。"""
    version_file = repository / "mineru/version.py"
    before = version_file.read_bytes()
    with pytest.raises(ValueError):
        source_version(repository, tag)
    assert version_file.read_bytes() == before


def wheel(directory: Path, *, version: str = "4.0.12", requires_python: str = ">=3.11,<3.15", ui_pin: str = "==4.0.12") -> Path:
    """构造最小发行包以测试实际 METADATA 和摘要，无需安装模型依赖。"""
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "mineru-4.0.12-py3-none-any.whl"
    with ZipFile(target, "w") as archive:
        archive.writestr(
            "mineru-4.0.12.dist-info/METADATA",
            f"Name: mineru\nVersion: {version}\nRequires-Python: {requires_python}\n"
            "Classifier: Programming Language :: Python :: 3.11\n"
            'Requires-Dist: mineru-webui==4.0.12; extra == "webui"\n'
            'Requires-Dist: mineru[full,webui]; extra == "all"\n',
        )
    with ZipFile(directory / "mineru_webui-4.0.12-py3-none-any.whl", "w") as archive:
        archive.writestr(
            "mineru_webui-4.0.12.dist-info/METADATA",
            "Name: mineru-webui\nVersion: 4.0.12\nRequires-Python: >=3.11,<3.15\n"
            f"Classifier: Programming Language :: Python :: 3.11\nRequires-Dist: mineru{ui_pin}\n",
        )
    return target


def test_webui_pins_and_version_match_source(repository: Path) -> None:
    """持续检查真实项目和测试项目，不允许漏改其中一个版本。"""
    source_version(ROOT, "")
    ui = repository / "webui/pyproject.toml"
    ui.write_text(ui.read_text(encoding="utf-8").replace("mineru==", "mineru>="), encoding="utf-8")
    with pytest.raises(ValueError, match="pin"):
        source_version(repository, "")


@pytest.mark.parametrize("failure", ["version", "python", "multiple", "missing", "missing-ui", "ui-pin", "ui-version", "leak"])
def test_release_rejects_wrong_or_ambiguous_wheel(repository: Path, failure: str) -> None:
    """构建内容漂移、产物缺失或多个候选不能进入发布。"""
    directory = repository / "dist"
    artifact = wheel(
        directory,
        ui_pin=">=4.0.12" if failure == "ui-pin" else "==4.0.12",
        version="4.0.13" if failure == "version" else "4.0.12",
        requires_python=">=3.10" if failure == "python" else ">=3.11,<3.15",
    )
    if failure == "multiple":
        (directory / "another.whl").write_bytes(artifact.read_bytes())
    elif failure == "missing":
        artifact.unlink()
    elif failure == "missing-ui":
        next(directory.glob("mineru_webui-*.whl")).unlink()
    elif failure == "ui-version":
        next(directory.glob("mineru_webui-*.whl")).rename(directory / "mineru_webui-4.0.11-py3-none-any.whl")
    elif failure == "leak":
        with ZipFile(artifact, "a") as archive:
            archive.writestr("mineru/resources/pdf_preview/viewer.html", "")
    with pytest.raises(ValueError):
        verify_wheels(repository, directory, Version("4.0.12"))


def test_release_cli_records_exact_commit_and_rejects_dirty_source(repository: Path) -> None:
    """端到端校验标签、源码 SHA 和 wheel 摘要，未提交的版本漂移必须失败。"""
    artifact = wheel(repository / "dist")
    head = git(repository, "rev-parse", "HEAD")
    command = [
        sys.executable,
        str(ROOT / "scripts/ci/check_release.py"),
        "--commit",
        head,
        "--tag",
        "mineru-4.0.12-released",
        "--wheel-dir",
        str(artifact.parent),
        "--output",
        "release.json",
    ]
    subprocess.run(command, check=True)
    record = json.loads((repository / "release.json").read_text())
    assert record["source_commit"] == head and record["version"] == "4.0.12"
    assert record["wheel"] == artifact.name and len(record["wheel_sha256"]) == 64
    assert record["webui_wheel"].startswith("mineru_webui-") and len(record["webui_wheel_sha256"]) == 64
    (repository / "mineru/version.py").write_text('__version__ = "4.0.13"\n', encoding="utf-8")
    assert subprocess.run(command, capture_output=True).returncode != 0
    assert json.loads((repository / "release.json").read_text()) == record


@pytest.mark.parametrize(
    ("event_name", "event"),
    [
        ("workflow_dispatch", {}),
        ("workflow_call", {}),
        ("push", {"before": "0" * 40, "ref": "refs/heads/new"}),
        ("push", {"ref": "refs/tags/mineru-4.1.1-released"}),
        ("push", {"before": "1" * 40, "ref": "refs/heads/main"}),
    ],
)
def test_unknown_differences_and_release_events_enable_all_checks(
    repository: Path, tmp_path: Path, event_name: str, event: dict[str, str]
) -> None:
    """真实 CLI 对首次推送、发布、手动调用和取不到基点的提交保持完整验证。"""
    payload = tmp_path / "event.json"
    payload.write_text(json.dumps(event), encoding="utf-8")
    output = tmp_path / "outputs"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/ci/changes.py")],
        capture_output=True,
        text=True,
        check=True,
        env={
            **os.environ,
            "GITHUB_EVENT_NAME": event_name,
            "GITHUB_EVENT_PATH": str(payload),
            "GITHUB_SHA": git(repository, "rev-parse", "HEAD"),
            "GITHUB_OUTPUT": str(output),
        },
    )
    assert json.loads(result.stdout) == {"code": True, "docs": True, "issue_templates": True}


def test_real_template_version_push_only_selects_lightweight_checks(repository: Path, tmp_path: Path) -> None:
    """以真实版本选项提交验证自动发布后的 push 分流，而非仅匹配提交名称或作者。"""
    template = repository / ".github/ISSUE_TEMPLATE/bug_report.yml"
    template.parent.mkdir(parents=True)
    template.write_text('options: ["4.1.0"]\n', encoding="utf-8")
    git(repository, "add", ".")
    git(repository, "commit", "-m", "seed form")
    base = git(repository, "rev-parse", "HEAD")
    template.write_text('options: ["4.1.1", "4.1.0"]\n', encoding="utf-8")
    git(repository, "add", ".")
    git(repository, "commit", "-m", "sync recent releases")
    paths = changed_paths("push", {"before": base, "ref": "refs/heads/master"}, git(repository, "rev-parse", "HEAD"))
    assert paths == [".github/ISSUE_TEMPLATE/bug_report.yml"]
    assert classify_paths(paths) == {"code": False, "docs": False, "issue_templates": True}


@pytest.mark.parametrize(
    ("code", "forms", "lint", "tests", "torch", "success"),
    [
        ("false", "true", "success", "skipped", "skipped", True),
        ("false", "true", "failure", "skipped", "skipped", False),
        ("false", "true", "cancelled", "skipped", "skipped", False),
        ("false", "true", "skipped", "skipped", "skipped", False),
        ("true", "true", "success", "success", "success", True),
        ("true", "false", "success", "failure", "success", False),
        ("true", "false", "success", "success", "failure", False),
        ("false", "false", "skipped", "skipped", "skipped", True),
        ("false", "", "skipped", "skipped", "skipped", False),
    ],
)
def test_ci_result_requires_lightweight_and_applicable_full_checks(
    code: str, forms: str, lint: str, tests: str, torch: str, success: bool
) -> None:
    """执行真实汇总脚本，模板校验失败或取消也不能被矩阵跳过状态掩盖。"""
    workflow = yaml.safe_load((ROOT / ".github/workflows/cli.yml").read_text(encoding="utf-8"))
    script = workflow["jobs"]["ci-result"]["steps"][0]["run"]
    result = subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", script],
        capture_output=True,
        check=False,
        env={
            **os.environ,
            "CHANGES_RESULT": "success",
            "CODE_CHANGED": code,
            "ISSUE_TEMPLATES_CHANGED": forms,
            "LINT_RESULT": lint,
            "TEST_RESULT": tests,
            "TORCH_RESULT": torch,
        },
    )
    assert (result.returncode == 0) is success


def test_template_checks_have_no_product_dependency_installation() -> None:
    """轻量入口使用独立测试目录；产品扫描和两个推理测试任务仍受 code 标记约束。"""
    jobs = yaml.safe_load((ROOT / ".github/workflows/cli.yml").read_text(encoding="utf-8"))["jobs"]
    assert jobs["lint"]["if"] == "needs.changes.outputs.code == 'true' || needs.changes.outputs.issue_templates == 'true'"
    assert jobs["cli-test"]["if"] == jobs["torch-test"]["if"] == "needs.changes.outputs.code == 'true'"
    product = next(step for step in jobs["lint"]["steps"] if step.get("name") == "Check product Python")
    assert product["if"] == "needs.changes.outputs.code == 'true'"
    lightweight = "\n".join(step.get("run", "") for step in jobs["lint"]["steps"] if "if" not in step)
    assert "--confcutdir=tests/ci tests/ci" in lightweight
    assert "PyYAML" in lightweight and "'.[test]'" not in lightweight and "compileall" not in lightweight


@pytest.mark.parametrize("region", ["china", "global"])
def test_docker_preinstalls_webui(region: str) -> None:
    """通用镜像预装 WebUI 和 Torch，沿用基础镜像已有的 vLLM。"""
    dockerfile = (ROOT / "docker" / region / "Dockerfile").read_text(encoding="utf-8")
    assert "mineru[torch,webui]" in dockerfile


def test_release_build_and_tests_share_source_gate() -> None:
    """构建与测试可并行，发布仍等待全部验证，模板同步只获取分支顶端。"""
    jobs = yaml.safe_load((ROOT / ".github/workflows/python-package.yml").read_text(encoding="utf-8"))["jobs"]
    assert jobs["tests"]["needs"] == "validate-source"
    assert jobs["build"]["needs"] == ["validate-source"]
    assert jobs["check-install"]["needs"] == ["build"]
    assert set(jobs["publish"]["needs"]) == {"tests", "build", "check-install"}
    assert jobs["publish"]["environment"]["name"] == "pypi"
    steps = jobs["sync-issue-template"]["steps"]
    checkout = next(step for step in steps if step.get("uses", "").startswith("actions/checkout@"))
    assert checkout["with"]["fetch-depth"] == 1
    assert any('git fetch --depth=1 origin "$RELEASE_BRANCH"' in step.get("run", "") for step in steps)


def test_release_install_matrix_keeps_equivalent_wheel_smokes() -> None:
    """三个系统都用原生 pip 验证 3.12，其余版本在选定解释器的 uv 环境执行相同冒烟。"""
    workflow = yaml.safe_load((ROOT / ".github/workflows/python-package.yml").read_text(encoding="utf-8"))
    job = workflow["jobs"]["check-install"]
    assert set(job["strategy"]["matrix"]["os"]) == {"ubuntu-latest", "windows-latest", "macos-latest"}
    assert set(job["strategy"]["matrix"]["python-version"]) == {"3.11", "3.12", "3.13", "3.14"}
    steps = job["steps"]
    assert all("pip install --upgrade pip" not in step.get("run", "") for step in steps)
    pip = next(step for step in steps if "python -m pip install" in step.get("run", ""))
    uv = next(step for step in steps if "uv pip install" in step.get("run", ""))
    setup_uv = next(step for step in steps if step.get("uses") == "astral-sh/setup-uv@v7")
    assert pip["if"] == "matrix.python-version == '3.12'"
    assert uv["if"] == setup_uv["if"] == "matrix.python-version != '3.12'"
    assert setup_uv["with"]["enable-cache"] is False
    assert "uv venv --python \"$(python -c 'import sys; print(sys.executable)')\"" in uv["run"].splitlines()
    for step, installer, runner in [(pip, "python -m pip", ""), (uv, "uv pip", "uv run --no-project --no-sync ")]:
        commands = step["run"].splitlines()
        assert f'{installer} install --only-binary=docvortex "$core"' in commands
        assert f'{installer} install --only-binary=docvortex --find-links dist "$core[webui]"' in commands
        assert f"{runner}mineru-webui --help" in commands
        assert f"{installer} check" in commands
        assert f"{runner}mineru version --json" in commands
        assert f"{runner}mineru-kit --version" in commands
    smoke = next(line for line in pip["run"].splitlines() if line.startswith("python -I -c "))
    assert f"uv run --no-project --no-sync {smoke}" in uv["run"].splitlines()


@pytest.mark.parametrize("python", ["3.11", "3.12", "3.13", "3.14"])
def test_linux_pytest_arguments_and_coverage_core(python: str) -> None:
    """以各矩阵版本执行真实 Bash 分支，记录 pytest 收到的参数和覆盖率环境。"""
    jobs = yaml.safe_load((ROOT / ".github/workflows/cli.yml").read_text(encoding="utf-8"))["jobs"]
    step = next(step for step in jobs["cli-test"]["steps"] if step.get("name") == "Run Linux unit tests")
    assert step["if"] == "runner.os == 'Linux'"
    assert set(jobs["ci-result"]["needs"]) == {"changes", "lint", "cli-test", "torch-test"}
    script = step["run"].replace("${{ matrix.python }}", python)
    probe = """unset COVERAGE_CORE
jq() { :; }
uv() { printf '%s\\n' "${COVERAGE_CORE-unset}" "$@"; }
"""
    core, *args = subprocess.check_output(["bash", "-e", "-c", probe + script], text=True).splitlines()
    assert args[:6] == ["run", "--no-project", "--no-sync", "python", "-m", "pytest"]
    assert "--strict-markers" in args and "not torch" in args and "tests/unittest" in args
    assert args[args.index("-n") + 1] == "4" and "--dist=loadgroup" in args
    assert core == ("sysmon" if python == "3.12" else "unset")
    expected = {
        "--cov=mineru",
        "--cov=mineru_webui",
        "--cov-report=term:skip-covered",
        "--cov-report=xml:build/ci/coverage.xml",
        "--cov-precision=2",
        "--cov-fail-under=58",
    }
    assert {arg for arg in args if arg.startswith("--cov")} == (expected if python == "3.12" else set())
