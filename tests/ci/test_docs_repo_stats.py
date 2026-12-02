"""验证统计发布的失败保留、页面兜底和仅写 gh-pages 的边界。"""

from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request

import pytest
import yaml

from scripts.ci import docs_repo_stats as stats
from scripts.ci.changes import classify_paths

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def github_api(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """替换 HTTP 传输并检查请求认证，保留真实 URL、响应读取及异常协议。"""
    responses: list[object] = [
        {"full_name": "opendatalab/MinerU", "stargazers_count": 12345, "forks_count": 678},
        {"tag_name": "v4.3.0"},
    ]

    def open_response(request: Request, *, timeout: int) -> io.BytesIO:
        """按真实请求顺序返回 JSON 字节流或 HTTP 异常。"""
        assert request.full_url in {
            "https://api.github.com/repos/opendatalab/MinerU",
            "https://api.github.com/repos/opendatalab/MinerU/releases/latest",
        }
        assert request.get_header("Authorization") == "Bearer test-token"
        assert timeout == 15
        result = responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(stats, "urlopen", open_response)
    return responses


def snapshot(path: Path) -> stats.RepoStats:
    """创建已有成功快照，供失败保留和无变化场景使用。"""
    value = stats.RepoStats(
        repository="opendatalab/MinerU", stars=12345, forks=678, version="v4.3.0", updated_at="2026-12-01T00:00:00Z"
    )
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")
    return value


def test_unchanged_statistics_do_not_rewrite_timestamp_or_file(tmp_path: Path, github_api: list[object]) -> None:
    """API 数据不变时保留原始字节及时间，避免无意义的定时提交。"""
    output = tmp_path / "repo-stats.json"
    previous = snapshot(output)
    before = output.read_bytes()
    assert stats.update_stats(output, token="test-token") == previous
    assert output.read_bytes() == before
    assert github_api == []


@pytest.mark.parametrize("failed_request", [0, 1])
def test_hourly_failure_leaves_published_file_untouched(tmp_path: Path, github_api: list[object], failed_request: int) -> None:
    """仓库或发行版接口限流时任务失败，已发布快照仍保持完整。"""
    output = tmp_path / "repo-stats.json"
    snapshot(output)
    before = output.read_bytes()
    github_api[failed_request] = HTTPError("https://api.github.com/", 403, "rate limited", {}, None)
    with pytest.raises(HTTPError):
        stats.update_stats(output, token="test-token")
    assert output.read_bytes() == before


def test_document_publish_copies_previous_snapshot_on_api_failure(tmp_path: Path, github_api: list[object]) -> None:
    """全量构建目录为空时，网络故障也不能让发布过程删除上次统计。"""
    previous = tmp_path / "previous.json"
    expected = snapshot(previous)
    github_api[0] = TimeoutError("GitHub unavailable")
    output = tmp_path / "site/repo-stats.json"
    stats.update_stats(output, previous=previous, token="test-token", allow_stale=True)
    assert json.loads(output.read_text()) == expected


def test_initial_failure_cannot_publish_fake_counts(tmp_path: Path, github_api: list[object]) -> None:
    """没有有效历史结果时必须报错，不能用零值或空对象伪装成功。"""
    github_api[0] = TimeoutError("GitHub unavailable")
    output = tmp_path / "repo-stats.json"
    with pytest.raises(TimeoutError):
        stats.update_stats(output, token="test-token", allow_stale=True)
    assert not output.exists()


def test_repository_without_release_still_publishes_counts(tmp_path: Path, github_api: list[object]) -> None:
    """发行版接口的正常 404 不应使 Star/Fork 缺失。"""
    github_api[1] = HTTPError("https://api.github.com/", 404, "Not Found", {}, None)
    output = tmp_path / "repo-stats.json"
    result = stats.update_stats(output, token="test-token")
    assert result["stars"] == 12345
    assert result["forks"] == 678
    assert result["version"] is None


@pytest.mark.parametrize("bad_value", [-1, True, "123", None])
def test_invalid_api_counts_do_not_replace_valid_snapshot(tmp_path: Path, github_api: list[Any], bad_value: Any) -> None:
    """错误响应中的非法计数不能覆盖已经展示的有效数据。"""
    output = tmp_path / "repo-stats.json"
    snapshot(output)
    before = output.read_bytes()
    github_api[0]["stargazers_count"] = bad_value
    with pytest.raises(ValueError):
        stats.update_stats(output, token="test-token")
    assert output.read_bytes() == before


def test_bad_previous_snapshot_can_recover(tmp_path: Path, github_api: list[object]) -> None:
    """历史文件损坏时仍能由有效 API 响应恢复，而非永久缓存失败。"""
    output = tmp_path / "repo-stats.json"
    output.write_text("{}", encoding="utf-8")
    stats.update_stats(output, token="test-token")
    assert json.loads(output.read_text())["stars"] == 12345


def test_embed_snapshot_is_safe_and_preserves_other_assets(tmp_path: Path) -> None:
    """中英文页面嵌入合法 JSON，标签转义不破坏 HTML 或其他产物。"""
    value = snapshot(tmp_path / "repo-stats.json")
    value["version"] = '</script><script>alert("tag")</script>&'
    template = '<html><script id="__repo_stats" type="application/json">null</script></html>'
    (tmp_path / "zh").mkdir()
    pages = [tmp_path / "index.html", tmp_path / "zh/index.html"]
    for page in pages:
        page.write_text(template, encoding="utf-8")
    redirect = tmp_path / "redirect.html"
    redirect.write_text("<html>redirect</html>", encoding="utf-8")
    image = tmp_path / "logo.png"
    image.write_bytes(b"unchanged image")
    assert stats.embed_stats(tmp_path, value) == 2
    for page in pages:
        content = page.read_text()
        assert content.count("</script>") == 1
        payload = content.split('type="application/json">')[1].split("</script>")[0]
        assert json.loads(payload) == value
    assert redirect.read_text() == "<html>redirect</html>"
    assert image.read_bytes() == b"unchanged image"


def git(directory: Path, *args: str) -> str:
    """在临时仓库执行真实 Git 操作，验证发布步骤实际写入的分支。"""
    return subprocess.check_output(["git", "-C", str(directory), *args], text=True).strip()


def test_hourly_publish_changes_only_gh_pages(tmp_path: Path, github_api: list[Any]) -> None:
    """执行工作流中的真实提交推送步骤，确认 master 和其他发布文件保持不变。"""
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    worktree = tmp_path / "published"
    worktree.mkdir()
    git(worktree, "init", "--initial-branch=master")
    git(worktree, "config", "user.name", "CI test")
    git(worktree, "config", "user.email", "ci@example.invalid")
    (worktree / "index.html").write_text("unchanged documentation", encoding="utf-8")
    git(worktree, "add", ".")
    git(worktree, "commit", "-m", "initial")
    master = git(worktree, "rev-parse", "HEAD")
    git(worktree, "remote", "add", "origin", str(remote))
    git(worktree, "push", "origin", "master")
    git(worktree, "checkout", "-b", "gh-pages")
    output = worktree / "repo-stats.json"
    snapshot(output)
    git(worktree, "add", "repo-stats.json")
    git(worktree, "commit", "-m", "initial statistics")
    git(worktree, "push", "origin", "gh-pages")
    before = git(worktree, "rev-parse", "HEAD")
    github_api[0]["stargazers_count"] = 12346
    stats.update_stats(output, token="test-token")
    workflow = yaml.safe_load((ROOT / ".github/workflows/mkdocs.yml").read_text())
    publish = workflow["jobs"]["docs-repo-stats"]["steps"][-1]["run"]
    subprocess.run(["bash", "-e", "-c", publish], cwd=worktree, check=True, env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1"})
    assert git(remote, "rev-parse", "master") == master
    assert git(remote, "diff", "--name-only", before, "gh-pages") == "repo-stats.json"
    assert git(remote, "show", "gh-pages:index.html") == "unchanged documentation"
    published = git(remote, "rev-parse", "gh-pages")
    subprocess.run(["bash", "-e", "-c", publish], cwd=worktree, check=True)
    assert git(remote, "rev-parse", "gh-pages") == published


def test_publish_jobs_share_a_non_cancelling_queue() -> None:
    """检查两条发布路径的排队与令牌边界，避免相互覆盖或推送后不部署。"""
    workflow = yaml.safe_load((ROOT / ".github/workflows/mkdocs.yml").read_text())
    jobs = workflow["jobs"]
    queue = {"group": "docs-gh-pages", "cancel-in-progress": False, "queue": "max"}
    assert jobs["docs-publish"]["concurrency"] == queue
    assert jobs["docs-repo-stats"]["concurrency"] == queue
    checkout = next(step for step in jobs["docs-repo-stats"]["steps"] if step.get("with", {}).get("ref") == "gh-pages")
    assert checkout["with"]["token"] == "${{ secrets.RELEASE_TOKEN }}"
    assert "github.ref == 'refs/heads/master'" in jobs["docs-repo-stats"]["if"]
    assert classify_paths(["scripts/ci/docs_repo_stats.py"])["docs"]
