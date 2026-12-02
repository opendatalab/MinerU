"""获取文档站仓库统计；只更新发布产物，失败时保留上次有效数据。"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REPOSITORY = "opendatalab/MinerU"


class RepoStats(TypedDict):
    """发布给浏览器的固定字段；时间表示这份统计快照的生成时间。"""

    repository: str
    stars: int
    forks: int
    version: str | None
    updated_at: str


def validate_stats(value: Any) -> RepoStats:
    """拒绝错误仓库、空结果和非法计数，避免覆盖可用快照。"""
    if not isinstance(value, dict) or value.get("repository") != REPOSITORY:
        raise ValueError("Invalid repository statistics identity")
    for key in ("stars", "forks"):
        if type(value.get(key)) is not int or not 0 <= value[key] <= 2**53 - 1:
            raise ValueError(f"Invalid repository statistics field: {key}")
    if "version" not in value or (value["version"] is not None and not isinstance(value["version"], str)):
        raise ValueError("Invalid repository statistics version")
    timestamp = value.get("updated_at")
    if not isinstance(timestamp, str) or datetime.fromisoformat(timestamp.replace("Z", "+00:00")).tzinfo is None:
        raise ValueError("Invalid repository statistics timestamp")
    return RepoStats(
        repository=REPOSITORY,
        stars=value["stars"],
        forks=value["forks"],
        version=value["version"],
        updated_at=timestamp,
    )


def request_json(path: str, token: str) -> dict[str, Any]:
    """用 Actions 的只读令牌访问固定 GitHub API，令牌不写入发布内容。"""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "MinerU-docs-repository-statistics",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(f"https://api.github.com/repos/{REPOSITORY}{path}", headers=headers)
    with urlopen(request, timeout=15) as response:
        result = json.load(response)
    if not isinstance(result, dict):
        raise ValueError("GitHub API returned an invalid object")
    return result


def fetch_stats(token: str) -> RepoStats:
    """读取仓库计数与最新正式发行版；无发行版时仍展示 Star/Fork。"""
    repository = request_json("", token)
    try:
        release = request_json("/releases/latest", token)
        version = release["tag_name"]
        if not isinstance(version, str) or not version:
            raise ValueError("GitHub API returned an invalid release tag")
    except HTTPError as error:
        if error.code != 404:
            raise
        version = None
    return validate_stats(
        {
            "repository": repository["full_name"],
            "stars": repository["stargazers_count"],
            "forks": repository["forks_count"],
            "version": version,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        }
    )


def update_stats(output: Path, *, previous: Path | None = None, token: str = "", allow_stale: bool = False) -> RepoStats:
    """无变化不改快照；定时失败报错，文档发布可显式使用旧快照继续。"""
    previous = previous if previous is not None else output
    old = None
    if previous.is_file():
        try:
            old = validate_stats(json.loads(previous.read_text(encoding="utf-8")))
        except (ValueError, TypeError) as error:
            print(f"::warning::Ignoring invalid previous repository statistics: {error}")
    try:
        stats = fetch_stats(token)
    except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as error:
        if not allow_stale or old is None:
            raise
        print(f"::warning::Repository statistics refresh failed; retaining the last valid snapshot: {error}")
        stats = old
    # 只有统计内容变化才生成新快照，避免仅因时间变化产生定时提交。
    if old is not None and all(stats[key] == old[key] for key in ("repository", "stars", "forks", "version")):
        stats = old
    if output != previous or stats != old:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return stats


def embed_stats(site_dir: Path, stats: RepoStats) -> int:
    """将有效快照嵌入新构建页面，首次访问或 JSON 请求失败时也能显示统计。"""
    payload = json.dumps(validate_stats(stats), ensure_ascii=True)
    payload = payload.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    pattern = re.compile(r'(<script id="__repo_stats" type="application/json">).*?(</script>)', re.DOTALL)
    count = 0
    for path in site_dir.rglob("*.html"):
        content = path.read_text(encoding="utf-8")
        # 使用回调保留 JSON 中的反斜线转义，避免把标签内容解析成 HTML。
        updated, matches = pattern.subn(lambda match: match[1] + payload + match[2], content)
        if matches:
            path.write_text(updated, encoding="utf-8")
            count += 1
    if not count:
        raise ValueError("No repository statistics placeholders found in the built site")
    return count


def main() -> None:
    """供定时任务和正常发布共用；只有正常发布需要更新页面内嵌快照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--allow-stale", action="store_true")
    parser.add_argument("--embed-site", type=Path)
    args = parser.parse_args()
    stats = update_stats(
        args.output, previous=args.previous, token=os.environ.get("GH_TOKEN", ""), allow_stale=args.allow_stale
    )
    if args.embed_site:
        print(f"Embedded repository statistics in {embed_stats(args.embed_site, stats)} pages")


if __name__ == "__main__":
    main()
