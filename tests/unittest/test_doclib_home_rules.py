"""验证路径规则开头的用户主目录可以匹配已登记的绝对路径。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.services.config_svc import ConfigService
from mineru.doclib.types import RuleType


@pytest.mark.parametrize("rule_type", ["exclude", "parsing_rule"])
@pytest.mark.parametrize(
    "pattern,relative_path,matches",
    [
        ("~/Private/*", "Private/2026/contract.pdf", True),
        ("~/Private/*", "Papers/Private/contract.pdf", False),
        ("*/Private/*", "Private/contract.pdf", True),
        ("~$*", "$report.pdf", False),
    ],
)
def test_rules_expand_leading_home_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rule_type: RuleType,
    pattern: str,
    relative_path: str,
    matches: bool,
) -> None:
    """两类规则都展开开头的 ~/，主目录名中的方括号不作为通配符。"""
    home = (tmp_path / "user[1]").resolve()
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    async def run() -> None:
        """通过真实配置服务登记规则并匹配主目录中的文件。"""
        db = DatabaseManager(str(tmp_path / "doclib.db"))
        await db.initialize()
        config = ConfigService(db)
        await config.add_rule("", rule_type, pattern)

        matched = await config.match_rules(str(home / relative_path), rule_type)

        assert [rule["pattern"] for rule in matched] == ([pattern] if matches else [])

    asyncio.run(run())
