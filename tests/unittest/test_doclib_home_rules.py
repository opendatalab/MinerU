"""验证路径规则在 Doclib 服务端展开主目录。"""

import asyncio
from pathlib import Path

import pytest

from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.services.config_svc import ConfigService, _expand_home_pattern
from mineru.doclib.types import RuleType


@pytest.mark.parametrize("rule_type", ["exclude", "parsing_rule"])
def test_rule_expands_literal_server_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rule_type: RuleType) -> None:
    """主目录中的方括号按字面匹配，模式本身保留通配符和波浪号。"""
    home = tmp_path / "user[1]"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))

    async def scenario() -> None:
        """从规则登记到匹配和命中计数均使用真实数据库。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        config = ConfigService(db)
        pattern = "~/papers/*.pdf"
        rule_id = await config.add_rule("papers", rule_type, pattern)
        matched = await config.match_rules(str(home / "papers" / "one.pdf"), rule_type)
        assert [(rule["id"], rule["pattern"]) for rule in matched] == [(rule_id, pattern)]
        assert not await config.match_rules(str(tmp_path / "user1" / "papers" / "one.pdf"), rule_type)
        stored = next(rule for rule in await config.list_rules(rule_type) if rule["id"] == rule_id)
        assert stored["pattern"] == pattern and stored["hit_count"] == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("pattern", ["~$*", "*/~$*", "docs/~/papers/*", "~other/*.pdf", "~"])
def test_non_home_patterns_stay_literal(pattern: str) -> None:
    """保留 Office 锁文件和位于路径中间的波浪号。"""
    assert _expand_home_pattern(pattern) == pattern
