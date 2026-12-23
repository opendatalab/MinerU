"""验证正文检索先应用过滤条件，再截取高分候选。"""

import asyncio
from pathlib import Path

from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.core.fts import FTSManager, tokenize_for_index
from mineru.doclib.services.search_svc import SearchService


def test_search_filters_before_taking_top_ranked_matches(tmp_path: Path) -> None:
    """高分的 basic PDF 不会挤掉按文件类型查找的 flash DOCX 或按档位查找的 advanced PDF。"""

    async def run() -> None:
        """用真实 SQLite 索引检验三种过滤条件各自返回的文档。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        try:
            high_rank = tokenize_for_index("benchmark benchmark benchmark")
            lower_rank = tokenize_for_index("monthly archive content benchmark results")
            lowest_rank = tokenize_for_index("monthly archive content quarterly benchmark results")
            documents = [("pdf", "basic", high_rank)] * 200 + [
                ("docx", "flash", lower_rank),
                ("docx", "flash", lowest_rank),
                ("pdf", "advanced", lower_rank),
                ("pdf", "advanced", lowest_rank),
            ]
            statements = []
            for index, (file_type, tier, text) in enumerate(documents):
                sha = f"{index:064x}"
                statements.extend(
                    [
                        (
                            "INSERT INTO docs (sha256, short_id, size_bytes, file_type, first_seen_at, updated_at) "
                            "VALUES (?, ?, 10, ?, 1, 1)",
                            (sha, str(index), file_type),
                        ),
                        (
                            "INSERT INTO fts_contents (sha256, tier, text) VALUES (?, ?, ?)",
                            (sha, tier, text),
                        ),
                    ],
                )
            await db.execute_atomic(statements)
            fts = FTSManager(db)
            service = SearchService(db, fts)

            top = await fts.search("benchmark", limit=200)
            assert len(top) == 200
            assert all(row["tier"] == "basic" for row in top)
            for filters, expected_ids in (
                ({"file_type": "DOCX"}, ["200", "201"]),
                ({"tier": "advanced"}, ["202", "203"]),
                ({"min_tier": "advanced"}, ["202", "203"]),
            ):
                first, total = await service.search("benchmark", limit=1, **filters)
                second, second_total = await service.search("benchmark", limit=1, offset=1, **filters)
                assert total == second_total == 2
                assert [row["short_id"] for row in [*first, *second]] == expected_ids
            assert await service.search("benchmark", tier="basic", min_tier="advanced") == ([], 0)
        finally:
            await db.close()

    asyncio.run(run())


def test_multilingual_metadata_respects_type_and_tier_filters(tmp_path: Path) -> None:
    """仅元数据命中时也要保留类型和档位限制，直读文本不属于解析档位。"""

    async def run() -> None:
        """让相同词分别命中标题和作者，验证过滤后的字段原文。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        fts = FTSManager(db)
        service = SearchService(db, fts)
        for kind, tier, title, author in [("pdf", "basic", "계약서", ""), ("text", None, "", "계약管理")]:
            await db.execute(
                "INSERT INTO docs (sha256, short_id, size_bytes, file_type, first_seen_at, updated_at) "
                "VALUES (?, ?, 1, ?, 1, 1)",
                (kind, kind, kind),
            )
            await fts.replace(sha256=kind, tier=tier, text="body", title=title, author=author)
        rows, total = await service.search("계약", min_tier="flash")
        assert total == 1 and rows[0]["title"] == "계약서"
        rows, total = await service.search("계약", file_type="text")
        assert total == 1 and rows[0]["author"] == "계약管理"
        assert await service.search("계약", file_type="text", tier="basic") == ([], 0)

    asyncio.run(run())
