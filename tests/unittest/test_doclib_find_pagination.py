"""验证文件名前缀、完整候选分页及 HTTP/SDK/CLI 的参数一致性。"""

from __future__ import annotations

from doclib_test_utils import DOCLIB_AUTH_HEADERS, TEST_DOCLIB_TOKEN, create_doclib_server

from mineru.doclib.services.ingest_svc import FileRefreshResult

import asyncio
import unicodedata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from mineru.cli.commands import search as search_commands
from mineru.cli.main import app
from mineru.doclib.client import DoclibClient
from mineru.doclib.core import fts as fts_module
from mineru.doclib.core.db import DatabaseManager
from mineru.doclib.core.fts import FTSManager, tokenize_for_index

from mineru.doclib.services.search_svc import SearchService
from mineru.doclib.types import FindResponse
from mineru.errors import InvalidRequestError


async def _filename_library(tmp_path: Path, filenames: list[str]) -> tuple[DatabaseManager, FTSManager, SearchService]:
    """一次事务建立真实 FTS 与文件记录，路径不同的同名文件保留独立身份。"""
    db = DatabaseManager(str(tmp_path / "library.sqlite"))
    await db.initialize()
    statements: list[tuple[str, tuple[Any, ...]]] = []
    for file_id, filename in enumerate(filenames, start=1):
        ext = Path(filename).suffix.lstrip(".")
        statements.extend(
            [
                (
                    "INSERT INTO files (id, path, filename, ext, size_bytes, mtime_ms, first_seen_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (file_id, str(tmp_path / str(file_id) / filename), filename, ext, 10, 1, 1, 1),
                ),
                (
                    "INSERT INTO fts_filenames (file_id, filename, ext) VALUES (?, ?, ?)",
                    (file_id, tokenize_for_index(filename), ext),
                ),
            ]
        )
    await db.execute_atomic(statements)
    fts = FTSManager(db)
    return db, fts, SearchService(db, fts)


def test_filename_prefix_is_applied_only_to_final_token(tmp_path: Path) -> None:
    """前缀查询覆盖中文和多词，显式星号等价且正文索引不自动补前缀。"""

    async def run() -> None:
        """在真实 SQLite FTS 上比较隐式与显式前缀查询。"""
        db, fts, _ = await _filename_library(
            tmp_path,
            ["bench1.pdf", "bench5.pdf", "annual report2026.pdf", "项目报告2026.pdf", "annualized report2026.pdf"],
        )
        try:
            await fts.replace(sha256="f" * 64, tier="standard", text="benchmark content", title="", author="")
            for query in ("bench", "bench*", "bench*  "):
                assert [row["file_id"] for row in await fts.search_filenames(query)] == [1, 2]
            assert [row["file_id"] for row in await fts.search_filenames("annual rep")] == [3]
            assert [row["file_id"] for row in await fts.search_filenames("项目报告")] == [4]
            assert [row["file_id"] for row in await fts.search_filenames("bench1")] == [1]
            assert await fts.search_filenames("   ") == []
            assert await fts.search("bench") == []
            assert len(await fts.search("benchmark")) == 1
        finally:
            await db.close()

    asyncio.run(run())


@pytest.mark.parametrize("use_jieba", [True, False], ids=["jieba", "no-jieba"])
def test_query_terms_and_ingested_filenames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_jieba: bool) -> None:
    """核对标点两侧的独立词、显式前缀和真实入库时分列保存的扩展名。"""
    if not use_jieba:
        monkeypatch.setattr(fts_module, "jieba", None)

    sep = fts_module.FTS_SEP
    cases = {
        "report.pdf": ['"report"', '"pdf"'],
        "отпуск.pdf": ['"отпуск"', '"pdf"'],
        "(test*)": ['"test"*'],
        "C++*": ['"C"*'],
        "(C++) gui": ['"C"', '"gui"'],
        "C++ guide": ['"C"', '"guide"'],
        "C++: guide": ['"C"', '"guide"'],
        "AT&T": ['"AT"', '"T"'],
        "(AT&T) serv*": ['"AT"', '"T"', '"serv"*'],
        "!()++": [],
        "Größe*": ['"Größe"*'],
        "отпуск*": ['"отпуск"*'],
        "계약*": [f'"계{sep}약"*'],
        "(계약)": [f'"계{sep}약"'],
        "こんにちは！": [f'"{sep.join("こんにちは")}"'],
    }
    for query, expected in cases.items():
        assert fts_module._literal_query_tokens(fts_module.tokenize_for_query(query)) == expected, query

    async def run() -> None:
        """按 ingest_svc 的参数写入同名异后缀文件，并用正文排除隐式前缀的干扰。"""
        db = DatabaseManager(str(tmp_path / "library.sqlite"))
        await db.initialize()
        fts = FTSManager(db)
        names = ["report.pdf", "отпуск.pdf", "Größe.pdf", "testing.txt", "report.txt", "reports.pdf"]
        for file_id, name in enumerate(names, 1):
            path = Path(name)
            await fts.upsert_filename(file_id, path.stem, path.suffix.lstrip("."))
        for file_id, query in enumerate([*names[:3], "(test*)"], 1):
            assert [row["file_id"] for row in await fts.search_filenames(query)] == [file_id], query
        await fts.replace(sha256="doc", tier=None, text="testing", title="", author="")
        assert [row["sha256"] for row in await fts.search("(test*)")] == ["doc"]

    asyncio.run(run())


def test_doclib_search_accepts_punctuation_in_queries(tmp_path: Path) -> None:
    """使用真实 SQLite 索引验证普通标点不会使文件名或正文查询失效。"""

    async def run() -> None:
        """分别检验文件名前缀和正文显式前缀查询能容纳普通标点。"""
        db, fts, _ = await _filename_library(tmp_path, ["C++ guide.pdf", "Python guide.pdf"])
        try:
            await fts.replace(sha256="a" * 64, tier="standard", text="C++ guide to AT&T services", title="", author="")
            await fts.replace(sha256="b" * 64, tier="standard", text="Python guide to other services", title="", author="")
            for query in ("C++ guide", "(C++) gui", "C++ gui*"):
                assert [row["file_id"] for row in await fts.search_filenames(query)] == [1]
            for query in ("C++: guide", "AT&T", "(AT&T) serv*"):
                assert [row["sha256"] for row in await fts.search(query)] == ["a" * 64]
            assert await fts.search("!()++") == []
        finally:
            await db.close()

    asyncio.run(run())


@pytest.mark.parametrize("use_jieba", [True, False], ids=["jieba", "no-jieba"])
def test_doclib_search_keeps_operator_words_as_terms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_jieba: bool) -> None:
    """英文操作符同名词参与查询，单词和多词检索均不能被静默删除或解释为操作符。"""
    if not use_jieba:
        monkeypatch.setattr(fts_module, "jieba", None)

    async def run() -> None:
        """以真实索引和对照文档检查词项保留、大小写及显式前缀语义。"""
        texts = ["near field", "far field", "OR logic", "logic", "rock and roll", "rock roll", "not included", "included"]
        db, fts, _ = await _filename_library(tmp_path, [f"{text}.pdf" for text in texts])
        try:
            for file_id, text in enumerate(texts, start=1):
                await fts.replace(sha256=f"{file_id:064x}", tier="standard", text=text, title="", author="")
            queries = {
                "AND": {5},
                "and": {5},
                "and*": {5},
                "OR": {3},
                "or": {3},
                "or*": {3},
                "NOT": {7},
                "not": {7},
                "not*": {7},
                "NEAR": {1},
                "near": {1},
                "near*": {1},
                "near field": {1},
                "OR logic": {3},
                "rock AND roll": {5},
                "not included": {7},
                "field OR logic": set(),
                "near NOT field": set(),
            }
            for query, file_ids in queries.items():
                assert {row["file_id"] for row in await fts.search_filenames(query)} == file_ids, query
                assert {row["sha256"] for row in await fts.search(query)} == {f"{file_id:064x}" for file_id in file_ids}, query
        finally:
            await db.close()

    asyncio.run(run())


@pytest.mark.parametrize("use_jieba", [True, False], ids=["jieba", "no-jieba"])
def test_doclib_search_keeps_unicode61_punctuation_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_jieba: bool
) -> None:
    """查询转义只消除语法错误，现有索引仍不通过加号或井号区分 C、C++ 和 C#。"""
    if not use_jieba:
        monkeypatch.setattr(fts_module, "jieba", None)

    async def run() -> None:
        """加入相同词项的标点对照样本，明确文件名和正文搜索的匹配边界。"""
        texts = ["C++ guide", "C guide", "C# guide", "Python guide"]
        db, fts, _ = await _filename_library(tmp_path, [f"{text}.pdf" for text in texts])
        try:
            for file_id, text in enumerate(texts, start=1):
                await fts.replace(sha256=f"{file_id:064x}", tier="standard", text=text, title="", author="")
            for query in ("C++ guide", "C# guide", "C guide"):
                assert {row["file_id"] for row in await fts.search_filenames(query)} == {1, 2, 3}, query
                assert {row["sha256"] for row in await fts.search(query)} == {f"{file_id:064x}" for file_id in (1, 2, 3)}, query
        finally:
            await db.close()

    asyncio.run(run())


def test_find_paginates_all_candidates_in_stable_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """六百余条同分候选跨过旧上限与元信息批次，每页无遗漏且总数不随 limit 变化。"""

    async def run() -> None:
        """记录元信息查询批次，同时遍历真实搜索的所有分页。"""
        db, _, service = await _filename_library(tmp_path, ["report.pdf"] * 601)
        batch_sizes: list[int] = []
        fetchall = db.fetchall

        async def record_fetchall(sql: str, params: tuple[Any, ...] | None = None) -> list[dict[str, Any]]:
            """只观察元信息批大小，不替换实际 SQL 结果。"""
            if "WHERE f.id IN" in sql:
                batch_sizes.append(sum(isinstance(value, int) for value in params or ()))
            return await fetchall(sql, params)

        monkeypatch.setattr(db, "fetchall", record_fetchall)
        try:
            paths: list[str] = []
            for offset in range(0, 601, 97):
                rows, total = await service.search_filenames("report", limit=97, offset=offset)
                assert total == 601
                paths.extend(row["paths"][0] for row in rows)
            assert paths == [str(tmp_path / str(index) / "report.pdf") for index in range(1, 602)]
            assert max(batch_sizes) == 256
            assert await service.search_filenames("report", limit=50, offset=601) == ([], 601)
            assert await service.search_filenames("missing", limit=50, offset=10) == ([], 0)
        finally:
            await db.close()

    asyncio.run(run())


def test_find_filters_and_refreshes_before_pagination(tmp_path: Path) -> None:
    """删除前面的索引记录不会使后续批次漏项，扩展名与有效文件数均先于分页生效。"""

    async def run() -> None:
        """刷新期间删除 FTS 行，验证分页依赖最初的有序候选快照。"""
        filenames = ["report.pdf"] * 270 + ["report.docx"] * 10
        db, fts, service = await _filename_library(tmp_path, filenames)
        refreshed_ids: list[int] = []

        async def refresh(path: str) -> FileRefreshResult:
            """把前三个路径标记为删除，同时移除其 FTS 行。"""
            file_id = int(Path(path).parent.name)
            refreshed_ids.append(file_id)
            if file_id <= 3:
                await db.execute("UPDATE files SET status='deleted' WHERE id=?", (file_id,))
                await fts.delete_filename(file_id)
                return FileRefreshResult(file=None, status="deleted")
            return FileRefreshResult(file=None, status="known")

        try:
            rows, total = await service.search_filenames("report", ext=".PDF", limit=10, offset=260, refresh_file=refresh)
            assert total == 267
            assert [int(Path(row["paths"][0]).parent.name) for row in rows] == list(range(264, 271))
            assert refreshed_ids == list(range(1, 271))
            rows, total = await service.search_filenames("report", ext="pdf", limit=2)
            assert total == 267
            assert [int(Path(row["paths"][0]).parent.name) for row in rows] == [4, 5]
        finally:
            await db.close()

    asyncio.run(run())


@pytest.mark.parametrize(("limit", "offset", "param"), [(0, 0, "limit"), (-1, 0, "limit"), (50, -1, "offset")])
def test_find_rejects_invalid_pagination(tmp_path: Path, limit: int, offset: int, param: str) -> None:
    """非法参数在查询前返回明确的产品校验错误。"""

    async def run() -> None:
        """空索引也必须校验分页参数。"""
        db, _, service = await _filename_library(tmp_path, [])
        try:
            with pytest.raises(InvalidRequestError) as error:
                await service.search_filenames("report", limit=limit, offset=offset)
            assert error.value.param == param
        finally:
            await db.close()

    asyncio.run(run())


def test_find_http_exposes_offset_and_validates_pagination(tmp_path: Path) -> None:
    """HTTP 参数、默认值、总数和错误结构与服务层一致。"""

    async def run() -> None:
        """通过实际 ASGI 路由请求文件名查询。"""
        db, _, service = await _filename_library(tmp_path, ["report.pdf"] * 4)

        async def refresh(path: str) -> FileRefreshResult:
            """保留已有有效记录，让接口走正常刷新边界。"""
            return FileRefreshResult(file=None, status="known")

        server = create_doclib_server(
            SimpleNamespace(db=db, search_svc=service, ingest_svc=SimpleNamespace(refresh_file=refresh))
        )
        try:
            parameters = server.app.openapi()["paths"]["/api/v1/find"]["get"]["parameters"]
            assert next(item for item in parameters if item["name"] == "offset")["schema"]["default"] == 0
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=server.app), base_url="http://test", headers=DOCLIB_AUTH_HEADERS
            ) as client:
                response = await client.get("/api/v1/find", params={"query": "report", "limit": 2, "offset": 2})
                assert response.status_code == 200
                assert response.json()["total"] == 4
                assert [int(Path(row["paths"][0]).parent.name) for row in response.json()["results"]] == [3, 4]
                for endpoint in ("search", "find"):
                    escaped = await client.get(f"/api/v1/{endpoint}", params={"query": "report\x1fpdf"})
                    assert escaped.status_code == 200 and escaped.json()["query"] == "report pdf"
                invalid = await client.get("/api/v1/find", params={"query": "report", "offset": -1})
                assert invalid.status_code == 400
                assert invalid.json()["error"]["param"] == "offset"
        finally:
            await db.close()

    asyncio.run(run())


def test_find_sdk_transmits_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    """公共同步 SDK 在请求中传递分页字段，而非只改变函数签名。"""
    calls: list[dict[str, Any]] = []

    def send_request(self: DoclibClient, method: str, path: str, *, params: dict[str, Any], json_data: Any) -> httpx.Response:
        """捕获实际 HTTP 参数，返回合法的文件名搜索响应。"""
        calls.append(params)
        return httpx.Response(
            200, request=httpx.Request(method, f"http://test{path}"), json={"results": [], "total": 601, "query": "report"}
        )

    monkeypatch.setattr(DoclibClient, "_send_request", send_request)
    client = DoclibClient(base_url="http://test", token=TEST_DOCLIB_TOKEN)
    try:
        assert client.find("report", ext="pdf", limit=10, offset=200).total == 601
        assert calls == [{"query": "report", "ext": "pdf", "limit": 10, "offset": 200}]
    finally:
        client.close()


def test_find_cli_passes_offset(monkeypatch: pytest.MonkeyPatch) -> None:
    """真实 Typer 命令把 --offset 传递到 SDK，并保留默认 limit。"""
    calls: list[dict[str, Any]] = []

    class Client:
        """只替换外部连接，保留完整的 CLI 参数解析。"""

        def __init__(self, *, timeout: int) -> None:
            """验证查询命令沿用原有超时设置。"""
            assert timeout == 10

        def find(self, query: str, **kwargs: Any) -> FindResponse:
            """记录 CLI 提交的分页参数。"""
            calls.append({"query": query, **kwargs})
            return FindResponse(results=[], total=300, query=query)

    monkeypatch.setattr(search_commands, "DoclibClient", Client)
    result = CliRunner().invoke(app, ["find", "report", "--ext", "pdf", "--offset", "200", "--json"])
    assert result.exit_code == 0
    assert calls == [{"query": "report", "ext": "pdf", "limit": 50, "offset": 200}]


@pytest.mark.parametrize("use_jieba", [True, False], ids=["jieba", "no-jieba"])
def test_multilingual_content_and_filename_terms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_jieba: bool) -> None:
    """同一组词检验正文和文件名，不得误中只含分散字母或音节的对照文档。"""
    if not use_jieba:
        monkeypatch.setattr(fts_module, "jieba", None)

    async def run() -> None:
        """保留整词、跨文字词界和短语的真实 SQLite 匹配语义。"""
        cases = [
            ("отпуск", ["отпуск", "отпуск*"]),
            ("человек", ["человек"]),
            ("μίσθωση", ["μίσθωση", "μίσθωση*"]),
            ("Größe", ["Größe", "Größe*"]),
            ("été", ["été", "ete", "e\u0301te\u0301"]),
            ("cafe", ["café", "cafe"]),
            ("Hợp đồng", ["Hợp đồng"]),
            ("Nguyễn", ["Nguyen", "Nguyễn"]),
            ("tiếng", ["tieng"]),
            ("계약서를", ["계약", "(계약)", "계약*", "계약 *", "계약"]),
            ("データベース設計書", ["データベース", "テ\u3099ータ"]),
            ("おすすめです", ["おすすめ", "(おすすめ)", "おすすめ*"]),
            ("らーめん屋", ["らーめん"]),
            ("こんにちは世界", ["こんにちは！"]),
            ("عقد", ["عقد"]),
            ("חוזה", ["חוזה"]),
            ("अनुबंध", ["अनुबंध"]),
            ("किराया", ["किराया"]),
            ("สัญญาว่าจ้าง", ["สัญญา"]),
        ]
        mixed = [
            ("项目 年度 报告", ["项目报告", "项目报告*"]),
            ("annual financial report", ["annual report"]),
            ("サーバー側の重大なエラー", ["サーバーのエラー"]),
            ("Python環境の新規インストールと方法", ["Pythonのインストール方法"]),
            ("メールで担当者へのお電話による問い合わせ", ["メールでのお問い合わせ"]),
            ("PDF 문서를 빠르게 Word 문서로 변환", ["PDF를 Word로 변환"]),
        ]
        # 混合查询允许跨词命中，分散字母反例仅针对整词和短语。
        scattered = " gap ".join("".join(text for text, _ in cases))
        cases.extend(mixed)
        texts = [text for text, _ in cases] + [scattered]
        db, fts, service = await _filename_library(tmp_path, [f"{text}.pdf" for text in texts])
        for i, text in enumerate(texts, 1):
            await fts.replace(sha256=f"{i:064x}", tier="standard", text=text, title="", author="")
        for i, (_, queries) in enumerate(cases, 1):
            for query in queries:
                assert [row["file_id"] for row in await fts.search_filenames(query)] == [i], query
                assert [row["sha256"] for row in await fts.search(query)] == [f"{i:064x}"], query
        rows, total = await service.search_filenames("계약")
        assert total == 1 and fts_module.FTS_SEP not in rows[0]["snippet"]

    asyncio.run(run())


def test_multilingual_whole_words_and_explicit_prefixes(tmp_path: Path) -> None:
    """正文按整词匹配，文件名末词与显式星号均允许更长的词形。"""

    async def run() -> None:
        """在扩展词形上区分精确与前缀匹配。"""
        pairs = [("отпуск", "отпуска"), ("μίσθωση", "μίσθωσης"), ("Größe", "Größen")]
        db, fts, _ = await _filename_library(tmp_path, [f"{word}.pdf" for _, word in pairs])
        for i, (prefix, word) in enumerate(pairs, 1):
            await fts.replace(sha256=str(i), tier=None, text=word, title="", author="")
            assert await fts.search(prefix) == []
            assert [row["sha256"] for row in await fts.search(prefix + "*")] == [str(i)]
            assert [row["file_id"] for row in await fts.search_filenames(prefix)] == [i]

    asyncio.run(run())


def test_combining_marks_preserve_words_and_highlights(tmp_path: Path) -> None:
    """泰文、天城文和阿拉伯文的组合标记应参与匹配并保留在高亮范围内。"""

    async def run() -> None:
        """对照仅组合标记不同的词，并核对正文整词与文件名前缀的区别。"""
        words = ["กัน", "กิน", "สวัสดี", "किराया", "कराया", "عَقْد"]
        _, fts, _ = await _filename_library(tmp_path, [f"{word}.pdf" for word in words])
        for i, word in enumerate(words, 1):
            await fts.replace(sha256=str(i), tier=None, text=word, title="", author="")
        for i, word in enumerate(words, 1):
            rows = await fts.search(word)
            assert [row["sha256"] for row in rows] == [str(i)], word
            assert fts_module.strip_sep(rows[0]["snippet"]) == f"<mark>{word}</mark>"
            assert [row["file_id"] for row in await fts.search_filenames(word)] == [i], word
        assert await fts.search("ع") == []
        for idx, (decorated, plain) in enumerate([("⚠️Warning", "Warning"), ("❤️Love", "Love")], start=len(words) + 1):
            await fts.replace(sha256=f"emoji-{idx}", tier=None, text=decorated, title="", author="")
            await fts.upsert_filename(idx, decorated, "pdf")
            for query in (plain, decorated):
                assert [row["sha256"] for row in await fts.search(query)] == [f"emoji-{idx}"], query
                assert [row["file_id"] for row in await fts.search_filenames(query)] == [idx], query

    asyncio.run(run())


def test_nfd_and_nfc_are_interchangeable_for_both_indexes(tmp_path: Path) -> None:
    """模拟 macOS 分解形式，验证双向查询及返回文件名不受索引归一化影响。"""

    async def run() -> None:
        """分别以 NFC 和 NFD 写入同一名称，再以两种形式检索。"""
        words = [
            ("été", "ete"),
            ("계약", "계약"),
            ("データ", "データ"),
            ("café", "cafe"),
            ("Nguyễn", "Nguyen"),
            ("tiếng", "tieng"),
            ("Hợp", "Hop"),
            ("Müller", "Muller"),
            ("İstanbul", "istanbul"),
        ]
        forms = [(word, unicodedata.normalize("NFD", word), plain) for word, plain in words]
        texts = [text for nfc, nfd, _ in forms for text in (nfc, nfd)]
        db, fts, service = await _filename_library(tmp_path, [f"{text}.pdf" for text in texts])
        for i, text in enumerate(texts, 1):
            await fts.replace(sha256=str(i), tier=None, text=text, title="", author="")
        for i, (nfc, nfd, plain) in enumerate(forms):
            for query in (nfc, nfd, plain):
                assert {row["sha256"] for row in await fts.search(query)} == {str(2 * i + 1), str(2 * i + 2)}
                rows, total = await service.search_filenames(query)
                assert total == 2 and {row["filename"] for row in rows} == {f"{nfc}.pdf", f"{nfd}.pdf"}

    asyncio.run(run())


def test_script_cluster_boundaries_and_literal_separators(monkeypatch: pytest.MonkeyPatch) -> None:
    """核对组合标记、长音符、扩展表意文字及用户输入的分隔符。"""
    sep = fts_module.FTS_SEP
    for word in ["Größe", "человек", "किराया", "عقد", "İstanbul", "Łódź", "ＡＢＣ", "漢\u0301"]:
        assert tokenize_for_index(word) == word
    for clusters in [
        ["ら", "ー", "め", "ん"],
        ["サ", "ー", "バ", "ー"],
        ["ｻ", "ｰ", "ﾊ", "ﾞ", "ｰ"],
        ["สั", "ญ", "ญ", "า"],
        ["ສັ", "ນ"],
        ["မြ", "န်"],
        ["ខ្", "មែ", "រ"],
        ["བོ", "ད"],
        ["㐀", "𠀀", "鿖"],
    ]:
        text = "".join(clusters)
        assert tokenize_for_index(text) == sep.join(clusters)
        assert fts_module.tokenize_for_query(text) == sep.join(clusters)
    assert fts_module._literal_query_tokens(fts_module.tokenize_for_query(f"계{sep}약")) == ['"계"', '"약"']
    assert fts_module.tokenize_for_query("メールでのお問い合わせ") == f"メ{sep}ー{sep}ル で の お 問 い 合 わ せ"
    text = "ＡＢＣ  合同\u0301！\n계약、สัญญา  résumé 123"
    assert fts_module.strip_sep(tokenize_for_index(text)) == text
    monkeypatch.setattr(fts_module, "jieba", None)
    assert tokenize_for_index("合\u0301同") == f"合\u0301{sep}同"
    assert fts_module.tokenize_for_query("合\u0301同") == "合\u0301 同"
