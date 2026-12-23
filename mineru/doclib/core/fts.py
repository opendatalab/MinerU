"""FTS5 manager and CJK tokenization."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from itertools import groupby
from typing import cast

try:
    import jieba
except ImportError:
    jieba = None  # type: ignore[assignment]

from ...types import TIER_ORDER, Tier
from ..rows import FtsContentSearchRow, FtsFilenameSearchRow
from .db import DatabaseManager

FTS_SEP = ""
# jieba 默认只切分 ASCII 和该范围内的汉字，其余字符逐字输出。
_JIEBA_HAN = re.compile("[\u4e00-\u9fd5]")


# ── tokenization ───────────────────────────────────────────────────


def tokenize_for_index(text: str) -> str:
    """Tokenize text for FTS storage.  Uses jieba + Unit Separator."""
    if not text or jieba is None:
        return text
    return FTS_SEP.join(jieba.cut(text))


def tokenize_for_query(text: str) -> str:
    """Tokenize query for FTS search.  Uses jieba + space, and FTS_SEP between the split letters of a word."""
    if not text or jieba is None:
        return text
    return " ".join(_join_split_letters(jieba.cut(text)))


def strip_sep(text: str) -> str:
    """Remove FTS separator from snippet output."""
    return text.replace(FTS_SEP, "")


# ── FTS manager ────────────────────────────────────────────────────


class FTSManager:
    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    # ── fts_contents ────────────────────────────────────────────

    @staticmethod
    def replacement_statements(
        *, sha256: str, tier: Tier | None, text: str, title: str, author: str, keep_higher_or_equal: bool = False
    ) -> list[tuple[str, tuple]]:
        """构造原子替换语句；解析发布时在同一事务中保留已有同档或更高档正文。"""
        delete_sql = "DELETE FROM fts_contents WHERE sha256=?"
        keep = ()
        if keep_higher_or_equal and tier is not None:
            keep = tuple(name for name, rank in TIER_ORDER.items() if rank >= TIER_ORDER[tier])
            delete_sql += f" AND (tier IS NULL OR tier NOT IN ({','.join('?' for _ in keep)}))"
        return [
            (delete_sql, (sha256, *keep)),
            (
                "INSERT INTO fts_contents (sha256, tier, text, title, author) "
                "SELECT ?, ?, ?, ?, ? WHERE NOT EXISTS (SELECT 1 FROM fts_contents WHERE sha256=?)",
                (sha256, tier, tokenize_for_index(text), title or "", author or "", sha256),
            ),
            ("DELETE FROM fts_rebuild_queue WHERE sha256=? AND changes()>0", (sha256,)),
        ]

    async def replace(
        self,
        *,
        sha256: str,
        tier: Tier | None,
        text: str,
        title: str,
        author: str,
    ) -> None:
        """Insert or replace content for a doc.  Caller is responsible
        for tier-gating (only call if new tier >= current)."""
        await self.db.execute_atomic(
            self.replacement_statements(sha256=sha256, tier=tier, text=text, title=title, author=author)
        )

    async def search(
        self,
        query: str,
        limit: int = 200,
        *,
        file_type: str | None = None,
        tiers: tuple[Tier, ...] | None = None,
    ) -> list[FtsContentSearchRow]:
        """按相关性检索正文，在候选上限之前应用文档类型和解析档位。"""
        tokens = _literal_query_tokens(tokenize_for_query(query))
        if not tokens or tiers == ():
            return []
        filters = [
            "fts_contents MATCH ?",
            "sha256 NOT IN (SELECT sha256 FROM fts_rebuild_queue)",
        ]
        params: list[str | int] = [" ".join(tokens)]
        if file_type:
            filters.append("EXISTS (SELECT 1 FROM docs WHERE docs.sha256 = fts_contents.sha256 AND docs.file_type = ?)")
            params.append(file_type.lower())
        if tiers is not None:
            placeholders = ", ".join("?" for _ in tiers)
            filters.append(f"tier IN ({placeholders})")
            params.extend(tiers)
        where = " AND ".join(filters)
        try:
            return cast(
                list[FtsContentSearchRow],
                await self.db.fetchall(
                    "SELECT sha256, title, author, tier, "
                    "snippet(fts_contents, 2, '<mark>', '</mark>', '...', 40) AS snippet, rank "
                    f"FROM fts_contents WHERE {where} ORDER BY rank LIMIT ?",
                    (*params, limit),
                ),
            )
        except Exception:
            return []

    async def get_tier(self, sha256: str) -> Tier | None:
        row = await self.db.fetchone("SELECT tier FROM fts_contents WHERE sha256=?", (sha256,))
        return cast(Tier | None, row["tier"]) if row else None

    async def delete(self, sha256: str) -> None:
        """同时移除正文索引和待迁移标记，防止已失效文档被重新索引。"""
        await self.db.execute_atomic(
            [
                ("DELETE FROM fts_contents WHERE sha256=?", (sha256,)),
                ("DELETE FROM fts_rebuild_queue WHERE sha256=?", (sha256,)),
            ]
        )

    # ── fts_filenames ────────────────────────────────────────────

    async def upsert_filename(self, file_id: int, filename: str, ext: str) -> None:
        await self.db.execute_atomic(
            [
                ("DELETE FROM fts_filenames WHERE file_id=?", (file_id,)),
                (
                    "INSERT INTO fts_filenames (file_id, filename, ext) VALUES (?, ?, ?)",
                    (file_id, tokenize_for_index(filename), ext),
                ),
            ]
        )

    async def search_filenames(self, query: str, limit: int | None = 50) -> list[FtsFilenameSearchRow]:
        """仅对文件名查询的最后一个词默认启用前缀匹配；None 获取完整候选快照。"""
        tokens = _literal_query_tokens(tokenize_for_query(query))
        if not tokens:
            return []
        if not tokens[-1].endswith("*"):
            tokens[-1] += "*"
        fts_query = " ".join(tokens)
        sql = (
            "SELECT file_id, ext, "
            "snippet(fts_filenames, 1, '<mark>', '</mark>', '...', 40) AS snippet "
            "FROM fts_filenames WHERE fts_filenames MATCH ? ORDER BY rank, file_id"
        )
        params: tuple[str | int, ...] = (fts_query,)
        if limit is not None:
            sql += " LIMIT ?"
            params += (limit,)
        try:
            return cast(
                list[FtsFilenameSearchRow],
                await self.db.fetchall(sql, params),
            )
        except Exception:
            return []

    async def delete_filename(self, file_id: int) -> None:
        await self.db.execute("DELETE FROM fts_filenames WHERE file_id=?", (file_id,))


# ── helpers ────────────────────────────────────────────────────────


def _letter_script(token: str) -> str | None:
    """返回字母所属的文字，取自 Unicode 名称首词（如 CYRILLIC）；ASCII 单词归入 LATIN，标点和含汉字的词返回 None。"""
    if not token.isalnum() or _JIEBA_HAN.search(token):
        return None
    if token.isascii():
        return "LATIN"
    # 长音符“ー”的名称以 KATAKANA-HIRAGANA 开头，归入片假名。
    return re.split("[ -]", unicodedata.name(token, ""), maxsplit=1)[0]


def _join_split_letters(tokens: Iterable[str]) -> list[str]:
    """将被 jieba 逐字切开的单词接回一个词项，避免变成一组不分先后的单字母条件。

    韩文、假名、俄文及带附加符号的拉丁文等在索引中逐字成词；同一单词的字母用 FTS_SEP 连接，由 FTS5 按短语匹配。
    日文和韩文常与其他文字连写，因此只连接同种文字，不同文字之间仍是独立条件。
    """
    # unicode61 不索引附加符号，忽略后天城文、泰文等单词的字母才相邻。
    letters = (token for token in tokens if not unicodedata.category(token[0]).startswith("M"))
    terms: list[str] = []
    for _, group in groupby(letters, key=str.isalnum):
        chunk = list(group)
        for script, same_script in groupby(chunk, key=_letter_script):
            run = list(same_script)
            # 与其他文字连写的平假名多为助词和词尾，要求其相连会漏掉词形不同的文档。
            if script is None or "".join(run).isascii() or (script == "HIRAGANA" and run != chunk):
                terms.extend(run)
            else:
                terms.append(FTS_SEP.join(run))
    return terms


def _literal_query_tokens(tokenized: str) -> list[str]:
    """将检索词转为 FTS5 引号字面量，前缀星号保留在引号外。

    字面量仍按既有 unicode61 索引分词，标点不保证参与匹配。
    """
    terms: list[str] = []
    # str.split() 会把词项内部的 FTS_SEP 也视为空白。
    for token in re.findall(rf"[\S{FTS_SEP}]+", tokenized):
        term = token.rstrip("*")
        prefix = term != token
        if not term:
            # Jieba 会把末尾星号分成独立词项，需将其接回前一个有效词项。
            if terms and not terms[-1].endswith("*"):
                terms[-1] += "*"
            continue
        # unicode61 索引以字母、数字和私用字符组成词项，跳过独立标点。
        if not any(char.isalnum() or unicodedata.category(char) == "Co" for char in term):
            continue
        # 加引号后操作符同名词也只是普通检索词，无需过滤 AND、OR、NOT、NEAR。
        escaped = term.replace('"', '""')
        suffix = "*" if prefix else ""
        terms.append(f'"{escaped}"{suffix}')
    return terms


MAX_FTS_CHARS = 30_000
FTS_HEAD_HALF = 15_000


def truncate_head_tail(text: str, max_chars: int = MAX_FTS_CHARS, half: int = FTS_HEAD_HALF) -> str:
    """超长正文仅保留首尾内容，沿用原有 FTS 长度与省略标记。"""
    if len(text) <= max_chars:
        return text
    return text[:half] + "\n...\n" + text[-half:]
