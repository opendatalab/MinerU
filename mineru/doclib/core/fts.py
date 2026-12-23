"""FTS5 索引管理与多语种分词。"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from typing import cast

try:
    import jieba
except ImportError:
    jieba = None  # type: ignore[assignment]

from ...types import TIER_ORDER, Tier
from ..rows import FtsContentSearchRow, FtsFilenameSearchRow
from .db import DatabaseManager

FTS_SEP = "\x1f"


# ── tokenization ───────────────────────────────────────────────────


def _script(ch: str, previous: str | None) -> str | None:
    """按基字符区分需要显式分词的文字，其余交给 unicode61。"""
    cp = ord(ch)
    if cp < 0x0E00:
        return None
    if 0x4E00 <= cp <= 0x9FD5:
        return "HAN"
    if (
        0xAC00 <= cp <= 0xD7A3
        or 0x1100 <= cp <= 0x11FF
        or 0x3130 <= cp <= 0x318F
        or 0xA960 <= cp <= 0xA97F
        or 0xD7B0 <= cp <= 0xD7FF
    ):
        return "HANGUL"
    if 0x3041 <= cp <= 0x3096 or 0x309D <= cp <= 0x309F:
        return "HIRAGANA"
    if cp in (0x30FC, 0xFF70):
        return "HIRAGANA" if previous == "HIRAGANA" else "KATAKANA"
    if (
        0x30A1 <= cp <= 0x30FA
        or 0x30FD <= cp <= 0x30FF
        or 0x31F0 <= cp <= 0x31FF
        or 0xFF66 <= cp <= 0xFF6F
        or 0xFF71 <= cp <= 0xFF9F
    ):
        return "KATAKANA"
    if 0x3400 <= cp <= 0x4DBF or 0x9FD6 <= cp <= 0x9FFF or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x323AF:
        return "CJK_EXT"
    if ch.isalnum():
        if 0x0E00 <= cp <= 0x0E7F:
            return "THAI"
        if 0x0E80 <= cp <= 0x0EFF:
            return "LAO"
        if 0x1000 <= cp <= 0x109F or 0xA9E0 <= cp <= 0xA9FF or 0xAA60 <= cp <= 0xAA7F:
            return "MYANMAR"
        if 0x1780 <= cp <= 0x17FF:
            return "KHMER"
        if 0x0F00 <= cp <= 0x0FFF:
            return "TIBETAN"
    return None


def _script_runs(text: str) -> Iterator[tuple[str | None, list[str]]]:
    """合并基字符及后续组合标记，再按相邻文字类型分段。"""
    script = None
    clusters: list[str] = []
    start = 0
    while start < len(text):
        end = start + 1
        while end < len(text) and unicodedata.category(text[end]).startswith("M"):
            end += 1
        current = _script(text[start], script)
        if clusters and current != script:
            yield script, clusters
            clusters = []
        script = current
        clusters.append(text[start:end])
        start = end
    if clusters:
        yield script, clusters


def _han_words(clusters: list[str]) -> Iterator[str]:
    """仅将汉字段交给 jieba，把单独切出的组合标记接回前一个词。"""
    if jieba is None:
        yield from clusters
        return
    word = ""
    for part in jieba.cut("".join(clusters)):
        if word and not unicodedata.category(part[0]).startswith("M"):
            yield word
            word = ""
        word += part
    if word:
        yield word


def tokenize_for_index(text: str) -> str:
    """汉字按词、假名等按字簇写入，保留其余文字的原始词界。"""
    pieces: list[str] = []
    for script, clusters in _script_runs(unicodedata.normalize("NFC", text)):
        if script == "HAN":
            pieces.extend(_han_words(clusters))
        elif script is None:
            # 防止附在符号后的组合标记（如 emoji 变体选择符 U+FE0F）在 Mn 词类中粘到后续单词开头。
            buf: list[str] = []
            for cluster in clusters:
                if len(cluster) > 1 and not (cluster[0].isalnum() or unicodedata.category(cluster[0]) == "Co"):
                    if buf:
                        pieces.append("".join(buf))
                        buf.clear()
                    pieces.append(cluster)
                else:
                    buf.append(cluster)
            if buf:
                pieces.append("".join(buf))
        else:
            pieces.extend(clusters)
    return FTS_SEP.join(pieces)


def _word_edge(run: tuple[str | None, list[str]], edge: int) -> bool:
    """检查邻段靠近平假名的一端是否为文字，标点和空白均为词界。"""
    script, clusters = run
    return script is not None or clusters[edge][0].isalnum()


def _query_words(clusters: list[str]) -> Iterator[str]:
    """按词界拆开文件名和扩展名，单独保留星号供前一个有效词使用。"""
    word: list[str] = []
    for cluster in clusters:
        if cluster[0].isalnum() or unicodedata.category(cluster[0]) == "Co":
            word.append(cluster)
            continue
        if word:
            yield "".join(word)
            word.clear()
        if cluster == "*":
            yield "*"
    if word:
        yield "".join(word)


def tokenize_for_query(text: str) -> str:
    """用分隔符保留连续字簇的短语边界，独立词项之间允许出现其他内容。"""
    text = unicodedata.normalize("NFC", text).replace(FTS_SEP, " ")
    runs = list(_script_runs(text))
    terms: list[str] = []
    for i, (script, clusters) in enumerate(runs):
        if script == "HAN":
            terms.extend(_han_words(clusters))
        elif script is None:
            terms.extend(_query_words(clusters))
        elif script == "HIRAGANA" and (
            (i > 0 and _word_edge(runs[i - 1], -1)) or (i + 1 < len(runs) and _word_edge(runs[i + 1], 0))
        ):
            # 与其他文字连写的平假名允许分散匹配，独立平假名仍需连续。
            terms.extend(clusters)
        else:
            terms.append(FTS_SEP.join(clusters))
    return " ".join(terms)


def strip_sep(text: str) -> str:
    """Remove FTS separator from snippet output."""
    return text.replace(FTS_SEP, "")


# ── FTS manager ────────────────────────────────────────────────────


class FTSManager:
    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    # ── fts_contents ────────────────────────────────────────────

    @staticmethod
    def content_insert_statement(*, sha256: str, tier: Tier | None, text: str, title: str, author: str) -> tuple[str, tuple]:
        """解析发布和旧索引迁移共用分词逻辑，保留事务内已存在的记录。"""
        return (
            "INSERT INTO fts_contents (sha256, tier, text, title, author) "
            "SELECT ?, ?, ?, ?, ? WHERE NOT EXISTS (SELECT 1 FROM fts_contents WHERE sha256=?)",
            (sha256, tier, tokenize_for_index(text), tokenize_for_index(title or ""), tokenize_for_index(author or ""), sha256),
        )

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
            FTSManager.content_insert_statement(sha256=sha256, tier=tier, text=text, title=title, author=author),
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

    @staticmethod
    def metadata_update_statement(sha256: str, *, title: str, author: str) -> tuple[str, tuple]:
        """构造可与源属性合并写入同一事务的索引更新语句。"""
        return (
            "UPDATE fts_contents SET title=?, author=? WHERE sha256=?",
            (tokenize_for_index(title), tokenize_for_index(author), sha256),
        )

    async def update_metadata(self, sha256: str, *, title: str, author: str) -> None:
        """同步已有索引的标题和作者，不改变正文和档位。"""
        await self.db.execute(*self.metadata_update_statement(sha256, title=title, author=author))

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


def _literal_query_tokens(tokenized: str) -> list[str]:
    """将检索词转为 FTS5 引号字面量，前缀星号保留在引号外。

    字面量仍按既有 unicode61 索引分词，标点不保证参与匹配。
    """
    terms: list[str] = []
    # str.split() 会把短语内部的分隔符也视为空白。
    for token in re.findall(rf"[\S{FTS_SEP}]+", tokenized):
        term = token.rstrip("*")
        prefix = term != token
        if not term:
            # 跨文字分段后末尾星号可能独立成词，需将其接回前一个有效词项。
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
