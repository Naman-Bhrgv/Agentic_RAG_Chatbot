"""Hybrid search: keyword (SQLite FTS5 / BM25) + meaning (Qwen embeddings)."""
from __future__ import annotations

import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RRF_K = 60       # standard constant for reciprocal rank fusion
CANDIDATES = 20  # how many results each method contributes

STOPWORDS = set(
    "a an and are as at be by can do does for from how i in is it me my of on or "
    "our should that the their there to was we what when where which who why will "
    "with you your".split()
)


@dataclass(frozen=True)
class Passage:
    chunk_id: int
    path: str
    page: int
    text: str
    url: str = ""       # web link, set for GitHub passages
    location: str = ""  # e.g. "lines 10-40"; PDFs fall back to the page

    @property
    def name(self) -> str:
        return self.path if self.url else Path(self.path).name

    @property
    def label(self) -> str:
        return f"{self.name}, {self.location or f'page {self.page}'}"

    @property
    def link(self) -> str:
        """GitHub lines, or a file link that opens the PDF at the cited page."""
        return self.url or f"{Path(self.path).as_uri()}#page={self.page}"


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> list[int]:
    """Merge ranked id lists; items ranked well by several lists rise to the top.

    Ties go to the item seen first, so the earlier list (keywords) wins them.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)  # stable sort


class Index:
    def __init__(self, db_path: str, qwen):
        if not Path(db_path).is_file():
            raise ValueError("No index found. Run:  python main.py ingest <pdf or folder> "
                             "and/or --github owner/repo")
        self.qwen = qwen
        with closing(sqlite3.connect(db_path)) as db:
            columns = {r[1] for r in db.execute("PRAGMA table_info(chunks)")}
            if "url" not in columns:
                raise ValueError("This index is from an older version. Run ingest again.")
            model = db.execute(
                "SELECT value FROM meta WHERE key = 'embed_model'").fetchone()[0]
            if model != qwen.settings.embed_model:
                raise ValueError(
                    f"The index was built with '{model}' but the current embedding model "
                    f"is '{qwen.settings.embed_model}'. Run ingest again.")
            rows = db.execute(
                "SELECT id, path, page, text, url, location, embedding "
                "FROM chunks ORDER BY id").fetchall()
        self.db_path = db_path
        self.passages = {r[0]: Passage(*r[:6]) for r in rows}
        self.ids = [r[0] for r in rows]
        # Fine in memory for thousands of passages.
        self.matrix = np.vstack([np.frombuffer(r[6], dtype=np.float32) for r in rows])

    def keyword_search(self, query: str, limit: int = CANDIDATES) -> list[int]:
        words = [w for w in re.findall(r"\w+", query.lower()) if w not in STOPWORDS]
        if not words:
            return []
        # Quote every word so user input is never parsed as FTS query syntax.
        match = " OR ".join(f'"{w}"' for w in dict.fromkeys(words))
        with closing(sqlite3.connect(self.db_path)) as db:
            rows = db.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
                "ORDER BY bm25(chunks_fts), rowid LIMIT ?", (match, limit)).fetchall()
        return [r[0] for r in rows]

    def vector_search(self, query: str, limit: int = CANDIDATES) -> list[int]:
        vector = np.array(self.qwen.embed([query], is_query=True)[0], dtype=np.float32)
        vector /= np.linalg.norm(vector) + 1e-12
        order = np.argsort(-(self.matrix @ vector), kind="stable")[:limit]
        return [self.ids[i] for i in order]

    def search(self, query: str, top_k: int = 5) -> list[Passage]:
        merged = reciprocal_rank_fusion(
            [self.keyword_search(query), self.vector_search(query)])
        return [self.passages[i] for i in merged[:top_k]]
