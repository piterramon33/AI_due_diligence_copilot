"""First-stage retrievers over Postgres: pgvector similarity and full-text search."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .models import Candidate

_SELECT_COLS = """
    c.id, c.document_id, c.content,
    c.metadata || jsonb_build_object(
        'chunk_index', c.chunk_index,
        'kind', c.kind,
        'page_start', c.page_start,
        'page_end', c.page_end,
        'section', c.section
    ) AS metadata
"""


@dataclass
class SearchFilters:
    """Optional restrictions applied to both retrievers."""

    document_ids: Sequence[str] | None = None
    doc_types: Sequence[str] | None = None  # filing, financial_statement, ...
    companies: Sequence[str] | None = None
    kinds: Sequence[str] | None = None  # 'text' | 'table'
    metadata: dict[str, Any] = field(default_factory=dict)  # jsonb containment

    def to_sql(self) -> tuple[str, list[Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if self.document_ids:
            clauses.append("c.document_id = ANY(%s)")
            params.append(list(self.document_ids))
        if self.doc_types:
            clauses.append("c.metadata ->> 'doc_type' = ANY(%s)")
            params.append(list(self.doc_types))
        if self.companies:
            clauses.append("c.metadata ->> 'company' = ANY(%s)")
            params.append(list(self.companies))
        if self.kinds:
            clauses.append("c.kind = ANY(%s)")
            params.append(list(self.kinds))
        if self.metadata:
            from psycopg.types.json import Jsonb

            clauses.append("c.metadata @> %s")
            params.append(Jsonb(self.metadata))
        sql = (" AND " + " AND ".join(clauses)) if clauses else ""
        return sql, params


def _uses_search_syntax(query: str) -> bool:
    q = f" {query} "
    return '"' in query or " -" in q or " OR " in q


def _row_to_candidate(row) -> Candidate:
    chunk_id, document_id, content, metadata, score = row
    return Candidate(
        chunk_id=chunk_id,
        document_id=document_id,
        text=content,
        metadata=metadata or {},
        score=float(score),
    )


class PgSearchStore:
    """Runs vector and keyword queries against the `chunks` table.

    `conn` is a psycopg 3 connection. The pgvector type adapter is registered on it.
    """

    def __init__(
        self,
        conn,
        text_search_config: str = "english",
        hnsw_ef_search: int = 100,
        keyword_ranking: str = "bm25",
        bm25_k1: float = 1.2,
        bm25_b: float = 0.75,
        bm25_pool: int = 200,
    ):
        from pgvector.psycopg import register_vector

        if keyword_ranking not in {"bm25", "ts_rank_cd"}:
            raise ValueError("keyword_ranking must be 'bm25' or 'ts_rank_cd'")
        register_vector(conn)
        self.conn = conn
        self.text_search_config = text_search_config
        self.hnsw_ef_search = hnsw_ef_search
        self.keyword_ranking = keyword_ranking
        self.bm25_k1 = float(bm25_k1)
        self.bm25_b = float(bm25_b)
        self.bm25_pool = int(bm25_pool)
        self._corpus_stats: tuple[float, int, float] | None = None  # (fetched_at, N, avgdl)
        self._companies: tuple[float, list[str]] | None = None  # (fetched_at, names)

    def known_companies(self) -> list[str]:
        """Distinct ``company`` values in chunk metadata (cached like the BM25 stats)."""
        now = time.monotonic()
        if self._companies is None or now - self._companies[0] > self._STATS_TTL_SECONDS:
            rows = self.conn.execute(
                "SELECT DISTINCT metadata ->> 'company' FROM chunks WHERE metadata ? 'company'"
            ).fetchall()
            self._companies = (now, sorted(r[0] for r in rows if r[0]))
        return self._companies[1]

    def vector_search(
        self, query_embedding: Sequence[float], limit: int, filters: SearchFilters | None = None
    ) -> list[Candidate]:
        import numpy as np

        where, params = (filters or SearchFilters()).to_sql()
        vec = np.asarray(query_embedding, dtype=np.float32)
        sql = f"""
            SELECT {_SELECT_COLS}, 1 - (c.embedding <=> %s) AS score
            FROM chunks c
            WHERE c.embedding IS NOT NULL {where}
            ORDER BY c.embedding <=> %s
            LIMIT %s
        """
        with self.conn.transaction(), self.conn.cursor() as cur:
            # SET LOCAL only lasts for this transaction. Higher ef_search = better
            # recall when filters discard many HNSW candidates.
            cur.execute(f"SET LOCAL hnsw.ef_search = {int(self.hnsw_ef_search)}")
            cur.execute(sql, [vec, *params, vec, limit])
            return [_row_to_candidate(r) for r in cur.fetchall()]

    def keyword_search(
        self, query: str, limit: int, filters: SearchFilters | None = None
    ) -> list[Candidate]:
        """Full-text search, ranked by BM25 by default.

        Postgres's own ts_rank_cd has no IDF, so on long natural-language
        questions it favours long prose chunks that repeat common words
        ("fiscal", "2026", the company name) over short table chunks holding the
        rare terms that matter. On the 10-K eval it put table evidence in the
        top 5 for 10% of table questions. BM25 is computed in SQL: document
        frequencies come from the GIN index (one count per query term), and N
        and the average chunk length are cached for a few minutes. To bound the
        cost, only the `bm25_pool` best chunks by ts_rank are BM25-scored.
        `keyword_ranking="ts_rank_cd"` restores the old ranking.

        Two query modes:
        - Plain questions ("what is the customer concentration risk") match
          ANY of the terms, so long natural-language questions still find
          chunks that mention only some of the words.
        - Queries using search syntax ("quoted phrase", -exclude, OR) go
          through websearch_to_tsquery and keep its strict semantics.
        """
        where, params = (filters or SearchFilters()).to_sql()
        cfg = self.text_search_config
        if self.keyword_ranking == "bm25" and not _uses_search_syntax(query):
            return self._bm25_search(query, limit, where, params)
        if _uses_search_syntax(query):
            tsq_sql = "websearch_to_tsquery(%s::regconfig, %s)"
        else:
            # Lexemes are already normalized by to_tsvector, so cast (not to_tsquery).
            tsq_sql = (
                "(SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery "
                "FROM unnest(to_tsvector(%s::regconfig, %s)))"
            )
        sql = f"""
            WITH q AS (SELECT {tsq_sql} AS tsq)
            SELECT {_SELECT_COLS}, ts_rank_cd(c.content_tsv, q.tsq, 32) AS score
            FROM chunks c, q
            WHERE q.tsq IS NOT NULL AND c.content_tsv @@ q.tsq {where}
            ORDER BY score DESC, c.id
            LIMIT %s
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, [cfg, query, *params, limit])
            return [_row_to_candidate(r) for r in cur.fetchall()]

    _STATS_TTL_SECONDS = 300

    def _stats(self) -> tuple[int, float]:
        now = time.monotonic()
        if self._corpus_stats is None or now - self._corpus_stats[0] > self._STATS_TTL_SECONDS:
            with self.conn.cursor() as cur:
                cur.execute("SELECT count(*), coalesce(avg(length(content_tsv)), 1) FROM chunks")
                n, avgdl = cur.fetchone()
            self._corpus_stats = (now, int(n), float(avgdl) or 1.0)
        return self._corpus_stats[1], self._corpus_stats[2]

    def _bm25_search(self, query: str, limit: int, where: str, params: list[Any]) -> list[Candidate]:
        n, avgdl = self._stats()
        if n == 0:
            return []
        k1, b = self.bm25_k1, self.bm25_b
        sql = f"""
            WITH ql AS (
                SELECT DISTINCT lexeme FROM unnest(to_tsvector(%s::regconfig, %s))
            ),
            w AS (
                SELECT ql.lexeme, ln(1 + ({n} - s.df + 0.5) / (s.df + 0.5)) AS idf
                FROM ql, LATERAL (
                    SELECT count(*) AS df FROM chunks d
                    WHERE d.content_tsv @@ quote_literal(ql.lexeme)::tsquery
                ) s
            ),
            q AS (SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS tsq FROM ql),
            pool AS (
                SELECT c.id, c.content_tsv
                FROM chunks c, q
                WHERE q.tsq IS NOT NULL AND c.content_tsv @@ q.tsq {where}
                ORDER BY ts_rank(c.content_tsv, q.tsq, 1) DESC, c.id
                LIMIT %s
            ),
            scored AS (
                SELECT pool.id, sum(
                    w.idf * (tf.n * {k1 + 1})
                    / (tf.n + {k1} * ({1 - b} + {b} * length(pool.content_tsv) / {avgdl}))
                ) AS score
                FROM pool
                CROSS JOIN LATERAL unnest(pool.content_tsv) u
                JOIN w ON w.lexeme = u.lexeme
                CROSS JOIN LATERAL (SELECT coalesce(array_length(u.positions, 1), 1) AS n) tf
                GROUP BY pool.id
            )
            SELECT {_SELECT_COLS}, scored.score
            FROM scored JOIN chunks c ON c.id = scored.id
            ORDER BY scored.score DESC, c.id
            LIMIT %s
        """
        with self.conn.cursor() as cur:
            cur.execute(sql, [self.text_search_config, query, *params, max(self.bm25_pool, limit), limit])
            return [_row_to_candidate(r) for r in cur.fetchall()]
