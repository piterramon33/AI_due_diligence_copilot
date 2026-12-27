"""Hybrid retrieval: vector + keyword, fused with RRF, then cross-encoder reranked."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

from .embeddings import Embedder
from .fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from .models import RetrievedChunk
from .query import expand_abbreviations
from .rerank import Reranker
from .routing import companies_in, focus_query
from .store import PgSearchStore, SearchFilters

log = logging.getLogger(__name__)


@dataclass
class RetrievalConfig:
    # GUESSES, tune once there is an eval set of diligence questions.
    vector_k: int = 50  # candidates from pgvector
    keyword_k: int = 50  # candidates from full-text search
    rrf_k: int = DEFAULT_RRF_K
    vector_weight: float = 1.0
    keyword_weight: float = 1.0
    rerank_top_n: int = 30  # how many fused candidates the cross-encoder sees
    top_k: int = 8  # chunks returned to generation
    min_rerank_score: float | None = None  # drop chunks below this, if set
    # Restrict the search to the companies a question names (see routing.py).
    # Several named companies are searched one by one and their results interleaved.
    route_companies: bool = True
    # For several companies, search each with the question rewritten for that company alone.
    focus_subqueries: bool = True
    # Append full forms of abbreviations such as R&D or capex (see query.py).
    expand_abbreviations: bool = True


class HybridRetriever:
    def __init__(
        self,
        store: PgSearchStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        config: RetrievalConfig | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.config = config or RetrievalConfig()

    def retrieve(
        self,
        query: str,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        top_k = top_k or self.config.top_k
        query = query.strip()
        if not query:
            return []

        named = self._named_companies(query, filters)
        if len(named) == 1:
            hits = self._search(query, replace(filters or SearchFilters(), companies=named), top_k)
            if hits:
                return hits
        elif len(named) > 1:
            per_company = [
                self._search(
                    focus_query(query, c, named) if self.config.focus_subqueries else query,
                    replace(filters or SearchFilters(), companies=[c]),
                    top_k,
                )
                for c in named
            ]
            hits = _interleave(per_company, top_k)
            if hits:
                return hits
        # No company named, or the named ones have nothing within the caller's filters.
        return self._search(query, filters, top_k)

    def _named_companies(self, query: str, filters: SearchFilters | None) -> list[str]:
        if not self.config.route_companies or (filters is not None and filters.companies):
            return []
        known = getattr(self.store, "known_companies", None)
        if known is None:
            return []
        try:
            return companies_in(query, known())
        except Exception:  # routing is an optimisation; never let it break search
            log.exception("company routing failed; searching without it")
            return []

    def _search(
        self, query: str, filters: SearchFilters | None, top_k: int
    ) -> list[RetrievedChunk]:
        cfg = self.config
        if cfg.expand_abbreviations:
            query = expand_abbreviations(query)
        vector_hits = self.store.vector_search(
            self.embedder.embed_query(query), cfg.vector_k, filters
        )
        keyword_hits = self.store.keyword_search(query, cfg.keyword_k, filters)
        fused = reciprocal_rank_fusion(
            {"vector": vector_hits, "keyword": keyword_hits},
            k=cfg.rrf_k,
            weights={"vector": cfg.vector_weight, "keyword": cfg.keyword_weight},
        )
        log.debug(
            "hybrid query=%r filters=%r vector=%d keyword=%d fused=%d",
            query, filters, len(vector_hits), len(keyword_hits), len(fused),
        )

        if self.reranker is None:
            return fused[:top_k]

        pool = fused[: cfg.rerank_top_n]
        scores = self.reranker.score(query, [c.text for c in pool])
        for chunk, s in zip(pool, scores, strict=True):
            chunk.rerank_score = s
        pool.sort(key=lambda c: (-c.rerank_score, -c.rrf_score, c.chunk_id))
        if cfg.min_rerank_score is not None:
            pool = [c for c in pool if c.rerank_score >= cfg.min_rerank_score]
        return pool[:top_k]


def _interleave(lists: list[list[RetrievedChunk]], limit: int) -> list[RetrievedChunk]:
    """Round-robin by rank so every named company is represented near the top."""
    out: list[RetrievedChunk] = []
    seen: set[str] = set()
    for i in range(max((len(x) for x in lists), default=0)):
        for hits in lists:
            if i < len(hits) and hits[i].chunk_id not in seen:
                seen.add(hits[i].chunk_id)
                out.append(hits[i])
                if len(out) == limit:
                    return out
    return out
