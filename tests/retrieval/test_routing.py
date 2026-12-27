from app.retrieval import HybridRetriever, RetrievalConfig, SearchFilters
from app.retrieval.models import Candidate
from app.retrieval.routing import companies_in, company_aliases

COMPANIES = ["Apple Inc.", "NVIDIA Corporation", "Tesla, Inc.", "Microsoft Corporation"]


def test_aliases_drop_legal_suffixes():
    assert company_aliases("Apple Inc.") == {"apple inc", "apple"}
    assert "nvidia" in company_aliases("NVIDIA Corporation")
    assert "tesla" in company_aliases("Tesla, Inc.")
    assert "coca cola" in company_aliases("The Coca-Cola Company")


def test_companies_in_matches_whole_words_in_order():
    assert companies_in("What were Apple's total net sales?", COMPANIES) == ["Apple Inc."]
    assert companies_in("Compare NVIDIA's and Apple's R&D", COMPANIES) == [
        "NVIDIA Corporation", "Apple Inc."
    ]
    assert companies_in("Pineapple shipments rose", COMPANIES) == []
    assert companies_in("How concentrated is the customer base?", COMPANIES) == []


class FakeStore:
    """Chunks per company; both retrievers return every chunk the filter allows."""

    def __init__(self):
        self.calls: list[SearchFilters | None] = []
        self.chunks = {
            "Apple Inc.": ["a1", "a2", "a3"],
            "NVIDIA Corporation": ["n1", "n2", "n3"],
        }

    def known_companies(self):
        return list(self.chunks)

    def _hits(self, filters):
        self.calls.append(filters)
        names = filters.companies if filters and filters.companies else list(self.chunks)
        if filters and filters.document_ids:
            names = [n for n in names if n[0].lower() in "".join(filters.document_ids)]
        return [
            Candidate(chunk_id=c, document_id=n[0], text=c, metadata={"company": n}, score=0.0)
            for n in names
            for c in self.chunks.get(n, [])
        ]

    def vector_search(self, emb, limit, filters=None):
        return self._hits(filters)[:limit]

    def keyword_search(self, query, limit, filters=None):
        return self._hits(filters)[:limit]


class FakeEmbedder:
    def embed_query(self, q):
        return [0.0]


def retriever(store, **cfg):
    return HybridRetriever(store, FakeEmbedder(), None, RetrievalConfig(**cfg))


def test_single_company_question_is_filtered_to_that_company():
    store = FakeStore()
    hits = retriever(store).retrieve("NVIDIA revenue", top_k=5)
    assert {h.chunk_id[0] for h in hits} == {"n"}
    assert store.calls[0].companies == ["NVIDIA Corporation"]


def test_multi_company_question_interleaves_results():
    hits = retriever(FakeStore()).retrieve("Apple vs NVIDIA revenue", top_k=4)
    assert [h.chunk_id for h in hits] == ["a1", "n1", "a2", "n2"]


def test_no_company_named_or_routing_off_searches_everything():
    store = FakeStore()
    hits = retriever(store).retrieve("total revenue", top_k=6)
    assert {h.chunk_id[0] for h in hits} == {"a", "n"}
    store = FakeStore()
    hits = retriever(store, route_companies=False).retrieve("NVIDIA revenue", top_k=6)
    assert {h.chunk_id[0] for h in hits} == {"a", "n"}


def test_caller_company_filter_wins_and_empty_route_falls_back():
    store = FakeStore()
    hits = retriever(store).retrieve("NVIDIA revenue", SearchFilters(companies=["Apple Inc."]), top_k=6)
    assert {h.chunk_id[0] for h in hits} == {"a"}
    # The question names NVIDIA but the caller limited search to Apple's document.
    store = FakeStore()
    hits = retriever(store).retrieve("NVIDIA revenue", SearchFilters(document_ids=["doc_a"]), top_k=6)
    assert {h.chunk_id[0] for h in hits} == {"a"}


def test_focus_query_keeps_one_company_of_a_list():
    from app.retrieval.routing import focus_query

    q = "Which of Apple, NVIDIA and Tesla had the highest revenue growth?"
    assert focus_query(q, "NVIDIA Corporation", COMPANIES) == "NVIDIA had the highest revenue growth?"
    q = "Compare Apple's and NVIDIA's fiscal 2026 R&D spending."
    assert focus_query(q, "Apple Inc.", COMPANIES) == "Apple's fiscal 2026 R&D spending."
    # Names in separate places are part of the question, not a list to split.
    q = "How much revenue does NVIDIA get from Microsoft?"
    assert focus_query(q, "NVIDIA Corporation", COMPANIES) == q


def test_multi_company_subqueries_are_rewritten_per_company():
    seen = []

    class Recording(FakeStore):
        def keyword_search(self, query, limit, filters=None):
            seen.append((filters.companies[0] if filters and filters.companies else None, query))
            return super().keyword_search(query, limit, filters)

    retriever(Recording()).retrieve("Compare Apple's and NVIDIA's revenue", top_k=4)
    assert seen == [("Apple Inc.", "Apple's revenue"), ("NVIDIA Corporation", "NVIDIA's revenue")]


def test_abbreviations_are_spelled_out():
    from app.retrieval.query import expand_abbreviations

    assert expand_abbreviations("Apple R&D in 2026") == "Apple R&D in 2026 (research and development)"
    assert expand_abbreviations("research and development (R&D)") == "research and development (R&D)"
    assert expand_abbreviations("total revenue") == "total revenue"
