"""The bundled 10-Ks preload, and the offline demo answers numeric questions from its tables."""

from __future__ import annotations

import pytest

from app.copilot.demo_llm import DemoLLM, table_rows
from app.copilot.qa import answer_question
from app.copilot.retrieve import KeywordRetriever
from app.demo import DEMO_FILINGS, preload, sample_questions, write_snapshot
from app.storage import InMemoryStore


@pytest.fixture(scope="module")
def demo_store():
    if not all(f.path.exists() for f in DEMO_FILINGS):
        pytest.skip("demo filings not bundled")
    store = InMemoryStore()
    assert len(preload(store)) == len(DEMO_FILINGS)
    return store


def test_preload_is_idempotent_and_labelled(demo_store):
    assert preload(demo_store) == []
    docs = demo_store.list_documents()
    assert sorted(d.company for d in docs) == sorted(f.company for f in DEMO_FILINGS)
    for doc in docs:
        assert doc.metadata["demo"] is True
        assert doc.metadata["source_url"].startswith("https://www.sec.gov/")
        assert doc.metadata.get("form_type") == "10-K"
        sections = {c.section for c in demo_store.get_chunks(doc.document_id)}
        assert "Item 1A. Risk Factors" in sections


def _contents(store):
    """Everything stored, in listing order, minus the ingestion time."""
    return [(d.model_dump(exclude={"ingested_at"}), store.get_chunks(d.document_id)) for d in store.list_documents()]


def test_snapshot_loads_the_same_filings_without_parsing(demo_store, tmp_path, monkeypatch):
    path = tmp_path / "snapshot.json"
    write_snapshot(path)
    monkeypatch.setattr("app.demo.ingest_bytes", lambda *a, **k: pytest.fail("parsed despite the snapshot"))
    store = InMemoryStore()
    assert len(preload(store, path)) == len(DEMO_FILINGS)
    assert _contents(store) == _contents(demo_store)


@pytest.mark.parametrize("content", ["not json", '{"key": "outdated", "filings": []}'])
def test_unusable_snapshot_falls_back_to_parsing(tmp_path, content):
    path = tmp_path / "snapshot.json"
    path.write_text(content)
    assert len(preload(InMemoryStore(), path)) == len(DEMO_FILINGS)


def _doc_id(store, company):
    return next(d.document_id for d in store.list_documents() if d.company == company)


def test_table_rows_glue_currency_and_percent_cells():
    md = "|  | 2026 | Change |  | 2025 |\n| --- | --- | --- | --- | --- |\n| iPhone | $254,098 | 21 | % | $209,586 |"
    assert table_rows(md) == ["iPhone: 2026: $254,098; Change: 21%; 2025: $209,586."]


def test_header_row_dollar_and_percent_columns_stay_apart():
    md = ("| (Dollars in millions) | 2025 | 2024 | $ | % |  |\n| --- | --- | --- | --- | --- | --- |\n"
          "| Total revenues | $94,827 | $97,690 | $(2,863) | (3) | % |")
    assert table_rows(md) == ["Total revenues: 2025: $94,827; 2024: $97,690; Change: $(2,863); Change: (3)%."]


def test_demo_answers_net_sales_from_the_table(demo_store):
    retriever = KeywordRetriever(demo_store)
    question = "What were total net sales and how did they change from last year?"
    chunks = retriever.search(question, [_doc_id(demo_store, "Apple Inc.")], 8)
    answer = answer_question(DemoLLM(), question, chunks)
    assert answer.claims, answer
    assert "478,834" in answer.claims[0].statement
    assert not answer.rejected


def test_every_filing_has_samples_and_each_gets_a_cited_answer(demo_store):
    samples = sample_questions(demo_store)
    assert {s["company"] for s in samples} == {f.company for f in DEMO_FILINGS}
    retriever = KeywordRetriever(demo_store)
    for s in samples:
        chunks = retriever.search(s["question"], [s["document_id"]], 8)
        assert {c.document_id for c in chunks} == {s["document_id"]}
        answer = answer_question(DemoLLM(), s["question"], chunks)
        assert answer.claims and all(c.citations for c in answer.claims), s["question"]


def test_public_demo_caps_uploads_and_protects_the_sample(client, monkeypatch):
    from app.api.documents import get_store as dep  # same dependency the client overrides

    store = client.app.dependency_overrides[dep]()
    n_samples = len(preload(store))
    sample = store.list_documents()[0].document_id
    monkeypatch.setenv("DDC_PUBLIC_DEMO", "1")
    monkeypatch.setenv("DDC_MAX_UPLOADS", "2")
    for i in range(3):
        r = client.post("/documents", files={"file": (f"n{i}.txt", f"# Note {i}\nRevenue grew {i}%.".encode(), "text/plain")})
        assert r.status_code == 201, r.text
    names = [d.filename for d in store.list_documents()]
    assert len(names) == n_samples + 2 and "n0.txt" not in names and "n2.txt" in names
    assert client.delete(f"/documents/{sample}").status_code == 403
    assert client.get("/api/status").json()["public_demo"] is True
