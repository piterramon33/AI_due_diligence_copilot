"""Short questions a first-time visitor types, in English or Spanish, over the bundled filings."""

from __future__ import annotations

import pytest

from app.copilot.plain_question import answer_plain_question, search_plan
from app.copilot.spanish import is_spanish, to_english
from app.demo import DEMO_FILINGS, preload
from app.storage import InMemoryStore


@pytest.fixture(scope="module")
def demo_store():
    if not all(f.path.exists() for f in DEMO_FILINGS):
        pytest.skip("demo filings not bundled")
    store = InMemoryStore()
    preload(store)
    return store


@pytest.mark.parametrize("question, parts", [
    ("What was Apple's revenue?", ["Apple", "$478,834 million"]),
    ("Apple revenue 2025", ["Apple", "$416,161 million the year before"]),
    ("How many employees does Tesla have?", ["Tesla", "134,785"]),
    ("Is Apple profitable?", ["Apple", "net margin of 27.6%"]),
    ("Did Tesla's revenue fall?", ["Tesla", "down 2.9%"]),
    ("How much did Apple make?", ["Apple", "$478,834 million", "net income of $132,175 million"]),
    ("¿Cuánto facturó Apple?", ["Apple", "$478,834 million"]),
    ("cuantos empleados tiene microsoft", ["Microsoft", "223,000"]),
    ("¿Cuál fue la ganancia neta de Microsoft?", ["Microsoft", "$133,749 million"]),
    ("¿Cuánto gastó NVIDIA en investigación y desarrollo?", ["NVIDIA", "$18,497 million"]),
    ("What does Apple do?", ["designs, manufactures and markets smartphones"]),
])
def test_one_company(demo_store, question, parts):
    answer, chunks = answer_plain_question(question, demo_store)
    assert len(answer.claims) == 1
    assert all(p in answer.claims[0].statement for p in parts), answer.claims[0].statement
    assert {c.chunk_id for c in answer.claims[0].citations} <= {c.chunk_id for c in chunks}
    assert ("en inglés" in (answer.note or "")) == is_spanish(question)


@pytest.mark.parametrize("question", ["What are Tesla's main risks?", "risks of tesla", "¿Cuáles son los principales riesgos de Tesla?"])
def test_risks_are_quoted_from_that_company(demo_store, question):
    tesla = next(d.document_id for d in demo_store.list_documents() if d.company == "Tesla, Inc.")
    answer, chunks = answer_plain_question(question, demo_store)
    assert len(answer.claims) >= 3 and {c.document_id for c in chunks} == {tesla}
    text = {c.chunk_id: " ".join(c.text.split()) for c in chunks}
    for claim in answer.claims:
        quote = claim.statement.split("”")[0].lstrip("“")
        assert quote in text[claim.citations[0].chunk_id]


@pytest.mark.parametrize("question, note", [
    ("What was Amazon's revenue?", "No filing from Amazon"),
    ("Which grew faster, Apple or Amazon?", "No filing from Amazon"),
    ("¿Cuáles fueron los ingresos de Mercado Libre?", "No hay ningún documento de Mercado Libre"),
])
def test_a_company_that_is_not_loaded_is_named_not_answered(demo_store, question, note):
    answer, _ = answer_plain_question(question, demo_store)
    assert not answer.claims and answer.insufficient_evidence and note in answer.note


def test_no_investment_advice(demo_store):
    answer, _ = answer_plain_question("Should I buy Tesla stock?", demo_store)
    assert "investment advice" in answer.note and "Tesla" in answer.claims[0].statement


@pytest.mark.parametrize("question", [
    "What was Azure revenue?",
    "How does Apple compete with Google?",
    "What are the main supply chain risks?",
    "What is Apple's market cap?",
    "What was Tesla's net income in 2020?",
    "How much revenue did Microsoft get from OpenAI?",
])
def test_anything_else_goes_to_search(demo_store, question):
    assert answer_plain_question(question, demo_store) is None


def test_search_is_narrowed_to_the_company_named(demo_store):
    ids = {d.company: d.document_id for d in demo_store.list_documents()}
    plan = search_plan("Who is the CEO of NVIDIA?", demo_store)
    assert plan.document_ids == [ids["NVIDIA Corporation"]]
    assert "NVIDIA" not in plan.query and "Chief Executive Officer" in plan.query
    assert search_plan("What about tariffs?", demo_store).document_ids is None
    # A ticked document wins: another company's name is then just a word.
    apple_only = [ids["Apple Inc."]]
    assert search_plan("competition with Microsoft", demo_store, apple_only).document_ids == apple_only


def test_spanish_words_become_the_filings_words():
    assert to_english("¿Cuáles son los riesgos de la cadena de suministro?") == "risks supply chain"
    for english in ("What are the main supply chain risks?", "Los Angeles factory", "net sales"):
        assert not is_spanish(english) and to_english(english) == english


def test_api_flags_weak_answers(client):
    from app.api.documents import get_store as dep  # same dependency the client overrides

    preload(client.app.dependency_overrides[dep]())
    ask = lambda q: client.post("/api/ask", json={"question": q}).json()["answer"]  # noqa: E731
    assert "may not answer" in ask("What is Apple's market cap?")["note"]
    assert "Probá" in ask("hola")["note"]
    strong = ask("How much did Azure and other cloud services revenue grow?")
    assert strong["claims"] and strong["note"] is None and strong["question"].startswith("How much did Azure")
