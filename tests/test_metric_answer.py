"""Questions that rank companies by a figure are answered from the filings' own figures, not from search."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.api.copilot import get_ui_llm
from app.copilot.metric_answer import answer_from_statements
from app.demo import DEMO_FILINGS, comparison_questions, preload
from app.generation import FakeLLM
from app.models import Chunk, Document
from app.storage import InMemoryStore

QUESTIONS = [json.loads(line) for line in (Path(__file__).parents[1] / "eval/10k_v1/questions.jsonl").read_text().splitlines() if line]

# Eval question -> what the first sentence must say, in ranking order. Checked by hand against `expected_answer`.
ANSWERED = {
    "cross-01": ["NVIDIA", "up 65.5%", "Apple", "up 15.1%", "Tesla", "down 2.9%"],
    "cross-02": ["Apple", "$45,765 million", "NVIDIA", "$18,497 million"],
    "cross-03": ["Microsoft", "$133,749 million", "Apple", "$132,175 million"],
    "cross-04": ["Apple", "$158,063 million", "Microsoft", "$155,237 million"],
    "cross-05": ["NVIDIA", "$120,067 million", "Tesla", "$3,794 million"],
    "cross-06": ["Microsoft", "$17.95", "Apple", "$8.98", "NVIDIA", "$4.90"],
    "cross-07": ["Microsoft", "$182,935 million", "Apple", "$145,097 million"],
    "cross-08": ["Tesla", "$8,527 million", "NVIDIA", "$6,042 million"],
    "cross-09": ["NVIDIA", "71.1%", "Apple", "48.8%", "Tesla", "18.0%"],
    "cross-10": ["Tesla", "up 41.2%", "Microsoft", "up 9.5%"],
    "cross-11": ["Microsoft", "about 223,000", "Apple", "about 167,000", "Tesla", "134,785", "NVIDIA", "about 42,000"],
    "cross-12": ["Apple", "$85.8 billion", "NVIDIA", "$40.4 billion", "Microsoft", "$16.7 billion"],
    "cross-13": ["NVIDIA", "up 65.5%", "Microsoft", "up 17.8%"],
    "cross-14": ["Apple", "$36,305 million", "Tesla", "$16,513 million"],
    "cross-15": ["NVIDIA", "up 60.1%", "Tesla", "down 38.5%"],
}


@pytest.fixture(scope="module")
def demo_store():
    if not all(f.path.exists() for f in DEMO_FILINGS):
        pytest.skip("demo filings not bundled")
    store = InMemoryStore()
    preload(store)
    return store


def _lead(question, store, ids=None):
    result = answer_from_statements(question, store, ids)
    return result and result[0].claims[0].statement


def _in_order(parts, text):
    at = -1
    for part in parts:
        at = text.find(part, at + 1)
        assert at >= 0, (part, text)


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q["id"])
def test_eval_questions_are_answered_right_or_left_to_search(demo_store, q):
    lead = _lead(q["question"], demo_store)
    if q["id"] in ANSWERED:
        _in_order(ANSWERED[q["id"]], lead)
    else:
        assert lead is None


@pytest.mark.parametrize("question, parts", [
    ("Which company grew faster?", ["NVIDIA", "highest revenue growth", "Microsoft", "Apple", "Tesla"]),
    ("¿Qué empresa creció más rápido?", ["NVIDIA", "highest revenue growth", "Microsoft", "Apple", "Tesla"]),
    ("¿Quién creció más, Apple o Microsoft?", ["Microsoft", "higher revenue growth", "Apple"]),
    ("Which company's revenue fell the most?", ["Tesla", "lowest revenue growth", "down 2.9%", "Apple"]),
    ("Which company has the lowest net margin?", ["Tesla", "4.0%", "Apple", "27.6%", "Microsoft", "NVIDIA"]),
    ("Which company spends the most on R&D as a percentage of revenue?",
     ["Microsoft", "10.7%", "Apple", "9.6%", "NVIDIA", "8.6%", "Tesla", "6.8%"]),
    ("¿Qué empresa tiene más empleados?", ["Microsoft", "about 223,000", "Apple", "Tesla", "NVIDIA"]),
    ("Which company has the highest EPS?", ["Microsoft", "$17.95", "Apple", "NVIDIA", "Tesla", "$1.08"]),
    ("Which company has the most cash?", ["Apple", "Microsoft", "$20,935 million", "Tesla", "NVIDIA", "$10,605 million"]),
    ("Which company grew operating cash flow fastest?", ["NVIDIA", "up 60.3%", "Microsoft", "up 34.4%", "Apple", "up 30.2%", "Tesla", "down 1.2%"]),
    ("Which company grew capex the most?", ["NVIDIA", "up 86.7%", "Microsoft", "up 79.6%", "Tesla", "down 24.8%", "Apple", "down 28.9%"]),
    ("Which company has the most free cash flow?", ["Apple", "$136,056 million", "NVIDIA", "$96,676 million", "Microsoft", "Tesla", "$6,220 million"]),
    ("Which company has the most debt?", ["Apple", "$80,111 million", "Microsoft", "$40,294 million", "NVIDIA", "Tesla", "$8,376 million"]),
    ("Which company bought back the most stock?", ["Apple", "NVIDIA", "Microsoft", "Left out", "Tesla"]),
])
def test_other_wordings(demo_store, question, parts):
    _in_order(parts, _lead(question, demo_store))


@pytest.mark.parametrize("question", [
    "Which company grew cloud revenue faster?",  # a segment, not the income statement line
    "Why did Apple grow faster than Microsoft?",
    "Which grew faster, Apple or Amazon?",  # Amazon isn't loaded
    "Which company grew faster than Apple?",
    "Did Apple grow faster?",
    "Which company generated the most cash?",  # a flow, not the balance
    "Which company has the most cash and marketable securities?",
    "Which company spends the most on employees?",
    "Which company has the highest revenue per employee?",
    "Which company grew headcount fastest?",  # filings state only this year's
    "Which company repurchased the most shares?",  # a count of shares, not money
    "Which company has the highest basic earnings per share?",
    "Compare Apple and Tesla's buybacks",  # Tesla reports none
    "Which company grew revenue and net income fastest?",
    "Which company's revenue fell the least?",
    "Compare Apple and Tesla's operating margin in 2026",  # Tesla's latest year is 2025
])
def test_anything_unclear_goes_to_search(demo_store, question):
    assert _lead(question, demo_store) is None


def test_scope_limits_the_companies(demo_store):
    ids = {d.company: d.document_id for d in demo_store.list_documents()}
    lead = _lead("Which company grew faster?", demo_store, [ids["Apple Inc."], ids["Tesla, Inc."]])
    assert lead.startswith("Apple Inc.") and "NVIDIA" not in lead
    assert _lead("Which company grew faster?", demo_store, [ids["Apple Inc."]]) is None


def _store(*filings):
    store = InMemoryStore()
    for n, (company, header, revenue, net) in enumerate(filings):
        text = "\n".join(["Table: (in millions)", "", f"| {' | '.join(header)} |", "| --- | --- | --- |",
                          f"| Revenue | {' | '.join(revenue)} |", f"| Net income | {' | '.join(net)} |"])
        doc = Document(document_id=f"doc_{n}", filename=f"{n}.htm", title=company, company=company, sha256=str(n),
                       mime_type="text/html", page_count=1)
        store.save(doc, [Chunk(chunk_id=f"doc_{n}:c0000", document_id=f"doc_{n}", chunk_index=0, text=text, kind="table",
                               page_start=1, page_end=1)])
    return store


YEAR = ["Year Ended December 31,", "2025", "2024"]


def test_growth_from_a_loss_is_left_out_and_named():
    store = _store(("Acme", YEAR, ["$20", "$10"], ["$2", "$1"]), ("Bolt", YEAR, ["$12", "$10"], ["$3", "$2"]),
                   ("Cog", YEAR, ["$30", "$10"], ["$5", "$(4)"]))
    lead = _lead("Which company grew net income fastest?", store)
    assert lead.startswith("Acme had the higher net income growth: up 100.0%, against Bolt (up 50.0%).")
    assert "Left out, because no comparable figure could be read: Cog." in lead
    assert _lead("Did Acme or Cog grow net income faster?", store) is None


def test_no_ranking_across_unknown_currencies_or_exact_ties():
    store = _store(("Acme", YEAR, ["$20", "$10"], ["$2", "$1"]), ("Bolt", YEAR, ["40", "20"], ["3", "2"]))
    assert _lead("Which company has the highest revenue?", store) is None
    assert _lead("Which company grew revenue fastest?", store) is None  # both doubled
    assert _lead("Which company has the highest net margin?", store).startswith("Acme")


def test_a_quarter_is_not_ranked_against_a_year():
    quarter = ["Three Months Ended March 31,", "2026", "2025"]
    store = _store(("Acme", YEAR, ["$20", "$10"], ["$2", "$1"]), ("Bolt", quarter, ["$12", "$10"], ["$3", "$2"]))
    assert _lead("Which company grew faster?", store) is None


def test_ask_endpoint_skips_search_and_the_model(client):
    from app.api.documents import get_store as dep  # same dependency the client overrides

    preload(client.app.dependency_overrides[dep]())

    def no_llm(*args):
        raise AssertionError("the model must not be called")

    client.app.dependency_overrides[get_ui_llm] = lambda: FakeLLM(no_llm)
    samples = client.get("/api/status").json()["comparison_questions"]
    assert samples
    for sample in samples:
        r = client.post("/api/ask", json=sample)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["retrieval"] == "filing figures"
        shown = {s["citation"]["chunk_id"] for s in body["sources"]}
        for claim in body["answer"]["claims"]:
            assert claim["citations"] and {c["chunk_id"] for c in claim["citations"]} <= shown


def test_no_comparison_samples_without_every_demo_filing():
    assert comparison_questions(InMemoryStore()) == []
