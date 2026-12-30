"""An executive summary gives every company's revenue in dollars, whatever search returns."""

from __future__ import annotations

import re

import pytest

from app.api.copilot import get_ui_llm
from app.copilot.compare import find_income_statement
from app.copilot.demo_llm import DemoLLM
from app.copilot.summary import Headline, _figures_claim
from app.demo import DEMO_FILINGS, preload
from app.generation import FakeLLM
from app.generation.types import DraftReport
from app.models import Chunk
from app.storage import InMemoryStore, get_store

# Printed in each filing's income statement, largest revenue first.
FIGURES = {
    "Apple Inc.": ["$478,834 million", "up 15.1%", "$158,063 million", "$132,175 million"],
    "Microsoft Corporation": ["$331,839 million", "up 17.8%", "$155,237 million", "$133,749 million"],
    "NVIDIA Corporation": ["$215,938 million", "up 65.5%", "$130,387 million", "$120,067 million"],
    "Tesla, Inc.": ["$94,827 million", "down 2.9%", "$4,355 million", "$3,794 million"],
}


@pytest.fixture(scope="module")
def demo_store():
    if not all(f.path.exists() for f in DEMO_FILINGS):
        pytest.skip("demo filings not bundled")
    store = InMemoryStore()
    preload(store)
    return store


def _summary(client, store, llm, ids=None):
    client.app.dependency_overrides[get_store] = lambda: store
    client.app.dependency_overrides[get_ui_llm] = lambda: llm
    r = client.post("/api/reports", json={"kind": "executive_summary", "document_ids": ids})
    assert r.status_code == 200, r.text
    return r.json()


def _check_line(claim, company):
    assert claim["statement"].startswith(f"{company}: revenue of ")
    for figure in FIGURES[company]:
        assert figure in claim["statement"]
    assert claim["citations"][0]["source_title"].startswith(company)


def test_summary_of_all_filings_opens_with_each_companys_revenue(client, demo_store):
    body = _summary(client, demo_store, DemoLLM())
    claims = body["report"]["claims"]
    for claim, company in zip(claims, FIGURES):
        _check_line(claim, company)
    risks = claims[len(FIGURES):]
    assert [c["category"] for c in risks] == [  # one per company, in the same order as the figures
        "risk: regulation and legal", "risk: competition", "risk: trade and geopolitics", "risk: supply chain",
    ]
    for claim, company in zip(risks, FIGURES):
        quote = re.fullmatch(rf"{re.escape(company)}: “(.+)” \[(.+)\]", claim["statement"])
        cited = demo_store.get_chunk(quote[2])
        assert quote[1] in " ".join(cited.text.split())
        assert cited.metadata["company"] == company and claim["citations"][0]["section"] == "Item 1A. Risk Factors"
    assert not any("100.0%" in c["statement"] for c in claims)
    shown = {s["citation"]["chunk_id"] for s in body["sources"]}
    assert all(ci["chunk_id"] in shown for c in claims for ci in c["citations"])


@pytest.mark.parametrize("company", FIGURES)
def test_summary_of_one_filing_opens_with_its_revenue(client, demo_store, company):
    ids = [d.document_id for d in demo_store.list_documents() if d.company == company]
    claims = _summary(client, demo_store, DemoLLM(), ids)["report"]["claims"]
    _check_line(claims[0], company)
    assert 1 < len(claims) <= 6
    assert not any(c["category"].startswith("risk:") for c in claims)  # nothing to set one filing against


def test_a_real_model_gets_every_income_statement(client, demo_store):
    prompts = []

    def responder(system, prompt, schema):
        prompts.append(prompt)
        return {"claims": [], "insufficient_evidence": True}

    report = _summary(client, demo_store, FakeLLM(responder))["report"]
    assert report["claims"] == []  # its own words only: nothing is added to them
    for doc in demo_store.list_documents():
        statement = find_income_statement(demo_store.get_chunks(doc.document_id))
        assert f'<source id="{statement.chunk.chunk_id}"' in prompts[0]


def _table(text):
    return Chunk(chunk_id="doc_x:c0001", document_id="doc_x", chunk_index=1, text=text, kind="table", page_start=1, page_end=1)


def test_a_loss_is_called_a_loss():
    chunk = _table("(in millions)\n\n| | 2025 | 2024 |\n|---|---|---|\n| Revenue | $80 | $100 |\n| Net loss | $(50) | $(20) |")
    text = _figures_claim(Headline("Acme", find_income_statement([chunk]))).statement
    assert text == "Acme: revenue of $80.0 million in fiscal 2025, down 20.0% from a year earlier; net loss of $50.0 million [doc_x:c0001]."


def test_percent_of_revenue_rows_are_never_headline_figures():
    table = "| | 2025 | 2024 |\n|---|---|---|\n| Revenue | 100.0 | % | 100.0 | % |\n| Net income | 55.6 | % | 55.8 | % |"
    prompt = f'<sources>\n<source id="doc_x:c0001">\n{table}\n</source>\n</sources>\n\nWrite an executive summary of Acme.'
    report = DemoLLM().generate(system="", prompt=prompt, schema=DraftReport)
    assert not any(re.search(r"100\.0|55\.6", c.statement) for c in report.claims)
