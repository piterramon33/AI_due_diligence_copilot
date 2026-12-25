"""Side-by-side comparison: figures read from the income statement, risks quoted from the risk factors."""

from __future__ import annotations

import pytest

from app.copilot.compare import compare_filings, find_income_statement, pick_risks
from app.demo import DEMO_FILINGS, preload
from app.models import Chunk
from app.storage import InMemoryStore


def _chunk(text, kind="table", section=None, n=0):
    return Chunk(chunk_id=f"doc_x:c{n:04d}", document_id="doc_x", chunk_index=n, text=text, kind=kind,
                 page_start=n + 1, page_end=n + 1, section=section)


def _table(*rows, caption="(in millions)"):
    head, *body = ["| " + " | ".join(r) + " |" for r in rows]
    return _chunk("\n".join([f"Table: Acme | {caption}", "", head, "|" + " --- |" * len(rows[0]), *body]))


@pytest.fixture(scope="module")
def demo_filings():
    if not all(f.path.exists() for f in DEMO_FILINGS):
        pytest.skip("demo filings not bundled")
    store = InMemoryStore()
    preload(store)
    return {d.company: (d, store.get_chunks(d.document_id)) for d in store.list_documents()}


# Copied by hand from the printed income statements:
# period, revenue, prior revenue, gross profit, operating income, net income, R&D
PRINTED = {
    "Apple Inc.": ("Year ended September 26, 2026", 478_834, 416_161, 233_602, 158_063, 132_175, 45_765),
    "Microsoft Corporation": ("Year ended June 30, 2026", 331_839, 281_724, 225_465, 155_237, 133_749, 35_562),
    "NVIDIA Corporation": ("Year ended Jan 25, 2026", 215_938, 130_497, 153_463, 130_387, 120_067, 18_497),
    "Tesla, Inc.": ("Year ended December 31, 2025", 94_827, 97_690, 17_094, 4_355, 3_794, 6_411),
}


@pytest.mark.parametrize("a, b", [("Apple Inc.", "Microsoft Corporation"), ("NVIDIA Corporation", "Tesla, Inc.")])
def test_demo_filings_match_their_printed_statements(demo_filings, a, b):
    result = compare_filings([demo_filings[a], demo_filings[b]])
    assert [f.company for f in result.filings] == [a, b]
    figures = {m.key: m.figures for m in result.metrics}
    for i, company in enumerate((a, b)):
        period, revenue, before, gross, operating, net, rnd = PRINTED[company]
        assert result.filings[i].period == period
        got = {key: row[i].value for key, row in figures.items()}
        assert got == pytest.approx({
            "revenue": revenue, "operating_income": operating, "net_income": net,
            "gross_margin": gross / revenue * 100, "operating_margin": operating / revenue * 100,
            "net_margin": net / revenue * 100, "rnd_share": rnd / revenue * 100,
        })
        assert figures["revenue"][i].change == pytest.approx((revenue / before - 1) * 100)


def test_demo_risks_are_verbatim_quotes_from_the_cited_risk_factor_passage(demo_filings):
    filings = list(demo_filings.values())
    for pair in (filings[:2], filings[2:]):
        result = compare_filings(pair)
        assert len(result.risks) == 8
        for i, (_, chunks) in enumerate(pair):
            passages = {c.chunk_id: c for c in chunks}
            quotes = [r.quotes[i] for r in result.risks]
            assert all(quotes)
            assert len({q.quote for q in quotes}) == len(quotes)
            for q in quotes:
                source = passages[q.citation.chunk_id]
                assert q.quote in " ".join(source.text.split())
                assert source.section.startswith("Item 1A")


def test_loss_oldest_year_first_and_thousands():
    s = find_income_statement([_table(
        ["Year Ended December 31,", "2024", "2025"],
        ["Total revenues", "$2,000", "$3,000"],
        ["Cost of revenues", "1,500", "1,800"],
        ["Loss from operations", "(400)", "(300)"],
        ["Net loss", "$(500)", "$(250)"],
        caption="(in thousands)",
    )])
    result = compare_filings([(_doc("A"), [s.chunk]), (_doc("B"), [])])
    figures = {m.key: m.figures[0] for m in result.metrics}
    assert result.filings[0].period == "Year ended December 31, 2025"
    assert [f.currency for f in result.filings] == ["$", ""]
    assert figures["revenue"].value == pytest.approx(3.0)
    assert figures["revenue"].change == pytest.approx(50)
    assert figures["gross_margin"].value == pytest.approx(40)  # no gross profit line: revenue minus cost
    assert figures["net_income"].value == pytest.approx(-0.25)
    assert figures["net_income"].change is None  # no percentage change from a loss
    assert figures["net_margin"].change == pytest.approx(-250 / 30 + 25)
    assert all(m.figures[1] is None for m in result.metrics)
    assert "No income statement could be read in B" in result.notes[0]


def _doc(company):
    from app.models import Document

    return Document(document_id=f"doc_{company}", filename="f.htm", title=company, company=company, sha256="0",
                    mime_type="text/html", page_count=1)


def test_tables_that_are_not_income_statements_are_ignored():
    segment = _table(["", "2025", "2024"], ["Revenue", "$10", "$9"], ["Operating income", "$2", "$1"])
    share = _table(["", "2025", "2024"], ["Revenue", "100.0", "100.0"], ["Net income", "12.0", "11.0"])
    no_scale = _table(["", "2025", "2024"], ["Revenue", "$10", "$9"], ["Net income", "$2", "$1"], caption="results")
    assert find_income_statement([segment, share, no_scale]) is None


def test_warns_when_a_quarter_is_compared_with_a_year():
    quarter = _table(["", "Three Months Ended", ""], ["", "Mar 31, 2026", "Mar 31, 2025"], ["Revenue", "$10", "$9"], ["Net income", "$2", "$1"])
    year = _table(["Year Ended December 31,", "2025", "2024"], ["Revenue", "$40", "$36"], ["Net income", "$8", "$4"])
    result = compare_filings([(_doc("Q"), [quarter]), (_doc("Y"), [year])])
    assert "different length" in result.notes[0]


def test_risks_skip_text_outside_the_risk_factors():
    text = "Competition could adversely affect our market share and our results of operations."
    risk = "Intense competition may harm our market share and force us to reduce our prices."
    chunks = [_chunk(text, "text", "Item 7. MD&A"), _chunk(risk, "text", "Item 1A. Risk Factors", 1)]
    assert pick_risks(chunks)["Competition"].quote == risk


def test_compare_endpoint(client, sample_10k_html):
    def upload(name, data):
        r = client.post("/documents", files={"file": (name, data, "text/html")}, data={"doc_type": "filing", "company": name})
        assert r.status_code == 201, r.text
        return r.json()["document"]["document_id"]

    a = upload("a.htm", sample_10k_html)
    b = upload("b.htm", sample_10k_html.replace(b"Acme", b"Bolt"))
    r = client.post("/api/compare", json={"document_ids": [a, b]})
    assert r.status_code == 200, r.text
    assert [f["company"] for f in r.json()["filings"]] == ["a.htm", "b.htm"]
    assert client.post("/api/compare", json={"document_ids": [a, a]}).status_code == 422
    assert client.post("/api/compare", json={"document_ids": [a]}).status_code == 422
    assert client.post("/api/compare", json={"document_ids": [a, "doc_missing"]}).status_code == 404
