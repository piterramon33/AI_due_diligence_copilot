"""Give an executive summary the headline figures of every company in it.

Search ranks passages, not companies: over several filings it can return one company's
"as a percentage of revenue" table and nobody's revenue. So the income statement of each filing is
read directly (see `compare.py`) and added to the passages every model gets. The offline demo, which
can only quote, also opens with one line per filing written from those rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from app.generation.types import ChunkLike, Citation, Claim, Report
from app.storage import ChunkStore

from .compare import TO_MILLIONS, IncomeStatement, _amount, _gross_from_cost, _ratio, find_income_statement, period_phrase
from .metric_answer import _money, _moved

MAX_POINTS = 6  # same cap as the generator's executive summary
MIN_QUOTES = 2  # keep a word on the business and its risks however many companies there are


@dataclass
class Headline:
    company: str
    statement: IncomeStatement


def read_headlines(store: ChunkStore, document_ids: Sequence[str] | None) -> list[Headline]:
    """The income statement of each selected document that has a readable one, largest revenue first."""
    found = []
    for doc in store.list_documents():
        if document_ids and doc.document_id not in document_ids:
            continue
        statement = find_income_statement(store.get_chunks(doc.document_id))
        if statement:
            _gross_from_cost(statement)
            found.append(Headline(doc.company or doc.title or doc.filename, statement))
    return sorted(found, key=lambda h: -h.statement.rows["revenue"].current * TO_MILLIONS[h.statement.scale])


def add_statements(chunks: Sequence[ChunkLike], headlines: list[Headline]) -> list[ChunkLike]:
    """Put the income statements in front of the passages found by search."""
    merged = {h.statement.chunk.chunk_id: h.statement.chunk for h in headlines}
    for chunk in chunks:
        merged.setdefault(chunk.chunk_id, chunk)
    return list(merged.values())


def _figures_claim(h: Headline) -> Claim:
    s = h.statement
    dollars = "$" in s.chunk.text

    def amount(key: str, name: str, loss: str) -> str | None:
        figure = _amount(s, key)
        if not figure:
            return None
        text = f"{name if figure.value >= 0 else loss} of {_money(abs(figure.value))}"
        if key == "revenue":
            text += f" in {period_phrase(s.period)}"
        if figure.change is not None and figure.value >= 0:
            text += f", {_moved(figure.change, False)}" + (" from a year earlier" if key == "revenue" else "")
        return text if dollars else text.replace("$", "")

    gross = _ratio(s, "gross")
    parts = [
        amount("revenue", "revenue", "revenue"),
        f"gross margin of {gross.value:.1f}%" if gross else None,
        amount("operating", "operating income", "operating loss"),
        amount("net", "net income", "net loss"),
    ]
    return Claim(
        statement=f"{h.company}: {'; '.join(p for p in parts if p)} [{s.chunk.chunk_id}].",
        citations=[Citation.from_chunk(s.chunk)],
        category="financials",
        rating="high",
    )


def lead_with_figures(report: Report, headlines: list[Headline]) -> Report:
    """Open an offline summary with one line of figures per filing, then its quotes."""
    if not headlines:
        return report
    quotes = [c for c in report.claims if not c.statement[:1].islower()]  # cut mid-sentence by a page break
    if len(headlines) > 1:  # a quote about one company's segment says little about all of them
        quotes = [c for c in quotes if c.category != "financials"]
    lead = [_figures_claim(h) for h in headlines]
    claims = lead + quotes[: max(MIN_QUOTES, MAX_POINTS - len(lead))]
    return report.model_copy(update={"claims": claims, "insufficient_evidence": False})
