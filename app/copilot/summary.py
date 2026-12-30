"""Give an executive summary the headline figures of every company in it.

Search ranks passages, not companies: over several filings it can return one company's
"as a percentage of revenue" table and nobody's revenue. So the income statement of each filing is
read directly (see `compare.py`) and added to the passages every model gets. The offline demo, which
can only quote, also opens with one line per filing written from those rows. Over several companies
it then quotes one risk from each, on the theme that filing dwells on more than the others do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from app.generation.types import ChunkLike, Citation, Claim, Report
from app.storage import ChunkStore

from .compare import TO_MILLIONS, IncomeStatement, _amount, _gross_from_cost, _ratio, find_income_statement, period_phrase, pick_risks, risk_shares
from .metric_answer import _money, _moved

MAX_POINTS = 6  # same cap as the generator's executive summary
MIN_QUOTES = 2  # when no risks can be read, keep a word on the business however many companies there are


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


def _company_risks(store: ChunkStore, headlines: list[Headline]) -> list[Claim]:
    """One verbatim risk per company, each on a different theme while themes last."""
    risks, shares = {}, {}
    for h in headlines:
        if h.company in risks:  # another filing of the same company
            continue
        chunks = store.get_chunks(h.statement.chunk.document_id)
        found = pick_risks(chunks)
        if found:
            risks[h.company], shares[h.company] = found, risk_shares(chunks)
    if len(risks) < 2:
        return []

    def lean(company: str, theme: str) -> float:
        others = [s[theme] for c, s in shares.items() if c != company]
        return shares[company][theme] - sum(others) / len(others)

    # The clearest leanings choose first.
    ranked = sorted(((lean(c, t), c, t) for c in risks for t in risks[c]), key=lambda r: -r[0])
    chosen: dict[str, str] = {}
    for fresh_only in (True, False):
        for _, company, theme in ranked:
            if company not in chosen and not (fresh_only and theme in chosen.values()):
                chosen[company] = theme
    claims = []
    for company in risks:  # same order as the figures
        risk = risks[company][chosen[company]]
        claims.append(Claim(
            statement=f"{company}: “{risk.quote}” [{risk.citation.chunk_id}]",
            citations=[risk.citation], category=f"risk: {chosen[company].lower()}", rating="medium",
        ))
    return claims


def add_company_lines(report: Report, headlines: list[Headline], store: ChunkStore) -> Report:
    """Open an offline summary with one line of figures per filing, then one risk per company or, for one, its quotes."""
    if not headlines:
        return report
    quotes = [c for c in report.claims if not c.statement[:1].islower()]  # cut mid-sentence by a page break
    if len(headlines) > 1:  # a quote about one company's segment says little about all of them
        quotes = [c for c in quotes if c.category != "financials"]
    lead = [_figures_claim(h) for h in headlines]
    claims = lead + (_company_risks(store, headlines) or quotes[: max(MIN_QUOTES, MAX_POINTS - len(lead))])
    return report.model_copy(update={"claims": claims, "insufficient_evidence": False})
