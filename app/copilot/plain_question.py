"""The short questions people type first: "What was Apple's revenue?", "Tesla risks", "¿Cuánto facturó Apple?".

Keyword search does badly on them. The company's name is on every page of its filing, so passages that repeat
it win over the income statement. Like `metric_answer.py`, this reads the figure (or the risk factors) from the
filing itself, and only when every word of the question is understood. Everything else goes to search, with
`search_plan` narrowing it to the company named.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.generation.demo import _sentences
from app.generation.types import Citation, Claim
from app.models import Chunk, Document
from app.retrieval.query import expand_abbreviations
from app.retrieval.routing import companies_in, company_aliases
from app.storage import ChunkStore

from .compare import pick_risks, risk_shares
from .metric_answer import (
    BALANCES, DEFAULT_METRIC, FELL, FLOW, GREW, GROUP, HIGH, LOW, MODEL, NEUTRAL, NOTES, NOTES_ES, WHICH, MetricQuestion,
    _and, _annual_statement, _detail, _entries, _plain, _words, _year, read_question,
)
from .qa import Answer
from .quoted_answers import TOPICS, quote_claim
from .retrieve import tokenize
from .revenue_lines import parse_line_question, line_claims
from .spanish import is_spanish, plain, to_english
from .summary import _company_risks, _figures_claim, read_headlines

MAX_RISKS = 5

# Companies a visitor may ask about that are usually not loaded. Only used when the rest of the question is
# understood, so "competition from Google" still goes to search.
WELL_KNOWN = (
    "Amazon", "Google", "Alphabet", "Meta", "Facebook", "Netflix", "Intel", "AMD", "Broadcom", "Qualcomm", "TSMC", "Oracle",
    "Salesforce", "Adobe", "IBM", "Cisco", "OpenAI", "Anthropic", "Samsung", "Sony", "Uber", "Airbnb", "Spotify", "PayPal", "Visa",
    "Mastercard", "JPMorgan", "Goldman Sachs", "Berkshire Hathaway", "Walmart", "Costco", "Coca-Cola", "Pepsi", "PepsiCo",
    "McDonald's", "Starbucks", "Nike", "Disney", "Boeing", "Ford", "General Motors", "Toyota", "BYD", "Rivian", "Pfizer",
    "Johnson & Johnson", "Exxon", "Chevron", "Palantir", "Coinbase", "Shopify", "Mercado Libre", "MercadoLibre", "YPF", "Globant",
)
MONEY = _words("compare compared comparison comparar compara comparacion earn earned earns make made makes money doing performance results financials "
               "finances numbers figures dinero plata resultados numeros finanzas va anda")
TALK = _words("tell show give me about please dame decime contame mostrame sobre como")
DOES = _words("hace hacen dedica se")
RISK = _words("risk risks riesgo riesgos")
RISK_TALK = _words("main key biggest top major principal principales mayores mayor factor factors factores face faces facing enfrenta there hay")
HEADING_RE = re.compile(r"^(?:GENERAL|Company Background|Our Company|Overview)\s+(?=[A-Z])")  # glued to the first sentence
BUSINESS_RE = re.compile(r"\bwhat (?:does|do|is|are)\b|\bwho (?:is|are)\b|\bque (?:hace|es)\b|\bquien es\b|a que se dedica", re.I)
ABOUT_RE = re.compile(r"\b(designs?|develops?|manufactures?|pioneered|technology company|sells?|provides?)\b", re.I)
ADVICE_RE = re.compile(r"\bshould i (?:buy|sell|invest)|\bgood (?:investment|buy)\b|\bconviene (?:comprar|vender|invertir)|\b(?:debo|deberia) (?:comprar|vender|invertir)", re.I)


@dataclass(frozen=True)
class SearchPlan:
    query: str  # in English, without the names of the companies it is narrowed to
    document_ids: list[str] | None


def _by_company(store: ChunkStore, document_ids: list[str] | None) -> dict[str, list[Document]]:
    found: dict[str, list[Document]] = {}
    for d in store.list_documents():
        if not document_ids or d.document_id in document_ids:
            found.setdefault(d.company or d.title or d.filename, []).append(d)
    return found


def _missing_companies(question: str, loaded: list[str]) -> list[str]:
    aliases = {a for name in loaded for a in company_aliases(name)}
    named = companies_in(question, [n for n in WELL_KNOWN if n.lower() not in aliases])
    # "meta", "visa" and "ford" are also words.
    return [n for n in named if n not in {"Meta", "Visa", "Ford"} or n in question]


def _answer(question: str, claims: list[Claim], store: ChunkStore, note: str | None = None) -> tuple[Answer, list[Chunk]]:
    ids = dict.fromkeys(c.chunk_id for claim in claims for c in claim.citations)
    chunks = [c for c in map(store.get_chunk, ids) if c]
    if claims and is_spanish(question):
        note = " ".join(filter(None, ["Los documentos están en inglés, así que la respuesta también.", note]))
    return Answer(question=question, claims=claims, insufficient_evidence=not claims, model=MODEL, note=note), chunks


def _not_loaded(question: str, missing: list[str], loaded: list[str]) -> str:
    names = ", ".join(loaded).rstrip(".")
    if is_spanish(question):
        return f"No hay ningún documento de {_and(missing)} cargado. Podés preguntar por: {names}."
    return f"No filing from {_and(missing)} is loaded here. You can ask about: {names}."


def _figures(question: str, metric: tuple, growth: bool, year: int | None, by_company: dict, store: ChunkStore):
    label, row, ratio, _ = metric
    for y in (year, year + 1) if year else (None,):  # a filing also prints the year before its own
        q = MetricQuestion(label, row, ratio, growth, False, tuple(by_company), y)
        entries, missing = _entries(q, by_company, store)
        if y != year:
            entries = [e for e in entries if e.figure.change is not None]
        if entries and (len(by_company) == 1 or not missing or len(entries) > 1):
            break
    else:
        return None
    claims = [Claim(statement=f"{_detail(e, q)} [{e.figure.citation.chunk_id}]", citations=[e.figure.citation],
                    category="figures", rating="high") for e in entries]
    return _answer(question, claims, store, (NOTES_ES if is_spanish(question) else NOTES).get(row) if row != "eps" else None)


def _risks(question: str, by_company: dict, store: ChunkStore):
    ids = [d.document_id for docs in by_company.values() for d in docs]
    if len(by_company) > 1:
        claims = _company_risks(store, read_headlines(store, ids))
    else:
        chunks = [c for i in ids for c in store.get_chunks(i)]
        found, shares = pick_risks(chunks), risk_shares(chunks)
        themes = sorted(found, key=lambda t: -shares.get(t, 0))[:MAX_RISKS]
        claims = [Claim(statement=f"“{found[t].quote}” [{found[t].citation.chunk_id}]", citations=[found[t].citation],
                        category=f"risk: {t.lower()}", rating="high") for t in themes]
    return _answer(question, claims, store) if claims else None


def _business(question: str, by_company: dict, store: ChunkStore):
    """The first sentence of each Business section that says what the company makes."""
    claims = []
    for company, docs in by_company.items():
        chunks = [c for c in store.get_chunks(docs[0].document_id) if re.match(r"item 1\. ", c.section or "", re.I) and c.kind != "table"]
        said = [(HEADING_RE.sub("", s), c) for c in chunks for s in _sentences(c.text) if ABOUT_RE.search(s) and s[:1].isupper() and len(s.split()) >= 8]
        claims += [Claim(statement=f"“{s}” [{c.chunk_id}]", citations=[Citation.from_chunk(c)], category=company, rating="high")
                   for s, c in said[:1]]
    return _answer(question, claims, store) if claims else None


def _topic(question: str, companies: list[str]):
    """The one-sentence topic the question asks about, when it asks nothing else."""
    text = _plain(question)
    for topic in TOPICS:
        if topic.asked.search(text) and topic.needs.search(text):
            read = read_question(topic.asked.sub(" ", text), companies)
            if not read.metrics and read.left - TALK - topic.extra <= WHICH | NEUTRAL:
                return topic, read.companies, read.years
    return None


def _quotes(question: str, topic, by_company: dict, years: frozenset[int], store: ChunkStore):
    claims, without = [], []
    for company, docs in by_company.items():
        claim = quote_claim(company, topic, store.get_chunks(docs[0].document_id))
        if claim and all(str(y) in claim.statement for y in years):
            claims.append(claim)
        else:
            without.append(company)
    if not claims:
        return None
    spanish = is_spanish(question)
    notes = [topic.note[spanish]] if topic.note else []
    if without:
        names = _and(without).rstrip(".")
        notes.append(f"Sin una frase clara sobre esto: {names}." if spanish else f"No clear sentence on this from: {names}.")
    return _answer(question, claims, store, " ".join(notes) or None)


def _revenue_lines(question: str, q, by_company: dict, years: frozenset[int], store: ChunkStore):
    claims = []
    for company, docs in by_company.items():
        statement = _annual_statement(docs, store, None)
        if statement and years <= {_year(statement), _year(statement) - 1}:
            claims += line_claims(company, q, store.get_chunks(statement.chunk.document_id), statement, _year(statement))
    if not claims:
        return None
    note = None
    if q.units:
        note = "El informe da las ventas en dinero, no en unidades." if is_spanish(question) else "The filing gives sales in money, not in units."
    return _answer(question, claims, store, note)


def answer_plain_question(question: str, store: ChunkStore, document_ids: list[str] | None = None) -> tuple[Answer, list[Chunk]] | None:
    """(answer, cited chunks), or None to let search answer."""
    by_company = _by_company(store, document_ids)
    if not by_company:
        return None
    missing = _missing_companies(question, list(by_company))
    asked_topic = _topic(question, [*by_company, *missing])
    if asked_topic:
        topic, named, years = asked_topic
        if missing:
            return _answer(question, [], store, _not_loaded(question, missing, list(by_company)))
        return _quotes(question, topic, {c: by_company[c] for c in named or by_company}, years, store)
    read = read_question(question, [*by_company, *missing])
    left = read.left - TALK
    metric = read.metrics[0] if len(read.metrics) == 1 else None
    growth = bool(left & (GREW | FELL))
    asked = None
    if len(read.metrics) > 1 or len(read.years) > 1:
        return None
    ranking = HIGH | LOW | GROUP if missing else frozenset()  # with every company loaded, `metric_answer` has had its turn
    if (metric or growth) and left <= GREW | FELL | WHICH | NEUTRAL | ranking and not (metric and metric[1] in BALANCES and left & FLOW):
        asked = "figures"
    elif not metric and left & RISK and left <= RISK | RISK_TALK | WHICH | NEUTRAL:
        asked = "risks"
    elif not metric and read.companies and left <= MONEY | DOES | WHICH | NEUTRAL:
        # Nothing but a name, or "how much did Apple make?": the headline figures. "What does Apple do?" goes to search.
        if left & MONEY or not BUSINESS_RE.search(plain(question)):
            asked = "overview"
        else:
            asked = "business"
    advice = read.companies and ADVICE_RE.search(plain(question))
    if advice:
        asked = "overview"
    if not asked:
        line = parse_line_question(read)
        if line and missing:
            return _answer(question, [], store, _not_loaded(question, missing, list(by_company)))
        return _revenue_lines(question, line, {c: by_company[c] for c in read.companies or by_company}, read.years, store) if line else None
    if missing:
        return _answer(question, [], store, _not_loaded(question, missing, list(by_company)))

    scope = {c: by_company[c] for c in read.companies or by_company}
    if asked == "figures":
        return _figures(question, metric or DEFAULT_METRIC, growth, next(iter(read.years), None), scope, store)
    if asked == "risks":
        return _risks(question, scope, store)
    if asked == "business":
        return _business(question, scope, store)
    headlines = read_headlines(store, [d.document_id for docs in scope.values() for d in docs])
    if not headlines or read.years:
        return None
    note = None
    if advice:
        note = ("Esta demo no da consejos de inversión. Estos son los números principales del informe anual." if is_spanish(question)
                else "This demo doesn't give investment advice. These are the headline figures from the annual report.")
    return _answer(question, [_figures_claim(h) for h in headlines], store, note)


def search_plan(question: str, store: ChunkStore, document_ids: list[str] | None = None) -> SearchPlan:
    """What to search for, and where: only the filings of the companies named, in the words the filings use."""
    query = to_english(question)
    by_company = _by_company(store, document_ids)
    named = companies_in(question, list(by_company))
    if named:
        document_ids = [d.document_id for c in named for d in by_company[c]]
        for alias in sorted({a for c in named for a in company_aliases(c)}, key=len, reverse=True):
            words = r"[\s,.\-]+".join(map(re.escape, alias.split()))
            query = re.sub(rf"(?<![\w&]){words}(?:['’]s?)?(?![\w&])", " ", query, flags=re.I)
    query = re.sub(r"\bCEO\b", "Chief Executive Officer", expand_abbreviations(query), flags=re.I)
    return SearchPlan(" ".join(query.split()), document_ids)


# Words of a question that say nothing about its subject.
FILLER = _words("much many share come came comes main key biggest total amount year last fiscal say says there get got change changed did would could "
                "should about during any some most more than have lose")
WANTS_NUMBER_RE = re.compile(r"\b(?:how much|how many|revenue|sales|price|rate|percent(?:age)?)\b", re.I)
MIN_COVERED = 0.6


def is_weak(query: str, claims: list[Claim]) -> bool:
    """Whether the best quote misses too much of what was asked to pass for an answer. Compares word beginnings,
    so "risks" meets "risk" and "manufacturing" meets "manufacture"."""
    asked = {t[:5] for t in tokenize(query) if t not in FILLER and not t.isdigit()}
    if not claims or not asked:
        return True
    quote = re.sub(r"\[doc_[^\]]*\]", "", claims[0].statement)
    figures = re.sub(r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December) \d+\b|\b(?:19|20)\d\d\b|\bNotes? \d+", "", quote)
    if WANTS_NUMBER_RE.search(query) and not re.search(r"\d", figures):
        return True
    said = {t[:5] for t in tokenize(quote)}
    return len(asked & said) / len(asked) < MIN_COVERED


def closest_passages_note(question: str) -> str:
    if is_spanish(question):
        return ("Estos son los pasajes más cercanos y puede que no respondan la pregunta. Están en inglés, como los documentos. "
                "Probá nombrar una empresa y un dato, por ejemplo “ingresos de Apple”.")
    return ("These are the closest passages and may not answer the question. "
            "Try naming a company and a figure, such as “Apple revenue”.")


def nothing_found_note(question: str) -> str:
    if is_spanish(question):
        return "No encontré nada sobre eso en los documentos. Probá nombrar una empresa y un dato, por ejemplo “ingresos de Apple”."
    return "Nothing about that was found in the filings. Try naming a company and a figure, such as “Apple revenue”."
