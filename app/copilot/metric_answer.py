"""Answer "which company grew faster?" from the figures in the filings instead of from search.

Search finds passages that talk about growth, but ranking companies needs the same figure from every
filing. `compare.py` reads the income statement and `filing_facts.py` a few figures from elsewhere (cash flow
statement, balance sheet, headcount, buybacks), so a question that asks to compare one of them across companies
is answered here, with no LLM: every number comes from a parsed row or a quoted sentence and cites its page.

The question parser is strict on purpose. Once the company names, the metric and the year are taken
out, every word left must be in a short list of neutral words. "Which grew cloud revenue faster?" or
"Why did Apple grow faster?" leave "cloud" and "why" behind, so they go to search as before.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.generation.types import Citation, Claim
from app.models import Chunk, Document
from app.retrieval.routing import companies_in, company_aliases
from app.storage import ChunkStore

from .compare import YEAR_RE, Figure, IncomeStatement, _amount, _gross_from_cost, _months, _ratio, find_income_statement, period_phrase
from .filing_facts import FACTS, Fact
from .qa import Answer

NAME = "filing figures"
MODEL = "figures read from the filings, no AI model"

# --- Reading the question -----------------------------------------------------

_REV = r"(?:revenues?|(?:net )?sales|ingresos|ventas(?: netas)?|facturacion|facturo|facturaron|vendio|vendieron)"
_RND = r"(?:r ?& ?d|research and development|investigacion y desarrollo)(?: (?:spending|expenses?|costs?|investment))?"
_OWN = r"(?:(?:of|its|their|own|common) )*"
# (label, row in the income statement or key in FACTS, is a ratio, pattern). Longer names first: the first match is taken out.
METRICS: list[tuple[str, str, bool, str]] = [
    ("R&D as a share of revenue", "rnd", True,
     rf"{_RND} (?:as )?(?:an? )?(?:percent|percentage|share) of (?:its |their )?(?:total |net )?{_REV}"),
    ("R&D spending", "rnd", False, _RND),
    ("gross margin", "gross", True, r"gross (?:profit )?margins?|margen(?:es)? brutos?"),
    ("operating margin", "operating", True, r"operating (?:income |profit )?margins?|margen(?:es)? operativos?"),
    ("net margin", "net", True, r"net (?:income |profit )?margins?|margen(?:es)? netos?|profitable|profitability|rentables?|rentabilidad"),
    ("diluted earnings per share", "eps", False,
     r"(?:diluted )?(?:(?:earnings|net income|profits?) per (?:diluted )?share|eps)"
     r"|(?:ganancias?|beneficios?|utilidad(?:es)?) (?:diluid[ao]s? )?por accion(?: diluid[ao]s?)?"),
    ("free cash flow", "free_cash", False, r"free cash flows?|fcf|flujos? de (?:caja|efectivo) libres?"),
    ("total debt", "debt", False, r"(?:total )?debts?|deudas?(?: total(?:es)?)?|owes?|debe"),
    ("total assets", "assets", False, r"(?:total )?assets|activos?(?: total(?:es)?)?"),
    ("total liabilities", "liabilities", False, r"(?:total )?liabilities|pasivos?(?: total(?:es)?)?"),
    ("shareholders' equity", "equity", False, r"(?:total )?(?:stockholders|shareholders) equity|patrimonio(?: neto)?"),
    ("operating cash flow", "operating_cash", False,
     r"operating cash flows?|cash flows? from operat(?:ions|ing activities)|cash (?:generated|provided) by operat(?:ions|ing activities)"
     r"|flujos? de (?:caja|efectivo) operativos?"),
    ("capital expenditures", "capex", False,
     r"capital (?:expenditures?|spending)|capex|(?:inversion(?:es)?|gastos?) (?:de|en) capital"),
    ("share buybacks", "buybacks", False,
     rf"(?:share|stock) (?:buybacks?|repurchases?)|buybacks?|(?:buying|bought|buy) back {_OWN}stock"
     rf"|repurchas(?:e|ed|es|ing) {_OWN}stock|recompras?(?: de (?:sus )?(?:propias )?acciones)?"),
    ("number of employees", "employees", False, r"(?:number of )?employees|headcount|people work(?:ing)?|(?:numero de |cantidad de )?empleados|(?:personas|gente) trabajan?"),
    ("operating income", "operating", False, r"operating (?:income|profits?)|income from operations|(?:resultado|ingreso|beneficio) operativo"),
    ("net income", "net", False, r"net (?:income|earnings|profits?)|(?:ganancia|utilidad|beneficio|resultado)s? net[ao]s?|earnings|profits?|ganancias?|gano|ganaron"),
    ("cash and cash equivalents", "cash", False,
     r"cash and (?:cash )?equivalents|cash(?: balances?| on hand)?|(?:efectivo|caja)(?: y equivalentes(?: de efectivo)?)?"),
    ("revenue", "revenue", False, _REV),
]
DEFAULT_METRIC = METRICS[-1]  # "which company grew faster?" means revenue


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


GREW = _words("grow grows grew grown growing growth increase increased change changed move moved rise rose "
              "crecio crecieron crece crecer crecimiento aumento aumentaron cambio")
FELL = _words("fall fell decline declined decrease decreased drop dropped shrink shrank cayo cayeron bajo bajaron")
HIGH = _words("faster fastest more most higher highest greater greatest bigger biggest larger largest better best mas mayor")
LOW = _words("slower slowest less least lower lowest smaller smallest fewer fewest menos menor")
WHICH = _words("which what who que cual quien")
GROUP = _words("company companies one empresa empresas compania companias")
NEUTRAL = _words(
    "the a an of in on for to and or vs versus than between by with from each both these those its their it they did does do "
    "was were is are has have had many this at earns generates makes reports spends how much compare compared comparison earn earned generate generated make made report "
    "reported spend spent year years fiscal fy latest last recent annual total rate percent percentage dollars figures "
    "el la los las de del en y o entre por con su sus cada una un fue tuvo tuvieron tiene cuanto como compara comparar "
    "ano anos ultimo ejercicio total tasa porcentaje rapido "
    "cuales cuantos cuantas cuanta fue fueron es son al gasto gastaron gasta gastan invirtio tienen este esta "
    "at end hold holds held al fin final cierre tenia tenian tienen"
)
# "Which company generated more cash?" isn't about the balance, nor "spends more on employees" about headcount.
FLOW = _words("earns generates makes spends earn earned generate generated make made spend spent gasto gastaron gasta gastan")
BALANCES = {"cash", "employees"}
YEAR_END = {"cash", "debt", "assets", "liabilities", "equity"}  # as of a date, not over the year


@dataclass(frozen=True)
class MetricQuestion:
    label: str
    row: str
    ratio: bool
    growth: bool  # rank by change instead of by value
    lowest: bool
    companies: tuple[str, ...]  # as named in the question; empty means every company in scope
    year: int | None


def _plain(text: str) -> str:
    """Lower case, no accents or punctuation, no possessive 's."""
    text = unicodedata.normalize("NFKD", text.lower().replace("’", "'"))
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"'s?\b|'", " ", text).replace("%", " percent ")
    return " ".join(re.findall(r"[a-z0-9&]+", text))


@dataclass(frozen=True)
class Reading:
    """A question taken apart: the companies and metrics it names, its years, and every other word."""

    companies: tuple[str, ...]
    metrics: tuple[tuple[str, str, bool, str], ...]
    years: frozenset[int]
    left: frozenset[str]


def read_question(question: str, companies: list[str]) -> Reading:
    text = _plain(question)
    named = companies_in(text, companies)
    for alias in sorted({a for n in named for a in company_aliases(n)}, key=len, reverse=True):
        text = re.sub(rf"(?<![a-z0-9&]){re.escape(alias)}(?![a-z0-9&])", " ", text)
    text = re.sub(r"\byear (?:over|on) year\b|\byoy\b", " growth ", " ".join(text.split()))

    # "bought back the most stock" -> "most buybacks"
    text = re.sub(r"\b(?:bought|buy|buying|repurchased) (?:back )?(?:the )?(more|most|less|least) (?:of )?(?:its |their )?(?:own )?stock\b", r"\1 buybacks", text)

    metrics = []
    for candidate in METRICS:
        text, hits = re.subn(rf"\b(?:{candidate[3]})\b", " ", text)
        if hits:
            metrics.append(candidate)
    years = frozenset(int(y) for y in re.findall(r"\b(?:fy ?)?(20\d\d)\b", text))
    left = frozenset(re.sub(r"\b(?:fy ?)?20\d\d\b", " ", text).split())
    return Reading(tuple(named), tuple(metrics), years, left)


def parse_question(question: str, companies: list[str]) -> MetricQuestion | None:
    """What to compare, or None when this isn't purely a comparison of one income statement figure."""
    read = read_question(question, companies)
    named, years, left = read.companies, read.years, read.left
    if len(read.metrics) > 1:
        return None  # two metrics in one question
    metric = read.metrics[0] if read.metrics else None
    if len(years) > 1 or left - (GREW | FELL | HIGH | LOW | WHICH | GROUP | NEUTRAL):
        return None

    growth, fell = bool(left & GREW), bool(left & FELL)
    high, low = bool(left & HIGH), bool(left & LOW)
    # Naming the companies is enough; otherwise the question has to ask "which company".
    if len(named) == 1 or (not named and not (left & WHICH and left & GROUP)):
        return None
    if (high and low) or (fell and (growth or low)):  # "which fell least?" is easy to get backwards
        return None
    if metric is None:
        if not (growth or fell) or not (high or low or left & WHICH):
            return None
        metric = DEFAULT_METRIC
    label, row, ratio, _ = metric
    if row in BALANCES and left & FLOW:
        return None
    if not named and not (growth or fell or high or low):
        return None
    if not ratio and not (growth or fell) and left & {"percent", "percentage", "porcentaje", "rate", "tasa"}:
        return None
    return MetricQuestion(label, row, ratio, growth or fell, low or fell, named, next(iter(years), None))


# --- Finding the figures ------------------------------------------------------


@dataclass
class _Entry:
    company: str
    statement: IncomeStatement
    figure: Figure
    fact: Fact | None  # None when the figure comes from the income statement rows


def _year(s: IncomeStatement) -> int:
    return int(YEAR_RE.search(s.period).group())


def _annual_statement(docs: list[Document], store: ChunkStore, year: int | None) -> IncomeStatement | None:
    """The company's annual income statement for `year`, or its latest one."""
    found = []
    for doc in docs:
        if str(doc.metadata.get("form_type") or "").upper().startswith("10-Q"):
            continue
        s = find_income_statement(store.get_chunks(doc.document_id))
        if s and _months(s.period) == "year" and year in (None, _year(s)):
            _gross_from_cost(s)
            found.append(s)
    return max(found, key=_year, default=None)


# --- Writing the answer -------------------------------------------------------


# What a reader could get wrong about a figure that isn't in every filing under the same definition.
NOTES = {
    "eps": "Per-share figures depend on each company's share count, so they don't rank the companies by profit.",
    "capex": "This is the cash paid in the cash flow statement; each filing's row is named below, because what it includes varies.",
    "employees": "Companies count staff differently (full-time only, full-time equivalents or everyone), as quoted below.",
    "buybacks": "These are the repurchases each filing describes in its text; the cash flow statement can show a different total.",
    "free_cash": "This is operating cash flow minus capital expenditures, a figure filings rarely print.",
    "debt": "This adds up the debt lines of the balance sheet; what they include varies, such as finance leases.",
    "cash": "Short-term investments and marketable securities are not included.",
}

NOTES_ES = {
    "capex": "Es lo pagado según el estado de flujo de efectivo; qué incluye varía según la empresa.",
    "employees": "Cada empresa cuenta a su personal de forma distinta, como dice la cita.",
    "buybacks": "Son las recompras que describe el texto; el estado de flujo de efectivo puede mostrar otro total.",
    "free_cash": "Es el flujo de caja operativo menos las inversiones de capital; los informes casi nunca lo publican.",
    "debt": "Es la suma de las líneas de deuda del balance; qué incluyen varía, por ejemplo arrendamientos financieros.",
    "cash": "No incluye inversiones de corto plazo ni títulos negociables.",
}


def _money(millions: float) -> str:
    digits = 0 if abs(millions) >= 100 else 1
    return f"{'-' if millions < 0 else ''}${abs(millions):,.{digits}f} million"


def _moved(change: float, ratio: bool) -> str:
    size = f"{abs(change):.1f}" + (" points" if ratio else "%")
    return f"{'up' if change >= 0 else 'down'} {size}"


def _fact_figure(fact: Fact | None) -> Figure | None:
    if not fact:
        return None
    change = (fact.value / fact.prior - 1) * 100 if fact.prior and fact.prior > 0 else None
    return Figure(value=fact.value, change=change, basis=fact.quote or fact.label, citation=Citation.from_chunk(fact.chunk))


def _show(e: _Entry, value: float) -> str:
    if e.fact and e.fact.unit == "count":
        return f"{value:,.0f}"
    if e.fact and e.fact.unit == "per_share":
        return f"{'-' if value < 0 else ''}${abs(value):,.2f}"
    return _money(value)


def _detail(e: _Entry, q: MetricQuestion) -> str:
    f = e.figure
    if e.fact and e.fact.quote:
        return f"{e.company}: “{e.fact.quote}”"
    row = e.fact or e.statement.rows[q.row]
    period = period_phrase(e.statement.period)
    when = f"at the end of {period}" if q.row in YEAR_END else f"in {period}"
    if q.ratio:
        text = f"{e.company}: {q.label} of {f.value:.1f}% {when}"
        if f.change is not None:
            text += f", {_moved(f.change, True)} from {f.value - f.change:.1f}% the year before"
        return f"{text} ({f.basis})."
    has_dollars = "$" in (e.fact.chunk if e.fact else e.statement.chunk).text

    def show(value: float) -> str:
        return _show(e, value) if has_dollars else _show(e, value).replace("$", "")

    label = f"“{row.label}”" if q.row == "capex" else row.label  # some run long: "..., net of sales"
    if e.fact:
        prior = row.prior
    else:
        prior = None if row.prior is None else row.prior * (f.value / row.current if row.current else 1.0)
    text = f"{e.company}: {label} of {show(f.value)} {when}"
    if prior is not None:
        before = show(prior)
        text += f", {_moved(f.change, False)} from {before} the year before" if f.change is not None else f", versus {before} the year before"
    return text + "."


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _entries(q: MetricQuestion, by_company: dict[str, list[Document]], store: ChunkStore) -> tuple[list[_Entry], list[str]]:
    """The asked figure of each company, and the companies whose filing has none that can be used."""
    entries, missing = [], []
    for company, docs in by_company.items():
        s = _annual_statement(docs, store, q.year)
        fact = None
        if s and q.row in FACTS:
            fact = FACTS[q.row](store.get_chunks(s.chunk.document_id), s, _year(s))
        figure = _fact_figure(fact) if q.row in FACTS else (_ratio if q.ratio else _amount)(s, q.row)
        has_unit = figure and (q.ratio or (fact and fact.unit == "count") or "$" in (fact.chunk if fact else s.chunk).text)
        if figure and (figure.change is not None if q.growth else has_unit):
            entries.append(_Entry(company, s, figure, fact))
        else:
            missing.append(company)
    return entries, missing


def answer_from_statements(
    question: str, store: ChunkStore, document_ids: list[str] | None = None
) -> tuple[Answer, list[Chunk]] | None:
    """(answer, cited chunks), or None to let search answer."""
    docs = [d for d in store.list_documents() if not document_ids or d.document_id in document_ids]
    by_company: dict[str, list[Document]] = {}
    for d in docs:
        by_company.setdefault(d.company or d.title or d.filename, []).append(d)
    q = parse_question(question, list(by_company)) if len(by_company) > 1 else None
    if not q:
        return None

    entries, missing = _entries(q, {c: by_company[c] for c in q.companies or by_company}, store)
    if len(entries) < 2 or (q.companies and missing):
        return None

    def key(e: _Entry) -> float:
        return e.figure.change if q.growth else e.figure.value

    entries.sort(key=key, reverse=not q.lowest)
    if key(entries[0]) == key(entries[1]):
        return None  # an exact tie has no winner to name

    def short(e: _Entry) -> str:
        if q.growth:
            return _moved(e.figure.change, q.ratio)
        return f"{e.figure.value:.1f}%" if q.ratio else (e.fact and e.fact.printed) or _show(e, e.figure.value)

    def cite(e: _Entry) -> str:
        return f"[{e.figure.citation.chunk_id}]"

    first, rest = entries[0], entries[1:]
    what = f"{q.label} {'change' if q.ratio else 'growth'}" if q.growth else q.label
    rank = ("lower" if q.lowest else "higher") if len(entries) == 2 else ("lowest" if q.lowest else "highest")
    lead = (
        f"{first.company} had the {rank} {what}: {short(first)}, "
        f"against {_and([f'{e.company} ({short(e)})' for e in rest])}."
    )
    if len({e.statement.period for e in entries}) > 1:
        lead += " Their fiscal years end on different dates."
    if missing:
        lead += f" Left out, because no comparable figure could be read: {_and(missing).rstrip('.')}."
    if q.row in NOTES:
        lead += f" {NOTES[q.row]}"
    claims = [Claim(statement=f"{lead} {' '.join(map(cite, entries))}", citations=[e.figure.citation for e in entries],
                    category="answer", rating="high")]
    claims += [Claim(statement=f"{_detail(e, q)} {cite(e)}", citations=[e.figure.citation], category="figures", rating="high")
               for e in entries]
    return Answer(question=question, claims=claims, model=MODEL), [e.fact.chunk if e.fact else e.statement.chunk for e in entries]
