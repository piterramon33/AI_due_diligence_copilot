"""Answer "which company grew faster?" from the income statements instead of from search.

Search finds passages that talk about growth, but ranking companies needs the same figure from every
filing. `compare.py` already reads those figures, so a question that asks to compare one of them across
companies is answered here, with no LLM: every number comes from a parsed row and cites its page.

The question parser is strict on purpose. Once the company names, the metric and the year are taken
out, every word left must be in a short list of neutral words. "Which grew cloud revenue faster?" or
"Why did Apple grow faster?" leave "cloud" and "why" behind, so they go to search as before.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from app.generation.types import Claim
from app.models import Chunk, Document
from app.retrieval.routing import companies_in, company_aliases
from app.storage import ChunkStore

from .compare import YEAR_RE, Figure, IncomeStatement, _amount, _gross_from_cost, _months, _ratio, find_income_statement
from .qa import Answer

NAME = "income statements"
MODEL = "figures read from the filings, no AI model"

# --- Reading the question -----------------------------------------------------

_REV = r"(?:revenues?|(?:net )?sales|ingresos|ventas(?: netas)?)"
_RND = r"(?:r ?& ?d|research and development|investigacion y desarrollo)(?: (?:spending|expenses?|costs?|investment))?"
# key -> (label, row in the income statement, is a ratio, pattern). Longer names first: the first match is taken out.
METRICS: list[tuple[str, str, bool, str]] = [
    ("R&D as a share of revenue", "rnd", True,
     rf"{_RND} (?:as )?(?:an? )?(?:percent|percentage|share) of (?:its |their )?(?:total |net )?{_REV}"),
    ("R&D spending", "rnd", False, _RND),
    ("gross margin", "gross", True, r"gross (?:profit )?margins?|margen(?:es)? brutos?"),
    ("operating margin", "operating", True, r"operating (?:income |profit )?margins?|margen(?:es)? operativos?"),
    ("net margin", "net", True, r"net (?:income |profit )?margins?|margen(?:es)? netos?"),
    ("operating income", "operating", False, r"operating (?:income|profits?)|income from operations|(?:resultado|ingreso|beneficio) operativo"),
    ("net income", "net", False, r"net (?:income|earnings|profits?)|(?:ganancia|utilidad|beneficio|resultado) net[ao]"),
    ("revenue", "revenue", False, _REV),
]
DEFAULT_METRIC = METRICS[-1]  # "which company grew faster?" means revenue


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


GREW = _words("grow grows grew grown growing growth increase increased change changed move moved rise rose "
              "crecio crecieron crece crecer crecimiento aumento aumentaron cambio")
FELL = _words("fall fell decline declined decrease decreased drop dropped shrink shrank cayo cayeron bajo bajaron")
HIGH = _words("faster fastest more most higher highest greater greatest bigger biggest larger largest better best mas mayor")
LOW = _words("slower slowest less least lower lowest smaller smallest menos menor")
WHICH = _words("which what who que cual quien")
GROUP = _words("company companies one empresa empresas compania companias")
NEUTRAL = _words(
    "the a an of in on for to and or vs versus than between by with from each both these those its their it they did does do "
    "was were is are has have had earns generates makes reports spends how much compare compared comparison earn earned generate generated make made report "
    "reported spend spent year years fiscal fy latest last recent annual total rate percent percentage dollars figures "
    "el la los las de del en y o entre por con su sus cada una un fue tuvo tuvieron tiene cuanto como compara comparar "
    "ano anos ultimo ejercicio total tasa porcentaje rapido"
)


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


def parse_question(question: str, companies: list[str]) -> MetricQuestion | None:
    """What to compare, or None when this isn't purely a comparison of one income statement figure."""
    text = _plain(question)
    named = companies_in(text, companies)
    for alias in sorted({a for n in named for a in company_aliases(n)}, key=len, reverse=True):
        text = re.sub(rf"(?<![a-z0-9&]){re.escape(alias)}(?![a-z0-9&])", " ", text)
    text = re.sub(r"\byear (?:over|on) year\b|\byoy\b", " growth ", " ".join(text.split()))

    metric = None
    for candidate in METRICS:
        text, hits = re.subn(rf"\b(?:{candidate[3]})\b", " ", text)
        if hits and metric:
            return None  # two metrics in one question
        if hits:
            metric = candidate
    years = {int(y) for y in re.findall(r"\b(?:fy ?)?(20\d\d)\b", text)}
    left = set(re.sub(r"\b(?:fy ?)?20\d\d\b", " ", text).split())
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
    if not named and not (growth or fell or high or low):
        return None
    if not ratio and not (growth or fell) and left & {"percent", "percentage", "porcentaje", "rate", "tasa"}:
        return None
    return MetricQuestion(label, row, ratio, growth or fell, low or fell, tuple(named), next(iter(years), None))


# --- Finding the figures ------------------------------------------------------


@dataclass
class _Entry:
    company: str
    statement: IncomeStatement
    figure: Figure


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


def _money(millions: float) -> str:
    digits = 0 if abs(millions) >= 100 else 1
    return f"{'-' if millions < 0 else ''}${abs(millions):,.{digits}f} million"


def _moved(change: float, ratio: bool) -> str:
    size = f"{abs(change):.1f}" + (" points" if ratio else "%")
    return f"{'up' if change >= 0 else 'down'} {size}"


def _detail(e: _Entry, q: MetricQuestion) -> str:
    row, f = e.statement.rows[q.row], e.figure
    period = re.sub(r"^Year ended", "the year ended", e.statement.period)
    if not period.startswith("the "):
        period = f"fiscal {period}"
    if q.ratio:
        text = f"{e.company}: {q.label} of {f.value:.1f}% in {period}"
        if f.change is not None:
            text += f", {_moved(f.change, True)} from {f.value - f.change:.1f}% the year before"
        return f"{text} ({f.basis})."
    has_dollars = "$" in e.statement.chunk.text
    scale = f.value / row.current if row.current else 1.0
    show = _money if has_dollars else lambda v: _money(v).replace("$", "")
    text = f"{e.company}: {row.label} of {show(f.value)} in {period}"
    if row.prior is not None:
        before = show(row.prior * scale)
        text += f", {_moved(f.change, False)} from {before} the year before" if f.change is not None else f", versus {before} the year before"
    return text + "."


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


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

    entries, missing = [], []
    for company in q.companies or by_company:
        s = _annual_statement(by_company[company], store, q.year)
        figure = (_ratio if q.ratio else _amount)(s, q.row)
        comparable = figure and (figure.change is not None if q.growth else q.ratio or "$" in s.chunk.text)
        if comparable:
            entries.append(_Entry(company, s, figure))
        else:
            missing.append(company)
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
        return f"{e.figure.value:.1f}%" if q.ratio else _money(e.figure.value)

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
        lead += f" Left out, because no comparable figure could be read: {_and(missing)}."
    claims = [Claim(statement=f"{lead} {' '.join(map(cite, entries))}", citations=[e.figure.citation for e in entries],
                    category="answer", rating="high")]
    claims += [Claim(statement=f"{_detail(e, q)} {cite(e)}", citations=[e.figure.citation], category="figures", rating="high")
               for e in entries]
    return Answer(question=question, claims=claims, model=MODEL), [e.statement.chunk for e in entries]
