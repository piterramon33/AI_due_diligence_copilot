"""Side-by-side comparison of two filings: revenue, margins and risks, each with its source passage.

No LLM is involved, so the result is the same in every mode:

- Figures are read from each filing's income statement table. Margins and growth are computed from
  those rows, and every figure carries the numbers it was computed from (`basis`).
- Risks are sentences quoted verbatim from the risk factors, one per theme and filing.

Anything that can't be read reliably is left empty instead of guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel

from app.generation.types import Citation
from app.models import Chunk, Document

from .demo_llm import _cells

# --- Response shapes ----------------------------------------------------------


class Figure(BaseModel):
    """One metric of one filing. Amounts are in millions, ratios in percent."""

    value: float
    change: float | None = None  # amounts: % vs the prior period; ratios: percentage points
    basis: str  # the source row, or the division it comes from, as printed in the filing
    citation: Citation


class MetricRow(BaseModel):
    key: str
    label: str
    unit: str  # "amount" | "percent"
    figures: list[Figure | None]


class RiskQuote(BaseModel):
    quote: str
    citation: Citation


class RiskRow(BaseModel):
    theme: str
    quotes: list[RiskQuote | None]


class ComparedFiling(BaseModel):
    document_id: str
    company: str
    title: str
    period: str | None = None
    prior_period: str | None = None
    currency: str = ""  # "$" when the income statement prints it, else unknown


class Comparison(BaseModel):
    filings: list[ComparedFiling]
    metrics: list[MetricRow]
    risks: list[RiskRow]
    notes: list[str]


# --- Income statement ---------------------------------------------------------

# metric -> row labels, best first. Labels are compared after `_norm_label`.
ROW_LABELS: dict[str, list[str]] = {
    "revenue": [
        r"total (net )?(sales|revenues?)( and other income)?", r"(net )?(sales|revenues?)", r"revenues?, net", r"net operating revenues?",
    ],
    "cost": [r"total costs? of (net )?(revenues?|sales|goods sold)", r"costs? of (net )?(revenues?|sales|goods sold|products sold)"],
    "gross": [r"(total )?gross (profit|margin)"],
    "rnd": [r"research and development( expenses?)?"],
    "operating": [r"(total )?operating (income|profit|loss)", r"(income|profit|loss) from operations"],
    # The part that belongs to the company's own shareholders, when the filing splits it out.
    "net": [
        r"net (income|earnings|loss) (attributable|available|applicable) to (?!.*noncontrolling|.*non-controlling).+",
        r"(consolidated )?net (income|earnings|loss)",
    ],
}
YEAR_RE = re.compile(r"\b(?:19|20)\d\d\b")
SCALE_RE = re.compile(r"\bin (thousands|millions|billions)\b", re.I)
TO_MILLIONS = {"thousands": 0.001, "millions": 1.0, "billions": 1000.0}
NUMBER_RE = re.compile(r"\$?\s*(\()?\s*\$?\s*(-?[\d,]*\.?\d+)\s*\)?")


@dataclass
class _Row:
    label: str
    current: float
    prior: float | None
    current_text: str


@dataclass
class IncomeStatement:
    chunk: Chunk
    period: str
    prior_period: str | None
    scale: str
    rows: dict[str, _Row] = field(default_factory=dict)


def _norm_label(label: str) -> str:
    """'Operating income/(loss) (1)' -> 'operating income'."""
    text = re.sub(r"\([^)]*\)", " ", label.lower())
    return " ".join(text.replace("/", " ").rstrip(" :").split())


def _number(cell: str) -> float | None:
    """'$(4,901)' -> -4901.0. None for dashes, words and percentages."""
    m = NUMBER_RE.fullmatch(cell.strip())
    if not m:
        return None
    value = float(m.group(2).replace(",", ""))
    return -value if m.group(1) else value


def _period_label(prefix: str, cell: str) -> str:
    """('Year Ended June 30,', '2026') -> 'Year ended June 30, 2026'."""
    prefix = prefix if re.search(r"\bended\b", prefix, re.I) else ""
    text = re.sub(r"\byears ended\b", "Year ended", f"{prefix} {cell}".strip(), flags=re.I)
    return re.sub(r"\bEnded\b", "ended", text)


def period_phrase(period: str) -> str:
    """'Year ended June 30, 2026' -> 'the year ended June 30, 2026'; a bare '2026' -> 'fiscal 2026'."""
    if re.search(r"\bended\b", period, re.I):
        return f"the {period[0].lower()}{period[1:]}"
    return f"fiscal {period}"


@dataclass
class TableRow:
    heading: str  # the last row without figures above this one, e.g. "Earnings per share:"
    label: str
    current: float
    prior: float | None
    current_text: str


@dataclass
class PeriodTable:
    """A table whose columns are periods, read for its latest period and the one a year before."""

    period: str
    prior_period: str | None
    year: int
    rows: list[TableRow]


def read_period_table(chunk: Chunk) -> PeriodTable | None:
    prefix = heading = ""
    columns: list[str] = []  # non-empty header cells of the row that names the periods
    current = prior = -1
    years: dict[int, int] = {}
    rows: list[TableRow] = []
    for line in chunk.text.splitlines():
        if not line.startswith("|") or not set(line) - set("|-: "):
            continue
        cells = _cells(line)
        label, values = cells[0], [c for c in cells[1:] if c]
        if not columns:
            years = {i: int(YEAR_RE.search(v).group()) for i, v in enumerate(values) if len(YEAR_RE.findall(v)) == 1}
            if not years:
                prefix = next((c for c in [label, *values] if re.search(r"\bended\b", c, re.I)), prefix)
                continue
            if re.search(r"\bended\b", label, re.I):
                prefix = label
            columns = values
            # Columns may run newest or oldest first, and a 10-Q repeats years (quarter, then year to date).
            current = min(years, key=lambda i: (-years[i], i))
            prior = next((i for i, y in years.items() if y == years[current] - 1), -1)
            continue
        if not values:
            heading = label
        if len(values) != len(columns):
            continue  # can't tell which value belongs to which period
        now = _number(values[current])
        if now is None:
            continue
        before = _number(values[prior]) if prior >= 0 else None
        rows.append(TableRow(heading, " ".join(label.rstrip(" :").split()), now, before, values[current]))
    if not columns:
        return None
    return PeriodTable(
        period=_period_label(prefix, columns[current]),
        prior_period=_period_label(prefix, columns[prior]) if prior >= 0 else None,
        year=years[current],
        rows=rows,
    )


def _parse_income_statement(chunk: Chunk) -> IncomeStatement | None:
    """Read a table as an income statement, or None when it isn't one."""
    scale = SCALE_RE.search(chunk.text)
    table = read_period_table(chunk) if chunk.kind == "table" and scale else None
    if not table:
        return None
    found: dict[str, tuple[int, _Row]] = {}
    for r in table.rows:
        name = _norm_label(r.label)
        for key, patterns in ROW_LABELS.items():
            rank = next((n for n, p in enumerate(patterns) if re.fullmatch(p, name)), None)
            if rank is None or (key in found and found[key][0] <= rank):
                continue
            sign = -1 if re.search(r"\bloss\b", name) and r.current > 0 else 1  # "Net loss | 50"
            row = _Row(r.label, sign * r.current, None if r.prior is None else sign * r.prior, r.current_text)
            found[key] = (rank, row)
    rows = {k: r for k, (_, r) in found.items()}
    # Net income rules out segment tables; 100 rules out "as a percentage of revenue" tables.
    if "revenue" not in rows or "net" not in rows or rows["revenue"].current <= 0 or rows["revenue"].current == 100:
        return None
    return IncomeStatement(
        chunk=chunk, period=table.period, prior_period=table.prior_period, scale=scale.group(1).lower(), rows=rows
    )


def find_income_statement(chunks: list[Chunk]) -> IncomeStatement | None:
    """The table with the most income statement lines; the first one wins a tie."""
    parsed = [s for s in map(_parse_income_statement, chunks) if s]
    return max(parsed, key=lambda s: len(s.rows), default=None)


def _growth(row: _Row) -> float | None:
    if row.prior is None or row.prior <= 0:  # a percentage change from a loss means nothing
        return None
    return (row.current / row.prior - 1) * 100


def _amount(s: IncomeStatement | None, key: str) -> Figure | None:
    row = s.rows.get(key) if s else None
    if not row:
        return None
    return Figure(
        value=row.current * TO_MILLIONS[s.scale],
        change=_growth(row),
        basis=f"{row.label}: {row.current_text} ({s.scale})",
        citation=Citation.from_chunk(s.chunk),
    )


def _ratio(s: IncomeStatement | None, key: str) -> Figure | None:
    row = s.rows.get(key) if s else None
    if not row:
        return None
    revenue = s.rows["revenue"]
    value = row.current / revenue.current * 100
    change = None
    if row.prior is not None and revenue.prior and revenue.prior > 0:
        change = value - row.prior / revenue.prior * 100
    return Figure(
        value=value,
        change=change,
        basis=f"{row.label} {row.current_text} ÷ {revenue.label} {revenue.current_text}",
        citation=Citation.from_chunk(s.chunk),
    )


def _gross_from_cost(s: IncomeStatement) -> None:
    """Some filings print cost of revenue but no gross profit line."""
    revenue, cost = s.rows["revenue"], s.rows.get("cost")
    if "gross" in s.rows or not cost:
        return
    spent, spent_before = abs(cost.current), None if cost.prior is None else abs(cost.prior)
    before = None if spent_before is None or revenue.prior is None else revenue.prior - spent_before
    s.rows["gross"] = _Row(
        "", revenue.current - spent, before, f"({revenue.label} {revenue.current_text} − {cost.label} {cost.current_text})"
    )


METRICS = [
    ("revenue", "Revenue", "amount", _amount, "revenue"),
    ("gross_margin", "Gross margin", "percent", _ratio, "gross"),
    ("operating_income", "Operating income", "amount", _amount, "operating"),
    ("operating_margin", "Operating margin", "percent", _ratio, "operating"),
    ("net_income", "Net income", "amount", _amount, "net"),
    ("net_margin", "Net margin", "percent", _ratio, "net"),
    ("rnd_share", "R&D as % of revenue", "percent", _ratio, "rnd"),
]

# --- Risks --------------------------------------------------------------------

# GUESS: themes most 10-Ks cover, with the patterns that signal each one.
RISK_THEMES: dict[str, list[str]] = {
    "Competition": [r"\bcompetit", r"market share", r"pric(e|ing) (pressure|competition)"],
    "Supply chain": [r"\bsuppliers?\b", r"\bsupply\b", r"manufactur", r"\bcomponents?\b", r"(single|sole|limited)[- ]sources?", r"shortage", r"foundr"],
    "Demand and customers": [
        r"\bdemand\b", r"(loss of|lose|largest|major|sales to) customers?", r"concentrat", r"limited number of",
        r"consumer (confidence|spending)", r"economic conditions",
    ],
    "Trade and geopolitics": [
        r"tariff", r"export", r"geopolitic", r"\btrade (and|restrict|dispute|polic|agreement|tension)|international trade",
        r"\bchina\b", r"taiwan", r"politic", r"international (disputes|operations)",
    ],
    "Regulation and legal": [r"\blaws\b", r"regulat", r"litigation|legal proceedings", r"antitrust", r"investigations?\b", r"complian"],
    "Cybersecurity and privacy": [r"cyber", r"\bsecurity (incident|vulnerab|breach)|data security", r"breach", r"unauthorized access", r"privacy", r"data protection"],
    "Artificial intelligence": [r"artificial intelligence|\bai\b", r"\b(use|development|deployment|issues) (of|in|relating to)\b.*\bai\b", r"machine learning", r"responsible"],
    "Key people": [r"key (personnel|employees|people)|executives", r"\b(employees|personnel|talent)\b", r"\bretain|retention", r"\bskilled"],
}
# Narrow themes pick first, so a cyber sentence that mentions lawsuits isn't spent on "Regulation and legal".
PICK_ORDER = ["Cybersecurity and privacy", "Artificial intelligence", "Key people", "Trade and geopolitics"]
# At least this must match, whatever else does.
REQUIRED = {
    "Artificial intelligence": r"^(?!.*\b(employees|talent)).*(artificial intelligence|\bai\b)",  # hiring goes under key people
    "Key people": r"\b(employees|personnel|talent|executives)\b",
}
# Sentences that lean on the one before them don't read well alone.
DEPENDENT_RE = re.compile(
    r"(any|each|all|some|many) of (the|these|those)|the foregoing|the (above|following)|(this|these|those|such|they|it|also|however|moreover"
    r"|additionally|likewise|similarly|further(more)?|accordingly|consequently|therefore)\b|in addition|as a result|for example|in particular|if any",
    re.I,
)
HARM_RE = re.compile(r"\b(adverse(ly)?|harm(ed|s)?|could|may|might|risks?|disrupt\w*|unable|fail(s|ure)?|damage|reduce[sd]?|loss(es)?)\b", re.I)
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9•])")
MIN_QUOTE, MAX_QUOTE = 60, 380


def _risk_chunks(chunks: list[Chunk]) -> list[Chunk]:
    text = [c for c in chunks if c.kind == "text"]
    return [c for c in text if re.search(r"risk factors", c.section or "", re.I)] or text


def _risk_sentences(chunks: list[Chunk]) -> list[tuple[str, Chunk, bool]]:
    """(sentence, chunk, stands alone as its own paragraph), whole sentences only."""
    out = []
    previous = ""
    for chunk in chunks:
        for n, para in enumerate(chunk.text.split("\n\n")):
            sentences = [s.strip(" •") for s in SENTENCE_SPLIT_RE.split(" ".join(para.split()))]
            for sentence in sentences:
                if not MIN_QUOTE <= len(sentence) <= MAX_QUOTE or not sentence[0].isupper() or sentence[-1] != ".":
                    continue
                if DEPENDENT_RE.match(sentence):
                    continue
                if "|" in sentence or "Table of Contents" in sentence:  # running page headers
                    continue
                if n == 0 and sentence in previous:  # overlap copied from the previous chunk, maybe cut mid-sentence
                    continue
                out.append((sentence, chunk, len(sentences) == 1))
        previous = " ".join(chunk.text.split())
    return out


def risk_shares(chunks: list[Chunk]) -> dict[str, float]:
    """Share of the filing's risk sentences that touch each theme."""
    sentences = [s.lower() for s, _, _ in _risk_sentences(_risk_chunks(chunks)) if HARM_RE.search(s)]
    shares = {}
    for theme, patterns in RISK_THEMES.items():
        terms, required = [re.compile(p) for p in patterns], re.compile(REQUIRED.get(theme, ""))
        hits = sum(1 for s in sentences if required.search(s) and any(t.search(s) for t in terms))
        shares[theme] = hits / len(sentences) if sentences else 0.0
    return shares


def pick_risks(chunks: list[Chunk]) -> dict[str, RiskQuote]:
    """Best sentence per theme. A sentence is used once, for the first theme that picks it."""
    sentences = _risk_sentences(_risk_chunks(chunks))
    picked: dict[str, RiskQuote] = {}
    used: set[str] = set()
    for theme in sorted(RISK_THEMES, key=lambda t: PICK_ORDER.index(t) if t in PICK_ORDER else len(PICK_ORDER)):
        terms = [re.compile(t) for t in RISK_THEMES[theme]]
        required = re.compile(REQUIRED.get(theme, ""))
        best, best_score = None, float("-inf")
        for sentence, chunk, alone in sentences:
            low = sentence.lower()
            hits = sum(bool(t.search(low)) for t in terms)
            if not hits or sentence in used or not required.search(low) or not HARM_RE.search(sentence):
                continue
            # Risk factors open with a one-sentence paragraph that sums them up: prefer those, and shorter ones.
            score = hits + (1.5 if alone else 0) - len(sentence) / MAX_QUOTE
            if score > best_score:  # ties go to the earlier sentence; filings lead with what matters most
                best, best_score = (sentence, chunk), score
        if best:
            used.add(best[0])
            picked[theme] = RiskQuote(quote=best[0], citation=Citation.from_chunk(best[1]))
    return picked


# --- Putting both filings together --------------------------------------------


def _months(period: str) -> str:
    m = re.search(r"\b(three|six|nine|\d+) months|\bquarter", period, re.I)
    return m.group(0).lower() if m else "year"


def compare_filings(filings: list[tuple[Document, list[Chunk]]]) -> Comparison:
    statements = [find_income_statement(chunks) for _, chunks in filings]
    for s in statements:
        if s:
            _gross_from_cost(s)
    names = [doc.company or doc.title or doc.filename for doc, _ in filings]
    metrics = []
    for key, label, unit, build, row in METRICS:
        figures = [build(s, row) for s in statements]
        if any(figures):
            metrics.append(MetricRow(key=key, label=label, unit=unit, figures=figures))
    risks = [pick_risks(chunks) for _, chunks in filings]
    notes = [f"No income statement could be read in {n}, so its figures are empty." for n, s in zip(names, statements) if not s]
    periods = [s.period for s in statements if s]
    if len({_months(p) for p in periods}) > 1:
        notes.append("The two filings cover periods of different length, so amounts are not directly comparable.")
    elif len(set(periods)) > 1:
        notes.append("The two fiscal years end on different dates, so the figures don't cover exactly the same months.")
    return Comparison(
        filings=[
            ComparedFiling(
                document_id=doc.document_id, company=name, title=doc.title or doc.filename,
                period=s.period if s else None, prior_period=s.prior_period if s else None,
                currency="$" if s and "$" in s.chunk.text else "",
            )
            for (doc, _), name, s in zip(filings, names, statements)
        ],
        metrics=metrics,
        risks=[RiskRow(theme=t, quotes=[r.get(t) for r in risks]) for t in RISK_THEMES if any(t in r for r in risks)],
        notes=notes,
    )
