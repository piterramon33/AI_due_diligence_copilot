"""Revenue of one product, segment or region: "iPhone revenue", "Tesla energy sales", "ventas de Apple en China".

Filings break revenue down in tables whose rows add up to the revenue line of the income statement. That total is
how a breakdown is told apart from tables with the same row names, such as unearned revenue or cost by segment:
only rows above a total that equals the company's revenue are read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.generation.types import Citation, Claim
from app.models import Chunk
from app.retrieval.routing import company_aliases

from .compare import TO_MILLIONS, IncomeStatement, period_phrase
from .filing_facts import _tables
from .metric_answer import FELL, GREW, HIGH, LOW, NEUTRAL, WHICH, Reading, _money, _moved, _plain, _words

SELL = _words("sell sells sold selling units unidades come comes came from share part portion get gets bring brings make vende venden viene vienen parte "
              "segment segments business division line category unit segmento negocio division linea categoria region market")
UNITS = _words("many cuantos cuantas units unidades")
BY_KIND = {
    "region": _words("region regions country countries geography geographic location regiones pais paises geografia"),
    "segment": _words("segment segments segmento segmentos division divisions divisiones"),
    "product": _words("product products category categories producto productos categoria categorias breakdown desglose line lines source"),
}
SAME = {
    "china": ("greater", "china"), "usa": ("united", "states"), "us": ("united", "states"), "eeuu": ("united", "states"),
    "unidos": ("united", "states"), "estados": (), "europa": ("europe",), "japon": ("japan",), "servicios": ("services",),
    "energia": ("energy",), "almacenamiento": ("storage",), "autos": ("automotive",), "automotriz": ("automotive",), "car": ("automotive",),
    "auto": ("automotive",), "vehicle": ("automotive",), "vehiculos": ("automotive",), "centros": ("data", "center"), "centro": ("data", "center"),
    "datos": (), "redes": ("networking",), "juegos": ("gaming",), "videojuegos": ("gaming",), "videogames": ("gaming",), "busqueda": ("search",),
}
NOT_A_NAME = _words("total net revenue revenues segment and of from products product")
PLACES = _words("china japan europe americas taiwan singapore germany asia") | {"united states"}


@dataclass(frozen=True)
class Line:
    label: str
    words: tuple[str, ...]  # what a question must use to mean this line
    value: float  # millions
    prior: float | None
    chunk: Chunk


@dataclass(frozen=True)
class Breakdown:
    kind: str
    lines: tuple[Line, ...]


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _name_words(label: str, company: str) -> tuple[str, ...]:
    text = _plain(re.sub(r"\([^)]*\)", " ", label))
    for alias in sorted(company_aliases(company), key=len, reverse=True):
        text = re.sub(rf"\b{re.escape(alias)}\b", " ", text)
    return tuple(_stem(w) for w in text.split() if w not in NOT_A_NAME and w not in NEUTRAL and w != "&")


def read_breakdowns(company: str, chunks: list[Chunk], statement: IncomeStatement, year: int) -> list[Breakdown]:
    revenue = statement.rows["revenue"].current * TO_MILLIONS[statement.scale]
    found = []
    for chunk, scale, table in _tables(chunks, year):
        by_heading = [r for r in table.rows if r.heading and _plain(r.label) in {"revenue", "revenues", "net sales", "total revenue"}]
        if len(by_heading) > 2:  # segments as headings, each with its own revenue row
            rows, names, ends = by_heading, [r.heading for r in by_heading], lambda r: _plain(r.heading).startswith("total")
        else:
            rows, names, ends = table.rows, [r.label for r in table.rows], lambda r: _plain(r.label).startswith("total")
        end = next((i for i, r in enumerate(rows) if ends(r) and abs(r.current * scale - revenue) < 0.5), None)
        if not end or end < 2:
            continue
        lines = tuple(
            Line(re.sub(r"\s*\(\d+\)", "", name).rstrip(" :"), _name_words(name, company), r.current * scale,
                 None if r.prior is None else r.prior * scale, chunk)
            for r, name in zip(rows[:end], names)
        )
        text = " ".join(_plain(line.label) for line in lines)
        kind = "segment" if len(by_heading) > 2 else "region" if sum(p in text for p in PLACES) >= 2 or "united states" in text else "product"
        found.append(Breakdown(kind, lines))
    return found


def _match(asked: list[frozenset[str]], breakdowns: list[Breakdown]) -> list[Line]:
    """The line that means what was asked, or several when the words fit them equally ("Microsoft 365")."""
    for words in asked:
        fits = [
            line for b in breakdowns for line in b.lines
            if line.words and words <= set(line.words) and (line.words[0] in words or len(words) > 1)
        ]
        if fits:
            least = min(len(set(line.words)) for line in fits)
            by_value = {line.value: line for line in reversed(fits) if len(set(line.words)) == least}
            return list(by_value.values())[::-1]
    return []


@dataclass(frozen=True)
class LineQuestion:
    asked: tuple[frozenset[str], ...]  # the words as typed, then with synonyms
    by: str | None  # "revenue by product": list the whole breakdown
    growth: bool
    fell: bool
    units: bool


def parse_line_question(read: Reading) -> LineQuestion | None:
    """What is left of the question once it is known to be about sales, or None when it isn't."""
    left = read.left
    growth = bool(left & (GREW | FELL))
    if any(m[1] != "revenue" for m in read.metrics) or not (read.metrics or growth or left & {"sell", "sells", "sold", "share"}):
        return None
    by = next((kind for kind, words in BY_KIND.items() if left & words), None)
    rest = left - NEUTRAL - WHICH - GREW - FELL
    if by and not rest - SELL - HIGH - LOW - BY_KIND[by]:
        return LineQuestion((), by, growth, bool(left & FELL), False)
    words = [_stem(w) for w in rest - SELL - BY_KIND["segment"]]
    if not words or left & (HIGH | LOW):
        return None
    synonyms = frozenset(_stem(s) for w in words for s in SAME.get(w, SAME.get(w + "s", (w,))))
    return LineQuestion((frozenset(words), synonyms), None, growth, bool(left & FELL), bool(left & UNITS))


def _change(line: Line) -> float | None:
    return (line.value / line.prior - 1) * 100 if line.prior and line.prior > 0 else None


def line_claims(company: str, q: LineQuestion, chunks: list[Chunk], statement: IncomeStatement, year: int) -> list[Claim]:
    breakdowns = read_breakdowns(company, chunks, statement, year)
    revenue = statement.rows["revenue"].current * TO_MILLIONS[statement.scale]
    when = f"in {period_phrase(statement.period)}"

    def money(line: Line) -> str:
        return _money(line.value) if "$" in line.chunk.text else _money(line.value).replace("$", "")

    if q.by:
        kinds = [b for b in breakdowns if b.kind == q.by] or [b for b in breakdowns if q.by == "segment"]
        if not kinds:
            return []
        lines = [line for line in max(kinds, key=lambda b: len(b.lines)).lines if not line.label.lower().startswith("total")]
        lines.sort(key=lambda line: -line.value if not q.growth else (_change(line) or 0) * (1 if q.fell else -1))
        parts = []
        for line in lines:
            change = _change(line)
            parts.append(f"{line.label} {money(line)} ({line.value / revenue * 100:.1f}%{'' if change is None else ', ' + _moved(change, False)})")
        overlap = " Some lines are part of another one." if sum(line.value for line in lines) > revenue * 1.005 else ""
        chunk = lines[0].chunk
        return [Claim(statement=f"{company}: revenue by {q.by} {when}, with its share of the total: {'; '.join(parts)}.{overlap} [{chunk.chunk_id}]",
                      citations=[Citation.from_chunk(chunk)], category="figures", rating="high")]
    claims = []
    for line in _match(list(q.asked), breakdowns)[:3]:
        name = line.label if re.search(r"\b(revenues?|sales)\b", line.label, re.I) else f"{line.label} revenue"
        text = f"{company}: {name} of {money(line)} {when}"
        change = _change(line)
        if change is not None:
            text += f", {_moved(change, False)} from {_money(line.prior) if '$' in line.chunk.text else _money(line.prior).replace('$', '')} the year before"
        text += f"; {line.value / revenue * 100:.1f}% of total revenue."
        claims.append(Claim(statement=f"{text} [{line.chunk.chunk_id}]", citations=[Citation.from_chunk(line.chunk)], category="figures", rating="high"))
    return claims
