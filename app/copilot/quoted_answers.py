"""Common questions a filing answers in one sentence: who the CEO is, dividends, vehicles delivered, big customers.

Each topic has the words people ask it with and the sentences that settle it, best first. The sentence is quoted
word for word. As in `filing_facts.py`, a filing without a sentence that fits gives nothing, never a near miss.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.generation.types import Citation, Claim
from app.models import Chunk

from .filing_facts import _sentences

_NAME = r"[A-Z][\w.'’-]+(?: [A-Z][\w.'’-]*)*"
SIGNED_CEO_RE = re.compile(r"^\| */s/ *([^|]+?) *\| *([^|]*\bChief Executive Officer\b[^|]*?) *\|", re.M)


@dataclass(frozen=True)
class Topic:
    name: str
    asked: re.Pattern  # on the plain, lower-case question; every match is taken out of it
    needs: re.Pattern  # must be in the question too
    said: tuple[re.Pattern, ...]
    extra: frozenset[str] = field(default_factory=frozenset)  # other words the question may use
    note: tuple[str, str] | None = None  # English, Spanish


TOPICS = (
    Topic("chief executive", re.compile(r"\b(?:ceo|chief executive(?: officer)?|director(?:a)? ejecutiv[oa]|runs|leads|dirige)\b"),
          re.compile(""), (
              re.compile(rf"^{_NAME} .*\bserved as our [^.]*\bChief Executive Officer\b"),
              re.compile(rf"^{_NAME} was appointed [^.]*\b(?:and|as|appointed) Chief Executive Officer in\b"),
              re.compile(rf"\bservices of {_NAME}, [^.]*\bChief Executive Officer\b"),
          )),
    Topic("dividends", re.compile(r"\b(?:cash |quarterly )?dividend(?:o|s|os)?\b"), re.compile(""), (
        re.compile(r"\bquarterly (?:cash )?dividend was \$"),
        re.compile(r"\bpaid (?:cash )?dividends [^.]*\$"),
        re.compile(r"\bdeclared (?:cash )?dividends [^.]*\$"),
        re.compile(r"\bnever declared or paid (?:any )?(?:cash )?dividends\b"),
    ), frozenset("pay pays paid paying paga pagan pago reparte per share por accion".split())),
    Topic("vehicles delivered", re.compile(r"\b(?:cars?|vehicles?|autos?|vehiculos?|coches|deliver(?:ed|y|ies|s)?|entreg\w+|sold|sell|sells|vendio|vende)\b"),
          re.compile(r"\b(?:cars?|vehicles?|autos?|vehiculos?|coches)\b.*\bdeliver|deliver|entreg|\b(?:how many|cuantos)\b.*\b(?:cars?|vehicles?|autos?|vehiculos?|coches)\b"),
          (re.compile(r"\bdelivered (?:a total of )?(?:approximately |about )?\d[\d.,]*(?: million)? (?:\w+ )?vehicles\b"),),
          frozenset("produce produced make made produjo fabrico".split())),
    Topic("customer concentration", re.compile(r"\b(?:customers?|clientes?)\b"),
          re.compile(r"\b(?:biggest|largest|main|major|top|key|mayor(?:es)?|principal(?:es)?|concentration)\b"), (
              re.compile(r"\bone (?:direct )?customer (?:represented|accounted for) \d+% of (?:our )?(?:total |net )*revenues?\b"),
              re.compile(r"^No (?:sales to an individual |single )?customer\b[^.]*\b10% "),
          ), frozenset("biggest largest main major top key mayor mayores principal principales concentration".split()),
          ("Filings give the share of large customers but rarely name them.", "Los informes dan el peso de los clientes grandes, pero casi nunca los nombran.")),
    Topic("market value", re.compile(r"\b(?:market (?:cap|capitalization|value)|valuation|worth|capitalizacion(?: de mercado| bursatil)?|valor de mercado|vale)\b"),
          re.compile(""), (re.compile(r"\baggregate market value of\b"),), frozenset(),
          ("This is the value of the shares held by outside investors on the date quoted, not today's market cap.",
           "Es el valor de las acciones en manos de inversores externos en la fecha citada, no la capitalización de hoy.")),
)


def find_quote(topic: Topic, chunks: list[Chunk]) -> tuple[str, Chunk] | None:
    """(the text to show, its passage)."""
    if topic.name == "chief executive":
        for chunk in chunks:
            m = SIGNED_CEO_RE.search(chunk.text)
            if m:
                name = m[1].title() if m[1].isupper() else m[1]
                return f"the filing is signed by {name}, “{m[2]}”", chunk
    sentences = _sentences(chunks)
    for pattern in topic.said:
        for sentence, chunk in sentences:
            if pattern.search(sentence) and sentence[-1] == "." and len(sentence) < 600:
                return f"“{sentence}”", chunk
    return None


def quote_claim(company: str, topic: Topic, chunks: list[Chunk]) -> Claim | None:
    found = find_quote(topic, chunks)
    if not found:
        return None
    text, chunk = found
    return Claim(statement=f"{company}: {text} [{chunk.chunk_id}]", citations=[Citation.from_chunk(chunk)], category=topic.name, rating="high")
