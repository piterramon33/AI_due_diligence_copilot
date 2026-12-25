"""Company routing: send a question that names a company to that company's chunks.

A question like "What were Apple's total net sales?" shares most of its words
("total", "net sales", "fiscal 2026") with every 10-K in the index, so without
help the first-stage retrievers happily return Microsoft's or Tesla's revenue
table. The company name is the one token that tells them apart, and a hard
filter on it works better than hoping the ranking weighs it enough.

Matching is deliberately plain: the company names come from the indexed chunks'
``company`` metadata, legal suffixes are dropped ("Apple Inc." -> "apple",
"NVIDIA Corporation" -> "nvidia"), and an alias must appear as a whole word.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# Trailing words that are part of the legal name but never how people refer to it.
_LEGAL_SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "companies",
    "ltd", "limited", "plc", "llc", "lp", "llp", "sa", "ag", "nv", "se", "spa",
    "holdings", "holding", "group", "the",
}
_MIN_ALIAS_LEN = 3  # avoid matching one- or two-letter names inside ordinary text


def company_aliases(name: str) -> set[str]:
    """Lower-case ways a question may refer to ``name``."""
    words = re.findall(r"[a-z0-9&]+", name.lower())
    aliases = {" ".join(words)} if words else set()
    while words and words[-1] in _LEGAL_SUFFIXES:
        words.pop()
    while words and words[0] == "the":
        words.pop(0)
    if words:
        aliases.add(" ".join(words))
    return {a for a in aliases if len(a) >= _MIN_ALIAS_LEN}


def companies_in(query: str, companies: Iterable[str]) -> list[str]:
    """Companies from ``companies`` that ``query`` names, in order of first mention."""
    text = " ".join(re.findall(r"[a-z0-9&]+", query.lower()))
    found: list[tuple[int, str]] = []
    for name in companies:
        positions = []
        for alias in company_aliases(name):
            m = re.search(rf"(?<![a-z0-9&]){re.escape(alias)}(?![a-z0-9&])", text)
            if m:
                positions.append(m.start())
        if positions:
            found.append((min(positions), name))
    found.sort()
    return [name for _, name in found]
