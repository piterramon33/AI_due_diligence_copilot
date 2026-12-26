"""Spell out financial abbreviations that filings write in full.

10-K tables say "Research and development", "Selling, general and administrative"
or "Purchases of property and equipment", while people ask about "R&D", "SG&A"
or "capex". Neither full-text search nor a small embedding model links the two
reliably, so the expansion is appended to the question before searching.
"""

from __future__ import annotations

import re

ABBREVIATIONS: dict[str, str] = {
    "r&d": "research and development",
    "sg&a": "selling, general and administrative",
    "g&a": "general and administrative",
    "capex": "capital expenditures",
    "pp&e": "property, plant and equipment",
    "opex": "operating expenses",
    "cogs": "cost of sales cost of revenue",
    "eps": "earnings per share",
    "fcf": "free cash flow",
    "ebit": "operating income",
    "yoy": "year over year",
    "m&a": "mergers and acquisitions",
    "rpo": "remaining performance obligation",
    "headcount": "employees",
}
_PATTERN = re.compile(
    r"(?<![\w&])(" + "|".join(re.escape(k) for k in sorted(ABBREVIATIONS, key=len, reverse=True)) + r")(?![\w&])",
    re.IGNORECASE,
)


def expand_abbreviations(query: str) -> str:
    """``query`` with the full form of each abbreviation it uses appended once."""
    extra: list[str] = []
    for m in _PATTERN.finditer(query):
        full = ABBREVIATIONS[m.group(1).lower()]
        if full not in extra and full.lower() not in query.lower():
            extra.append(full)
    return f"{query} ({'; '.join(extra)})" if extra else query
