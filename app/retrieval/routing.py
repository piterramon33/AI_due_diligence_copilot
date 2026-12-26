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



_GAP = re.compile(r"^(?:\s|,|;|&|\band\b|\bor\b|\bvs\b\.?|\bversus\b)*$", re.IGNORECASE)


def _mentions(query: str, names: Iterable[str]) -> list[tuple[int, int, str]]:
    found = []
    for name in names:
        for alias in sorted(company_aliases(name), key=len, reverse=True):
            words = r"[\s,\-]+".join(map(re.escape, alias.split()))
            for m in re.finditer(rf"(?<![\w&]){words}(?:['’]s)?(?![\w&])", query, re.IGNORECASE):
                if not any(a < m.end() and m.start() < b for a, b, _ in found):
                    found.append((m.start(), m.end(), name))
    return sorted(found)


def focus_query(query: str, company: str, others: Iterable[str]) -> str:
    """Rewrite a multi-company question into one about ``company`` alone.

    "Compare Apple's and NVIDIA's fiscal 2026 R&D spending" becomes, for NVIDIA,
    "NVIDIA's fiscal 2026 R&D spending". A list of names ("Apple, NVIDIA and
    Tesla") is replaced by the one name and a leading "compare"/"which of" goes, so the retrievers and the reranker
    look for that company's own figure rather than a passage comparing companies.
    """
    names = {company, *others}
    mentions = _mentions(query, names)
    mine = [m for m in mentions if m[2] == company]
    if not mine or len(mentions) < 2:
        return query
    keep = query[mine[0][0]:mine[0][1]]
    groups: list[list[tuple[int, int, str]]] = [[mentions[0]]]
    for m in mentions[1:]:
        prev = groups[-1][-1]
        if _GAP.match(query[prev[1]:m[0]]):
            groups[-1].append(m)
        else:
            groups.append([m])
    if len(groups) != 1:
        # Names in different places ("NVIDIA's revenue from Microsoft") are part of
        # the question itself, not a list of companies to compare: keep it whole.
        return query
    out, pos = [], 0
    for g in groups:
        out.append(query[pos:g[0][0]])
        if any(m[2] == company for m in g):
            out.append(keep)
        pos = g[-1][1]
    out.append(query[pos:])
    text = "".join(out)
    text = re.sub(r"^\s*(?:compare|contrast)\s+(?:the\s+)?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\s*which\s+of\s+(?:the\s+)?", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text[:1].upper() + text[1:] if text else query
