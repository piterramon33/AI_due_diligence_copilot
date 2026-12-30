"""Figures from outside the income statement lines: read when unambiguous, left out otherwise."""

from __future__ import annotations

import pytest

from app.copilot.compare import find_income_statement
from app.copilot.filing_facts import FACTS
from app.models import Chunk


def _chunk(text, kind="text", section="Item 1. Business", n=1):
    return Chunk(chunk_id=f"doc_x:c{n:04d}", document_id="doc_x", chunk_index=n, text=text, kind=kind,
                 page_start=1, page_end=1, section=section)


def _table(*rows, n=1, header=("Year Ended December 31,", "2025", "2024")):
    lines = ["| " + " | ".join(r) + " |" for r in (header, *rows)]
    return _chunk("\n".join(["Table: Acme | (in millions, except per share data)", "", *lines]), "table", "Item 8", n)


INCOME = [("Revenue", "$20", "$10"), ("Net income", "$2", "$1")]


def _read(key, *chunks, income=INCOME):
    statement = find_income_statement([_table(*income, n=0)])
    fact = FACTS[key]([statement.chunk, *chunks], statement, 2025)
    return fact and (fact.value, fact.prior)


def test_eps_is_not_the_share_count():
    per_share = [("Net income per share:", "", ""), ("Basic", "$0.21", "$0.11"), ("Diluted", "$0.20", "$0.10")]
    shares = [("Weighted average shares used in per share computation:", "", ""), ("Diluted", "10", "9")]
    assert _read("eps", income=INCOME + shares + per_share) == (0.20, 0.10)
    assert _read("eps", income=INCOME + shares) is None
    assert _read("eps", income=INCOME + [("Net loss per share, diluted", "$0.20", "$0.10")]) == (-0.20, -0.10)


CASH_FLOW = [("Net income", "$2", "$1"), ("Net cash provided by (used in) operating activities", "(5)", "4"),
             ("Net cash used in investing activities", "(1)", "(1)"), ("Net cash from financing activities", "1", "1")]


def test_cash_flow_statement():
    capex = ("Purchases of property, plant and equipment", "(3)", "(2)")
    unpaid = ("Purchases of property and equipment included in accounts payable", "9", "9")
    assert _read("operating_cash", _table(*CASH_FLOW)) == (-5, 4)
    assert _read("capex", _table(*CASH_FLOW, capex, unpaid)) == (3, 2)
    assert _read("capex", _table(*CASH_FLOW)) is None
    # Two rows of purchases: neither one is the total.
    assert _read("capex", _table(*CASH_FLOW, capex, ("Additions to property and equipment under leases", "(1)", "(1)"))) is None
    # A statement for another year than the income statement's.
    assert _read("operating_cash", _table(*CASH_FLOW, header=("Year Ended December 31,", "2024", "2023"))) is None


def test_cash_comes_from_the_company_balance_sheet_not_from_a_part_of_it():
    dates = ("", "December 31, 2025", "December 31, 2024")
    part = _table(("Cash and cash equivalents", "$1", "$1"), ("Total assets", "$5", "$4"), n=1, header=dates)
    whole = _table(("Cash and cash equivalents", "$7", "$6"), ("Total assets", "$50", "$40"), n=2, header=dates)
    assert _read("cash", part, whole) == (7, 6)
    assert _read("cash", _table(("Cash and cash equivalents", "$7", "$6"), header=dates)) is None


@pytest.mark.parametrize("sentence, count", [
    ("As of December 31, 2025, we had 1,200 full-time employees.", 1200),
    ("As of December 31, 2025, we employed approximately 2.1 million associates worldwide.", 2_100_000),
    ("At the end of 2025, our headcount was 950.", 950),
    ("As of December 31, 2025, we had 6,000 employees in the region.", None),
    ("As of December 31, 2025, we had 300 employees engaged in research.", None),
    ("As of December 31, 2025, we had 500 part-time employees.", None),
    ("As of December 31, 2024, we had 1,100 employees.", None),
    ("We had 1,100 employees.", None),
])
def test_employees(sentence, count):
    assert _read("employees", _chunk(sentence)) == (count and (count, None))


def test_conflicting_sentences_are_left_out():
    a, b = "As of December 31, 2025, we had 1,200 employees.", "As of December 31, 2025, we had 900 employees."
    assert _read("employees", _chunk(f"{a} {b}")) is None


@pytest.mark.parametrize("sentence, millions", [
    ("During 2025, we repurchased $1.5 billion of our common stock.", 1500),
    ("In fiscal years 2025 and 2024, we repurchased 3 million and 2 million shares of our common stock for $40 million and "
     "$30 million, respectively.", None),
    ("During fiscal years 2025 and 2024, we repurchased 3 million shares and 2 million shares of our common stock for "
     "$40 million and $30 million, respectively.", 40),
    ("During 2024, we repurchased $1.5 billion of our common stock.", None),
    ("From January 1, 2026 through February 1, 2026, we repurchased 8 million shares of our common stock for $1.5 billion.", None),
])
def test_buybacks(sentence, millions):
    assert _read("buybacks", _chunk(sentence, section="Item 7")) == (millions and (millions, None))
