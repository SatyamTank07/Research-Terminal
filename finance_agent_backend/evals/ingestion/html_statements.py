"""The 3 primary statements read straight from the original HTML's inline XBRL: the answer key for step 17.

Every number in an inline-XBRL 10-K is wrapped in an `ix:nonFraction` tag naming its concept. A statement is found by
concepts that only it carries together:
  balance sheet     total assets (`Assets`) and total liabilities and equity (`LiabilitiesAndStockholdersEquity`);
  cash flow         the operating, investing and financing totals (`NetCashProvidedByUsedIn<...>Activities`, the
                    continuing-operations variants included);
  income statement  earnings per share (`EarningsPerShare...`) and the income tax line (`IncomeTaxExpenseBenefit...`).
A statement printed over a page break is 2-3 HTML tables, so each statement is the smallest run of consecutive tables
(at most MAX_TABLES) holding its concepts; among runs of the same size the one with the most numbers wins (the full
statement, not a summary table), then the earlier one. Only the tagged numbers are kept: they are what the statement
reports, and the text around them (labels, "$", parentheses) is compared by step 16, not here. A fact printed as a
dash still counts for the concepts, not as a number.
"""

import re
import warnings
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

STATEMENTS = ("income_statement", "balance_sheet", "cash_flow")
MAX_TABLES = 3
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _income_statement(concepts: Set[str]) -> bool:
    return any(c.startswith("EarningsPerShare") for c in concepts) and any(
        c.startswith("IncomeTaxExpenseBenefit") for c in concepts
    )


def _balance_sheet(concepts: Set[str]) -> bool:
    return {"Assets", "LiabilitiesAndStockholdersEquity"} <= concepts


def _cash_flow(concepts: Set[str]) -> bool:
    return all(
        any(c.startswith(f"NetCashProvidedByUsedIn{activity}Activities") for c in concepts)
        for activity in ("Operating", "Investing", "Financing")
    )


SIGNATURES: Dict[str, Callable[[Set[str]], bool]] = {
    "income_statement": _income_statement,
    "balance_sheet": _balance_sheet,
    "cash_flow": _cash_flow,
}


@dataclass(frozen=True)
class Fact:
    concept: str  # local name, prefix dropped: "Assets"
    value: Optional[str]  # the printed number, normalized by `number_value`; None for a dash or a word (a nil fact)


@dataclass(frozen=True)
class HtmlStatement:
    statement: str  # "balance_sheet"...
    first_table: int  # position of its first table among the HTML's tables
    tables: int  # 1, or 2-3 when printed over a page break
    numbers: Tuple[str, ...]


def number_value(text: str) -> Optional[str]:
    """The printed number as a plain value, so "2,407.40" and "2407.4" compare equal; None when it is no number
    ("no", "—")."""
    cleaned = text.replace(",", "").strip().strip("()$").strip()
    if not any(ch.isdigit() for ch in cleaned):
        return None
    try:
        return format(Decimal(cleaned).normalize(), "f")
    except InvalidOperation:
        return None


def numbers_in(text: str) -> List[str]:
    """Every number in a stored chunk's text, normalized like the HTML facts."""
    return [v for v in (number_value(n) for n in _NUMBER.findall(text)) if v is not None]


def table_facts(html: str) -> List[List[Fact]]:
    """The tagged facts of every HTML table, in document order (a table without any is an empty list). A number
    wrapped in two nested tags is printed once, so only the innermost tag counts."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    tables: List[List[Fact]] = []
    for table in soup.find_all("table"):
        facts = []
        for tag in table.find_all("ix:nonfraction"):
            if tag.find("ix:nonfraction") is not None:
                continue
            facts.append(Fact(tag.get("name", "").split(":")[-1], number_value(tag.get_text(""))))
        tables.append(facts)
    return tables


def find_statements(tables: Sequence[Sequence[Fact]]) -> Dict[str, HtmlStatement]:
    """Each statement's smallest run of consecutive tables holding its concepts (see the module docstring)."""
    found: Dict[str, HtmlStatement] = {}
    for size in range(1, MAX_TABLES + 1):
        for statement, signature in SIGNATURES.items():
            if statement in found:
                continue
            runs = []
            for start in range(len(tables)):
                if not tables[start]:
                    continue
                facts = [f for table in tables[start:start + size] for f in table]
                if signature({f.concept for f in facts}):
                    runs.append((len(facts), -start, start, facts))
            if runs:
                _, _, start, facts = max(runs)
                found[statement] = HtmlStatement(statement, start, size, tuple(f.value for f in facts if f.value is not None))
    return found


def read_statements(path: Path) -> Dict[str, HtmlStatement]:
    return find_statements(table_facts(path.read_text(encoding="utf-8", errors="ignore")))
