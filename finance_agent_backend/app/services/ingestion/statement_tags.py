"""Which primary statement a table is, read from the iXBRL concepts tagged on its numbers.

Every 10-K since 2019 tags each number with its us-gaap concept, and some concepts are printed on one statement only:
total liabilities and equity on the balance sheet, net cash from operating activities with the investing or financing
total on the cash flow statement. The tag only names the table; its values are still read from its printed rows.

A table is
  the balance sheet       when it carries total liabilities and equity together with total assets;
  the cash flow statement when it carries net cash from operating activities with the investing or financing total;
  the income statement    when it carries earnings per share with revenue, operating income or pre-tax income, and
                          neither of the two above (an EPS note has no revenue line, a segment note no EPS);
  none                    otherwise (notes, MD&A tables, untagged tables).
The score is how many of the kind's marker concepts the table carries, so the full statement outranks a partial copy.
"""

from dataclasses import dataclass
from typing import Iterable, List, Set

from bs4 import Tag

_BALANCE = ("Assets", "AssetsCurrent", "Liabilities", "LiabilitiesCurrent", "LiabilitiesAndStockholdersEquity",
            "StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")
_OPERATING_CASH = "NetCashProvidedByUsedInOperatingActivities"
_INVESTING_CASH = "NetCashProvidedByUsedInInvestingActivities"
_FINANCING_CASH = "NetCashProvidedByUsedInFinancingActivities"
_CASH_PREFIXES = (_OPERATING_CASH, _INVESTING_CASH, _FINANCING_CASH,
                  "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecrease")
_EPS = ("EarningsPerShareBasic", "EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted")
_TOP_LINE_PREFIXES = ("Revenues", "RevenueFromContractWithCustomer", "OperatingIncomeLoss",
                      "IncomeLossFromContinuingOperationsBeforeIncomeTaxes")
_INCOME = _EPS + _TOP_LINE_PREFIXES + ("NetIncomeLoss", "CostOfRevenue", "CostOfGoodsAndServicesSold")


@dataclass(frozen=True)
class StatementTag:
    kind: str  # income_statement | balance_sheet | cash_flow | none
    score: int  # marker concepts of that kind the table carries


def _local(concept: str) -> str:
    return concept.split(":", 1)[-1]


def _count(names: Set[str], prefixes: Iterable[str]) -> int:
    return sum(1 for name in names if any(name.startswith(p) for p in prefixes))


def statement_tag(concepts: Iterable[str]) -> StatementTag:
    """The statement a table with these concepts is (prefix "us-gaap:" optional)."""
    names = {_local(c) for c in concepts}
    if "LiabilitiesAndStockholdersEquity" in names and "Assets" in names:
        return StatementTag("balance_sheet", len(names & set(_BALANCE)))
    has = lambda prefix: any(name.startswith(prefix) for name in names)
    if has(_OPERATING_CASH) and (has(_INVESTING_CASH) or has(_FINANCING_CASH)):
        return StatementTag("cash_flow", _count(names, _CASH_PREFIXES))
    if names & set(_EPS) and _count(names, _TOP_LINE_PREFIXES):
        return StatementTag("income_statement", _count(names, _INCOME))
    return StatementTag("none", 0)


_MARKERS = {"balance_sheet": _BALANCE, "cash_flow": _CASH_PREFIXES, "income_statement": _INCOME}


def marker_count(concepts: Iterable[str], kind: str) -> int:
    """How many of the statement's marker concepts a table carries (a partial statement carries some)."""
    return _count({_local(c) for c in concepts}, _MARKERS.get(kind, ()))


def is_complete(concepts: Iterable[str], kind: str) -> bool:
    """Whether a table carries the whole statement: both sides of the balance sheet, all three cash flow sections,
    earnings per share and the top line of the income statement. A statement split by a page break is not."""
    names = {_local(c) for c in concepts}
    has = lambda prefix: any(name.startswith(prefix) for name in names)
    if kind == "balance_sheet":
        return "Assets" in names and "LiabilitiesAndStockholdersEquity" in names
    if kind == "cash_flow":
        return has(_OPERATING_CASH) and has(_INVESTING_CASH) and has(_FINANCING_CASH)
    if kind == "income_statement":
        return bool(names & set(_EPS)) and any(has(p) for p in _TOP_LINE_PREFIXES)
    return False


def table_concepts(table: Tag) -> List[str]:
    """The concepts of the tagged numbers in the table, in order of first appearance."""
    seen: List[str] = []
    for fact in table.find_all(lambda t: t.name is not None and t.name.lower() == "ix:nonfraction"):
        name = fact.get("name")
        if name and name not in seen:
            seen.append(name)
    return seen
