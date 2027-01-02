"""Receivables and inventory that came with the companies bought in a year, read from the filing's standard tags.

They raise the year-end balance without a customer paying later or stock left unsold, so the screens on growth leave them
out. Only an amount that clearly belongs to a purchase of the year is read; whenever the tags leave a doubt the smaller
amount is taken, or none, and the growth stands as printed:
- dated at a year end: a note may restate an older purchase there, so it is no purchase date;
- cut up by anything but the company bought (an estimate, a revision): not the amount that came in;
- one amount tagged for two names, or two amounts on one day: one purchase, or a total beside its parts.
"""

from calendar import monthrange
from datetime import date
from typing import Any, Dict, List, Optional, Sequence

from app.agents.specialized.financial_auditor.context.audit_inputs import BOUGHT_FIELDS
from app.agents.specialized.financial_auditor.context.tagged.adapter import MILLION, year_of_period
from app.services.statement_tree import FilingTree, TreeFact

_ACQUIRED = "BusinessCombinationRecognizedIdentifiableAssetsAcquiredAndLiabilitiesAssumed"
# The audit input each tag fills.
TAGS = dict(zip(BOUGHT_FIELDS, (f"us-gaap:{_ACQUIRED}CurrentAssetsReceivables", f"us-gaap:{_ACQUIRED}Inventory")))
_COMPANY_AXIS = "BusinessAcquisitionAxis"
# A 52/53-week year ends within a week of the month end that notes write for it.
_WEEK = 7


def _is_year_end(day: date, year_ends: Sequence[date]) -> bool:
    month_end = day.day == monthrange(day.year, day.month)[1]
    return any(day == end or (month_end and abs((day - end).days) <= _WEEK) for end in year_ends)


def _whole_amount(fact: TreeFact) -> bool:
    return (bool(fact.value) and fact.value > 0 and not fact.hidden and fact.is_instant and fact.period_end is not None
            and {axis.split(":")[-1] for axis in fact.dimensions} <= {_COMPANY_AXIS})


def _came_in(facts: Sequence[TreeFact], start: date, end: date) -> float:
    """$ millions that came with the purchases dated inside the year."""
    first: Dict[str, TreeFact] = {}  # each company at its earliest date: a later one restates the same purchase
    for fact in sorted(facts, key=lambda f: (f.period_end, f.value)):
        day = date.fromisoformat(fact.period_end)
        if start < day < end and not _is_year_end(day, (start, end)):
            first.setdefault("".join(fact.dimensions.values()), fact)
    per_day: Dict[str, float] = {}
    for fact in first.values():
        per_day[fact.period_end] = max(per_day.get(fact.period_end, 0.0), fact.value / MILLION)
    amounts: List[float] = sorted(set(per_day.values()))
    if len(amounts) > 2 and abs(amounts[-1] - sum(amounts[:-1])) <= 0.01 * amounts[-1]:
        amounts.pop()  # the total of the others
    return sum(amounts)


def read_bought(tree: Optional[FilingTree], fiscal_year: int) -> Dict[int, Dict[str, float]]:
    """{fiscal year: {audit input: $ millions}} for the years in which the filing dates a purchase."""
    if tree is None:
        return {}
    ends = {year: date.fromisoformat(period) for period, year in year_of_period(tree, fiscal_year).items()}
    found: Dict[int, Dict[str, float]] = {}
    for name, tag in TAGS.items():
        facts = [fact for fact in tree.facts_by_concept.get(tag, ()) if _whole_amount(fact)]
        for year, end in ends.items():
            amount = _came_in(facts, ends[year - 1], end) if facts and year - 1 in ends else 0.0
            if amount:
                found.setdefault(year, {})[name] = round(amount, 4)
    return found


def add_bought(inputs: Dict[str, Any], bought: Dict[int, Dict[str, float]]) -> None:
    """Puts the amounts beside the yearly lines of the audit inputs."""
    for record in inputs["annual_financials"]:
        record.update(bought.get(record["fiscal_year"], {}))


__all__ = ["add_bought", "read_bought"]
