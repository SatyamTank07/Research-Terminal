"""What the filing itself shows about a proposed one-off: the tagged amount in the cited table, the totals it is added
into, and the printed row. The judge only chose the item; its words about direction and place are never read here."""

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from app.agents.specialized.financial_auditor.context.tagged.roles import has_unit, local
from app.agents.specialized.financial_auditor.modules.earnings_normalization.schema import NormalizationAdjustment
from app.agents.specialized.financial_auditor.modules.earnings_normalization.thresholds import YEAR_END_DRIFT_DAYS
from app.agents.specialized.financial_auditor.modules.statement_integrity import cites_figure
from app.agents.specialized.financial_auditor.modules.statement_integrity.thresholds import (
    CITED_FIGURE_TOLERANCE_ABS,
    CITED_FIGURE_TOLERANCE_RATIO,
)
from app.services.statement_tree import FilingTree, TreeFact

MILLION = 1e6
MAX_TOTALS_DEEP = 8
OPERATING_INCOME = "OperatingIncomeLoss"
PRETAX_STARTS = "IncomeLossFromContinuingOperationsBeforeIncomeTaxes"
PROFIT_TOTALS = (OPERATING_INCOME, "NetIncomeLoss", "ProfitLoss")

Parents = Dict[str, Set[Tuple[str, float]]]  # concept -> the totals it is added into, each with its +1 / -1 weight
Path = Tuple[Tuple[str, float], ...]  # the totals on the way up, each with the sign the amount has in it


@dataclass(frozen=True)
class PrintedRow:
    """One table row that prints the amount."""

    label: str
    bracketed: bool


@dataclass(frozen=True)
class TaggedAmount:
    """One tag the filing gives the amount, and every way up from it to a profit line."""

    concept: str
    positive: bool
    label: str
    paths: FrozenSet[Path]


@dataclass(frozen=True)
class FilingEvidence:
    tagged: Tuple[TaggedAmount, ...] = ()
    rows: Tuple[PrintedRow, ...] = ()
    other_period_only: bool = False  # the table tags this amount, but not for the item's year
    prints_operating_income: bool = False


def is_profit_line(concept: str) -> bool:
    name = local(concept)
    return name in PROFIT_TOTALS or name.startswith(PRETAX_STARTS)


def prints_operating_income(tree: FilingTree) -> bool:
    """Whether the company reports the line itself, and not only for its segments."""
    return any(local(concept) == OPERATING_INCOME and any(not fact.dimensions and fact.value is not None for fact in facts)
               for concept, facts in tree.facts_by_concept.items())


def totals_above(tree: FilingTree) -> Parents:
    """The filing's calculation links upside down."""
    parents: Parents = {}
    for role in tree.roles.values():
        for line in role.lines:
            for weight, child in line.calculation:
                parents.setdefault(child, set()).add((line.concept, weight))
    return parents


def paths_up(concept: str, parents: Parents) -> FrozenSet[Path]:
    """Every chain of totals from the concept to the first profit line, or to where the links end."""
    found: Set[Path] = set()

    def climb(current: str, sign: float, path: Path) -> None:
        above = [(total, sign * weight) for total, weight in parents.get(current, ())
                 if total != concept and total not in {seen for seen, _ in path}]
        if not above or len(path) >= MAX_TOTALS_DEEP or (path and is_profit_line(current)):
            if path:
                found.add(path)
            return
        for total, signed in above:
            climb(total, signed, (*path, (total, signed)))

    climb(concept, 1.0, ())
    return frozenset(found)


def find_evidence(adjustment: NormalizationAdjustment, tree: Optional[FilingTree], filing_year: int,
                  text: str) -> FilingEvidence:
    """What the cited table (`text`) and, when the filing has tags, its tree show about the item."""
    rows = _closest(adjustment.label, _rows_printing(adjustment.amount, text))
    if tree is None:
        return FilingEvidence(rows=tuple(rows))
    same = [fact for facts in tree.facts_by_concept.values() for fact in facts if _is_the_amount(fact, adjustment)]
    of_year = [fact for fact in same if _in_year(fact, tree.period_end, filing_year - adjustment.fiscal_year)]
    nearest = min((_distance(fact, adjustment) for fact in of_year), default=0.0)
    parents = totals_above(tree)
    tagged = {TaggedAmount(fact.concept, fact.value > 0, fact.row_label or "", paths_up(fact.concept, parents))
              for fact in of_year if _distance(fact, adjustment) <= nearest + 1e-9}
    return FilingEvidence(tuple(_closest(adjustment.label, sorted(tagged, key=lambda one: one.concept))), tuple(rows),
                          bool(same) and not of_year, prints_operating_income(tree))


def _is_the_amount(fact: TreeFact, adjustment: NormalizationAdjustment) -> bool:
    if fact.chunk_id != adjustment.source_chunk_id or not fact.value or fact.hidden or not has_unit(fact, "USD"):
        return False
    tolerance = max(CITED_FIGURE_TOLERANCE_ABS, CITED_FIGURE_TOLERANCE_RATIO * adjustment.amount)
    return _distance(fact, adjustment) <= tolerance


def _distance(fact: TreeFact, adjustment: NormalizationAdjustment) -> float:
    return abs(abs(fact.value or 0.0) / MILLION - adjustment.amount)


def _in_year(fact: TreeFact, newest_year_end: str, years_back: int) -> bool:
    """An amount of the fiscal year or of a part of it (a charge of one quarter); a balance at a date is neither."""
    if fact.is_instant or fact.period_end is None:
        return False
    drift = timedelta(days=YEAR_END_DRIFT_DAYS)
    year_end = date.fromisoformat(newest_year_end) - timedelta(days=round(365.25 * years_back))
    return (date.fromisoformat(fact.period_start) >= year_end - timedelta(days=365) - drift
            and date.fromisoformat(fact.period_end) <= year_end + drift)


def _rows_printing(amount: float, text: str) -> List[PrintedRow]:
    rows = []
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not line.strip().startswith("|") or len(cells) < 2 or not re.search(r"[A-Za-z]", cells[0]):
            continue
        for at, cell in enumerate(cells[1:], start=1):
            if re.search(r"\d", cell) and cites_figure(amount, cell):
                # a filing may print the bracket in the cell before its number
                rows.append(PrintedRow(cells[0], "(" in cell or "-" in cell or cells[at - 1].rstrip("$ ").endswith("(")))
                break
    return list(dict.fromkeys(rows))


def _closest(label: str, found: list) -> list:
    """With several rows of one amount, those that share the most words with the item's label: it says which row the
    judge meant, never what the row means."""
    wanted = set(re.findall(r"[a-z]{3,}", label.lower()))
    shared = [len(wanted & set(re.findall(r"[a-z]{3,}", one.label.lower()))) for one in found]
    return [one for one, count in zip(found, shared) if count == max(shared)]
