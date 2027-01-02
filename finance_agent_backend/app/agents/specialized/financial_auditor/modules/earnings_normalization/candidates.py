"""The amounts of a filing that may be one-offs, for every year its tables show. Code reads them from the tags, so the
amount, the year and the source are the filing's own; whether an item is a one-off is not decided here.

A row is one tag (with the plan, company or asset it is given for) and its amount per year, so a cost that comes back
every year can be seen as one. Which tags are looked at follows the kind of event their name states, in the words of the
accounting standards; company-made tags are read the same way.
"""

import re
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from app.agents.specialized.financial_auditor.context.tagged.roles import has_unit, local
from app.agents.specialized.financial_auditor.modules.earnings_normalization.gather import MILLION, totals_above
from app.agents.specialized.financial_auditor.modules.earnings_normalization.thresholds import (
    CANDIDATE_SHARE_OF_PROFIT,
    MAX_CANDIDATES,
    YEAR_END_DRIFT_DAYS,
)
from app.agents.specialized.financial_auditor.modules.earnings_normalization.explanations import notes_of_row, sentences_on
from app.services.statement_tree import ANNUAL_DAYS, FilingTree, TreeFact

_EVENT = re.compile(
    r"\bimpair|\bwrite ?(?:down|off)|\brestructuring\b|\bseverance\b|\bexit costs?\b|\bdisposal\b|\bdivest|\bdiscontinued\b|"
    r"\b(?:gains?|loss(?:es)?)\b.*\b(?:on|related to)\b|\bgains? from\b|\bextinguish|\blitigation\b|\bsettlements?\b|\btermination\b|"
    r"\bcontingent consideration\b.*\bchange|\bchange\b.*\bcontingent consideration\b|\bremeasurement\b|\bbargain purchase\b|"
    r"\b(?:acquisition|merger|integration|separation|transaction)\b.*\bcosts?\b|\bin process\b|"
    r"\bunusual\b|\binfrequent\b|\binsurance recover|\bcasualty\b|\bdisaster\b|"
    r"\benacted\b|\btax cuts\b|\bvaluation allowance\b"
)
# No event of the year's profit: other comprehensive income, hedges and currency, balances and their movements, cash paid
# or received, plans and estimates, pension and share plans, credit losses, pro forma figures. Nor the yearly result of
# companies held in part, the single lines of a business that is being given up, or a cost named without the event.
_NO_EVENT = re.compile(
    r"comprehensive|accumulated|hedg|derivative|foreign currency|translation|available for sale|payment|\bpaid\b|proceeds|"
    r"reserve|accru|expected|incurred to date|liabilit(?!y\d*$)|obligation|amortization|defined benefit|pension|postretirement|"
    r"share based|stock issued|percent|\brate\b|consideration transferred|carrying|fair value of|increase decrease|"
    r"unrecognized|revenue|receivable|credit loss|pro forma|per share|before|continuing operations|net income|deferred|gross profit|"
    r"income loss from equity method|disposal group including discontinued|tax effect|activities|expenditures|consideration received|"
    r"fair value measurement|fair value$|temporary equity|excluding acquired"
)
# A line of the tax reconciliation: what follows names the event.
_TAX_LINE = re.compile(r"^(?:effective )?income tax (?:rate )?reconciliation (.+)")
# What an event's name has in common wherever the filing prints it.
_KINDS = tuple(re.compile(words) for words in (
    r"\bimpair|\bwrite ?(?:down|off)", r"\brestructuring\b|\bseverance\b|\bexit costs?\b", r"\bsales?\b|\bdispos|\bdivest",
    r"\bextinguish", r"\blitigation\b|\blegal\b", r"\bcontingent consideration\b", r"\bacquisition\b|\bintegration\b|\bmerger\b"))
_RECONCILING = "MaterialReconcilingItemsMember"
# Axes that cut one amount up again and name no event of their own.
_CUTS = re.compile(r"Segment|ConsolidationItems|StatementGeographical|IncomeStatementLocation|EquityComponents|ScenarioAxis|"
                   r"ProductOrService|RangeAxis")


@dataclass(frozen=True)
class CandidateYear:
    amount: float  # $ millions, positive
    chunk_id: str


@dataclass(frozen=True)
class OneOffCandidate:
    """One row of the list: what the filing calls it, its amount in each year, and the row that already holds it."""

    id: str
    label: str
    kind: str
    years: Mapping[int, CandidateYear]
    part_of: Optional[str] = None
    notes: Tuple[str, ...] = ()  # what the filing says about the amounts


@dataclass
class _Row:
    concept: str
    members: FrozenSet[str]
    label: str
    years: Dict[int, CandidateYear] = field(default_factory=dict)
    concepts: Set[str] = field(default_factory=set)
    printed: Set[Tuple[str, str]] = field(default_factory=set)  # (table, row label) of each place it is read from


def words_of(name: str) -> str:
    """A tag's or a member's name as lower-case words."""
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", local(name))
    return " ".join(re.sub(r"[^A-Za-z0-9]+", " ", spaced).lower().split())


def is_event(concept: str) -> bool:
    words = words_of(concept)
    tax_line = _TAX_LINE.match(words)
    if tax_line:
        return bool(_EVENT.search(tax_line.group(1)))
    return bool(_EVENT.search(words)) and not _NO_EVENT.search(words)


def measure_of_profit(operating_income: Optional[float], pretax_income: Optional[float]) -> Optional[float]:
    """What a year's amounts are measured against; pre-tax income for a company that prints no operating income."""
    return pretax_income if operating_income is None else operating_income


def list_candidates(tree: Optional[FilingTree], fiscal_year: int,
                    profit: Mapping[int, Optional[float]]) -> List[OneOffCandidate]:
    """The rows whose amount in some year is large enough to matter, largest share of that year's profit first.
    `profit` is the yearly profit ($ millions) that an amount is measured against; a year without one is left out."""
    if tree is None:
        return []
    base = {year: abs(value) for year, value in profit.items() if value}
    rows = _merged([row for row in _rows(tree, fiscal_year, set(base)) if _share(row, base) >= CANDIDATE_SHARE_OF_PROFIT])
    rows = sorted(rows, key=lambda row: -_share(row, base))[:MAX_CANDIDATES]
    ids = {id(row): f"c{number}" for number, row in enumerate(rows, start=1)}
    parents = totals_above(tree)
    cash_flow = {chunk.chunk_id for chunk in tree.statement_tables.get("cash_flow", ())}
    listed = []
    for row in rows:
        whole = _whole(row, rows, parents) or _first_printed(row, rows, cash_flow)
        notes = tuple(dict.fromkeys(note for chunk_id, label in sorted(row.printed) for note in notes_of_row(tree, chunk_id, label)))
        notes = notes or sentences_on(tree, [found.amount for _, found in sorted(row.years.items(), reverse=True)],
                                      [_KINDS[number] for number in sorted(_kinds_of([row.concept]))])
        listed.append(OneOffCandidate(ids[id(row)], row.label, words_of(row.concept), dict(sorted(row.years.items(), reverse=True)),
                                      ids[id(whole)] if whole else None, notes))
    return listed


def _share(row: _Row, base: Mapping[int, float]) -> float:
    return max((found.amount / base[year] for year, found in row.years.items() if year in base), default=0.0)


def _rows(tree: FilingTree, fiscal_year: int, years: Set[int]) -> List[_Row]:
    rows: List[_Row] = []
    for concept, facts in tree.facts_by_concept.items():
        if not is_event(concept):
            continue
        by_members: Dict[FrozenSet[str], _Row] = {}
        plain = {year for fact in facts if not fact.dimensions and (year := _year(fact, tree.period_end, fiscal_year))}
        for fact in facts:
            year = _year(fact, tree.period_end, fiscal_year)
            if year not in years or fact.chunk_id is None or not fact.value or fact.hidden or not has_unit(fact, "USD"):
                continue
            if year in plain and any(_CUTS.search(axis) for axis in fact.dimensions):
                continue
            members = frozenset(fact.dimensions.values())
            row = by_members.setdefault(members, _Row(concept, members, _label(concept, fact, members), concepts={concept}))
            row.printed.add((fact.chunk_id, fact.row_label or ""))
            found = CandidateYear(round(abs(fact.value) / MILLION, 3), fact.chunk_id)
            if year not in row.years or found.amount > row.years[year].amount:  # a rounded copy of the same amount
                row.years[year] = found
        rows += by_members.values()
    return rows


def _year(fact: TreeFact, newest_year_end: str, fiscal_year: int) -> Optional[int]:
    """The fiscal year a full-year amount belongs to."""
    if fact.is_instant or fact.period_end is None:
        return None
    start, end = date.fromisoformat(fact.period_start), date.fromisoformat(fact.period_end)
    if not ANNUAL_DAYS[0] <= (end - start).days <= ANNUAL_DAYS[1]:
        return None
    back = round((date.fromisoformat(newest_year_end) - end).days / 365.25)
    same_day = date.fromisoformat(newest_year_end) - timedelta(days=round(365.25 * back))
    return fiscal_year - back if back >= 0 and abs(end - same_day) <= timedelta(days=YEAR_END_DRIFT_DAYS) else None


def _label(concept: str, fact: TreeFact, members: Iterable[str]) -> str:
    """The printed row, and whom or what the amount is for when the filing tags it."""
    row = re.sub(r"\s+", " ", fact.row_label or "").strip(" :")
    named = [re.sub(r" (?:member|domain)$", "", words_of(member)) for member in sorted(members)]
    return (row or words_of(concept)) + (f" ({', '.join(named)})" if named else "")


def _merged(rows: Sequence[_Row]) -> List[_Row]:
    """One row for the same amounts under several tags (the statement, the cash flow and a note often print one event)."""
    kept: List[_Row] = []
    for row in sorted(rows, key=lambda one: (-len(one.years), len(one.members))):
        twin = next((other for other in kept if all(_same(found.amount, other.years.get(year)) for year, found in row.years.items())),
                    None)
        if twin is None:
            kept.append(replace(row, concepts=set(row.concepts), printed=set(row.printed)))
        else:
            twin.concepts |= row.concepts
            twin.printed |= row.printed
    return kept


def _same(amount: float, other: Optional[CandidateYear]) -> bool:
    return other is not None and abs(amount - other.amount) <= 0.001 * max(amount, other.amount)


def _whole(row: _Row, rows: Sequence[_Row], parents: Mapping[str, Set[Tuple[str, float]]]) -> Optional[_Row]:
    """The smallest listed row that holds this one: the same tag for the whole company, or a total above it."""
    above = {total for concept in row.concepts for total in _all_above(concept, parents)}
    holders = [other for other in rows if other is not row and _larger(other, row) and (
        (row.members and not other.members and row.concepts & other.concepts) or (not other.members and above & other.concepts))]
    return min(holders, key=lambda other: max(found.amount for found in other.years.values()), default=None)


def _first_printed(row: _Row, rows: Sequence[_Row], cash_flow: Set[str]) -> Optional[_Row]:
    """The cash flow statement and the segment reconciliation only repeat events of the year's profit, often without a
    link. Such a row belongs to the smallest row of the same kind that is printed elsewhere, before tax, and is at least
    as large in every one of its years."""
    def repeats(one: _Row) -> bool:
        return any(_RECONCILING in member for member in one.members) or {chunk_id for chunk_id, _ in one.printed} <= cash_flow

    if not repeats(row):
        return None
    if any(_TAX_LINE.match(words_of(concept)) for concept in row.concepts):
        return None
    holders = [other for other in rows if other is not row and not other.members and not repeats(other)
               and not any(_TAX_LINE.match(words_of(concept)) for concept in other.concepts)
               and row.years.keys() <= other.years.keys() and _kinds_of(row.concepts) & _kinds_of(other.concepts) and _larger(other, row)]
    return min(holders, key=lambda other: max(found.amount for found in other.years.values()), default=None)


def _kinds_of(concepts: Iterable[str]) -> Set[int]:
    return {number for number, kind in enumerate(_KINDS) for concept in concepts if kind.search(words_of(concept))}


def _larger(whole: _Row, part: _Row) -> bool:
    shared = whole.years.keys() & part.years.keys()
    return bool(shared) and all(whole.years[year].amount >= part.years[year].amount for year in shared)


def _all_above(concept: str, parents: Mapping[str, Set[Tuple[str, float]]]) -> Set[str]:
    found: Set[str] = set()
    waiting = [concept]
    while waiting:
        for total, _ in parents.get(waiting.pop(), ()):
            if total not in found and total != concept:
                found.add(total)
                waiting.append(total)
    return found
