"""The amounts of a filing that may be one-offs, for every year its tables and paragraphs show. Code reads them from the
tags, so the amount and the source are the filing's own; whether an item is a one-off is not decided here. An amount that
stands in a paragraph only is listed with its sentence, and not without one.

A row is one tag (with the plan, company or asset it is given for) and its amount per year, so a cost that comes back
every year can be seen as one. Which tags are looked at follows the kind of event their name states, in the words of the
accounting standards; company-made tags are read the same way.
"""

import re
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Dict, FrozenSet, Iterable, List, Mapping, Optional, Pattern, Sequence, Set, Tuple

from app.agents.specialized.financial_auditor.context.tagged.roles import has_unit
from app.agents.specialized.financial_auditor.modules.earnings_normalization.explanations import (
    FiscalCalendar,
    Passage,
    around,
    notes_of_row,
    passages_of,
    printed_as,
    sentence_of_event,
    sentences_on,
)
from app.agents.specialized.financial_auditor.modules.earnings_normalization.gather import (
    MILLION,
    in_year,
    label_of,
    totals_above,
    words_of,
)
from app.agents.specialized.financial_auditor.modules.earnings_normalization.thresholds import (
    CANDIDATE_SHARE_OF_PROFIT,
    MAX_CANDIDATES,
    YEAR_END_DRIFT_DAYS,
)
from app.agents.specialized.financial_auditor.modules.earnings_normalization.verify import sign_by_tag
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
    r"fair value measurement|fair value$|temporary equity|excluding acquired|"
    r"extinguishment of debt amount|(?<!non )\bcash\b|\bafter tax\b|mortgage loans"
)
# A line of the tax reconciliation: what follows names the event.
_TAX_LINE = re.compile(r"^(?:effective )?income tax (?:rate )?reconciliation (.+)")
# What an event's name has in common wherever the filing prints it.
_KINDS = tuple(re.compile(words) for words in (
    r"\bimpair|\bwrite ?(?:down|off)", r"\brestructuring\b|\bseverance\b|\bexit costs?\b", r"\bsales?\b|\bsold\b|\bdispos|\bdivest",
    r"\bextinguish", r"\blitigation\b|\blegal\b|\bcourt\b|\blawsuits?\b", r"\bcontingent consideration\b", r"\bacquisition\b|\bintegration\b|\bmerger\b"))
# Words of a tag's name that many unrelated sentences share.
_COMMON_WORDS = frozenset("amount amounts income tax before after effect rate effective reconciliation business expense expenses "
                          "cost costs charges other operating total assets asset loss losses related change from with "
                          "unusual infrequent item items related".split())
_RECONCILING = "MaterialReconcilingItemsMember"
# Axes that cut one amount up again and name no event of their own.
_PLACE_IN_STATEMENT = "IncomeStatementLocation"  # says only which line of the statement holds the amount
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
    may_be_in: Tuple[str, ...] = ()  # every row that may hold it, `part_of` among them: the filing often does not say
    nets: Tuple[str, ...] = ()  # of a net cash flow row: events too large to be a part of it, which it offsets


@dataclass
class _Row:
    concept: str
    members: FrozenSet[str]
    label: str
    years: Dict[int, CandidateYear] = field(default_factory=dict)
    concepts: Set[str] = field(default_factory=set)
    printed: Set[Tuple[str, str]] = field(default_factory=set)  # (table, row label) of each place it is read from
    told: Dict[int, str] = field(default_factory=dict)  # the sentence of an amount that stands in a paragraph
    rounding: Dict[int, float] = field(default_factory=dict)  # $ millions by which such an amount may be rounded
    signs: Set[int] = field(default_factory=set)  # what its tags say it did to profit
    names_no_event: bool = False  # a segment's total: the filing tags it for a part of the company only

    @property
    def in_text_only(self) -> bool:
        return not self.printed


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
    passages = passages_of(tree)
    found = [*_rows(tree, fiscal_year, set(base)), *_rows_in_text(tree, fiscal_year, set(base), passages)]
    rows = _merged([row for row in found if _share(row, base) >= CANDIDATE_SHARE_OF_PROFIT])
    rows = sorted(rows, key=lambda row: -_share(row, base))[:MAX_CANDIDATES]
    ids = {id(row): f"c{number}" for number, row in enumerate(rows, start=1)}
    parents = totals_above(tree)
    cash_flow = {chunk.chunk_id for chunk in tree.statement_tables.get("cash_flow", ())}
    marked = {id(row): tuple(dict.fromkeys(note for chunk_id, label in sorted(row.printed)
                                           for note in notes_of_row(tree, chunk_id, label))) for row in rows}
    listed = []
    for row in rows:
        whole = _whole(row, rows, parents) or _first_printed(row, rows, cash_flow) or _explained_by(row, rows, marked)
        holders = [*([whole] if whole else []), *(_possible_holders(row, rows) if row.in_text_only else [])]
        told = tuple(text for _, text in sorted(row.told.items(), reverse=True))
        notes = marked[id(row)] or told or sentences_on(
            passages, [year.amount for _, year in sorted(row.years.items(), reverse=True)],
            [_KINDS[number] for number in sorted(_kinds_of([row.concept]))])
        listed.append(OneOffCandidate(ids[id(row)], row.label, words_of(row.concept), dict(sorted(row.years.items(), reverse=True)),
                                      ids[id(whole)] if whole else None, notes,
                                      tuple(dict.fromkeys(ids[id(one)] for one in holders)),
                                      tuple(ids[id(one)] for one in _offset_in(row, rows, cash_flow))))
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
            row = by_members.setdefault(members, _Row(concept, members, label_of(concept, fact, members), concepts={concept}))
            row.printed.add((fact.chunk_id, fact.row_label or ""))
            row.signs |= {sign_by_tag(concept, fact.value > 0)} - {None}
            found = CandidateYear(round(abs(fact.value) / MILLION, 3), fact.chunk_id)
            if year not in row.years or found.amount > row.years[year].amount:  # a rounded copy of the same amount
                row.years[year] = found
        rows += by_members.values()
    return rows


def _rows_in_text(tree: FilingTree, fiscal_year: int, years: Set[int], passages: Sequence[Passage]) -> List[_Row]:
    """The event amounts that the filing tags in a paragraph, each with its sentence. An amount tagged for a quarter is
    an amount of its year, unless the year's own is there too."""
    calendar = FiscalCalendar(tree, fiscal_year, years)
    rows: List[_Row] = []
    for concept, facts in tree.facts_by_concept.items():
        if not is_event(concept):
            continue
        in_text = [(fact, year) for fact in facts
                   if fact.chunk_id is None and fact.value and not fact.hidden and has_unit(fact, "USD")
                   for year in years if in_year(fact, tree.period_end, fiscal_year - year)]
        whole_year = {(year, frozenset(fact.dimensions.values())) for fact, year in in_text if _year(fact, tree.period_end, fiscal_year)}
        plain = {year for fact in facts if not fact.dimensions and (year := _year(fact, tree.period_end, fiscal_year))}
        unplaced = {year for fact, year in in_text if not _is_placed(fact)}
        by_members: Dict[FrozenSet[str], _Row] = {}
        for fact, tagged_year in in_text:
            members = frozenset(fact.dimensions.values())
            if _year(fact, tree.period_end, fiscal_year) is None and (tagged_year, members) in whole_year:
                continue
            if tagged_year in plain and any(_CUTS.search(axis) for axis in fact.dimensions):
                continue
            if tagged_year in unplaced and _is_placed(fact):
                continue
            amount = round(abs(fact.value) / MILLION, 3)
            sentence = sentence_of_event(passages, amount, tagged_year, _patterns_of(concept), calendar)
            if sentence is None or sentence[0] not in years:
                continue
            year, passage = sentence
            row = by_members.setdefault(members, _Row(
                concept, members, label_of(concept, fact, members), concepts={concept},
                names_no_event=bool(members) and all(_CUTS.search(axis) for axis in fact.dimensions)))
            if year not in row.years or amount > row.years[year].amount:
                row.years[year] = CandidateYear(amount, passage.chunk_id)
                row.told[year] = around(passage.text, amount)
                row.rounding[year] = 0.5 * 10 ** -(fact.decimals or 0) / MILLION if fact.decimals is not None else 0.0
                row.signs |= {sign_by_tag(concept, fact.value > 0)} - {None}
        rows += [row for row in by_members.values() if not _adds_up_years(row, by_members.values())]
    return rows


def _is_placed(fact: TreeFact) -> bool:
    return any(_PLACE_IN_STATEMENT in axis for axis in fact.dimensions)


def _adds_up_years(row: _Row, rows: Iterable[_Row]) -> bool:
    """A plan's total over several years, tagged as if it were one year's."""
    amounts = {found.amount for found in row.years.values()}
    return len(amounts) == 1 and any(
        len(other.years) > 1 and abs(sum(found.amount for found in other.years.values()) - max(amounts)) < 0.05
        for other in rows if other is not row)


def _patterns_of(concept: str) -> List[Pattern[str]]:
    """What a sentence about this tag's event has to name: its kind, or a telling word of the tag."""
    kinds = [_KINDS[number] for number in sorted(_kinds_of([concept]))]
    words = {word for word in words_of(concept).split() if len(word) > 3} - _COMMON_WORDS
    return kinds + [re.compile(rf"\b{word}") for word in sorted(words)]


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


def _merged(rows: Sequence[_Row]) -> List[_Row]:
    """One row for the same amounts under several tags (the statement, the cash flow and a note often print one event)."""
    kept: List[_Row] = []
    for row in sorted(rows, key=lambda one: (one.in_text_only, -len(one.years), len(one.members))):
        if row.in_text_only:
            row = _without_known_years(row, kept)
            if row.years:
                kept.append(row)
            continue
        twin = next((other for other in kept if all(_same(found.amount, other.years.get(year)) for year, found in row.years.items())),
                    None)
        if twin is None:
            kept.append(replace(row, concepts=set(row.concepts), printed=set(row.printed)))
        else:
            twin.concepts |= row.concepts
            twin.printed |= row.printed
            twin.signs |= row.signs
    return kept


def _without_known_years(row: _Row, kept: Sequence[_Row]) -> _Row:
    """A paragraph often repeats a listed amount, rounded: the listed row then takes over its sentence."""
    left = dict(row.years)
    for year, found in row.years.items():
        for other in kept:
            listed = other.years.get(year)
            rounded = listed is not None and abs(found.amount - listed.amount) <= row.rounding[year] \
                and bool(_kinds_of(row.concepts) & _kinds_of(other.concepts)) and not _opposite(row, other)
            if _same(found.amount, listed) or rounded:
                other.told.setdefault(year, row.told[year])
                del left[year]
                break
    return replace(row, years=left, told={year: row.told[year] for year in left})


def _opposite(one: _Row, other: _Row) -> bool:
    return bool(one.signs and other.signs) and not one.signs & other.signs


def _same(amount: float, other: Optional[CandidateYear]) -> bool:
    return other is not None and abs(amount - other.amount) <= 0.001 * max(amount, other.amount)


def _whole(row: _Row, rows: Sequence[_Row], parents: Mapping[str, Set[Tuple[str, float]]]) -> Optional[_Row]:
    """The smallest listed row that holds this one: the same tag for the whole company or a wider group, or a total above
    it."""
    above = {total for concept in row.concepts for total in _all_above(concept, parents)}
    holders = [other for other in rows if other is not row and _larger(other, row) and (
        (not other.members and above & other.concepts)
        or (row.concepts & other.concepts and (other.members < row.members or (
            row.in_text_only and other.names_no_event and not row.names_no_event))))]
    return min(holders, key=lambda other: max(found.amount for found in other.years.values()), default=None)


def _first_printed(row: _Row, rows: Sequence[_Row], cash_flow: Set[str]) -> Optional[_Row]:
    """The cash flow statement and the segment reconciliation only repeat events of the year's profit, often without a
    link. Such a row belongs to the smallest row of the same kind that is printed elsewhere, before tax, and is at least
    as large in every one of its years. So does a paragraph that names one event out of a row, also out of a cash flow
    row when no other has it, or repeats another event of the same company or plan: taking the larger row only is safer
    than taking an amount out twice."""
    def repeats(one: _Row) -> bool:
        return any(_RECONCILING in member for member in one.members) or _only_in(cash_flow, one)

    if not (repeats(row) or row.in_text_only):
        return None
    holders = [other for other in _possible_holders(row, rows) if other.members or not other.in_text_only]
    elsewhere = [other for other in holders if not repeats(other)]
    return min(elsewhere or (holders if row.in_text_only else []), default=None, key=lambda other: (
        -len(_kinds_of(row.concepts) & _kinds_of(other.concepts)) if row.in_text_only else 0,
        max(found.amount for found in other.years.values())))


def _possible_holders(row: _Row, rows: Sequence[_Row]) -> List[_Row]:
    """The rows of the same kind, before tax and for the whole company, that are as large in every one of its years. For
    a paragraph's amount also those of a wider group."""
    if _is_tax_line(row):
        return []
    return [other for other in rows if other is not row and not _opposite(row, other) and not _is_tax_line(other)
            and (not other.members or (row.in_text_only and other.members <= row.members))
            and row.years.keys() <= other.years.keys() and _kinds_of(row.concepts) & _kinds_of(other.concepts) and _larger(other, row)]


def _offset_in(row: _Row, rows: Sequence[_Row], cash_flow: Set[str]) -> List[_Row]:
    """A cash flow row of gains less losses can be smaller than one event in it."""
    words = " ".join(words_of(concept) for concept in row.concepts)
    if not _only_in(cash_flow, row) or not re.search(r"\bgains?\b", words) or not re.search(r"\bloss(?:es)?\b", words):
        return []
    return [other for other in rows if other is not row and not _is_tax_line(other) and _kinds_of(row.concepts) & _kinds_of(other.concepts)
            and any(year in row.years and found.amount > row.years[year].amount for year, found in other.years.items())]


def _only_in(tables: Set[str], row: _Row) -> bool:
    return bool(row.printed) and {chunk_id for chunk_id, _ in row.printed} <= tables


def _is_tax_line(row: _Row) -> bool:
    return any(_TAX_LINE.match(words_of(concept)) for concept in row.concepts)


def _explained_by(row: _Row, rows: Sequence[_Row], marked: Mapping[int, Sequence[str]]) -> Optional[_Row]:
    """The row whose own notes give this paragraph's amount. It may be the smaller one: gains and losses can offset in it."""
    if not row.in_text_only:
        return None
    amounts = [printed_as(found.amount) for found in row.years.values()]
    return next((other for other in rows if other is not row and row.years.keys() <= other.years.keys()
                 and all(any(amount.search(note) for note in marked[id(other)]) for amount in amounts)), None)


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
