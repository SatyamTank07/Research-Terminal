"""Compares the items the Auditor took out of earnings with the answer key, and adds the results up.

Recall: of the one-offs that are not small, how many the Auditor took out. Each event counts once: a label whose parts are
counted is not counted itself, and taking out the whole finds its parts. A one-off is found when at least half of its
amount was taken out, even if from the wrong place or in the wrong direction. Precision: of the items taken out, how many are one-offs. Debatable items and items without a label
are named for the user to decide, and precision is shown with and without them.

A right item can still carry a wrong amount, direction or place. These are errors of their own: the item was well chosen
and the normal profit is wrong all the same. A place the Auditor itself calls unknown is no wrong place, and no right one.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from app.agents.specialized.financial_auditor import FinancialAuditOutput
from app.agents.specialized.financial_auditor.modules.earnings_normalization import NormalizationAdjustment
from evals.audits.labels import BEFORE_TAX, DEBATABLE, NORMAL, ONE_OFF, OPERATING, FilingLabels, OneOffLabel
from evals.audits.matches import FilingMatches, Held, Match, match_of, same, signed_sum

RIGHT, DUPLICATE, WRONG, MIXED, UNDECIDED, NO_LABEL = (
    "right", "duplicate", "normal cost", "partly normal cost", "debatable", "no label")
OUTCOMES = (RIGHT, DUPLICATE, WRONG, MIXED, UNDECIDED, NO_LABEL)
AMOUNT_TOLERANCE = 0.01
FOUND_SHARE = 0.5
PLACE_UNKNOWN = "place unknown"
FEW = 20  # with fewer one-offs than this, a single one moves recall by more than five points


@dataclass(frozen=True)
class Result:
    """One item the Auditor took out and what the key says about it."""

    item: NormalizationAdjustment
    match: Match
    outcome: str
    errors: Tuple[str, ...]  # wrong amount, direction or place, or an unknown place; only for a right item
    tax_error: Optional[str]  # an amount before tax taken from net income as if it were after tax


@dataclass(frozen=True)
class YearMargin:
    """The normal operating margin of one year, in % of revenue."""

    fiscal_year: int
    reported: Optional[float]  # by the Auditor
    auditor: Optional[float]
    key_reported: float
    key: float  # without the one-offs
    key_wide: float  # also without the unusual part of the debatable items

    @property
    def gap(self) -> Optional[float]:
        return None if self.auditor is None else self.auditor - self.key


@dataclass(frozen=True)
class OneOffScore:
    filing: FilingLabels
    results: Tuple[Result, ...]
    found: Tuple[OneOffLabel, ...]
    missed: Tuple[OneOffLabel, ...]
    margins: Tuple[YearMargin, ...]

    def count(self, outcome: str) -> int:
        return sum(result.outcome == outcome for result in self.results)


def reported_items(audit: FinancialAuditOutput) -> List[NormalizationAdjustment]:
    return [item for year in audit.earnings_quality for item in year.adjustments]


def counted_labels(filing: FilingLabels) -> List[OneOffLabel]:
    """The one-offs recall asks for: not small, and each event once."""
    large = [label for label in filing.one_offs if label.verdict == ONE_OFF and not label.small]
    return [label for label in large if not any(part in large for part in filing.parts(label))]


def grade(filing: FilingLabels, audit: FinancialAuditOutput, matches: FilingMatches) -> OneOffScore:
    """Needs a match for every item."""
    taken: Dict[Tuple[int, str], float] = {}  # label -> how much of it was taken out so far
    results: List[Result] = []
    for item in reported_items(audit):
        match = match_of(item, filing, matches)
        outcome = _outcome(match, filing, taken)
        add_held(match, filing, taken)
        right = outcome == RIGHT
        results.append(Result(item, match, outcome, tuple(_errors(item, match, filing)) if right else (),
                              _tax_error(item, match, filing) if right else None))
    counted = counted_labels(filing)
    found = tuple(label for label in counted if share_taken(label, filing, taken) >= FOUND_SHARE)
    return OneOffScore(filing, tuple(results), found, tuple(label for label in counted if label not in found),
                       tuple(year_margins(filing, audit)))


def add_held(match: Match, filing: FilingLabels, taken: Dict[Tuple[int, str], float]) -> None:
    for held in match.holds:
        label = filing.one_off(match.fiscal_year, held.label)
        taken[label.key] = taken.get(label.key, 0.0) + _amount(held, label)


def _amount(held: Held, label: OneOffLabel) -> float:
    return label.amount if held.amount is None else held.amount


def share_taken(label: OneOffLabel, filing: FilingLabels, taken: Dict[Tuple[int, str], float]) -> float:
    """How much of the event was taken out: by itself, inside a larger one, or in its parts."""
    itself = [taken.get(one.key, 0.0) / one.amount for one in (label, *filing.wholes(label))]
    parts = sum(taken.get(part.key, 0.0) * (1 if part.signed > 0 else -1) for part in filing.parts(label))
    return min(1.0, max(*itself, parts / label.signed))


def holds_of(match: Match, filing: FilingLabels) -> List[OneOffLabel]:
    return [filing.one_off(match.fiscal_year, held.label) for held in match.holds]


def _outcome(match: Match, filing: FilingLabels, taken: Dict[Tuple[int, str], float]) -> str:
    if not match.holds:
        return NO_LABEL
    verdicts = {label.verdict for label in holds_of(match, filing)}
    if verdicts == {NORMAL}:
        return WRONG
    if NORMAL in verdicts:
        return MIXED
    if any(_counted_twice(held, filing.one_off(match.fiscal_year, held.label), filing, taken) for held in match.holds):
        return DUPLICATE
    return UNDECIDED if DEBATABLE in verdicts else RIGHT


def _counted_twice(held: Held, label: OneOffLabel, filing: FilingLabels, taken: Dict[Tuple[int, str], float]) -> bool:
    if any(other.key in taken for other in (*filing.wholes(label), *filing.parts(label))):
        return True
    return taken.get(label.key, 0.0) + _amount(held, label) > label.amount * (1 + AMOUNT_TOLERANCE)


def _errors(item: NormalizationAdjustment, match: Match, filing: FilingLabels) -> List[str]:
    key = signed_sum(match.holds, match.fiscal_year, filing)
    found = []
    if not same(item.amount, abs(key), AMOUNT_TOLERANCE):
        found.append(f"wrong amount: {item.amount:,.0f}, the key has {abs(key):,.0f}")
    if key and (item.signed_effect > 0) != (key > 0):
        found.append(f"wrong direction: it {'raised' if key > 0 else 'lowered'} earnings")
    places = list(dict.fromkeys(label.place for label in holds_of(match, filing)))
    if item.affects == "place_unknown":
        found.append(f"{PLACE_UNKNOWN}: the Auditor could not confirm it, it sits in {' and '.join(places)}")
    elif {place == OPERATING for place in places} != {item.affects == "operating_income"}:
        found.append(f"wrong place: taken out of {item.affects.replace('_', ' ')}, it sits in {' and '.join(places)}")
    return found


def _tax_error(item: NormalizationAdjustment, match: Match, filing: FilingLabels) -> Optional[str]:
    before = any(label.basis == BEFORE_TAX for label in holds_of(match, filing))
    if not before or item.affects != "net_income":
        return None
    return "its amount is before tax and was taken from net income as if after tax"


# ----------------------------------------------------------------------
# The normal operating margin
# ----------------------------------------------------------------------
def year_margins(filing: FilingLabels, audit: FinancialAuditOutput) -> List[YearMargin]:
    history = {year.fiscal_year: year for year in audit.multi_year_history}
    found = []
    for quality in audit.earnings_quality:
        base, reported = filing.year(quality.fiscal_year), history.get(quality.fiscal_year)
        if base is not None:
            found.append(YearMargin(
                quality.fiscal_year, reported.operating_margin_pct if reported else None, quality.normalized_operating_margin_pct,
                100 * base.operating_income / base.revenue, _margin(filing, quality.fiscal_year, (ONE_OFF,)),
                _margin(filing, quality.fiscal_year, (ONE_OFF, DEBATABLE))))
    return found


def _margin(filing: FilingLabels, fiscal_year: int, verdicts: Sequence[str]) -> float:
    """The key's operating income less these items, each event once, over revenue."""
    base = filing.year(fiscal_year)
    taken = [label for label in filing.one_offs
             if label.fiscal_year == fiscal_year and label.place == OPERATING and label.verdict in verdicts]
    effect = 0.0
    for label in taken:
        if not any(whole in taken for whole in filing.wholes(label)):
            size = label.unusual_amount if label.verdict == DEBATABLE and label.unusual_amount else label.amount
            effect += size if label.signed > 0 else -size
    return 100 * (base.operating_income - effect) / base.revenue


# ----------------------------------------------------------------------
# Words
# ----------------------------------------------------------------------
def describe_scores(scores: Sequence[OneOffScore]) -> List[str]:
    """Recall and precision of these filings together, each with the counts behind it."""
    found, missed = (sum(len(getattr(score, part)) for score in scores) for part in ("found", "missed"))
    counts = {outcome: sum(score.count(outcome) for score in scores) for outcome in OUTCOMES}
    everything = sum(counts.values())
    decided = everything - counts[UNDECIDED] - counts[NO_LABEL]
    right = [result for score in scores for result in score.results if result.outcome == RIGHT]
    wrong = sum(any(not error.startswith(PLACE_UNKNOWN) for error in result.errors) for result in right)
    unknown = sum(any(error.startswith(PLACE_UNKNOWN) for error in result.errors) for result in right)
    return [
        f"  recall: {share(found, found + missed, 'one-offs that are not small were taken out')}",
        f"  precision, all items: {share(counts[RIGHT], everything, 'items taken out are one-offs')}",
        f"  precision, without debatable and unlabelled items: {share(counts[RIGHT], decided, 'items taken out are one-offs')}",
        f"  items taken out: {', '.join(f'{count} {outcome}' for outcome, count in counts.items())}",
        f"  right items with a wrong amount, direction or place: {share(wrong, len(right), 'right items')}",
        f"  right items whose place the Auditor left unknown: {share(unknown, len(right), 'right items')}",
    ]


def describe_margins(score: OneOffScore) -> List[str]:
    lines = ["  normal operating margin, % of revenue (the gap of the latest year goes into the forecast's starting margin):"]
    for year in score.margins:
        auditor = "unknown" if year.auditor is None else f"{year.auditor:.1f}"
        gap = "" if year.gap is None else f", gap {round(year.gap, 1) + 0.0:+.1f} points"
        lines.append(f"    FY{year.fiscal_year}: reported {year.key_reported:.1f}, key {year.key:.1f}, Auditor {auditor}{gap}"
                     f" (key without debatable items too: {year.key_wide:.1f})")
        if year.reported is not None and abs(year.reported - year.key_reported) >= 0.1:
            lines.append(f"      the Auditor starts from another reported margin, {year.reported:.1f}")
    return lines


def too_few(scores: Sequence[OneOffScore]) -> Optional[str]:
    counted = sum(len(score.found) + len(score.missed) for score in scores)
    return (f"  a trial, not a reliable score: {len(scores)} filing(s) with {counted} one-offs, and a score needs at least {FEW}"
            if counted < FEW else None)


def share(part: int, whole: int, what: str) -> str:
    return f"{part} of {whole} {what} ({part / whole:.0%})" if whole else f"0 of 0 {what}"
