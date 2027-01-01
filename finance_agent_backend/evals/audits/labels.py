"""The answer key, kept in git: which items of a 10-K are one-offs, and which warnings its numbers deserve.

Labels are drafted from the filing alone by a reader who has not seen the Financial Auditor's results, then decided by the
user. The rules for one-offs cover every year of the income statement:
- "one-off": a separate event that is not part of running the business and is not expected to come back.
- "normal cost": it comes back. A similar cost in every year shown is normal, whatever the company calls it.
- "debatable": careful readers could decide either way, mostly because one year is far larger than the others.
- One label per event and year. `part_of` names the larger label that already holds this amount.
- `place` follows where the filing prints the item, held against the operating income in `base`. An item printed outside it
  cannot be removed from it.
- "small" is under 5% of the year's operating income, for a tax item of its net income.
The rules for flags cover the latest year and ask three questions. "Explained" means that the numbers look unusual and the
filing gives an ordinary reason; it deserves no warning, like "nothing unusual".
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.agents.specialized.business_strategist import FilingChunk
from evals import filing_quotes
from evals.filing_quotes import LabelQuote

LABELS = Path(__file__).resolve().parent / "labels.json"
ONE_OFF, NORMAL, DEBATABLE = "one-off", "normal cost", "debatable"
VERDICTS = (ONE_OFF, NORMAL, DEBATABLE)
RAISED, LOWERED = "raised", "lowered"
OPERATING, BELOW_OPERATING, TAX = "operating income", "below operating income", "tax"
PLACES = (OPERATING, BELOW_OPERATING, TAX)
BEFORE_TAX, AFTER_TAX = "before tax", "after tax"
SMALL_SHARE = 0.05

RECEIVABLES, INVENTORY, CASH = "receivables", "inventory", "cash"
QUESTIONS = (RECEIVABLES, INVENTORY, CASH)
WARNING, EXPLAINED, NOTHING_UNUSUAL = "real warning", "explained", "nothing unusual"
FLAG_VERDICTS = (WARNING, EXPLAINED, NOTHING_UNUSUAL, DEBATABLE)
LINES = ("present", "none", "too small")


@dataclass(frozen=True)
class YearBase:
    """What the filing prints for one year, $ millions."""

    fiscal_year: int
    revenue: float
    operating_income: float
    operating_income_derived: Optional[str]  # the calculation, for a filing that prints no such line
    pretax_income: float
    income_tax: float
    net_income: float
    quotes: Tuple[LabelQuote, ...]


@dataclass(frozen=True)
class OneOffLabel:
    name: str
    fiscal_year: int
    verdict: str
    amount: float  # $ millions, always positive
    effect: str  # what it did to reported earnings
    place: str
    basis: str
    small: bool
    covers: str
    quotes: Tuple[LabelQuote, ...]
    reason: str
    user_checked: bool
    amount_calculation: Optional[str] = None
    part_of: Optional[str] = None
    unusual_amount: Optional[float] = None
    debatable_why: Optional[str] = None

    @property
    def key(self) -> Tuple[int, str]:
        return self.fiscal_year, self.name

    @property
    def signed(self) -> float:
        """What it added to reported earnings; normal earnings are the reported ones less this."""
        return self.amount if self.effect == RAISED else -self.amount


@dataclass(frozen=True)
class FlagLabel:
    question: str
    verdict: str
    line: str
    figures: Dict[str, Any]
    quotes: Tuple[LabelQuote, ...]
    reason: str
    user_checked: bool
    debatable_why: Optional[str] = None


@dataclass(frozen=True)
class FilingLabels:
    ticker: str
    fiscal_year: int
    base: Tuple[YearBase, ...]
    one_offs: Tuple[OneOffLabel, ...]  # empty: the one-offs of this filing are not labelled
    flags: Tuple[FlagLabel, ...]
    notes: Optional[str] = None

    @property
    def name(self) -> str:
        return f"{self.ticker} FY{self.fiscal_year}"

    def one_off(self, fiscal_year: int, name: str) -> Optional[OneOffLabel]:
        return next((label for label in self.one_offs if label.key == (fiscal_year, name)), None)

    def year(self, fiscal_year: int) -> Optional[YearBase]:
        return next((base for base in self.base if base.fiscal_year == fiscal_year), None)

    def wholes(self, label: OneOffLabel) -> List[OneOffLabel]:
        """The larger labels that hold this one, nearest first."""
        found: List[OneOffLabel] = []
        while label.part_of is not None:
            label = self.one_off(label.fiscal_year, label.part_of)
            if label is None or label in found:
                break
            found.append(label)
        return found

    def parts(self, label: OneOffLabel) -> List[OneOffLabel]:
        """Every smaller label inside this one, at any depth."""
        return [other for other in self.one_offs if label in self.wholes(other)]


def load_labels(path: Path = LABELS) -> List[FilingLabels]:
    filings = [_read(raw) for raw in json.loads(path.read_text(encoding="utf-8"))]
    tickers = [filing.ticker for filing in filings]
    if len(set(tickers)) != len(tickers):
        raise ValueError(f"{path.name}: a company is labelled twice")
    return filings


def _read(raw: Dict[str, Any]) -> FilingLabels:
    def made(kind: Any, entries: Sequence[Dict[str, Any]]) -> Tuple[Any, ...]:
        return tuple(kind(**{**entry, "quotes": tuple(LabelQuote(**quote) for quote in entry["quotes"])}) for entry in entries)
    filing = FilingLabels(raw["ticker"], raw["fiscal_year"], made(YearBase, raw["base"]), made(OneOffLabel, raw["one_offs"]),
                          made(FlagLabel, raw["flags"]), raw.get("notes"))
    problems = _problems(filing)
    if problems:
        raise ValueError(f"{filing.name}: {'; '.join(problems)}")
    return filing


def _problems(filing: FilingLabels) -> List[str]:
    found = []
    keys = [label.key for label in filing.one_offs]
    if len(set(keys)) != len(keys):
        found.append("two one-off labels have one name and year")
    if sorted(flag.question for flag in filing.flags) != sorted(QUESTIONS):
        found.append(f"the flags answer {', '.join(QUESTIONS)}, each once")
    for label in filing.one_offs:
        found += [f"FY{label.fiscal_year} {label.name}: {problem}" for problem in _one_off_problems(label, filing)]
    for flag in filing.flags:
        found += [f"{flag.question}: {problem}" for problem in _flag_problems(flag)]
    return found


def _one_off_problems(label: OneOffLabel, filing: FilingLabels) -> List[str]:
    found = _shared_problems(label)
    base = filing.year(label.fiscal_year)
    if label.verdict not in VERDICTS or label.place not in PLACES or label.effect not in (RAISED, LOWERED) \
            or label.basis not in (BEFORE_TAX, AFTER_TAX):
        found.append("unknown verdict, place, effect or basis")
    if not label.amount > 0:
        found.append("the amount is positive; `effect` holds the direction")
    if not (label.name.strip() and label.covers.strip()):
        found.append("needs a name and what it covers")
    if label.part_of is not None:
        whole = filing.one_off(label.fiscal_year, label.part_of)
        if whole is None or label in [whole, *filing.wholes(whole)]:
            found.append("part_of names another label of the same year")
    if label.unusual_amount is not None and not _one_offs_inside(label, filing) <= label.unusual_amount <= label.amount:
        found.append("the unusual amount is at most the amount, and at least the one-offs inside it")
    if base is None:
        found.append("its year has no base figures")
    elif label.small != (label.amount < SMALL_SHARE * abs(base.net_income if label.place == TAX else base.operating_income)):
        found.append(f"small means under {SMALL_SHARE:.0%} of the year's profit")
    return found


def _one_offs_inside(label: OneOffLabel, filing: FilingLabels) -> float:
    """How much of the label its firm one-offs are, each event once."""
    inside = [part for part in filing.parts(label) if part.verdict == ONE_OFF]
    net = sum(part.signed for part in inside if not any(whole in inside for whole in filing.wholes(part)))
    return net if label.signed > 0 else -net


def _flag_problems(flag: FlagLabel) -> List[str]:
    found = _shared_problems(flag)
    if flag.verdict not in FLAG_VERDICTS or flag.line not in LINES:
        found.append("unknown verdict or line")
    if flag.line != "present" and flag.verdict == WARNING:
        found.append("a line that is missing or too small deserves no warning")
    return found


def _shared_problems(label: Any) -> List[str]:
    found = []
    if not label.reason.strip() or not label.quotes or not all(quote.quote.strip() for quote in label.quotes):
        found.append("needs a reason and a quote")
    if (label.verdict == DEBATABLE) != bool(label.debatable_why):
        found.append("a debatable label, and no other, says why it is debatable")
    if not isinstance(label.user_checked, bool):
        found.append("user_checked is true or false")
    return found


def misplaced_quotes(filing: FilingLabels, chunks: Sequence[FilingChunk]) -> List[str]:
    named = [(f"{filing.name}, FY{base.fiscal_year} base figures", base.quotes) for base in filing.base]
    named += [(f"{filing.name}, FY{label.fiscal_year} {label.name}", label.quotes) for label in filing.one_offs]
    named += [(f"{filing.name}, {flag.question}", flag.quotes) for flag in filing.flags]
    return filing_quotes.misplaced_quotes(named, chunks)
