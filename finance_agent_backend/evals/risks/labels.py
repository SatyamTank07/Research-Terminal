"""The answer key, kept in git: which risks a careful analyst would put in a short risk section on a 10-K.

Labels are drafted from the filing alone by a reader who has not seen the Risk Analyst's results, then decided by the user.
The rules:
- "top": the 5 to 8 risks that matter most, in order. Each is specific to this company, and large or already happening:
  about 5% of revenue, about 3 points of operating margin, or lasting damage to the business. "Could" alone is not enough.
- "acceptable": specific to this company and worth listing, but not top.
- "not worth listing": generic text that almost any company could print; only the few most likely to be picked by mistake.
- One label per underlying risk: the same cause and the same harm. `covers` and `does_not_cover` draw its borders.
- "debatable" marks a label that careful readers could place in "top" or in "acceptable".
- Every risk is disclosed in Item 1A or in the pending legal matters; Items 1, 7 and 8 only show how big it is.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.agents.shared.quotes import match_quote
from app.agents.specialized.business_strategist import FilingChunk
from evals import filing_quotes
from evals.filing_quotes import LabelQuote

SIZE_ONLY = ("Item 1", "Item 7")  # these show how big a risk is; the disclosure itself stands in Item 1A or a legal note
LABELS = Path(__file__).resolve().parent / "labels.json"
TOP, ACCEPTABLE, NOT_WORTH_LISTING = "top", "acceptable", "not worth listing"
GROUPS = (TOP, ACCEPTABLE, NOT_WORTH_LISTING)
TOP_RANGE = range(5, 9)


@dataclass(frozen=True)
class RiskLabel:
    name: str
    group: str
    covers: str
    does_not_cover: str
    quotes: Tuple[LabelQuote, ...]  # only the decisive ones state the risk; the others show its size
    reason: str
    user_checked: bool
    rank: Optional[int] = None  # 1 is the most important; top labels only
    debatable: bool = False
    debatable_why: Optional[str] = None
    size: Optional[str] = None  # as the filing states it


@dataclass(frozen=True)
class FilingLabels:
    ticker: str
    fiscal_year: int
    labels: Tuple[RiskLabel, ...]

    @property
    def name(self) -> str:
        return f"{self.ticker} FY{self.fiscal_year}"

    def label(self, name: str) -> Optional[RiskLabel]:
        return next((label for label in self.labels if label.name == name), None)


def load_labels(path: Path = LABELS) -> List[FilingLabels]:
    filings = [_read(raw) for raw in json.loads(path.read_text(encoding="utf-8"))]
    tickers = [filing.ticker for filing in filings]
    if len(set(tickers)) != len(tickers):
        raise ValueError(f"{path.name}: a company is labelled twice")
    return filings


def _read(raw: Dict[str, Any]) -> FilingLabels:
    labels = tuple(RiskLabel(**{**label, "quotes": tuple(LabelQuote(**quote) for quote in label["quotes"])})
                   for label in raw["labels"])
    filing = FilingLabels(raw["ticker"], raw["fiscal_year"], labels)
    problems = _problems(filing)
    if problems:
        raise ValueError(f"{filing.name}: {'; '.join(problems)}")
    return filing


def _problems(filing: FilingLabels) -> List[str]:
    found = []
    names = [label.name for label in filing.labels]
    if len(set(names)) != len(names):
        found.append("two labels have one name")
    ranks = [label.rank for label in filing.labels if label.group == TOP]
    if len(ranks) not in TOP_RANGE:
        found.append(f"{len(ranks)} top labels, not {TOP_RANGE[0]} to {TOP_RANGE[-1]}")
    if ranks != list(range(1, len(ranks) + 1)):
        found.append("the top labels are not ranked 1, 2, 3 ... in this order")
    for label in filing.labels:
        if label.group not in GROUPS:
            found.append(f"{label.name}: unknown group")
        if label.group != TOP and label.rank is not None:
            found.append(f"{label.name}: only a top label has a rank")
        if label.debatable and (label.group not in (TOP, ACCEPTABLE) or not label.debatable_why):
            found.append(f"{label.name}: debatable is between top and acceptable, and says why")
        if not (label.name.strip() and label.covers.strip() and label.does_not_cover.strip() and label.reason.strip()):
            found.append(f"{label.name}: needs a name, its borders and a reason")
        if not label.quotes or not all(match_quote(quote.quote, quote.quote) for quote in label.quotes):
            found.append(f"{label.name}: needs a quote, each of at least four words")
        elif not any(quote.decisive for quote in label.quotes):
            found.append(f"{label.name}: needs a decisive quote")
        if any(quote.decisive and quote.item in SIZE_ONLY for quote in label.quotes):
            found.append(f"{label.name}: a quote from {' or '.join(SIZE_ONLY)} shows a size and is not decisive")
        if not isinstance(label.user_checked, bool) or not isinstance(label.debatable, bool):
            found.append(f"{label.name}: user_checked and debatable are true or false")
    return found


def misplaced_quotes(filing: FilingLabels, chunks: Sequence[FilingChunk]) -> List[str]:
    return filing_quotes.misplaced_quotes([(f"{filing.name}, {label.name}", label.quotes) for label in filing.labels], chunks)
