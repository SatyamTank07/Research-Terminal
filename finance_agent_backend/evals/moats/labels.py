"""The answer key, kept in git: which moats a 10-K supports, for the company and for its reportable segments.

Labels are drafted from the filing alone by a reader who has not seen the Strategist's results, then decided by the user.
The rules:
- "supported" needs a quote that, read alone, states how the advantage works. Marketing, strategy statements, standard
  intellectual-property text and plain size do not count.
- A long contract, a purchase duty or a large commitment alone is not a switching cost: it shows that a customer cannot
  leave yet, not that leaving is painful once it can.
- A risk warning counts when it can only be true if the advantage exists today.
- "debatable" is for a label two careful readers could decide either way; it is never scored.
- The company is judged on all five types. A segment is judged on the types the filing says something about for it; any
  other type is one the reader found no proof for.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from app.agents.shared.quotes import match_quote
from app.agents.specialized.business_strategist import FilingChunk
from app.agents.specialized.business_strategist.modules.competition_and_moat import MOAT_TYPES

LABELS = Path(__file__).resolve().parent / "labels.json"
SUPPORTED, NOT_SUPPORTED, DEBATABLE = "supported", "not supported", "debatable"
VERDICTS = (SUPPORTED, NOT_SUPPORTED, DEBATABLE)
COMPANY = "company"
TYPES = tuple(moat for moat in MOAT_TYPES if moat != "None")


@dataclass(frozen=True)
class LabelQuote:
    chunk_id: str
    item: str
    quote: str
    decisive: bool = True  # False: it backs the label up, but would not be enough without the other quote


@dataclass(frozen=True)
class MoatLabel:
    scope: str  # COMPANY or the name of a reportable segment
    moat: str
    verdict: str
    quotes: Tuple[LabelQuote, ...]  # the proof; for "not supported" the closest text, which falls short
    reason: str
    user_checked: bool


@dataclass(frozen=True)
class FilingLabels:
    ticker: str
    fiscal_year: int
    segments: Tuple[str, ...]
    labels: Tuple[MoatLabel, ...]

    @property
    def name(self) -> str:
        return f"{self.ticker} FY{self.fiscal_year}"


def load_labels(path: Path = LABELS) -> List[FilingLabels]:
    filings = [_read(raw) for raw in json.loads(path.read_text(encoding="utf-8"))]
    names = [filing.ticker for filing in filings]
    if len(set(names)) != len(names):
        raise ValueError(f"{path.name}: a company is labelled twice")
    return filings


def _read(raw: Dict[str, Any]) -> FilingLabels:
    labels = tuple(MoatLabel(**{**label, "quotes": tuple(LabelQuote(**quote) for quote in label["quotes"])})
                   for label in raw["labels"])
    filing = FilingLabels(raw["ticker"], raw["fiscal_year"], tuple(raw["segments"]), labels)
    problems = _problems(filing)
    if problems:
        raise ValueError(f"{filing.name}: {'; '.join(problems)}")
    return filing


def _problems(filing: FilingLabels) -> List[str]:
    found = []
    keys = [(label.scope, label.moat) for label in filing.labels]
    if sorted(moat for scope, moat in keys if scope == COMPANY) != sorted(TYPES):
        found.append("the company needs one label for each of the five moat types")
    if len(set(keys)) != len(keys):
        found.append("a moat is labelled twice")
    for label in filing.labels:
        where = f"{label.scope}, {label.moat}"
        if label.scope != COMPANY and label.scope not in filing.segments:
            found.append(f"{where}: unknown segment")
        if label.moat not in TYPES:
            found.append(f"{where}: unknown moat type")
        if label.verdict not in VERDICTS:
            found.append(f"{where}: unknown verdict")
        if not label.quotes or not all(match_quote(quote.quote, quote.quote) for quote in label.quotes):
            found.append(f"{where}: needs a quote, each of at least four words")
        elif not any(quote.decisive for quote in label.quotes):
            found.append(f"{where}: needs a decisive quote")
        if not isinstance(label.user_checked, bool):
            found.append(f"{where}: user_checked is true or false")
    return found


def misplaced_quotes(filing: FilingLabels, chunks: Sequence[FilingChunk]) -> List[str]:
    """Labels whose quote is not word for word in its chunk and Item, which a re-ingested filing can cause."""
    held = {chunk.chunk_id: (chunk.item, " ".join(chunk.content.split())) for chunk in chunks}
    found = []
    for label in filing.labels:
        for quote in label.quotes:
            item, text = held.get(quote.chunk_id, (None, ""))
            if item != quote.item or " ".join(quote.quote.split()) not in text:
                found.append(f"{filing.name}, {label.scope}, {label.moat}: a quote is not in chunk {quote.chunk_id} of {quote.item}")
    return found
