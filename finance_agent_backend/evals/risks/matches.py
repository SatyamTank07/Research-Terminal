"""Which label each risk belongs to, kept in git. Titles are free text, so a reader decides it by cause and harm, never by
shared words.

A match is tied to the risk's title and summary, word for word. When the model writes either one differently, the match no
longer applies and the scorer asks for a new one. Risks that the model proposed and the report does not hold are matched
too: they show whether a missed risk was proposed at all.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from evals.risks.labels import FilingLabels

MATCHES = Path(__file__).resolve().parent / "matches.json"
RiskText = Tuple[str, str]  # title, summary


@dataclass(frozen=True)
class Match:
    title: str
    summary: str
    label: Optional[str]  # the name of a label; None: no label fits
    reason: str
    user_checked: bool
    could_be: Tuple[Optional[str], ...] = ()  # the other answers of an unsure match: names of labels, or None

    @property
    def text(self) -> RiskText:
        return self.title, self.summary

    @property
    def unsure(self) -> bool:
        return bool(self.could_be)


Matches = Mapping[RiskText, Match]


def load_matches(filings: Sequence[FilingLabels], path: Path = MATCHES) -> Dict[str, Matches]:
    """The matches of each labelled filing, by its name; a filing without any has an empty entry."""
    read: Dict[str, Dict[RiskText, Match]] = {filing.name: {} for filing in filings}
    if not path.exists():
        return read
    keys = {filing.name: filing for filing in filings}
    for raw in json.loads(path.read_text(encoding="utf-8")):
        name = f"{raw['ticker']} FY{raw['fiscal_year']}"
        if name not in keys:
            raise ValueError(f"{path.name}: {name} has no labels")
        read[name] = _read(keys[name], raw["risks"])
    return read


def _read(filing: FilingLabels, risks: Sequence[Dict[str, Any]]) -> Dict[RiskText, Match]:
    found: Dict[RiskText, Match] = {}
    for raw in risks:
        match = Match(**{**raw, "could_be": tuple(raw.get("could_be", ()))})
        problem = _problem(match, filing)
        if match.text in found:
            problem = "matched twice"
        if problem:
            raise ValueError(f"{filing.name}, '{match.title}': {problem}")
        found[match.text] = match
    return found


def _problem(match: Match, filing: FilingLabels) -> Optional[str]:
    for name in (match.label, *match.could_be):
        if name is not None and filing.label(name) is None:
            return f"there is no label '{name}'"
    if match.label in match.could_be:
        return "could_be names another answer than the label"
    if not (match.title.strip() and match.summary.strip() and match.reason.strip()):
        return "needs a title, a summary and a reason"
    if not isinstance(match.user_checked, bool):
        return "user_checked is true or false"
    return None


def unmatched(risks: Sequence[RiskText], matches: Matches) -> List[RiskText]:
    return [risk for risk in risks if risk not in matches]
