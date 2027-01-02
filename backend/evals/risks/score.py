"""Compares the risks a report holds with the answer key, and adds the results up.

Recall: of the top labels that are not debatable, how many the report has. Precision: of the reported risks, how many
belong to a label that deserves a place (top, acceptable or debatable). A second risk on the same label is a duplicate and
is not right. A risk that fits no label is not wrong by itself, because the reader may have left it out of the key: it is
named for the user to decide, and precision is shown with and without it.

Likelihood and impact ratings are not scored, and neither is whether a quote proves its risk (`evals.grounding` does that).
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Set, Tuple

from app.agents.specialized.risk_analyst import RiskAuditOutput, RiskItem
from evals.risks.labels import NOT_WORTH_LISTING, TOP, FilingLabels, RiskLabel
from evals.risks.matches import Match, Matches

RIGHT, DUPLICATE, GENERIC, NO_LABEL = "right", "duplicate", "generic", "no label"
MAIN_THREAT_RANKS = 3
FEW = 20  # with fewer top labels than this, a single one moves recall by more than five points


@dataclass(frozen=True)
class Result:
    """One reported risk and what the key says about it."""

    risk: RiskItem
    match: Match
    label: Optional[RiskLabel]
    outcome: str


@dataclass(frozen=True)
class FilingScore:
    filing: FilingLabels
    results: Tuple[Result, ...]
    found: Tuple[RiskLabel, ...]  # top labels, not debatable, that the report has
    missed: Tuple[RiskLabel, ...]
    debatable: Tuple[Tuple[RiskLabel, bool], ...]  # debatable labels, and whether the report has them; never in recall
    main_threat: Optional[Result]

    def count(self, outcome: str) -> int:
        return sum(result.outcome == outcome for result in self.results)

    @property
    def main_threat_is_right(self) -> Optional[bool]:
        """Whether the report's main threat is one of the first top labels; None when it names none or fits no label."""
        if self.main_threat is None or self.main_threat.label is None:
            return None
        rank = self.main_threat.label.rank
        return rank is not None and rank <= MAIN_THREAT_RANKS


def grade(filing: FilingLabels, risk_audit: RiskAuditOutput, matches: Matches) -> FilingScore:
    """Needs a match for every reported risk."""
    results: List[Result] = []
    seen: Set[str] = set()
    for risk in risk_audit.identified_risks:
        match = matches[(risk.risk_title, risk.risk_summary)]
        label = filing.label(match.label) if match.label is not None else None
        results.append(Result(risk, match, label, _outcome(label, seen)))
        if label is not None:
            seen.add(label.name)
    counted = [label for label in filing.labels if label.group == TOP and not label.debatable]
    return FilingScore(
        filing=filing, results=tuple(results),
        found=tuple(label for label in counted if label.name in seen),
        missed=tuple(label for label in counted if label.name not in seen),
        debatable=tuple((label, label.name in seen) for label in filing.labels if label.debatable),
        main_threat=next((r for r in results if r.risk.risk_id == risk_audit.primary_threat_risk_id), None))


def _outcome(label: Optional[RiskLabel], seen: Set[str]) -> str:
    if label is None:
        return NO_LABEL
    if label.group == NOT_WORTH_LISTING:
        return GENERIC
    return DUPLICATE if label.name in seen else RIGHT


def describe_scores(scores: Sequence[FilingScore]) -> List[str]:
    """Recall, precision and the main threat of these filings together, each with the counts behind it."""
    found, missed = (sum(len(getattr(s, part)) for s in scores) for part in ("found", "missed"))
    right, duplicate, generic, unlabelled = (sum(s.count(o) for s in scores) for o in (RIGHT, DUPLICATE, GENERIC, NO_LABEL))
    reported = right + duplicate + generic + unlabelled
    judged = [s.main_threat_is_right for s in scores if s.main_threat_is_right is not None]
    open_threats = f", {len(scores) - len(judged)} not judged" if len(judged) < len(scores) else ""
    return [
        f"  recall: {_share(found, found + missed, 'top risks are in the report')}",
        f"  precision, no label counted as wrong: {_share(right, reported, 'reported risks deserve their place')}",
        f"  precision, no label left out: {_share(right, reported - unlabelled, 'reported risks deserve their place')}",
        f"  reported risks: {right} right, {duplicate} duplicate, {generic} generic, {unlabelled} with no label",
        f"  main threat among the first {MAIN_THREAT_RANKS} top labels: {_share(sum(judged), len(judged), 'reports')}{open_threats}",
    ]


def too_few(scores: Sequence[FilingScore]) -> Optional[str]:
    top = sum(len(s.found) + len(s.missed) for s in scores)
    return (f"  a trial, not a reliable score: {len(scores)} filing(s) with {top} top labels, and a score needs at least {FEW}"
            if top < FEW else None)


def _share(part: int, whole: int, what: str) -> str:
    return f"{part} of {whole} {what} ({part / whole:.0%})" if whole else "nothing to score"
