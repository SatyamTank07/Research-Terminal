"""Compares the moats a report holds with the answer key, and adds the results up.

Precision: of the reported moats the key judges, how many are right. Recall: of the moats the key supports, how many are
reported. Most labels say "not supported", so a Strategist that reports nothing would look good on a plain share of right
answers; the moats it rightly left alone are therefore counted apart. Company and segment moats are never added together.

"Right" means that the key supports this moat. Whether the quote the report shows for it is good proof is not scored here
but graded in `evals.grounding`.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from app.agents.specialized.business_strategist import BusinessMoatOutput
from app.agents.specialized.business_strategist.modules.competition_and_moat.verify import coerce_moat
from app.agents.specialized.business_strategist.modules.revenue_mix import (
    SegmentExtraction,
    match_name,
    name_key,
    top_level_line_names,
)
from evals.moats.labels import COMPANY, DEBATABLE, SUPPORTED, TYPES, FilingLabels, MoatLabel

RIGHT, WRONG, MISSED, LEFT_ALONE = "right", "wrong", "missed", "rightly left alone"
NOT_SCORED, NOT_JUDGED = "debatable, not scored", "not judged"
NOT_ASKED = "never asked about"  # left alone, but only because our code did not find the segment in the filing
FEW = 20  # with fewer supported moats than this, a single one moves recall by more than five points
Moat = Tuple[str, str]  # scope, moat type


@dataclass(frozen=True)
class Claim:
    """A moat with the quotes given for it, as the model proposed it or as the report kept it."""

    scope: str
    moat: str
    quotes: Tuple[str, ...]


@dataclass(frozen=True)
class Result:
    filing: str
    scope: str
    moat: str
    outcome: str
    label: Optional[MoatLabel] = None  # None: the reader found no proof for it, or the key has no such segment
    claim: Optional[Claim] = None


def _scope(name: str, filing: FilingLabels) -> str:
    """The key's own name for a segment, whatever its case, punctuation or suffix. Any other name stays as it is and is not
    judged: a product line whose name contains a segment's is not that segment."""
    return {name_key(segment): segment for segment in filing.segments}.get(name_key(name), name)


def reported_moats(moat: BusinessMoatOutput, filing: FilingLabels) -> List[Claim]:
    """The moats a reader of the report sees."""
    def quotes(claims: Sequence[str], subject: Optional[str]) -> Tuple[str, ...]:
        return tuple(e.quote for e in moat.evidence if e.claim in claims and (subject is None or e.subject == subject))

    found = []
    if moat.economic_moat_type != "None":
        found.append(Claim(COMPANY, moat.economic_moat_type, quotes(["primary_moat"], None)))
    found += [Claim(COMPANY, kind, quotes(["secondary_moat"], kind)) for kind in moat.secondary_moat_types]
    found += [Claim(_scope(s.segment_name, filing), s.moat_type, quotes(["segment_moat"], s.segment_name))
              for s in moat.segment_specific_moats if s.moat_type != "None"]
    return found


def proposed_moats(reply: Mapping[str, Any], filing: FilingLabels, moat: BusinessMoatOutput) -> List[Claim]:
    """The moats in the model's raw reply, before any check. Segments are matched as the Strategist matches them, to the
    names it took from this filing. A moat named in words that are no moat type keeps those words as its type."""
    names = moat.reportable_segments or top_level_line_names(SegmentExtraction(revenue_lines=moat.revenue_lines))
    targets = {name_key(name): name for name in names}
    found = []
    for field in ("primary_moat", "secondary_moats", "segment_moats"):
        entries = reply.get(field)
        for entry in entries if isinstance(entries, list) else [entries]:
            entry = {"type": entry} if isinstance(entry, str) else entry
            named = entry.get("type") if isinstance(entry, dict) else None
            kind = coerce_moat(named) or (named.strip() if isinstance(named, str) else "")
            if kind in ("", "None"):
                continue
            scope = COMPANY
            if field == "segment_moats":
                segment = str(entry.get("segment_name") or "unnamed segment")
                scope = _scope(match_name(segment, targets) or segment, filing)
            evidence = entry.get("evidence")
            evidence = evidence if isinstance(evidence, list) else [evidence]
            found.append(Claim(scope, kind, tuple(str(e["quote"]) for e in evidence if isinstance(e, dict) and e.get("quote"))))
    return found


def judge(claim: Claim, filing: FilingLabels) -> Result:
    """What the key says about a claimed moat. A type it does not list for a segment it knows is wrong: the reader looked
    and found no proof."""
    label = next((l for l in filing.labels if (l.scope, l.moat) == (claim.scope, claim.moat)), None)
    if label is None:
        outcome = WRONG if claim.scope in filing.segments and claim.moat in TYPES else NOT_JUDGED
    else:
        outcome = {SUPPORTED: RIGHT, DEBATABLE: NOT_SCORED}.get(label.verdict, WRONG)
    return Result(filing.name, claim.scope, claim.moat, outcome, label, claim)


def asked_about(scope: str, filing: FilingLabels, moat: BusinessMoatOutput) -> bool:
    """Whether the Strategist's prompt named this scope: a segment its code did not find is never put to the model."""
    return scope == COMPANY or scope in {_scope(name, filing) for name in moat.reportable_segments}


def grade(filing: FilingLabels, moat: BusinessMoatOutput) -> List[Result]:
    """One result for each moat the report holds, and for each labelled moat it does not."""
    first: Dict[Moat, Claim] = {}
    for claim in reported_moats(moat, filing):
        first.setdefault((claim.scope, claim.moat), claim)
    unclaimed = {SUPPORTED: MISSED, DEBATABLE: NOT_SCORED}
    return [judge(claim, filing) for claim in first.values()] + [
        Result(filing.name, label.scope, label.moat, unclaimed.get(
            label.verdict, LEFT_ALONE if asked_about(label.scope, filing, moat) else NOT_ASKED), label)
        for label in filing.labels if (label.scope, label.moat) not in first]


@dataclass(frozen=True)
class Score:
    right: int
    wrong: int
    missed: int
    left_alone: int
    not_supported: int  # labels that say so, reported or not, where the model was asked

    def describe(self) -> List[str]:
        supported = self.right + self.missed
        few = [f"  too few labels to judge the Strategist by: a score needs at least {FEW} supported moats"]
        return [
            f"  precision: {_share(self.right, self.right + self.wrong, 'reported moats are right', 'no moat was reported')}",
            f"  recall: {_share(self.right, supported, 'supported moats were found', 'no label says supported')}",
            f"  rightly left alone: {_share(self.left_alone, self.not_supported, 'moats the filing does not support', 'no such label')}",
        ] + (few if supported < FEW else [])


def _share(part: int, whole: int, what: str, nothing: str) -> str:
    return f"{part} of {whole} {what} ({part / whole:.0%})" if whole else f"nothing to score, {nothing}"


def score(results: Sequence[Result]) -> Score:
    outcomes = [r.outcome for r in results]
    return Score(
        right=outcomes.count(RIGHT), wrong=outcomes.count(WRONG), missed=outcomes.count(MISSED),
        left_alone=outcomes.count(LEFT_ALONE),
        not_supported=sum(r.label is not None and r.outcome in (WRONG, LEFT_ALONE) for r in results))
