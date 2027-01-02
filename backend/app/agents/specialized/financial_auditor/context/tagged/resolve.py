"""The resolver: per field and period, the candidates the roles found, checked by the maths, become one value or a
visible gap with its reason (spec section 3).

1. No candidate: the backup, when given, is asked (layer 4); its value is used only when a maths check holds with it.
   Still none: a missing statement or a required line is a gap ("no tag"); an optional line is not reported (0 for a
   balance most filers do not have).
2. A line tagged twice with different values, or one the role cannot read whole, is ambiguous.
3. Candidates that agree within rounding are one value. Several different values: the maths chooses when exactly one
   makes its identities hold; otherwise ambiguous.
4. Every check that breaks (an identity, or one of the filing's calculation links) turns every field in it into a gap:
   a broken check cannot say which term is wrong, so none is used silently. A check with a backup value in it accuses
   the backup value only: the tagged values beside it are the evidence the backup is tested against.

Every result keeps the candidate chosen, the ones rejected and the checks that touch it: the signals part E scores.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES
from app.agents.specialized.financial_auditor.context.tagged.maths import (
    HELPER_CONCEPTS,
    Check,
    CheckResult,
    calculation_checks,
    helper_values,
    identity_checks,
    tolerance,
)
from app.agents.specialized.financial_auditor.context.tagged.roles import Candidate, FieldRole, find
from app.services.statement_tree import STATEMENT_KINDS, FilingTree

# Backups (layer 4): called only when a field's role finds no candidate; returns candidates to confirm with maths.
Backup = Callable[[FilingTree, FieldRole, str], List[Candidate]]


class Status(Enum):
    PICKED = "picked"
    NOT_REPORTED = "not reported"
    GAP_NO_TAG = "gap: no tag"
    GAP_MATHS_BROKE = "gap: maths broke"
    GAP_AMBIGUOUS = "gap: ambiguous"
    GAP_BACKUP_NOT_CONFIRMED = "gap: backup not confirmed"
    GAP_LOW_CONFIDENCE = "gap: low confidence"  # a flagged pick the decision step could not stand behind

    @property
    def is_gap(self) -> bool:
        return self.value.startswith("gap")


@dataclass(frozen=True)
class Review:
    """What layers 5-6 said about a pick: the confidence model's probability of it, why it was flagged (None when
    not), what the decision step did (kept | switched | gap | not run; None when not flagged), and whether the
    confidence call ran at all."""

    confidence: float
    flag: Optional[str]
    decision: Optional[str]
    ran: bool


@dataclass
class FieldResult:
    field: str
    period: str
    value: Optional[float]  # in the facts' unit ($ or shares), None for a gap
    status: Status
    reason: str = ""
    chosen: Optional[Candidate] = None
    rejected: Tuple[Candidate, ...] = ()
    checks: List[Check] = field(default_factory=list)
    review: Optional[Review] = None  # set by layers 5-6 only
    from_backup: bool = False  # the value tried was a backup guess (layer 4), not a value at the field's position

    @property
    def source(self) -> Optional[str]:
        return self.chosen.source.value if self.chosen else None


def _same(a: Candidate, b: Candidate) -> bool:
    return abs(a.value - b.value) <= tolerance([a.decimals, b.decimals]) + 1e-9


def _groups(found: Sequence[Candidate]) -> List[List[Candidate]]:
    groups: List[List[Candidate]] = []
    for candidate in found:
        for group in groups:
            if _same(group[0], candidate):
                group.append(candidate)
                break
        else:
            groups.append([candidate])
    return groups


def _numbers(chosen: Dict[str, Candidate], helpers) -> Dict[str, Tuple[Optional[float], Optional[int]]]:
    numbers = dict(helpers)
    numbers.update({name: (c.value, c.decimals) for name, c in chosen.items()})
    return numbers


def _touches(check: Check, name: str, candidate: Optional[Candidate]) -> bool:
    """The check has the field in it: by name, by the concept read, or through a helper total that is the same
    concept (the cash roll's operating total is the operating cash flow line)."""
    if name in check.names:
        return True
    if candidate is None:
        return False
    concepts = set(candidate.concepts)
    return any(term in concepts or concepts & set(HELPER_CONCEPTS.get(term, ())) for term in check.names)


def _accused(check: Check, name: str, chosen: Dict[str, Candidate], backed_up: set) -> bool:
    """A broken check accuses its backup values when it has any (a tagged value is never convicted by a backup one),
    else every field in it."""
    suspects = [other for other in backed_up if _touches(check, other, chosen.get(other))]
    return name in suspects if suspects else True


KIND_WORDS = {"income_statement": "income statement", "balance_sheet": "balance sheet", "cash_flow": "cash flow statement"}


def resolve_period(tree: FilingTree, period: str, backup: Optional[Backup] = None) -> Dict[str, FieldResult]:
    results: Dict[str, FieldResult] = {}
    chosen: Dict[str, Candidate] = {}
    pending: Dict[str, List[List[Candidate]]] = {}
    backed_up = set()

    for name, role in FIELD_ROLES.items():
        if tree.statement_role(role.statement) is None:
            results[name] = FieldResult(name, period, None, Status.GAP_NO_TAG,
                                        f"no {KIND_WORDS.get(role.statement, role.statement)} in the tree")
            continue
        found, unresolved = find(tree, role, period)
        if unresolved:
            results[name] = FieldResult(name, period, None, Status.GAP_AMBIGUOUS, unresolved)
            continue
        if not found and backup is not None:
            found = backup(tree, role, period)
            backed_up.add(name) if found else None
        if not found:
            if role.absent_means_zero:
                results[name] = FieldResult(name, period, 0.0, Status.NOT_REPORTED, "no line: none reported (0)")
            elif role.optional:
                results[name] = FieldResult(name, period, None, Status.NOT_REPORTED, "the statement prints no such line")
            else:
                results[name] = FieldResult(name, period, None, Status.GAP_NO_TAG, "no line at the role's position")
            continue
        if any(c.conflict for c in found):
            results[name] = FieldResult(name, period, None, Status.GAP_AMBIGUOUS,
                                        "the line is tagged twice with different values", rejected=tuple(found))
            continue
        groups = _groups(found)
        if len(groups) == 1:
            chosen[name] = groups[0][0]
            results[name] = FieldResult(name, period, groups[0][0].value, Status.PICKED, chosen=groups[0][0],
                                        rejected=tuple(groups[0][1:]))
        else:
            pending[name] = groups

    helpers = helper_values(tree, period)
    for name, groups in pending.items():
        fits = []
        for group in groups:
            trial = _numbers({**chosen, name: group[0]}, helpers)
            mine = [c for c in identity_checks(trial, period) if name in c.names]
            if any(c.result is CheckResult.HELD for c in mine) and not any(c.result is CheckResult.BROKEN for c in mine):
                fits.append(group)
        everyone = tuple(c for group in groups for c in group)
        if len(fits) == 1:
            pick = fits[0][0]
            chosen[name] = pick
            results[name] = FieldResult(name, period, pick.value, Status.PICKED,
                                        "the maths chose it among different candidates", pick,
                                        tuple(c for c in everyone if c is not pick))
        else:
            results[name] = FieldResult(name, period, None, Status.GAP_AMBIGUOUS,
                                        "different candidates and the maths cannot choose", rejected=everyone)

    checks = identity_checks(_numbers(chosen, helpers), period)
    for kind in STATEMENT_KINDS:
        role = tree.statement_role(kind)
        if role is not None:
            checks += calculation_checks(tree, role, period)

    broken = [c for c in checks if c.result is CheckResult.BROKEN]
    for name, result in results.items():
        result.from_backup = name in backed_up
        candidate = chosen.get(name)
        result.checks = [c for c in checks if _touches(c, name, candidate)]
        if result.status is not Status.PICKED:
            continue
        breaks = [c for c in broken if _touches(c, name, candidate) and _accused(c, name, chosen, backed_up)]
        if breaks:
            result.status, result.value = Status.GAP_MATHS_BROKE, None
            result.reason = "broken: " + ", ".join(c.name for c in breaks)
            continue
        if name in backed_up and not any(c.result is CheckResult.HELD for c in result.checks):
            result.status, result.value = Status.GAP_BACKUP_NOT_CONFIRMED, None
            result.reason = "a backup value no maths check confirms"
            continue
        held = [c.name for c in result.checks if c.result is CheckResult.HELD]
        note = f"held: {', '.join(held)}" if held else "unchecked: no maths check could test it"
        result.reason = f"{result.reason}; {note}" if result.reason else note
    return results


def resolve_filing(tree: FilingTree, periods: Iterable[str], backup: Optional[Backup] = None
                   ) -> Dict[Tuple[str, str], FieldResult]:
    """(field, period) -> result, for every field and every requested period."""
    out: Dict[Tuple[str, str], FieldResult] = {}
    for period in periods:
        for name, result in resolve_period(tree, period, backup).items():
            out[(name, period)] = result
    return out
