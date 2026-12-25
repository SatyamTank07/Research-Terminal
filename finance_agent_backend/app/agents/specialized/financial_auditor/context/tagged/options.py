"""Choice options for a picked field (layer 5's input): what an analyst would check a number against.

For every (field, period) the resolver picked, the options are our pick, the candidates the resolver turned down, the
nearest printed rows above and below our line under the same parent in the statement, and "none of these". Options
with equal values (within the facts' rounding) are one option carrying every label. Gaps and "not reported" fields get
no options: there is nothing to check.

A calculated option is labelled with how it was read from the filing, never with our own doubt about it
(`Candidate.caution`).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES
from app.agents.specialized.financial_auditor.context.tagged.maths import tolerance
from app.agents.specialized.financial_auditor.context.tagged.resolve import FieldResult, Status
from app.agents.specialized.financial_auditor.context.tagged.roles import Candidate, Source, is_company
from app.services.statement_tree import FilingTree, Line, Role

NEIGHBOURS = 2  # printed rows above and below our line
NONE_LABEL = "none of these"
_LAST = 10 ** 9  # a candidate with no line in the statement sorts after the statement's rows


@dataclass(frozen=True)
class Option:
    id: str
    value: Optional[float]  # None for "none of these"
    labels: Tuple[str, ...]
    candidate: Optional[Candidate]
    is_ours: bool = False
    is_none: bool = False


@dataclass(frozen=True)
class FieldOptions:
    field: str
    period: str
    options: Tuple[Option, ...]
    ours_id: str


def option_id(index: int) -> str:
    letters = ""
    index += 1
    while index:
        index, rest = divmod(index - 1, 26)
        letters = chr(ord("a") + rest) + letters
    return letters


def _line_of(role: Role, candidate: Candidate) -> Optional[Line]:
    for fact in candidate.facts:
        line = role.line(fact.concept)
        if line is not None:
            return line
    return None


def _parent_children(role: Role, line: Line) -> List[Line]:
    for other in role.lines:
        if any(child is line for child in other.children):
            return other.children
    return role.roots


def _label(candidate: Candidate, line: Optional[Line]) -> str:
    if candidate.source in (Source.SUM, Source.DERIVED, Source.TABLE) and candidate.reason:
        return candidate.reason
    for fact in candidate.facts:
        if fact.row_label:
            return fact.row_label
    if line is not None:
        return line.label or line.local
    return candidate.concepts[0].split(":", 1)[-1] if candidate.concepts else candidate.reason


def _row_candidate(field: str, line: Line, period: str) -> Optional[Candidate]:
    fact = line.values.get(period)
    if fact is None or fact.value is None or line.conflict:
        return None
    source = Source.COMPANY_TAG if is_company(line.concept) else Source.TAG
    return Candidate(field, fact.value, fact.decimals, (fact,), source, reason="neighbouring row")


def _neighbours(role: Role, line: Line, field: str, period: str) -> List[Candidate]:
    siblings = _parent_children(role, line)
    at = next(i for i, sibling in enumerate(siblings) if sibling is line)
    found: List[Candidate] = []
    for direction in (-1, 1):
        taken, i = 0, at + direction
        while 0 <= i < len(siblings) and taken < NEIGHBOURS:
            candidate = _row_candidate(field, siblings[i], period)
            if candidate is not None:
                found.append(candidate)
                taken += 1
            i += direction
    return found


def _position(role: Role, candidate: Candidate) -> int:
    line = _line_of(role, candidate)
    return next((i for i, other in enumerate(role.lines) if other is line), _LAST) if line else _LAST


def _same(a: Candidate, b: Candidate) -> bool:
    return abs(a.value - b.value) <= tolerance([a.decimals, b.decimals]) + 1e-9


def _field_options(role: Role, result: FieldResult) -> FieldOptions:
    ours = result.chosen
    line = _line_of(role, ours)
    pool: List[Tuple[Candidate, bool]] = [(ours, True)] + [(c, False) for c in result.rejected]
    if line is not None:
        pool += [(c, False) for c in _neighbours(role, line, result.field, result.period)]
    pool.sort(key=lambda item: _position(role, item[0]))

    merged: List[List] = []  # [candidate, labels, is_ours]
    for candidate, is_ours in pool:
        label = _label(candidate, _line_of(role, candidate))
        group = next((g for g in merged if _same(g[0], candidate)), None)
        if group is None:
            merged.append([candidate, [label], is_ours])
            continue
        if label not in group[1]:
            group[1].append(label)
        if is_ours:
            group[0], group[2] = candidate, True

    options = [Option(option_id(i), c.value, tuple(labels), c, is_ours=mine)
               for i, (c, labels, mine) in enumerate(merged)]
    options.append(Option(option_id(len(options)), None, (NONE_LABEL,), None, is_none=True))
    ours_id = next(o.id for o in options if o.is_ours)
    return FieldOptions(result.field, result.period, tuple(options), ours_id)


def build_options(tree: FilingTree, results: Dict[Tuple[str, str], FieldResult]
                  ) -> Dict[Tuple[str, str], FieldOptions]:
    """(field, period) -> its options, for every picked result with a chosen candidate."""
    out: Dict[Tuple[str, str], FieldOptions] = {}
    for key, result in results.items():
        if result.status is not Status.PICKED or result.chosen is None:
            continue
        role = tree.statement_role(FIELD_ROLES[result.field].statement)
        if role is None:
            continue
        out[key] = _field_options(role, result)
    return out
