"""Field roles (layer 2, position): a field is read from where a line sits in the statement tree, not from its name.

A `FieldRole` names the field, the statement it lives on and a finder that walks the tree and returns every
`Candidate` sitting at the role's position for a period: the top line, the line tax is subtracted from, a line inside a
cash-flow section. Standard us-gaap tag families only hint which lines to look at; a company-made tag is taken when it
sits exactly at the position. A finder never picks between two candidates: the resolver does, with the maths.

The helpers here are shared by every finder in `fields.py`.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from app.services.statement_tree import STATEMENT_KINDS, FilingTree, Line, Role, TreeFact

STANDARD_PREFIXES = ("us-gaap:", "dei:", "srt:")


class Source(Enum):
    TAG = "tag"  # one standard us-gaap fact at the position
    COMPANY_TAG = "company tag"  # one company-made fact at the position
    SUM = "sum"  # tagged parts added up (or a total less parts that do not belong)
    DERIVED = "derived"  # computed from other tagged lines (issued - treasury)
    TABLE = "table"  # read from the printed table (backup)


@dataclass(frozen=True)
class Candidate:
    """A value a role found for a field and period, with the facts behind it. `signs`: how each fact enters a
    calculated value (1 added, -1 subtracted), in the order of `facts`; empty when every fact is added. `reason` says how the value was read, in
    facts of the filing; `caution` is our own doubt about it, kept in the provenance and never shown to a reviewer, who
    would judge the doubt instead of the amount."""

    field: str
    value: float
    decimals: Optional[int]
    facts: Tuple[TreeFact, ...]
    source: Source
    reason: str = ""
    conflict: bool = False  # the line itself was tagged twice with different values
    signs: Tuple[float, ...] = ()
    caution: str = ""

    @property
    def provenance(self) -> str:
        return "; ".join(text for text in (self.reason, self.caution) if text)

    @property
    def concepts(self) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(f.concept for f in self.facts))

    @property
    def parts(self) -> Tuple[Tuple[float, TreeFact], ...]:
        """(sign, fact) of everything the value is calculated from. Empty when the parts do not add up to it: a value
        read from the printed table (no facts), or a zero whose fact only shows that the filing has none."""
        signs = self.signs or (1.0,) * len(self.facts)
        found = tuple(zip(signs, self.facts))
        return found if found and abs(sum(s * f.value for s, f in found) - self.value) < 0.5 else ()


Finder = Callable[[FilingTree, str], List[Candidate]]


class Unresolved(Exception):
    """Raised by a finder when the line is there but cannot be read whole (a combined line a note splits with no
    trade amount, debt printed only by segment): a gap with this reason, never "not reported"."""


@dataclass(frozen=True)
class FieldRole:
    """`statement`: income_statement | balance_sheet | cash_flow. `unit`: USD or shares. `absent_means_zero`: a
    balance most filers do not have (minority interests), read as 0 when the statement is complete and lacks it.
    `graded`: the answer key grades the field (the rest are maths-checked only). `optional`: filers may legitimately
    not print it (no operating income line, no inventories): absent from a present statement it is not reported, not a
    gap."""

    name: str
    statement: str
    finder: Finder
    unit: str = "USD"
    absent_means_zero: bool = False
    graded: bool = True
    optional: bool = False


def is_company(concept: str) -> bool:
    return not concept.startswith(STANDARD_PREFIXES)


def local(concept: str) -> str:
    return concept.split(":", 1)[-1]


def has_unit(fact: TreeFact, unit: str) -> bool:
    if "/" in fact.unit:
        return False
    if unit == "shares":
        return fact.unit.endswith("shares")
    return fact.unit.startswith("iso4217:")


def line_fact(line: Line, period: str, unit: str = "USD") -> Optional[TreeFact]:
    fact = line.values.get(period)
    return fact if fact is not None and has_unit(fact, unit) else None


def from_facts(name: str, facts: Sequence[TreeFact], value: float, source: Source, reason: str = "",
               conflict: bool = False, signs: Sequence[float] = (), caution: str = "") -> Candidate:
    decimals = [f.decimals for f in facts]
    precision = None if any(d is None for d in decimals) else min(decimals)
    return Candidate(name, value, precision, tuple(facts), source, reason, conflict, tuple(signs), caution)


def from_line(name: str, line: Line, period: str, unit: str = "USD", reason: str = "",
              source: Optional[Source] = None) -> Optional[Candidate]:
    fact = line_fact(line, period, unit)
    if fact is None:
        return None
    source = source or (Source.COMPANY_TAG if is_company(line.concept) else Source.TAG)
    return from_facts(name, [fact], fact.value, source, reason, conflict=period in line.conflicts)


def value_lines(role: Optional[Role], period: str, unit: str = "USD") -> List[Line]:
    """The role's lines with a value for the period, in reading order, each concept once."""
    if role is None:
        return []
    seen, out = set(), []
    for line in role.lines:
        if line.concept not in seen and line_fact(line, period, unit) is not None:
            seen.add(line.concept)
            out.append(line)
    return out


def in_family(line: Line, family: Iterable[str]) -> bool:
    return local(line.concept) in family


def has_words(concept: str, words: Iterable[str]) -> bool:
    name = local(concept).lower()
    return any(word.lower() in name for word in words)


def calc_children(role: Role, concept: str) -> Tuple[Tuple[float, str], ...]:
    line = role.line(concept)
    return line.calculation if line else ()


def outermost(role: Role, lines: List[Line]) -> List[Line]:
    """Lines that are not a calculation child of another line in the list (the total over its parts)."""
    concepts = {line.concept for line in lines}
    children = {child for line in lines for _, child in calc_children(role, line.concept) if child in concepts}
    return [line for line in lines if line.concept not in children]


def note_roles(tree: FilingTree) -> List[Role]:
    """Every role that is not a primary statement (or the balance sheet's parenthetical)."""
    statements = set(tree.statement_roles.values())
    if tree.parenthetical_role is not None:
        statements.add(tree.parenthetical_role.uri)
    return [role for uri, role in tree.roles.items() if uri not in statements]


def distinct(found: Iterable[Optional[Candidate]]) -> List[Candidate]:
    """Candidates without the ones repeating an earlier value from the same concept."""
    out, seen = [], set()
    for candidate in found:
        if candidate is None:
            continue
        key = (candidate.concepts, round(candidate.value))
        if key not in seen:
            seen.add(key)
            out.append(candidate)
    return out


def find(tree: FilingTree, field_or_role, period: str) -> Tuple[List[Candidate], Optional[str]]:
    """(every candidate the field's role finds for the period, the reason the line could not be read or None)."""
    from app.agents.specialized.financial_auditor.context.tagged.fields import FIELD_ROLES

    role = FIELD_ROLES[field_or_role] if isinstance(field_or_role, str) else field_or_role
    try:
        return role.finder(tree, period), None
    except Unresolved as unresolved:
        return [], str(unresolved)


def candidates(tree: FilingTree, field_or_role, period: str) -> List[Candidate]:
    """Every candidate the field's role finds for the period."""
    return find(tree, field_or_role, period)[0]


__all__ = [
    "STATEMENT_KINDS", "Candidate", "FieldRole", "Finder", "Source", "Unresolved", "calc_children", "candidates",
    "distinct", "find",
    "from_facts", "from_line", "has_unit", "has_words", "in_family", "is_company", "line_fact", "local", "note_roles",
    "outermost", "value_lines",
]
