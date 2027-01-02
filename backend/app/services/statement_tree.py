"""One filing's tagged facts laid out by the filing's own presentation and calculation links.

A role of the presentation linkbase (a statement or a note) becomes an ordered tree of lines: each line is a concept
with its depth, its printed row label, its preferred label (a total, a negated label), its consolidated value per period
and its calculation children with their +1 / -1 weights. Which role is the income statement, the balance sheet or the
cash flow statement comes from ingestion's own statement pick: the role covering most of the concepts tagged in that
statement's table chunks. The tree makes no finance judgement; the field rules that read it do.

Values: a duration of about a year (350-380 days, so 52/53-week years count) is keyed by its end date, an instant by its
date; quarters and other durations are left out. A fact with dimensions (a segment, a share class) is never a line's
value, only a member of the line. The same concept and period tagged twice collapses into the most precise fact when
the values agree within the less precise one's rounding (a rounded copy in the text); otherwise the line is conflicted.

Footnotes: the marked notes printed right under a table ("(2) Included in ...") are kept by the table's chunk and mark.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

ANNUAL_DAYS = (350, 380)
STATEMENT_KINDS = ("income_statement", "balance_sheet", "cash_flow")
NEGATED = "negated"
# "(2) Included in interest expense": a footnote's mark and its text; a rule of underscores may come before the first.
FOOTNOTE = re.compile(r"^[(\[](\w{1,2})[)\]]\s*(\S.*)$")
FOOTNOTE_RULE = re.compile(r"^[\s_\\]*$")


@dataclass(frozen=True)
class TreeFact:
    """One tagged number: concept, period, dimensions, unit, value (scaled and signed) and where it is printed."""

    concept: str
    value: Optional[float]
    period_start: Optional[str]
    period_end: Optional[str]
    dimensions: Dict[str, str]
    unit: str
    decimals: Optional[int]  # None for INF (exact)
    hidden: bool
    text: str
    chunk_id: Optional[str]
    row_label: str
    fact_id: str

    @property
    def is_instant(self) -> bool:
        return self.period_start is None


@dataclass(frozen=True)
class TreeArc:
    """One linkbase arc (kind: presentation | calculation)."""

    kind: str
    role: str
    parent: str
    child: str
    order: Optional[float]
    weight: Optional[float]
    preferred_label: Optional[str]


@dataclass(frozen=True)
class StatementChunk:
    """A table chunk ingestion named a primary statement, with its markdown and its statement score."""

    chunk_id: str
    kind: str
    markdown: str
    score: float


@dataclass
class Line:
    """One concept at its place in a role."""

    concept: str
    depth: int
    order: Optional[float]
    preferred_label: Optional[str]
    label: str = ""
    children: List["Line"] = field(default_factory=list)
    calculation: Tuple[Tuple[float, str], ...] = ()
    values: Dict[str, TreeFact] = field(default_factory=dict)
    members: Dict[Tuple[str, str], Dict[str, TreeFact]] = field(default_factory=dict)
    conflicts: Dict[str, Tuple[TreeFact, ...]] = field(default_factory=dict)

    @property
    def local(self) -> str:
        return self.concept.split(":", 1)[-1]

    @property
    def conflict(self) -> bool:
        return bool(self.conflicts)

    @property
    def negated_label(self) -> bool:
        return NEGATED in (self.preferred_label or "").lower()


@dataclass
class Role:
    """A presentation role as lines in reading order (depth-first by arc order)."""

    uri: str
    lines: List[Line]
    roots: List[Line]
    has_calculation: bool

    @property
    def concepts(self) -> Set[str]:
        return {line.concept for line in self.lines}

    def line(self, concept: str) -> Optional[Line]:
        """The first line of the concept (prefix optional)."""
        for line in self.lines:
            if line.concept == concept or line.local == concept:
                return line
        return None


@dataclass
class FilingTree:
    period_end: str
    periods: Tuple[str, ...]  # annual period ends up to the filing's period end, newest first
    roles: Dict[str, Role]
    statement_roles: Dict[str, str]  # kind -> role uri
    parenthetical_role: Optional[Role]  # the balance sheet's parenthetical role (share counts, par value)
    statement_tables: Dict[str, List[StatementChunk]]  # kind -> its chunks, best statement score first
    facts_by_concept: Dict[str, List[TreeFact]]
    ticker: str = ""
    fiscal_year: int = 0
    footnotes: Dict[str, Dict[str, str]] = field(default_factory=dict)  # table chunk -> mark -> text
    # (amount, period end) -> the balance-sheet lines the filing says hold it, concept names without their prefix
    named_lines: Dict[Tuple[str, str], Tuple[str, ...]] = field(default_factory=dict)
    texts: Dict[str, str] = field(default_factory=dict)  # chunk id -> its text as stored
    prose: Tuple[str, ...] = ()  # the texts that are not tables, in reading order

    def statement_role(self, kind: str) -> Optional[Role]:
        uri = self.statement_roles.get(kind)
        return self.roles.get(uri) if uri else None


def read_footnotes(chunks: Sequence[Tuple[str, str]]) -> Dict[str, Dict[str, str]]:
    """The footnotes under each chunk's table, from the filing's chunks (id, text) in reading order: ingestion cuts a
    table from the text after it, so they open the next chunk. Reading stops at the first line that is not one."""
    found: Dict[str, Dict[str, str]] = {}
    for (chunk_id, _), (_, following) in zip(chunks, chunks[1:]):
        notes: Dict[str, str] = {}
        for text in following.splitlines():
            if FOOTNOTE_RULE.match(text):
                continue
            match = FOOTNOTE.match(text.strip())
            if match is None:
                break
            notes.setdefault(match.group(1), match.group(2))
        if notes:
            found[chunk_id] = notes
    return found


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def _period_key(fact: TreeFact) -> Optional[str]:
    """The fact's key: an instant's date, an annual duration's end; None for any other duration."""
    if fact.period_end is None:
        return None
    if fact.is_instant:
        return fact.period_end
    low, high = ANNUAL_DAYS
    return fact.period_end if low <= _days(fact.period_start, fact.period_end) <= high else None


def _precision(fact: TreeFact) -> float:
    return float("inf") if fact.decimals is None else fact.decimals


def _agrees(best: TreeFact, other: TreeFact) -> bool:
    """`other` is `best` written to its own (lower) precision."""
    if best.value is None or other.value is None:
        return best.value == other.value
    half_unit = 0.0 if other.decimals is None else 0.5 * 10 ** (-other.decimals)
    return abs(best.value - other.value) <= half_unit + 1e-6 * max(1.0, abs(best.value))


def _collapse(facts: List[TreeFact]) -> Tuple[TreeFact, Tuple[TreeFact, ...]]:
    """The most precise fact, and every distinct fact when they do not all agree with it (else ())."""
    ordered = sorted(facts, key=_precision, reverse=True)
    best = ordered[0]
    if all(_agrees(best, other) for other in ordered[1:]):
        return best, ()
    distinct = {(f.value, f.decimals): f for f in ordered}
    return best, tuple(distinct.values())


@dataclass
class _ConceptValues:
    values: Dict[str, TreeFact]
    members: Dict[Tuple[str, str], Dict[str, TreeFact]]
    conflicts: Dict[str, Tuple[TreeFact, ...]]
    label: str


def _concept_values(facts: List[TreeFact], statement_chunk_ids: Set[str]) -> _ConceptValues:
    plain: Dict[str, List[TreeFact]] = defaultdict(list)
    dimensioned: Dict[Tuple[str, str], Dict[str, List[TreeFact]]] = defaultdict(lambda: defaultdict(list))
    for fact in facts:
        key = _period_key(fact)
        if key is None or fact.value is None:
            continue
        if not fact.dimensions:
            plain[key].append(fact)
        elif len(fact.dimensions) == 1:
            ((axis, member),) = fact.dimensions.items()
            dimensioned[(axis, member)][key].append(fact)
    values, conflicts = {}, {}
    for key, group in plain.items():
        values[key], clash = _collapse(group)
        if clash:
            conflicts[key] = clash
    members = {dim: {key: _collapse(group)[0] for key, group in by_key.items()} for dim, by_key in dimensioned.items()}
    in_statement = [f.row_label for f in facts if f.row_label and f.chunk_id in statement_chunk_ids]
    any_label = [f.row_label for f in facts if f.row_label]
    return _ConceptValues(values, members, conflicts, (in_statement or any_label or [""])[0])


def _calculation_children(arcs: List[TreeArc]) -> Dict[str, Dict[str, Tuple[Tuple[float, str], ...]]]:
    """calc role uri -> parent -> ((weight, child), ...) in arc order."""
    by_role: Dict[str, Dict[str, List[TreeArc]]] = defaultdict(lambda: defaultdict(list))
    for arc in arcs:
        by_role[arc.role][arc.parent].append(arc)
    return {
        role: {parent: tuple((a.weight if a.weight is not None else 1.0, a.child)
                             for a in sorted(children, key=lambda a: a.order or 0.0))
               for parent, children in parents.items()}
        for role, parents in by_role.items()
    }


def _calc_concepts(parents: Dict[str, Tuple[Tuple[float, str], ...]]) -> Set[str]:
    return set(parents) | {child for children in parents.values() for _, child in children}


def _matching_calculation(uri: str, concepts: Set[str], calc: Dict[str, Dict[str, Tuple[Tuple[float, str], ...]]]):
    """The calculation role for a presentation role: the same URI, else the one sharing the most concepts."""
    if uri in calc:
        return calc[uri]
    best, best_overlap = None, 0
    for parents in calc.values():
        overlap = len(concepts & _calc_concepts(parents))
        if overlap > best_overlap:
            best, best_overlap = parents, overlap
    return best if best_overlap >= 2 else None


def _build_role(uri: str, arcs: List[TreeArc], values: Dict[str, _ConceptValues],
                calc: Dict[str, Dict[str, Tuple[Tuple[float, str], ...]]]) -> Role:
    children: Dict[str, List[TreeArc]] = defaultdict(list)
    for arc in arcs:
        children[arc.parent].append(arc)
    child_concepts = {arc.child for arc in arcs}
    root_concepts = [p for p in dict.fromkeys(arc.parent for arc in arcs) if p not in child_concepts]
    lines: List[Line] = []

    def make(concept: str, depth: int, order: Optional[float], preferred: Optional[str], seen: Tuple[str, ...]) -> Line:
        cv = values.get(concept)
        line = Line(concept, depth, order, preferred, label=cv.label if cv else "",
                    values=dict(cv.values) if cv else {}, members=dict(cv.members) if cv else {},
                    conflicts=dict(cv.conflicts) if cv else {})
        lines.append(line)
        if concept not in seen:
            for arc in sorted(children.get(concept, []), key=lambda a: a.order or 0.0):
                line.children.append(make(arc.child, depth + 1, arc.order, arc.preferred_label, seen + (concept,)))
        return line

    roots = [make(concept, 0, None, None, ()) for concept in root_concepts]
    concepts = {line.concept for line in lines}
    matched = _matching_calculation(uri, concepts, calc)
    if matched:
        for line in lines:
            line.calculation = matched.get(line.concept, ())
    return Role(uri, lines, roots, matched is not None)


def _best_role(concepts: Set[str], roles: Dict[str, Role], exclude: Sequence[str] = ()) -> Optional[str]:
    """The role covering most of `concepts` (ties: the smaller role); None when none covers any."""
    best, best_key = None, (0, 0)
    for uri, role in roles.items():
        if uri in exclude:
            continue
        overlap = len(concepts & role.concepts)
        key = (overlap, -len(role.concepts))
        if overlap and key > best_key:
            best, best_key = uri, key
    return best


def read_named_lines(rows: Iterable[Tuple[str, str, Dict[str, str], str]]) -> Dict[Tuple[str, str], Tuple[str, ...]]:
    """(amount, period end) -> its lines, from (concept, period end, dimensions, line) rows; an amount named only for
    a part of the company (a dimension) is left out."""
    found: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for concept, period_end, dimensions, line in rows:
        if not dimensions and line not in found[(concept.split(":", 1)[-1], period_end)]:
            found[(concept.split(":", 1)[-1], period_end)].append(line)
    return {key: tuple(sorted(lines)) for key, lines in found.items() if lines}


def build_tree(facts: Iterable[TreeFact], arcs: Iterable[TreeArc], statement_chunks: Iterable[StatementChunk],
               period_end: str, ticker: str = "", fiscal_year: int = 0,
               footnotes: Optional[Dict[str, Dict[str, str]]] = None,
               named_lines: Optional[Dict[Tuple[str, str], Tuple[str, ...]]] = None,
               texts: Optional[Dict[str, str]] = None, prose: Sequence[str] = ()) -> FilingTree:
    facts, arcs, chunks = list(facts), list(arcs), list(statement_chunks)
    by_concept: Dict[str, List[TreeFact]] = defaultdict(list)
    for fact in facts:
        by_concept[fact.concept].append(fact)
    statement_chunk_ids = {c.chunk_id for c in chunks}
    values = {concept: _concept_values(group, statement_chunk_ids) for concept, group in by_concept.items()}

    presentation: Dict[str, List[TreeArc]] = defaultdict(list)
    for arc in arcs:
        if arc.kind == "presentation":
            presentation[arc.role].append(arc)
    calc = _calculation_children([a for a in arcs if a.kind == "calculation"])
    roles = {uri: _build_role(uri, role_arcs, values, calc) for uri, role_arcs in presentation.items()}

    tables: Dict[str, List[StatementChunk]] = defaultdict(list)
    for chunk in sorted(chunks, key=lambda c: -c.score):
        tables[chunk.kind].append(chunk)
    statement_roles: Dict[str, str] = {}
    parenthetical = None
    for kind, kind_chunks in tables.items():
        ids = {c.chunk_id for c in kind_chunks}
        concepts = {f.concept for f in facts if f.chunk_id in ids}
        uri = _best_role(concepts, roles)
        if uri is None:
            continue
        statement_roles[kind] = uri
        if kind == "balance_sheet":
            leftover = concepts - roles[uri].concepts
            paren_uri = _best_role(leftover, roles, exclude=[uri]) if leftover else None
            parenthetical = roles[paren_uri] if paren_uri else None

    periods = sorted({f.period_end for f in facts
                      if not f.is_instant and not f.dimensions and _period_key(f) and f.period_end <= period_end},
                     reverse=True)
    return FilingTree(period_end, tuple(periods), roles, statement_roles, parenthetical, dict(tables), dict(by_concept),
                      ticker, fiscal_year, footnotes or {}, named_lines or {}, texts or {}, tuple(prose))


def load_tree(ticker: str, fiscal_year: int) -> Optional[FilingTree]:
    """The stored 10-K's tree; None when the filing, its period end or its facts are missing."""
    from app.database import SessionLocal
    from app.models import Document, DocumentChunk, FilingFact, FilingLineName, FilingLinkbaseArc

    db = SessionLocal()
    try:
        doc = (db.query(Document)
               .filter(Document.ticker == ticker, Document.fiscal_year == fiscal_year, Document.filing_type == "10-K")
               .first())
        if doc is None or not doc.period_end_date:
            return None
        facts = [TreeFact(f.concept, f.value, f.period_start, f.period_end, f.dimensions or {}, f.unit, f.decimals,
                          f.hidden, f.text, f.chunk_id, f.row_label, f.fact_id)
                 for f in db.query(FilingFact).filter(FilingFact.document_id == doc.id)]
        if not facts:
            return None
        arcs = [TreeArc(a.kind, a.role, a.parent_concept, a.child_concept, a.order, a.weight, a.preferred_label)
                for a in db.query(FilingLinkbaseArc).filter(FilingLinkbaseArc.document_id == doc.id)]
        chunks = []
        for c in db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id, DocumentChunk.chunk_type == "table"):
            meta = c.metadata_ or {}
            if meta.get("statement") in STATEMENT_KINDS:
                chunks.append(StatementChunk(c.id, meta["statement"], c.content, float(meta.get("statement_score") or 0)))
        stored = [(chunk_id, content or "", chunk_type) for chunk_id, content, chunk_type in
                  db.query(DocumentChunk.id, DocumentChunk.content, DocumentChunk.chunk_type)
                  .filter(DocumentChunk.document_id == doc.id).order_by(DocumentChunk.chunk_index)]
        footnotes = read_footnotes([(chunk_id, content) for chunk_id, content, _ in stored])
        named = read_named_lines((n.concept, n.period_end, n.dimensions or {}, n.line) for n in
                                 db.query(FilingLineName).filter(FilingLineName.document_id == doc.id))
        return build_tree(facts, arcs, chunks, doc.period_end_date, ticker, fiscal_year, footnotes, named,
                          texts={chunk_id: content for chunk_id, content, _ in stored},
                          prose=[content for _, content, chunk_type in stored if chunk_type == "narrative"])
    finally:
        db.close()
