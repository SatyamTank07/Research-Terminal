"""Small hand-built filing trees for the tagged-extraction tests (no database)."""

from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

from app.services.statement_tree import FilingTree, StatementChunk, TreeArc, TreeFact, build_tree

PERIOD_END = "2031-12-31"
PRIOR_END = "2030-12-31"
YEAR_START = {"2031-12-31": "2031-01-01", "2030-12-31": "2030-01-01", "2029-12-31": "2029-01-01"}
DURATION_KINDS = ("income_statement", "cash_flow")
M = 1e6

Value = Union[None, float, Dict[str, float]]


def role_uri(kind: str) -> str:
    return f"http://exco.com/role/{kind}"


def _concept(name: str) -> str:
    return name if ":" in name else f"us-gaap:{name}"


def _facts(concept: str, value: Value, duration: bool, chunk_id: Optional[str], *, decimals: Optional[int] = -6,
           unit: str = "iso4217:USD", dimensions: Optional[dict] = None, scale: float = M,
           row_label: str = "") -> List[TreeFact]:
    if value is None:
        return []
    by_end = value if isinstance(value, dict) else {PERIOD_END: value}
    return [TreeFact(concept, v * scale, YEAR_START[end] if duration else None, end, dict(dimensions or {}), unit,
                     decimals, False, str(v), chunk_id, row_label, "")
            for end, v in by_end.items()]


Row = Tuple  # (concept, value[, options dict]); options: parent, unit, decimals, preferred_label, members, member_labels, row_label, chunk_id


def make_tree(statements: Dict[str, Sequence[Row]], calcs: Iterable[Tuple[str, str, float]] = (),
              notes: Dict[str, Sequence[Row]] = None, extra_facts: Iterable[TreeFact] = (),
              chunk_markdown: Dict[str, str] = None, period_end: str = PERIOD_END,
              footnotes: Dict[str, Dict[str, str]] = None,
              named_lines: Dict[Tuple[str, str], Tuple[str, ...]] = None) -> FilingTree:
    """`statements`: kind -> rows printed in order under one abstract root (an option `parent` nests a row).
    `calcs`: (parent, child, weight) for the statement roles (matched to the role by shared concepts).
    `notes`: role name -> rows (facts outside the statement chunks). Values are in millions."""
    facts: List[TreeFact] = list(extra_facts)
    arcs: List[TreeArc] = []
    chunks: List[StatementChunk] = []
    groups = [(kind, role_uri(kind), rows, kind, kind in DURATION_KINDS) for kind, rows in statements.items()]
    groups += [(name, f"http://exco.com/role/{name}", rows, None, True) for name, rows in (notes or {}).items()]
    for name, uri, rows, chunk_id, duration in groups:
        root = f"us-gaap:{name}Abstract"
        for order, row in enumerate(rows, start=1):
            concept, value = _concept(row[0]), row[1]
            options = row[2] if len(row) > 2 else {}
            parent = _concept(options["parent"]) if "parent" in options else root
            arcs.append(TreeArc("presentation", uri, parent, concept, float(order), None, options.get("preferred_label")))
            is_duration = options.get("duration", duration)
            printed_in = options.get("chunk_id", chunk_id)
            unit = options.get("unit", "iso4217:USD")
            scale = 1.0 if unit not in ("iso4217:USD", "xbrli:shares") else M
            facts += _facts(concept, value, is_duration, printed_in, unit=unit, decimals=options.get("decimals", -6),
                            scale=scale, row_label=options.get("row_label", ""))
            for (axis, member), member_value in options.get("members", {}).items():
                facts += _facts(concept, member_value, is_duration, printed_in, unit=unit, dimensions={axis: member},
                                scale=scale, row_label=options.get("member_labels", {}).get(member, ""))
        if chunk_id:
            chunks.append(StatementChunk(chunk_id, name, (chunk_markdown or {}).get(name, ""), 10))
    calc_role = "http://exco.com/role/calculation"
    for order, (parent, child, weight) in enumerate(calcs, start=1):
        arcs.append(TreeArc("calculation", calc_role, _concept(parent), _concept(child), float(order), weight, None))
    return build_tree(facts, arcs, chunks, period_end, footnotes=footnotes, named_lines=named_lines)


SHARES = {"unit": "xbrli:shares"}
