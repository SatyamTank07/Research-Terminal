"""The backup layer (layer 4): asked only when a field's role finds no tagged candidate at its position.

Tried in order, the first that finds anything wins:
1. a tagged statement line printed with the field's plain accounting label (several are added up);
2. derivations from other tagged facts: shares outstanding as issued less treasury or as the sum of the share classes;
   diluted shares as the basic count when the filing's basic and diluted EPS are equal (dilution within rounding);
3. the printed statement table: the row carrying the field's plain label, the period's column.

The resolver uses a backup value only when a maths check holds with it; otherwise the field is a gap
("backup not confirmed"). `GENERIC_LABEL_WORDS` is the only place the tagged package reads printed labels, and it holds
plain accounting words, never a company's own caption.
"""

import math
from datetime import date
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from app.agents.specialized.financial_auditor.context.tagged.fields import (
    SHARES_ISSUED,
    SHARES_OUTSTANDING,
    TREASURY_SHARES,
    one_fact,
    share_facts,
)
from app.agents.specialized.financial_auditor.context.tagged.maths import tolerance
from app.agents.specialized.financial_auditor.context.tagged.roles import (
    Candidate,
    FieldRole,
    Source,
    from_facts,
    from_line,
    line_fact,
    outermost,
    value_lines,
)
from app.services.financial_tables import normalize_label, parse_statement_table
from app.services.statement_tree import ANNUAL_DAYS, FilingTree, StatementChunk, TreeFact

# Field -> the plain labels a statement prints for it (compared whole, after normalize_label).
GENERIC_LABEL_WORDS: Dict[str, Tuple[str, ...]] = {
    "revenue": ("revenue", "revenues", "total revenue", "total revenues", "net revenue", "net revenues",
                "total net revenue", "total net revenues", "net sales", "total net sales", "sales"),
    "cost_of_revenue": ("cost of revenue", "cost of revenues", "total cost of revenue", "total cost of revenues",
                        "cost of sales", "total cost of sales", "cost of goods sold"),
    "gross_profit": ("gross profit", "gross margin"),
    "pretax_income": ("income before income taxes", "income before provision for income taxes",
                      "earnings before income taxes", "income before taxes"),
    "income_tax_expense": ("provision for income taxes", "income tax expense", "income taxes",
                           "provision for taxes on income"),
    "net_income_total": ("net income including noncontrolling interests",
                         "net earnings including noncontrolling interests"),
    "net_income": ("net income", "net earnings"),
    "total_assets": ("total assets",),
}

CLASS_AXIS = "StatementClassOfStockAxis"
BASIC_SHARES = ("WeightedAverageNumberOfSharesOutstandingBasic",)
EPS_BASIC = ("EarningsPerShareBasic",)
EPS_DILUTED = ("EarningsPerShareDiluted",)


# ------------------------------------------------------------------------------------------------------------------
# 1. A tagged line printed with the field's plain label
# ------------------------------------------------------------------------------------------------------------------
def _labelled_lines(tree: FilingTree, role: FieldRole, period: str) -> List[Candidate]:
    words = GENERIC_LABEL_WORDS.get(role.name)
    statement = tree.statement_role(role.statement)
    if not words or statement is None:
        return []
    lines = [line for line in value_lines(statement, period, role.unit)
             if normalize_label(line_fact(line, period, role.unit).row_label) in words]
    lines = outermost(statement, lines)
    if len(lines) == 1:
        label = line_fact(lines[0], period, role.unit).row_label
        found = from_line(role.name, lines[0], period, role.unit, reason=f'a tagged line printed as "{label}"')
        return [found] if found else []
    if lines:
        facts = [line_fact(line, period, role.unit) for line in lines]
        return [from_facts(role.name, facts, sum(f.value for f in facts), Source.SUM,
                           "tagged lines printed with the field's label, added up")]
    return []


# ------------------------------------------------------------------------------------------------------------------
# 2. Derivations
# ------------------------------------------------------------------------------------------------------------------
def _issued_less_treasury(tree: FilingTree, period: str) -> List[Candidate]:
    issued = one_fact(share_facts(tree, SHARES_ISSUED, period))
    treasury = one_fact(share_facts(tree, TREASURY_SHARES, period))
    if issued is None or treasury is None:
        return []
    return [from_facts("period_end_shares_outstanding", [issued, treasury], issued.value - treasury.value,
                       Source.DERIVED, "shares issued less treasury shares")]


def _share_classes(tree: FilingTree, period: str) -> List[Candidate]:
    by_member: Dict[str, List[TreeFact]] = {}
    for fact in share_facts(tree, SHARES_OUTSTANDING, period, CLASS_AXIS):
        by_member.setdefault(next(iter(fact.dimensions.values())), []).append(fact)
    if len(by_member) < 2:
        return []
    facts = [one_fact(group) for group in by_member.values()]
    if any(f is None for f in facts):
        return []
    return [from_facts("period_end_shares_outstanding", facts, sum(f.value for f in facts), Source.DERIVED,
                       f"the {len(facts)} share classes added up")]


def _annual_fact(tree: FilingTree, family, period: str) -> Optional[TreeFact]:
    low, high = ANNUAL_DAYS
    facts = []
    for concept in family:
        for fact in tree.facts_by_concept.get(f"us-gaap:{concept}", []):
            if (fact.period_end == period and fact.period_start and not fact.dimensions and fact.value is not None
                    and low <= _days(fact.period_start, fact.period_end) <= high):
                facts.append(fact)
    return one_fact(facts)


def _days(start: str, end: str) -> int:
    return (date.fromisoformat(end) - date.fromisoformat(start)).days


def _basic_for_diluted(tree: FilingTree, period: str) -> List[Candidate]:
    """Equal basic and diluted EPS bound the dilution within their rounding: the basic count is the diluted one."""
    basic = _annual_fact(tree, BASIC_SHARES, period)
    eps_basic = _annual_fact(tree, EPS_BASIC, period)
    eps_diluted = _annual_fact(tree, EPS_DILUTED, period)
    if basic is None or eps_basic is None or eps_diluted is None:
        return []
    if abs(eps_basic.value - eps_diluted.value) > tolerance([eps_basic.decimals, eps_diluted.decimals]) / 2:
        return []
    return [from_facts("weighted_diluted_shares", [basic], basic.value, Source.DERIVED,
                       f"the basic count: basic and diluted EPS are equal ({eps_diluted.value:g})")]


DERIVATIONS: Dict[str, Sequence[Callable[[FilingTree, str], List[Candidate]]]] = {
    "period_end_shares_outstanding": (_issued_less_treasury, _share_classes),
    "weighted_diluted_shares": (_basic_for_diluted,),
}


# ------------------------------------------------------------------------------------------------------------------
# 3. The printed table
# ------------------------------------------------------------------------------------------------------------------
def _table_read(tree: FilingTree, role: FieldRole, period: str, chunks: Sequence[StatementChunk]) -> List[Candidate]:
    words = GENERIC_LABEL_WORDS.get(role.name)
    if not words or role.unit != "USD":
        return []
    year = int(period[:4])
    for chunk in chunks:
        grid = parse_statement_table(chunk.markdown, chunk_id=chunk.chunk_id, filing_year=tree.fiscal_year)
        if grid.repeated_years or not grid.scale_divisor:
            continue
        decimals = round(-6 + math.log10(grid.scale_divisor))
        out, seen = [], set()
        for row in grid.value_rows:
            if row.norm_label in words and year in row.values:
                value = row.values[year] / grid.scale_divisor * 1e6
                if round(value) not in seen:
                    seen.add(round(value))
                    out.append(Candidate(role.name, value, decimals, (), Source.TABLE,
                                         f'read from the printed table, row "{row.label}"'))
        if out:
            return out
    return []


def backup_candidates(tree: FilingTree, role: FieldRole, period: str,
                      statement_chunks: Optional[Sequence[StatementChunk]] = None) -> List[Candidate]:
    """The backup's candidates for a field its role found nothing for, from the first source that has any."""
    found = _labelled_lines(tree, role, period)
    if found:
        return found
    for derive in DERIVATIONS.get(role.name, ()):
        found = derive(tree, period)
        if found:
            return found
    chunks = statement_chunks if statement_chunks is not None else tree.statement_tables.get(role.statement, [])
    return _table_read(tree, role, period, chunks)


__all__ = ["GENERIC_LABEL_WORDS", "backup_candidates"]
