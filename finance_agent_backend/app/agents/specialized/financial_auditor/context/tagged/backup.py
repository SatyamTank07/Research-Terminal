"""The backup layer (layer 4): asked only when a field's role finds no tagged candidate at its position.

Tried in order, the first that finds anything wins:
1. a tagged statement line printed with the field's plain accounting label (several are added up);
2. derivations from other tagged facts: shares outstanding as issued less treasury or as the sum of the share classes;
   diluted shares as the basic count when the filing's basic and diluted EPS are equal (dilution within rounding);
   operating income, for a statement that prints none, as pre-tax income less the non-operating lines the filing's
   own calculation links put inside it;
3. the printed statement table: the row carrying the field's plain label, the period's column.

The resolver uses a backup value only when a maths check holds with it; otherwise the field is a gap
("backup not confirmed"). `GENERIC_LABEL_WORDS` is the only place the tagged package reads printed labels, and it holds
plain accounting words, never a company's own caption.
"""

import math
import re
from datetime import date
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from app.agents.specialized.financial_auditor.context.tagged.fields import (
    SHARES_ISSUED,
    SHARES_OUTSTANDING,
    TREASURY_SHARES,
    one_fact,
    share_facts,
)
from app.agents.specialized.financial_auditor.context.tagged.maths import CheckResult, evaluate, tolerance
from app.agents.specialized.financial_auditor.context.tagged.roles import (
    Candidate,
    FieldRole,
    Source,
    find,
    from_facts,
    from_line,
    line_fact,
    local,
    outermost,
    value_lines,
)
from app.services.financial_tables import normalize_label, parse_statement_table
from app.services.statement_tree import ANNUAL_DAYS, FilingTree, Role, StatementChunk, TreeFact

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
                       Source.DERIVED, "shares issued less treasury shares", signs=[1.0, -1.0])]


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


# Operating income from pre-tax income. A line is non-operating when its tag's name (standard or the company's own)
# says so in plain accounting words; every other line stays operating.
NONOPERATING_WORDS = ("Nonoperating", "EquityMethod", "ExcludingServiceCost", "ExtinguishmentOfDebt")
INTEREST_STARTS = ("Interest", "InvestmentIncome")
INTEREST_WORDS = ("Expense", "Charges", "Income")
FINANCE_ARM_MEMBER = "us-gaap:FinancialServiceMember"  # revenue from a lending / leasing arm, on the product axis
PRODUCT_AXIS = "ProductOrServiceAxis"
# A printed part of a revenue line ("revenues and other income") is non-operating by its member's name or by its
# printed row label in plain accounting words: other income, income from (equity) affiliates.
MEMBER_WORDS = ("Nonoperating", "EquityMethod", "EquityAffiliate")
AFFILIATE_WORDS = ("affiliates", "affiliate", "unconsolidated")


def _interest_expense(name: str) -> bool:
    return name.startswith("Interest") and ("Expense" in name or "Charges" in name)


def is_nonoperating(concept: str, finance_arm: bool = False) -> bool:
    """A non-operating line by its tag's name: non-operating income or expense, interest and investment income,
    interest expense (operating for a filer with a finance arm, where it is the cost of the finance revenue),
    equity-method income, the non-service part of pension cost, gains or losses on extinguishing debt."""
    name = local(concept)
    if "Operating" in name.replace("Nonoperating", ""):
        return False  # e.g. operating and non-operating costs together, or operating interest income
    if any(word in name for word in NONOPERATING_WORDS):
        return True
    if name.startswith(INTEREST_STARTS) and any(word in name for word in INTEREST_WORDS):
        return not (finance_arm and _interest_expense(name))
    return False


def _nonoperating_part(member: str, row_label: str) -> bool:
    if any(word in local(member) for word in MEMBER_WORDS):
        return True
    words = re.sub(r"[^a-z ]", " ", normalize_label(row_label)).split()
    if words[:2] == ["other", "income"]:
        return True
    return any(w in words for w in AFFILIATE_WORDS) and ("income" in words or "earnings" in words)


def _printed_parts(tree: FilingTree, line, period: str) -> List[TreeFact]:
    """The non-operating parts of a line the statement prints split by product or service (a member each)."""
    printed = {chunk.chunk_id for chunk in tree.statement_tables.get("income_statement", [])}
    parts = []
    for (axis, member), values in line.members.items():
        fact = values.get(period)
        if (PRODUCT_AXIS in axis and fact is not None and fact.value is not None and fact.chunk_id in printed
                and member != FINANCE_ARM_MEMBER and _nonoperating_part(member, fact.row_label)):
            parts.append(fact)
    return parts


def _has_finance_arm(tree: FilingTree, statement: Role, period: str) -> bool:
    return any(member == FINANCE_ARM_MEMBER and period in values
               for line in statement.lines if "Revenue" in local(line.concept)
               for (_, member), values in line.members.items())


def _operating_from_pretax(tree: FilingTree, period: str) -> List[Candidate]:
    """Pre-tax income less the non-operating lines inside it, each signed by the calculation links that lead to it
    (weights multiplied down nested subtotals). Nothing when pre-tax income has no calculation links, a
    non-operating line has no value, or a subtotal on the way does not add up."""
    statement = tree.statement_role("income_statement")
    pretax, _ = find(tree, "pretax_income", period)
    if statement is None or len(pretax) != 1 or len(pretax[0].facts) != 1:
        return []
    top = statement.line(pretax[0].facts[0].concept)
    if top is None or not top.calculation:
        return []
    finance_arm = _has_finance_arm(tree, statement, period)
    removed: List[Tuple[float, TreeFact]] = []

    def walk(line, sign: float) -> bool:
        for weight, child in line.calculation:
            child_line = statement.line(child)
            if is_nonoperating(child, finance_arm):
                fact = line_fact(child_line, period) if child_line is not None else None
                if fact is None or fact.value is None:
                    return False
                removed.append((sign * weight, fact))
            elif child_line is not None and child_line.calculation:
                if not walk(child_line, sign * weight):
                    return False
            elif child_line is not None:  # a single line, perhaps printed in parts (revenues and other income)
                removed.extend((sign * weight, part) for part in _printed_parts(tree, child_line, period))
        return _adds_up(statement, line, period)

    if not walk(top, 1.0):
        return []
    pretax_fact = pretax[0].facts[0]
    value = pretax_fact.value - sum(sign * fact.value for sign, fact in removed)
    names = ", ".join(_name(fact) for _, fact in removed) or "none"
    reason = f"derived from pre-tax income (removed: {names})"
    caution = ""
    if _equity_income_elsewhere(tree, [fact for _, fact in removed]):
        caution = ("the filing reports equity-method income that is not a line of its own here, so it may still be "
                   "inside operating income")
    return [from_facts("operating_income", [pretax_fact] + [fact for _, fact in removed], value, Source.DERIVED,
                       reason, signs=[1.0] + [-sign for sign, _ in removed], caution=caution)]


def _name(fact: TreeFact) -> str:
    """The tag, or for a printed part of a line its member ("Revenues [IncomeFromEquityAffiliatesMember]")."""
    if fact.dimensions:
        return f"{local(fact.concept)} [{local(next(iter(fact.dimensions.values())))}]"
    return local(fact.concept)


def _equity_income_elsewhere(tree: FilingTree, removed: Sequence[TreeFact]) -> bool:
    """The filing tags equity-method income (or its cash-flow adjustment) but none of the removed lines is it."""
    if any(_nonoperating_part(member, "") or "Equity" in local(member)
           for fact in removed for member in fact.dimensions.values()):
        return False
    if any("EquityMethod" in local(fact.concept) for fact in removed):
        return False
    return any("EquityMethod" in local(concept) and "Income" in local(concept) and "Before" not in local(concept)
               for concept in tree.facts_by_concept)


def _adds_up(statement: Role, line, period: str) -> bool:
    """False only when the subtotal's printed value and its parts are all there and disagree."""
    total = line.values.get(period)
    if total is None or total.value is None:
        return True
    terms = []
    for weight, child in line.calculation:
        child_line = statement.line(child)
        fact = child_line.values.get(period) if child_line is not None else None
        terms.append((weight, child, fact.value if fact else None, fact.decimals if fact else None))
    check = evaluate(line.concept, period, (line.concept, total.value, total.decimals), terms)
    return check.result is not CheckResult.BROKEN


DERIVATIONS: Dict[str, Sequence[Callable[[FilingTree, str], List[Candidate]]]] = {
    "period_end_shares_outstanding": (_issued_less_treasury, _share_classes),
    "weighted_diluted_shares": (_basic_for_diluted,),
    "operating_income": (_operating_from_pretax,),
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


__all__ = ["GENERIC_LABEL_WORDS", "backup_candidates", "is_nonoperating"]
