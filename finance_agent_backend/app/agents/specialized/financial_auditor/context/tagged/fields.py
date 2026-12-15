"""The fields the Financial Auditor reads, each as a role in the statement tree (definitions: the answer key's README).

Tag families list standard us-gaap concepts, written from the taxonomy; they hint which lines to look at. Position
decides: the top line, the line tax is subtracted from, the outermost of a total and its parts. Word lists are plain
accounting words read in concept and member names (a company-made tag carries the words of its line).
"""

from typing import Dict, List

from app.agents.specialized.financial_auditor.context.tagged.roles import (
    Candidate,
    FieldRole,
    Source,
    calc_children,
    distinct,
    from_facts,
    from_line,
    has_unit,
    has_words,
    in_family,
    is_company,
    line_fact,
    local,
    note_roles,
    outermost,
    value_lines,
)
from app.services.statement_tree import FilingTree, Line

IS = "income_statement"

# ------------------------------------------------------------------------------------------------------------------
# Tag families (us-gaap)
# ------------------------------------------------------------------------------------------------------------------
REVENUE = (
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet", "SalesRevenueGoodsNet", "SalesRevenueServicesNet", "RevenuesNetOfInterestExpense",
    "RegulatedAndUnregulatedOperatingRevenue", "RevenueNet",
)
REVENUE_WORDS = ("Revenue", "Sales")
# Parts of a "revenues and other income" block that are not revenue (S-X 5-03 caption 1).
NON_REVENUE_WORDS = ("EquityMethod", "EquityAffiliate", "EquityInvestee", "EquityEarnings", "Nonoperating",
                     "NonOperating", "InvestmentIncome", "InterestIncome", "InterestAndDividendIncome", "GainLoss",
                     "GainOn", "LossOn")
OTHER_INCOME_WORDS = ("OtherIncome",)
COST_OF_REVENUE = ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold", "CostOfServices",
                   "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization")
GROSS_PROFIT = ("GrossProfit",)
OPERATING_EXPENSES = ("OperatingExpenses",)
OPERATING_INCOME = ("OperatingIncomeLoss",)
OPERATING_INCOME_WORDS = ("OperatingIncome",)
INTEREST_EXPENSE = ("InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt", "InterestAndDebtExpense",
                    "InterestExpenseOperating")
INTEREST_INCOME = ("InvestmentIncomeInterest", "InvestmentIncomeInterestAndDividend", "InterestIncomeOther")
INCOME_TAX = ("IncomeTaxExpenseBenefit", "IncomeTaxExpenseBenefitContinuingOperations")
NET_INCOME_TOTAL = ("ProfitLoss",)
NET_INCOME = ("NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic")
MINORITY_INCOME = ("NetIncomeLossAttributableToNoncontrollingInterest",)
DILUTED_SHARES = ("WeightedAverageNumberOfDilutedSharesOutstanding",)


# ------------------------------------------------------------------------------------------------------------------
# Shared finders
# ------------------------------------------------------------------------------------------------------------------
def _role(tree: FilingTree, kind: str):
    return tree.statement_role(kind)


def _family_lines(tree: FilingTree, kind: str, family, period: str, unit: str = "USD") -> List[Line]:
    return [line for line in value_lines(_role(tree, kind), period, unit) if in_family(line, family)]


def _outermost_family(name: str, kind: str, family, unit: str = "USD"):
    def find(tree: FilingTree, period: str) -> List[Candidate]:
        role = _role(tree, kind)
        lines = _family_lines(tree, kind, family, period, unit)
        return distinct(from_line(name, line, period, unit) for line in (outermost(role, lines) if role else []))
    return find


def _first_family(name: str, kind: str, family, unit: str = "USD"):
    """The first family member (in family order) the statement prints: the family is ordered by meaning."""
    def find(tree: FilingTree, period: str) -> List[Candidate]:
        lines = _family_lines(tree, kind, family, period, unit)
        for concept in family:
            hits = [line for line in lines if local(line.concept) == concept]
            if hits:
                return distinct(from_line(name, line, period, unit) for line in hits)
        return []
    return find


def _note_candidates(name: str, tree: FilingTree, family, period: str, unit: str = "USD") -> List[Candidate]:
    found = []
    for role in note_roles(tree):
        for line in value_lines(role, period, unit):
            if in_family(line, family):
                found.append(from_line(name, line, period, unit, reason=f"from a note ({role.uri.rsplit('/', 1)[-1]})"))
    # one candidate per distinct value: notes repeat each other
    out, seen = [], set()
    for candidate in found:
        if candidate is not None and round(candidate.value) not in seen:
            seen.add(round(candidate.value))
            out.append(candidate)
    return out


# ------------------------------------------------------------------------------------------------------------------
# Income statement
# ------------------------------------------------------------------------------------------------------------------
def _non_revenue(names: List[str]) -> List[str]:
    """The parts of a revenue total that are not revenue; plain "other income" only inside a block that also adds
    equity or non-operating income (a "revenues and other income" block), else it is the filer's own revenue line."""
    out = [n for n in names if has_words(n, NON_REVENUE_WORDS)]
    if out:
        out += [n for n in names if n not in out and has_words(n, OTHER_INCOME_WORDS)]
    return out


def _revenue_from_line(tree: FilingTree, line: Line, period: str) -> Candidate:
    role = _role(tree, IS)
    fact = line_fact(line, period)
    children = calc_children(role, line.concept)
    drop = _non_revenue([child for _, child in children])
    if drop:
        kept = [(w, role.line(c)) for w, c in children if c not in drop]
        parts = [(w, line_fact(child, period)) for w, child in kept if child is not None]
        if parts and all(f is not None for _, f in parts):
            value = sum(w * f.value for w, f in parts)
            return from_facts("revenue", [f for _, f in parts], value, Source.SUM,
                              f"total {local(line.concept)} less {', '.join(local(c) for c in drop)}")
    statement_chunks = {c.chunk_id for c in tree.statement_tables.get(IS, [])}
    members = {(axis, member): by_period[period] for (axis, member), by_period in line.members.items()
               if period in by_period and by_period[period].chunk_id in statement_chunks}
    dropped = _non_revenue([member for _, member in members])
    if dropped:
        removed = [f for (_, member), f in members.items() if member in dropped]
        value = fact.value - sum(f.value for f in removed)
        return from_facts("revenue", [fact] + removed, value, Source.SUM,
                          f"total {local(line.concept)} less printed {', '.join(local(m) for m in dropped)}")
    return from_line("revenue", line, period)


def revenue(tree: FilingTree, period: str) -> List[Candidate]:
    role = _role(tree, IS)
    lines = _family_lines(tree, IS, REVENUE, period)
    if lines:
        return distinct(_revenue_from_line(tree, line, period) for line in outermost(role, lines))
    for line in value_lines(role, period):
        if is_company(line.concept) and has_words(line.concept, REVENUE_WORDS) and not has_words(line.concept, ("Cost",)):
            return [from_line("revenue", line, period, reason="company-made top line")]
    return []


def pretax_income(tree: FilingTree, period: str) -> List[Candidate]:
    """The line income tax is subtracted from: in the calculation where tax carries -1, the sibling printed last
    before the tax line; without calculation links, the value line printed directly above the tax line."""
    role = _role(tree, IS)
    lines = value_lines(role, period)
    order = {line.concept: i for i, line in enumerate(lines)}
    taxes = [line for line in lines if in_family(line, INCOME_TAX)]
    found = []
    for tax in taxes:
        parents = [line for line in role.lines if (-1.0, tax.concept) in line.calculation]
        for parent in parents:
            siblings = [role.line(child) for weight, child in parent.calculation
                        if weight > 0 and child != tax.concept and child in order]
            above = [s for s in siblings if order[s.concept] < order[tax.concept]]
            if above:
                found.append(from_line("pretax_income", max(above, key=lambda s: order[s.concept]), period,
                                       reason="the line tax is subtracted from"))
        if not parents and order[tax.concept] > 0:
            found.append(from_line("pretax_income", lines[order[tax.concept] - 1], period,
                                   reason="printed directly above the tax line"))
    return distinct(found)


def net_income_total(tree: FilingTree, period: str) -> List[Candidate]:
    hits = _family_lines(tree, IS, NET_INCOME_TOTAL, period)
    if hits:
        return distinct(from_line("net_income_total", line, period) for line in hits)
    if _family_lines(tree, IS, MINORITY_INCOME, period):
        return []
    return distinct(from_line("net_income_total", line, period, reason="no minority interests: net income is the total")
                    for line in _family_lines(tree, IS, ("NetIncomeLoss",), period))


def operating_income(tree: FilingTree, period: str) -> List[Candidate]:
    hits = _family_lines(tree, IS, OPERATING_INCOME, period)
    if not hits:
        hits = [line for line in value_lines(_role(tree, IS), period)
                if is_company(line.concept) and has_words(line.concept, OPERATING_INCOME_WORDS)
                and not has_words(line.concept, ("Non", "Before", "Tax", "Percent"))]
    return distinct(from_line("operating_income", line, period) for line in hits)


def interest_expense(tree: FilingTree, period: str) -> List[Candidate]:
    found = _outermost_family("interest_expense", IS, INTEREST_EXPENSE)(tree, period)
    return found or _note_candidates("interest_expense", tree, INTEREST_EXPENSE, period)


def weighted_diluted_shares(tree: FilingTree, period: str) -> List[Candidate]:
    hits = _family_lines(tree, IS, DILUTED_SHARES, period, "shares")
    if hits:
        return distinct(from_line("weighted_diluted_shares", line, period, "shares") for line in hits)
    return _note_candidates("weighted_diluted_shares", tree, DILUTED_SHARES, period, "shares")


FIELD_ROLES: Dict[str, FieldRole] = {role.name: role for role in (
    FieldRole("revenue", IS, revenue),
    FieldRole("cost_of_revenue", IS, _outermost_family("cost_of_revenue", IS, COST_OF_REVENUE), graded=False,
              optional=True),
    FieldRole("gross_profit", IS, _first_family("gross_profit", IS, GROSS_PROFIT), graded=False, optional=True),
    FieldRole("operating_expenses", IS, _first_family("operating_expenses", IS, OPERATING_EXPENSES), graded=False,
              optional=True),
    FieldRole("operating_income", IS, operating_income, optional=True),
    FieldRole("interest_income", IS, _outermost_family("interest_income", IS, INTEREST_INCOME), graded=False,
              optional=True),
    FieldRole("interest_expense", IS, interest_expense, optional=True),
    FieldRole("pretax_income", IS, pretax_income),
    FieldRole("income_tax_expense", IS, _first_family("income_tax_expense", IS, INCOME_TAX)),
    FieldRole("net_income_total", IS, net_income_total),
    FieldRole("net_income", IS, _first_family("net_income", IS, NET_INCOME)),
    FieldRole("weighted_diluted_shares", IS, weighted_diluted_shares, unit="shares"),
)}
