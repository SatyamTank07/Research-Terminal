"""The fields the Financial Auditor reads, each as a role in the statement tree (definitions: the answer key's README).

Tag families list standard us-gaap concepts, written from the taxonomy; they hint which lines to look at. Position
decides: the top line, the line tax is subtracted from, the outermost of a total and its parts. Word lists are plain
accounting words read in concept and member names (a company-made tag carries the words of its line).
"""

from typing import Dict, List, Optional, Tuple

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
from app.services.statement_tree import FilingTree, Line, Role

IS = "income_statement"
CF = "cash_flow"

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
OTHER_INCOME_LABEL = "other income"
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
# Cash flow: the continuing subtotal first (answer-key README rule), then the whole.
OPERATING_CASH_FLOW = ("NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
                       "NetCashProvidedByUsedInOperatingActivities")
INVESTING_CASH_FLOW = ("NetCashProvidedByUsedInInvestingActivitiesContinuingOperations",
                       "NetCashProvidedByUsedInInvestingActivities")
DEPRECIATION_WORDS = ("Depreciation", "Amortization", "Depletion")
# Amortization that is not of property or intangibles: leases, contract and debt costs, inventory step-ups, premiums.
NOT_DEPRECIATION_WORDS = ("RightOfUse", "LeaseAsset", "Inventory", "ContractCost", "CostsToObtain", "CostToObtain",
                          "Debt", "Financing", "Discount", "Premium", "Deferred", "ShareBased", "StockBased",
                          "Accumulated")
CAPEX = ("PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
         "PaymentsToAcquireOtherProductiveAssets", "PaymentsToAcquireOtherPropertyPlantAndEquipment",
         "PaymentsToAcquireEquipmentOnLease", "PaymentsForCapitalImprovements",
         "PaymentsToAcquireOilAndGasPropertyAndEquipment", "PaymentsToAcquireOilAndGasProperty")
# Residual "other" payments: capex only when the filer prints no main property line (else another investment).
OTHER_CAPEX = ("PaymentsToAcquireOtherProductiveAssets", "PaymentsToAcquireOtherPropertyPlantAndEquipment")
CAPEX_WORDS = ("PropertyPlant", "CapitalExpenditure", "AdditionsToProperty", "PurchasesOfProperty")
NOT_CAPEX_WORDS = ("Proceeds", "Sale", "Disposal", "Accrued", "Unpaid")
STOCK_COMPENSATION = ("ShareBasedCompensation", "AllocatedShareBasedCompensationExpense")
STOCK_COMPENSATION_WORDS = ("ShareBased", "StockBased", "StockCompensation", "ShareCompensation")
# Tax effects, settlements and cash around awards are not the expense.
NOT_STOCK_COMPENSATION_WORDS = ("Tax", "Withholding", "Excess", "Payments", "Proceeds", "Liabilit", "Settle",
                                "Unrecognized", "NotYetRecognized", "Intrinsic", "Nonvested", "Issued", "Issuance")
DEFERRED_TAX = ("DeferredIncomeTaxExpenseBenefit", "DeferredIncomeTaxesAndTaxCredits", "IncreaseDecreaseInDeferredIncomeTaxes",
                "DeferredIncomeTaxExpenseBenefitContinuingOperations")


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
def _non_revenue(parts: List[Tuple[str, str]]) -> List[str]:
    """The parts (name, printed label) of a revenue total that are not revenue; "other income" (in the name or the
    printed label) only inside a block that also adds equity or non-operating income (a "revenues and other income"
    block), else it is the filer's own revenue line."""
    out = [name for name, _ in parts if has_words(name, NON_REVENUE_WORDS)]
    if out:
        out += [name for name, label in parts if name not in out
                and (has_words(name, OTHER_INCOME_WORDS) or OTHER_INCOME_LABEL in (label or "").lower())]
    return out


def _revenue_from_line(tree: FilingTree, line: Line, period: str) -> Candidate:
    role = _role(tree, IS)
    fact = line_fact(line, period)
    children = calc_children(role, line.concept)
    drop = _non_revenue([(child, getattr(role.line(child), "label", "")) for _, child in children])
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
    dropped = _non_revenue([(member, f.row_label) for (_, member), f in members.items()])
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
    hits = _family_lines(tree, CF, NET_INCOME_TOTAL, period)
    if hits:  # the minority share netted elsewhere on the income statement: the cash flow starts from the total
        return distinct(from_line("net_income_total", line, period, reason="the cash flow statement's net income")
                        for line in hits)
    if _family_lines(tree, IS, MINORITY_INCOME, period):
        return []
    tagged_elsewhere = _note_candidates("net_income_total", tree, NET_INCOME_TOTAL, period)
    if tagged_elsewhere:  # e.g. the equity statement's consolidated net income
        return tagged_elsewhere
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


# ------------------------------------------------------------------------------------------------------------------
# Cash flow
# ------------------------------------------------------------------------------------------------------------------
def _total_lines(tree: FilingTree, family, period: str) -> List[Line]:
    return _family_lines(tree, CF, family, period)


def _calc_section(role: Role, concept: str, sign: float = 1.0, seen=None) -> List[Tuple[float, Line]]:
    """Every line under `concept` in the calculation, with its sign relative to it."""
    seen = set() if seen is None else seen
    out = []
    for weight, child in calc_children(role, concept):
        if child in seen:
            continue
        seen.add(child)
        line = role.line(child)
        if line is not None:
            out.append((sign * weight, line))
            out += _calc_section(role, child, sign * weight, seen)
    return out


def _presentation_section(role: Role, total: Line) -> List[Tuple[Optional[float], Line]]:
    """Without calculation links: the lines printed under the same heading as the total, before it (sign unknown)."""
    for parent in role.lines:
        if any(child is total for child in parent.children):
            out, stack = [], [c for c in parent.children if c is not total]
            while stack:
                line = stack.pop(0)
                out.append((None, line))
                stack = list(line.children) + stack
            order = {id(line): i for i, line in enumerate(role.lines)}
            return [(w, l) for w, l in out if order.get(id(l), 0) < order.get(id(total), 0)]
    return []


def _section(tree: FilingTree, family, period: str) -> List[Tuple[Optional[float], Line]]:
    """The lines of a cash-flow section (operating, investing): the calculation under its total(s), else the
    printed lines under its heading. Each line once, with its sign toward the total (None when unknown)."""
    role = _role(tree, CF)
    if role is None:
        return []
    totals = _total_lines(tree, family, period)
    out, seen = [], {line.concept for line in totals}
    for total in totals:
        section = _calc_section(role, total.concept) or _presentation_section(role, total)
        for sign, line in section:
            if line.concept not in seen and line_fact(line, period) is not None:
                seen.add(line.concept)
                out.append((sign, line))
    return out


def _summed(name: str, role: Role, lines: List[Line], period: str, reason: str = "",
            signs: Optional[Dict[str, float]] = None) -> Optional[Candidate]:
    """One line as it is, several (the outermost of them) added up."""
    lines = outermost(role, lines)
    if not lines:
        return None
    signs = signs or {}
    if len(lines) == 1 and signs.get(lines[0].concept, 1.0) == 1.0:
        return from_line(name, lines[0], period, reason=reason)
    facts = [line_fact(line, period) for line in lines]
    value = sum(signs.get(line.concept, 1.0) * fact.value for line, fact in zip(lines, facts))
    if len(lines) == 1:
        return from_facts(name, facts, value, Source.COMPANY_TAG, reason or "oriented by its calculation weight")
    return from_facts(name, facts, value, Source.SUM,
                      reason or "the sum of " + ", ".join(local(line.concept) for line in lines),
                      conflict=any(period in line.conflicts for line in lines))


def operating_cash_flow(tree: FilingTree, period: str) -> List[Candidate]:
    return _first_family("operating_cash_flow", CF, OPERATING_CASH_FLOW)(tree, period)


def _add_backs(tree: FilingTree, period: str, keep) -> List[Line]:
    return [line for sign, line in _section(tree, OPERATING_CASH_FLOW, period) if sign != -1.0 and keep(line)]


def depreciation_amortization(tree: FilingTree, period: str) -> List[Candidate]:
    """The add-back(s) for depreciation and amortization of property and intangibles among operating adjustments;
    two lines (depreciation; amortization of intangibles) are summed. Never a narrower note figure."""
    lines = _add_backs(tree, period, lambda line: has_words(line.concept, DEPRECIATION_WORDS)
                       and not has_words(line.concept, NOT_DEPRECIATION_WORDS))
    return distinct([_summed("depreciation_amortization", _role(tree, CF), lines, period)])


def capital_expenditures(tree: FilingTree, period: str) -> List[Candidate]:
    """Gross cash paid for property and equipment in investing activities (with intangibles in the same line and
    equipment leased to others), before sale proceeds; positive."""
    section = _section(tree, INVESTING_CASH_FLOW, period)
    lines, signs = [], {}
    for sign, line in section:
        standard = in_family(line, CAPEX)
        company = (is_company(line.concept) and has_words(line.concept, CAPEX_WORDS)
                   and not has_words(line.concept, NOT_CAPEX_WORDS))
        if standard or company:
            lines.append(line)
            if company:
                value = line_fact(line, period).value
                signs[line.concept] = -sign if sign is not None else (1.0 if value >= 0 else -1.0)
    if any(not in_family(line, OTHER_CAPEX) for line in lines):
        lines = [line for line in lines if not in_family(line, OTHER_CAPEX)]
    return distinct([_summed("capital_expenditures", _role(tree, CF), lines, period, signs=signs)])


def _stock_compensation_line(line: Line) -> bool:
    return ((in_family(line, STOCK_COMPENSATION) or has_words(line.concept, STOCK_COMPENSATION_WORDS))
            and not has_words(line.concept, NOT_STOCK_COMPENSATION_WORDS))


def _award_amortization_line(line: Line) -> bool:
    """An equity or note line labelled as the expense: amortization of stock-based awards."""
    return (has_words(line.concept, ("Amortization",)) and has_words(line.concept, ("StockBasedAward", "ShareBasedAward"))
            and not has_words(line.concept, NOT_STOCK_COMPENSATION_WORDS))


def stock_based_compensation(tree: FilingTree, period: str) -> List[Candidate]:
    """The operating add-back; none printed, the notes' pre-tax expense (an after-tax figure is never used)."""
    lines = _add_backs(tree, period, _stock_compensation_line)
    if lines:
        return distinct([_summed("stock_based_compensation", _role(tree, CF), lines, period)])
    found = []
    for role in note_roles(tree):
        for line in value_lines(role, period):
            if in_family(line, STOCK_COMPENSATION) or _award_amortization_line(line):
                found.append(from_line("stock_based_compensation", line, period,
                                       reason=f"no add-back printed: from a note ({role.uri.rsplit('/', 1)[-1]})"))
    out, seen = [], set()
    for candidate in found:
        if candidate is not None and round(candidate.value) not in seen:
            seen.add(round(candidate.value))
            out.append(candidate)
    return out


def deferred_income_taxes(tree: FilingTree, period: str) -> List[Candidate]:
    lines = _add_backs(tree, period, lambda line: in_family(line, DEFERRED_TAX))
    return distinct([_summed("deferred_income_taxes", _role(tree, CF), lines, period)])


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
    FieldRole("operating_cash_flow", CF, operating_cash_flow),
    FieldRole("capital_expenditures", CF, capital_expenditures),
    FieldRole("depreciation_amortization", CF, depreciation_amortization),
    FieldRole("stock_based_compensation", CF, stock_based_compensation),
    FieldRole("deferred_income_taxes", CF, deferred_income_taxes, graded=False, optional=True),
)}
