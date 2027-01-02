"""The fields the Financial Auditor reads, each as a role in the statement tree (definitions: the answer key's README).

Tag families list standard us-gaap concepts, written from the taxonomy; they hint which lines to look at. Position
decides: the top line, the line tax is subtracted from, the outermost of a total and its parts. Word lists are plain
accounting words read in concept and member names (a company-made tag carries the words of its line).
"""

import re
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Set, Tuple

from app.agents.specialized.financial_auditor.context.tagged.maths import tolerance
from app.agents.specialized.financial_auditor.context.tagged.roles import (
    Candidate,
    FieldRole,
    Source,
    Unresolved,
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
from app.services.statement_tree import FilingTree, Line, Role, TreeFact

IS = "income_statement"
CF = "cash_flow"
BS = "balance_sheet"

# ------------------------------------------------------------------------------------------------------------------
# Tag families (us-gaap)
# ------------------------------------------------------------------------------------------------------------------
REVENUE = (
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet", "SalesRevenueGoodsNet", "SalesRevenueServicesNet", "RevenuesNetOfInterestExpense",
    "RegulatedAndUnregulatedOperatingRevenue", "RevenueNet",
)
REVENUE_WORDS = ("Revenue", "Sales")
NOT_REVENUE_WORDS = ("Cost", "Marketing", "Expense")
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
# Interest on finance leases: leases are not debt, so it is taken out of a printed interest expense that holds it.
LEASE_INTEREST = "FinanceLeaseInterestExpense"
NOT_LEASE_INTEREST_WORDS = ("Income", "Payment", "Paid", "Rate")
LEASE_CASH_WORDS = ("OperatingActivit", "OperatingCash")
LEASE_CASH = "FinanceLeaseInterestPaymentOnLiability"
# Lease interest paid in operating cash flow below this share of the lease interest cost: part of the cost went
# elsewhere (capitalized into assets). The two are normally equal but for rounding and payment dates.
LEASE_CASH_FLOOR = 0.5
FOOTNOTE_MARK = re.compile(r"[(\[](\w{1,2})[)\]]")
# Where a footnote says an amount is charged ("included in interest expense and merchandise costs").
CHARGED_TO = re.compile(r"\b(?:included|reported|recorded|recognized|classified|presented)\b[\w\s]*?\b(?:in|within)\b(.*)", re.I)
OTHER_CHARGE_WORDS = ("cost", "expense", "capitalized", "inventor", "property")
INTEREST_INCOME = ("InvestmentIncomeInterest", "InvestmentIncomeInterestAndDividend", "InterestIncomeOther")
PRETAX_WORDS = ("BeforeIncomeTax", "BeforeTax", "BeforeProvisionForIncomeTax", "Pretax", "PreTax")
INCOME_TAX = ("IncomeTaxExpenseBenefit", "IncomeTaxExpenseBenefitContinuingOperations")
NET_INCOME_TOTAL = ("ProfitLoss",)
NET_INCOME = ("NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic")
MINORITY_INCOME = ("NetIncomeLossAttributableToNoncontrollingInterest",)
DILUTED_SHARES = ("WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfShareOutstandingBasicAndDiluted")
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
                              f"total {local(line.concept)} less {', '.join(local(c) for c in drop)}",
                              signs=[w for w, _ in parts])
    statement_chunks = {c.chunk_id for c in tree.statement_tables.get(IS, [])}
    members = {(axis, member): by_period[period] for (axis, member), by_period in line.members.items()
               if period in by_period and by_period[period].chunk_id in statement_chunks}
    dropped = _non_revenue([(member, f.row_label) for (_, member), f in members.items()])
    if dropped:
        removed = [f for (_, member), f in members.items() if member in dropped]
        value = fact.value - sum(f.value for f in removed)
        return from_facts("revenue", [fact] + removed, value, Source.SUM,
                          f"total {local(line.concept)} less printed {', '.join(local(m) for m in dropped)}",
                          signs=[1.0] + [-1.0] * len(removed))
    return from_line("revenue", line, period)


def revenue(tree: FilingTree, period: str) -> List[Candidate]:
    role = _role(tree, IS)
    lines = _family_lines(tree, IS, REVENUE, period)
    if lines:
        return distinct(_revenue_from_line(tree, line, period) for line in outermost(role, lines))
    company = [line for line in value_lines(role, period) if is_company(line.concept)
               and has_words(line.concept, REVENUE_WORDS) and not has_words(line.concept, NOT_REVENUE_WORDS)]
    tops = outermost(role, company)
    if len(tops) > 1:
        raise Unresolved("several company-made revenue lines and no calculation total over them: "
                         + ", ".join(local(line.concept) for line in tops))
    return [from_line("revenue", line, period, reason="company-made top line") for line in tops]


def _is_pretax(line: Line) -> bool:
    return has_words(line.concept, PRETAX_WORDS)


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
            others = [child for _, child in parent.calculation if child != tax.concept]
            siblings = [role.line(child) for weight, child in parent.calculation
                        if weight > 0 and child != tax.concept and child in order]
            above = [s for s in siblings if order[s.concept] < order[tax.concept]
                     and (len(others) == 1 or _is_pretax(s))]  # the only other term, else one tagged as pretax
            if above:
                found.append(from_line("pretax_income", max(above, key=lambda s: order[s.concept]), period,
                                       reason="the line tax is subtracted from"))
        above_tax = lines[order[tax.concept] - 1] if order[tax.concept] > 0 else None
        if not parents and above_tax is not None and _is_pretax(above_tax):
            found.append(from_line("pretax_income", above_tax, period, reason="printed directly above the tax line"))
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
                and not has_words(line.concept, ("Non", "Before", "Tax", "Percent", "Other"))
                and line.calculation]  # a subtotal the filing computes, not a single item named like one
    return distinct(from_line("operating_income", line, period) for line in hits)


def _finance_lease_only(dimensions: Dict[str, str]) -> bool:
    """No dimension, or one that says no more than "finance leases" or "in interest expense"."""
    return all(has_words(member, LEASE_WORDS + ("InterestExpense",)) for member in dimensions.values())


def _finance_lease_facts(tree: FilingTree, concept: str, period: str) -> List[TreeFact]:
    """The filer's own amounts of a finance-lease concept for the year, one per distinct value (rounded copies of a
    more precise one dropped)."""
    out: List[TreeFact] = []
    for role in tree.roles.values():
        line = role.line(concept)
        if line is None:
            continue
        by_member = [by_period.get(period) for by_period in line.members.values()]
        facts = [line_fact(line, period)] + [f for f in by_member if f is not None and has_unit(f, "USD")]
        for fact in facts:
            if (fact is not None and fact.value is not None and _finance_lease_only(fact.dimensions)
                    and not any(abs(fact.value - o.value) <= tolerance([fact.decimals, o.decimals]) for o in out)):
                out.append(fact)
    return out


def _has_own_line(tree: FilingTree, candidate: Candidate, period: str) -> bool:
    """The table that prints the interest expense prints lease interest too, on a line that is not a part of it."""
    picked = candidate.facts[0]
    if picked.chunk_id is None:
        return False
    parts = {child for role in tree.roles.values() for _, child in calc_children(role, picked.concept)}
    return any(has_words(concept, LEASE_WORDS) and has_words(concept, ("Interest",))
               and not has_words(concept, NOT_LEASE_INTEREST_WORDS) and concept not in parts
               and any(f.chunk_id == picked.chunk_id and f.period_end == period and f.value for f in facts)
               for concept, facts in tree.facts_by_concept.items())


def _charged_elsewhere(tree: FilingTree, period: str) -> Optional[str]:
    """The footnote on the lease-interest row, when it names another line than interest expense."""
    for fact in tree.facts_by_concept.get(f"us-gaap:{LEASE_INTEREST}", []):
        if fact.period_end != period:
            continue
        for mark in FOOTNOTE_MARK.findall(fact.row_label or ""):
            text = tree.footnotes.get(fact.chunk_id, {}).get(mark, "")
            charged = CHARGED_TO.search(text)
            if charged and any(w in charged.group(1).lower().replace("interest expense", "") for w in OTHER_CHARGE_WORDS):
                return text
    return None


def _lease_cash(tree: FilingTree, period: str) -> Optional[float]:
    """Finance-lease interest paid in operating cash flow, when tagged (a filer may use its own tag)."""
    concepts = [c for c in tree.facts_by_concept if local(c) == LEASE_CASH
                or (has_words(c, LEASE_WORDS) and has_words(c, LEASE_CASH_WORDS))]
    amounts = [sum(f.value for f in facts) for c in concepts if (facts := _finance_lease_facts(tree, c, period))]
    return max(amounts) if amounts else None


def _without_lease_interest(tree: FilingTree, candidate: Candidate, period: str) -> Candidate:
    """The printed interest expense less the finance-lease interest in it. A filing that does not say where its lease
    interest sits is read as presenting it with other interest expense; one that shows only part of it is there gives
    no value."""
    leases = [f for f in _finance_lease_facts(tree, f"us-gaap:{LEASE_INTEREST}", period) if f.value]
    if not leases or _has_own_line(tree, candidate, period):
        return candidate
    if len(leases) > 1:
        raise Unresolved("finance-lease interest is tagged with different amounts for the year")
    lease = leases[0]
    footnote = _charged_elsewhere(tree, period)
    if footnote:
        raise Unresolved(f"only part of the finance-lease interest is in interest expense, with no split: \"{footnote}\"")
    cash = _lease_cash(tree, period)
    if cash is not None and cash < LEASE_CASH_FLOOR * lease.value:
        raise Unresolved("the finance-lease interest paid in operating cash flow is far below its cost, so part of the "
                         "cost may not be in interest expense")
    if lease.value >= candidate.value:
        raise Unresolved("the finance-lease interest is not smaller than the printed interest expense")
    note = f"{local(candidate.facts[0].concept)} less finance-lease interest ({LEASE_INTEREST})"
    return from_facts(candidate.field, [*candidate.facts, lease], candidate.value - lease.value, Source.DERIVED,
                      f"{candidate.reason}; {note}" if candidate.reason else note, candidate.conflict,
                      signs=[1.0] * len(candidate.facts) + [-1.0])


def interest_expense(tree: FilingTree, period: str) -> List[Candidate]:
    """Interest on debt: the printed interest expense, less the finance-lease interest in it."""
    found = (_outermost_family("interest_expense", IS, INTEREST_EXPENSE)(tree, period)
             or _note_candidates("interest_expense", tree, INTEREST_EXPENSE, period))
    return [_without_lease_interest(tree, candidate, period) for candidate in found]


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
    weights = [signs.get(line.concept, 1.0) for line in lines]
    value = sum(weight * fact.value for weight, fact in zip(weights, facts))
    if len(lines) == 1:
        return from_facts(name, facts, value, Source.COMPANY_TAG, reason or "oriented by its calculation weight",
                          signs=weights)
    return from_facts(name, facts, value, Source.SUM,
                      reason or "the sum of " + ", ".join(local(line.concept) for line in lines),
                      conflict=any(period in line.conflicts for line in lines), signs=weights)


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


# ------------------------------------------------------------------------------------------------------------------
# Balance sheet
# ------------------------------------------------------------------------------------------------------------------
CASH = ("CashAndCashEquivalentsAtCarryingValue", "Cash", "CashAndDueFromBanks")
CASH_AND_RESTRICTED = ("CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",)
TRADE_RECEIVABLES = ("AccountsReceivableNetCurrent", "AccountsReceivableAfterAllowanceForCreditLossCurrent",
                     "AccountsReceivableExcludingAccruedInterestAfterAllowanceForCreditLossCurrent")
# The unclassified concept is the trade line only where the balance sheet prints it: in a note it is often a part.
PRINTED_TRADE_RECEIVABLES = TRADE_RECEIVABLES + ("AccountsReceivableNet",)
COMBINED_RECEIVABLES = ("ReceivablesNetCurrent", "AccountsNotesAndLoansReceivableNetCurrent",
                        "AccountsAndOtherReceivablesNetCurrent")
TRADE_PAYABLES = ("AccountsPayableCurrent", "AccountsPayableTradeCurrent")
COMBINED_PAYABLES = ("AccountsPayableAndAccruedLiabilitiesCurrent", "AccountsPayableAndAccruedLiabilitiesCurrentAndNoncurrent",
                     "AccountsPayableAndOtherAccruedLiabilitiesCurrent")


@dataclass(frozen=True)
class SplitWords:
    """Plain words that sort the parts a note prints of a line: `wanted` is what the field means, `not_wanted` anything
    else the line may hold. `concepts`: only facts whose tag carries one of these words are parts (none: any)."""

    field: str
    who: str
    wanted: Tuple[str, ...]
    not_wanted: Tuple[str, ...]
    concepts: Tuple[str, ...] = ()
    revenue_members: bool = False  # a part tagged with a member the filer reports revenue under is wanted


CUSTOMERS = SplitWords(
    "accounts_receivable", "customer", ("trade", "customer", "customers", "billed", "unbilled", "sales"),
    ("non trade", "nontrade", "contract asset", "contract assets", "insurance receivable", "insurance recoveries",
     "insurance recovery", "insurance recoverable", "joint interest", "joint interests", "joint interest billings",
     "sales tax", "sales taxes", "tax", "taxes", "notes", "note", "loan", "loans", "financing", "vendor", "vendors",
     "supplier", "suppliers", "rebate", "rebates", "related party", "related parties", "affiliate", "affiliates",
     "employee", "employees", "accrued interest", "interest receivable", "government", "grant", "grants", "derivative",
     "derivatives", "margin deposits", "disposed businesses"),
    concepts=("Receivable",), revenue_members=True)
SUPPLIERS = SplitWords(
    "accounts_payable", "supplier", ("trade", "accounts payable", "supply chain finance", "supplier finance",
                                     "supplier financing", "supplier", "suppliers", "vendor", "vendors"),
    ("non trade", "nontrade", "accrued", "accrual", "accruals", "employee", "employees", "compensation", "salaries",
     "wages", "payroll", "vacation", "benefits", "bonuses", "pension", "sales tax", "sales taxes", "tax", "taxes",
     "interest", "dividend", "dividends", "lease", "leases", "rent", "rents", "partner", "partners", "warranty",
     "warranties", "unearned", "deferred", "contract liability", "contract liabilities", "deposits", "customer",
     "customers", "derivative", "derivatives", "affiliate", "affiliates", "related party", "related parties", "rebate",
     "rebates", "incentives", "return", "returns", "royalty", "royalties", "marketing", "advertising", "insurance",
     "litigation", "legal", "casualty", "environmental", "restructuring", "contingent consideration", "debt", "notes",
     "loans", "borrowings", "overdraft", "overdrafts", "construction", "capital expenditures"))
OTHER_PARTS = ("other", "miscellaneous", "sundry")
ALLOWANCE_WORDS = ("Allowance",)
SEGMENT_AXIS = "StatementBusinessSegmentsAxis"
INVENTORY_TOTAL = ("InventoryNet",)
INVENTORY_WORDS = ("Inventor",)
SUPPLIES = ("MaterialsSuppliesAndOther", "OtherInventorySupplies")
NOT_INVENTORY_WORDS = ("Noncurrent", "Valuation", "LIFO", "Increase", "WriteDown", "Adjustment", "Allowance")
ASSETS_CURRENT = ("AssetsCurrent",)
LIABILITIES_CURRENT = ("LiabilitiesCurrent",)
ASSETS = ("Assets",)
PARENT_EQUITY = ("StockholdersEquity",)
EQUITY_WITH_MINORITY = ("StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",)
MINORITY = ("MinorityInterest",)
REDEEMABLE_MINORITY = ("RedeemableNoncontrollingInterestEquityCarryingAmount",
                       "RedeemableNoncontrollingInterestEquityCommonCarryingAmount",
                       "RedeemableNoncontrollingInterestEquityOtherCarryingAmount",
                       "RedeemableNoncontrollingInterestEquityPreferredCarryingAmount")
DEBT = ("CommercialPaper", "ShortTermBorrowings", "DebtCurrent", "LongTermDebtCurrent", "NotesAndLoansPayable",
        "NotesPayableCurrent", "LoansPayableCurrent", "OtherShortTermBorrowings", "ShortTermBankLoansAndNotesPayable",
        "LongTermDebtAndCapitalLeaseObligationsCurrent", "SecuredDebtCurrent", "ConvertibleNotesPayableCurrent",
        "LinesOfCreditCurrent", "LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities", "LongTermNotesAndLoans",
        "LongTermNotesPayable", "LongTermLoansPayable", "OtherLongTermDebtNoncurrent", "SecuredDebt", "UnsecuredDebt",
        "SeniorNotes", "ConvertibleNotesPayable", "ConvertibleDebtNoncurrent", "LongTermLineOfCredit",
        "SeniorLongTermNotes", "SecuredLongTermDebt", "UnsecuredLongTermDebt", "NotesPayable", "LoansPayable")
# A liability line named by these words is debt, whoever defined the tag; "OtherThan" names everything but the debt.
DEBT_WORDS = ("Debt", "Borrowing", "CommercialPaper", "NotesPayable", "LoansPayable", "NotesAndLoans")
NOT_DEBT_WORDS = ("Interest", "Issuance", "Cost", "Discount", "Premium", "Reserve", "Asset", "Securities", "Investment",
                  "Receivable", "Gain", "Loss", "Extinguishment", "Retirement", "Guarantee", "Covenant", "Fair", "Rate",
                  "Payments", "Proceeds", "Repayment", "Equity", "OtherThan")
# More words that make a printed liability line debt (in a note they also name limits, fees and terms).
LINE_DEBT_WORDS = ("LineOfCredit", "LinesOfCredit", "CreditFacilit", "Revolving", "TermLoan", "SeniorNotes",
                   "SubordinatedNotes", "ConvertibleNotes", "Debenture", "HomeLoanBank")
# Words of a liability line that may be borrowing: one that is not read as debt leaves the debt unknown.
MAY_BE_DEBT_WORDS = DEBT_WORDS + LINE_DEBT_WORDS + ("Loan", "Notes", "Bond", "Mortgage")
NEVER_BORROWED_WORDS = NOT_DEBT_WORDS + ("Servicing", "Commitment", "Derivative", "Customer", "Escrow", "Deposit",
                                         "Warrant")
# Parts of a name that hold a NOT_DEBT word and say nothing against debt: what the amount is net of, who owes it, its
# kind of rate or security.
DEBT_QUALIFIERS = re.compile(r"NetOf.*|VariableInterestEntit(y|ies)|AssetBacked|Corporate|(Fixed|Floating|Variable)Rate")
# Parts that make the amount something else than the plain balance (measured at fair value, interest included).
MIXED_DEBT = re.compile(r"(At|Of)?FairValue.*|(And|Including)(Accrued)?Interest.*")
CURRENT_WORDS = ("Current", "ShortTerm", "CommercialPaper")
# Debt balances a note tags beside the statement families (a debt line hidden inside another balance-sheet line).
DEBT_BALANCES = ("DebtInstrumentCarryingAmount", "DebtLongtermAndShorttermCombinedAmount", "LongTermDebtFairValue",
                 "DebtInstrumentFairValue", "LineOfCredit", "AdvancesFromFederalHomeLoanBanks", "JuniorSubordinatedNotes")
# The balance-sheet totals a "no debt" reading is anchored on (the year must be printed to say it has no debt).
LIABILITY_TOTALS = ("Liabilities", "LiabilitiesAndStockholdersEquity")
# Words of credit-line amounts that are available, not borrowed.
UNDRAWN_WORDS = ("Capacity", "Maximum", "Remaining", "Unused", "Available", "Undrawn")
LEASE_WORDS = ("CapitalLease", "FinanceLease")
LEASE_PARTS = ("FinanceLeaseLiabilityCurrent", "FinanceLeaseLiabilityNoncurrent")
# Largest disagreement, as a share of the debt read, between the removed finance leases and the leases the filing's
# own debt totals imply that is written down as a note instead of a gap (leases are a small part of most debt).
LEASE_MISMATCH_LIMIT = 0.02
# Largest share by which a debt total tagged in a note may differ from the sum of the balance sheet's debt lines (the
# note often gives the principal, before discounts and issuance costs).
DEBT_MISMATCH_LIMIT = 0.02
CURRENT_DEBT_PARTS = ("LongTermDebtCurrent", "ShortTermBorrowings", "CommercialPaper", "OtherShortTermBorrowings")
MARKETABLE = ("MarketableSecuritiesCurrent", "ShortTermInvestments", "OtherShortTermInvestments",
              "AvailableForSaleSecuritiesDebtSecuritiesCurrent", "DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent",
              "HeldToMaturitySecuritiesCurrent", "AvailableForSaleSecuritiesCurrent", "MarketableSecurities",
              "DebtSecuritiesCurrent", "AvailableForSaleSecuritiesDebtSecurities", "MarketableSecuritiesNoncurrent",
              "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
              "DebtSecuritiesAvailableForSaleExcludingAccruedInterestNoncurrent", "HeldToMaturitySecuritiesNoncurrent",
              "AvailableForSaleSecuritiesNoncurrent")
# Long-term investment lines that may mix marketable securities with private or equity-method stakes.
UNEXPLAINED_INVESTMENTS = ("LongTermInvestments", "OtherLongTermInvestments", "LongTermInvestmentsAndReceivablesNet",
                           "OtherInvestments", "Investments")
NONCURRENT_SECURITY_WORDS = ("Marketable", "AvailableForSale", "HeldToMaturity", "DebtSecurities")
PRIVATE_STAKE_WORDS = ("WithoutReadilyDeterminable", "EquityMethod", "NonMarketable", "Nonmarketable")
NOT_HOLDING_WORDS = PRIVATE_STAKE_WORDS + ("Derivative",)  # collateral of derivatives is a claim, not securities held
# Words that name marketable securities outright: such a line counts when it is a current asset.
CLEAR_SECURITIES_WORDS = ("MarketableSecurities", "HeldToMaturity", "AvailableForSale", "DebtSecurities")
# An asset line named by these words may be securities under a tag that MARKETABLE does not list.
MAY_BE_SECURITIES_WORDS = ("Securities", "Marketable", "HeldToMaturity", "AvailableForSale", "ShortTermInvestment",
                           "LongTermInvestment")
# Unless its name says otherwise: a total with the cash, restricted, lent or borrowed against, owed, or left out.
NOT_SECURITIES_WORDS = NOT_HOLDING_WORDS + ("Cash", "Restricted", "Resell", "Repurchase", "Borrowed", "Loaned",
                                            "Collateral", "Receivable", "OtherThan")


def _bs_first(tree: FilingTree, family, period: str) -> List[Line]:
    """The first family member (in family order) the balance sheet prints."""
    lines = _family_lines(tree, BS, family, period)
    for concept in family:
        hits = [line for line in lines if local(line.concept) == concept]
        if hits:
            return hits[:1]
    return []


def _tagged(tree: FilingTree, concept: str, period: str) -> List:
    """Undimensioned facts of the concept for the period, from any role, one per distinct value."""
    out, seen = [], set()
    for role in tree.roles.values():
        line = role.line(concept if ":" in concept else f"us-gaap:{concept}")
        fact = line_fact(line, period) if line is not None else None
        if fact is not None and round(fact.value) not in seen:
            seen.add(round(fact.value))
            out.append(fact)
    return out


def _tagged_any_period(tree: FilingTree, concept: str) -> bool:
    """The concept is tagged undimensioned as an instant for some date."""
    return any(f.period_start is None and not f.dimensions and f.value is not None
               for f in tree.facts_by_concept.get(f"us-gaap:{concept}", []))


def _single(tree: FilingTree, concept: str, period: str):
    facts = _tagged(tree, concept, period)
    return facts[0] if len(facts) == 1 else None


def _subtotal(name: str, family):
    def find(tree: FilingTree, period: str) -> List[Candidate]:
        return distinct(from_line(name, line, period) for line in _bs_first(tree, family, period))
    return find


def stockholders_equity(tree: FilingTree, period: str) -> List[Candidate]:
    """The parent's equity; printed only with minority interests inside, that total less the minority line."""
    hits = _bs_first(tree, PARENT_EQUITY, period)
    if hits:
        return distinct(from_line("stockholders_equity", line, period) for line in hits)
    totals = _bs_first(tree, EQUITY_WITH_MINORITY, period)
    if not totals:
        return []
    total = line_fact(totals[0], period)
    minority = [line_fact(line, period) for line in _bs_first(tree, MINORITY, period)]
    if not minority:
        return [from_line("stockholders_equity", totals[0], period, reason="no minority line printed: the total")]
    return [from_facts("stockholders_equity", [total] + minority, total.value - sum(f.value for f in minority),
                       Source.DERIVED, "total equity less the minority interests line",
                       signs=[1.0] + [-1.0] * len(minority))]


def cash_and_equivalents(tree: FilingTree, period: str) -> List[Candidate]:
    hits = _bs_first(tree, CASH, period)
    if hits:
        return distinct(from_line("cash_and_equivalents", line, period) for line in hits)
    company = [line for line in value_lines(_role(tree, BS), period)
               if is_company(line.concept) and has_words(line.concept, ("CashAndCashEquivalents",))
               and not has_words(line.concept, ("Restricted", "Investment", "Securities"))]
    if company:
        return distinct(from_line("cash_and_equivalents", line, period) for line in company[:1])
    return distinct(from_line("cash_and_equivalents", line, period,
                              reason="combined line: cash printed together with restricted cash, no split tagged")
                    for line in _bs_first(tree, CASH_AND_RESTRICTED, period))


def _broken_down(tree: FilingTree, concept: str, period: str) -> bool:
    """A note lists the combined line together with its parts."""
    for role in note_roles(tree):
        lines = value_lines(role, period)
        if any(line.concept == concept for line in lines) and len(lines) >= 3:
            return True
    return False


def _narrower(name: str, tree: FilingTree, combined: List[Line], trade_family, period: str,
              derive=None) -> List[Candidate]:
    """A combined line gives way to the narrower trade amount a note tags; with no split anywhere it is used and the
    reason says so; split in a note without a trade amount, it is a gap (no candidate)."""
    found = []
    for concept in trade_family:
        for fact in _tagged(tree, concept, period):
            found.append(from_facts(name, [fact], fact.value, Source.TAG,
                                    f"the combined line {local(combined[0].concept)} split: the trade amount"))
    if found:
        out, seen = [], set()
        for candidate in found:
            if round(candidate.value) not in seen:
                seen.add(round(candidate.value))
                out.append(candidate)
        return out
    if derive is not None:
        derived = derive(tree, period)
        if derived:
            return derived
    if _broken_down(tree, combined[0].concept, period):
        raise Unresolved(f"combined line {local(combined[0].concept)}: a note splits it but tags no trade amount")
    if any(_tagged_any_period(tree, concept) for concept in trade_family):
        raise Unresolved(f"combined line {local(combined[0].concept)}: the trade amount is tagged for another year "
                         "only; the combined line would not match it")
    return [from_line(name, combined[0], period, reason="combined line: no split tagged anywhere")]


def _printed_as_trade(line: Line, period: str, caption: str) -> bool:
    """A combined concept whose printed caption is the plain trade caption ("Accounts receivable, net")."""
    label = (line_fact(line, period).row_label or "").lower()
    label = re.sub(r"\(note[^)]*\)|[^a-z ]", " ", label)
    words = label.split()
    return " ".join(words[:2]) == caption and not set(words) & {"and", "notes", "other", "accrued", "loans"}


def _gross_less_allowance(tree: FilingTree, period: str) -> List[Candidate]:
    gross = _single(tree, "AccountsReceivableGrossCurrent", period)
    allowance = _single(tree, "AllowanceForDoubtfulAccountsReceivableCurrent", period)
    if gross is None or allowance is None:
        return []
    return [from_facts("accounts_receivable", [gross, allowance], gross.value - allowance.value, Source.DERIVED,
                       "trade receivables gross less the allowance", signs=[1.0, -1.0])]


def _words(text: str) -> str:
    """A label or tag name as plain lower-case words, padded so a phrase can be looked up whole."""
    text = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", text)
    return f" {' '.join(re.findall('[a-z]+', text.lower()))} "


def _named_kind(text: str, words: SplitWords) -> Optional[str]:
    """wanted | not wanted | other | unclear (words of both kinds); None when no word names it."""
    not_wanted = [phrase for phrase in words.not_wanted if f" {phrase} " in text]
    for phrase in sorted(not_wanted, key=len, reverse=True):
        text = text.replace(f" {phrase} ", " ")
    wanted = any(f" {phrase} " in text for phrase in words.wanted)
    if not_wanted:
        return "unclear" if wanted else "not wanted"
    if wanted:
        return "wanted"
    return "other" if any(f" {word} " in text for word in OTHER_PARTS) else None


def _part_kind(tree: FilingTree, fact: TreeFact, words: SplitWords) -> str:
    """What one printed part is: its printed label says it, else the name of its member or tag."""
    members = [local(member).removesuffix("Member") for member in fact.dimensions.values()]
    kind = (_named_kind(_words(fact.row_label), words)
            or _named_kind(" |".join(map(_words, members or [local(fact.concept)])), words))
    if kind is None and words.revenue_members and _tags_revenue(tree, set(fact.dimensions.values())):
        return "wanted"
    return kind or "unclear"


def _tags_revenue(tree: FilingTree, members: Set[str]) -> bool:
    """The filer reports revenue under one of these members: what it owes the filer is owed by customers."""
    return any(members & set(fact.dimensions.values())
               for concept in REVENUE for fact in tree.facts_by_concept.get(f"us-gaap:{concept}", []))


def _printed_parts(tree: FilingTree, line: Line, period: str,
                   words: SplitWords) -> List[Tuple[List[TreeFact], List[TreeFact]]]:
    """(parts, allowances) of every note table that prints the line's total and whose rows add up to it."""
    total = line_fact(line, period)
    total_words = ("Receivable",) if words is CUSTOMERS else ("Payable",)
    statement_chunks = {chunk.chunk_id for chunks in tree.statement_tables.values() for chunk in chunks}
    tables: Dict[str, List[TreeFact]] = {}
    for concept, facts in tree.facts_by_concept.items():
        if words.concepts and (not has_words(concept, words.concepts) or has_words(concept, ("Noncurrent",))):
            continue
        for fact in facts:
            if (fact.chunk_id and fact.chunk_id not in statement_chunks and fact.period_end == period
                    and fact.period_start is None and fact.value and has_unit(fact, "USD")
                    and not any(local(axis) == SEGMENT_AXIS for axis in fact.dimensions)):
                tables.setdefault(fact.chunk_id, []).append(fact)

    def same_total(fact: TreeFact) -> bool:
        return (not fact.dimensions and has_words(fact.concept, total_words)
                and not has_words(fact.concept, ALLOWANCE_WORDS)
                and abs(fact.value - total.value) <= tolerance([fact.decimals, total.decimals]))

    found = []
    for facts in tables.values():
        if not any(same_total(fact) for fact in facts):
            continue
        by_member = {fact.concept for fact in facts if fact.dimensions}
        allowances = [fact for fact in facts if has_words(fact.concept, ALLOWANCE_WORDS)]
        # an undimensioned amount of a concept also printed by member is those members' subtotal
        parts = [fact for fact in facts if fact not in allowances and not same_total(fact)
                 and (fact.dimensions or fact.concept not in by_member)]
        # one label on several parts: the split runs across columns, not rows ("Other" may head several rows)
        labels = [fact.row_label for fact in parts if _named_kind(_words(fact.row_label), words) != "other"]
        if len(parts) < 2 or len(set(labels)) < len(labels):
            continue
        left = total.value - sum(f.value for f in parts) + sum(abs(f.value) for f in allowances)
        if abs(left) <= tolerance([f.decimals for f in [total, *parts, *allowances]]):
            found.append((parts, allowances))
    return found


def _split_by_a_note(tree: FilingTree, line: Line, period: str, words: SplitWords) -> List[Candidate]:
    """What customers owe, or suppliers are owed, when a note splits the printed line and shows that it holds more than
    that. A part that cannot be named is a gap; a line whose parts are all wanted (or an unspecified "other") gives no
    candidate: it stays whole."""
    out = []
    for parts, allowances in _printed_parts(tree, line, period, words):
        kinds = [(_part_kind(tree, part, words), part) for part in parts]
        of = lambda *names: [part for kind, part in kinds if kind in names]
        named = lambda facts: ", ".join(f.row_label or local(f.concept) for f in facts)
        if of("unclear"):
            raise Unresolved(f"a note splits {local(line.concept)} into parts that cannot all be named as {words.who} "
                             f"balances or not: {named(of('unclear'))}")
        if not of("not wanted"):
            continue
        if not of("wanted"):
            raise Unresolved(f"a note splits {local(line.concept)} but names no {words.who} part: {named(parts)}")
        value = sum(f.value for f in of("wanted")) - sum(abs(f.value) for f in allowances)
        less = ", less the allowance" if allowances else ""
        out.append(from_facts(words.field, of("wanted") + allowances, value, Source.DERIVED,
                              f"the {words.who} parts of a note's split{less}; left out: "
                              f"{named(of('not wanted', 'other'))}",
                              signs=[1.0] * len(of("wanted")) + [-1.0 if f.value > 0 else 1.0 for f in allowances]))
    return distinct(out)


def accounts_receivable(tree: FilingTree, period: str) -> List[Candidate]:
    hits = _bs_first(tree, PRINTED_TRADE_RECEIVABLES, period)
    split = _split_by_a_note(tree, hits[0], period, CUSTOMERS) if hits else []
    if split:
        return split
    if hits:
        return distinct(from_line("accounts_receivable", line, period) for line in hits)
    combined = _bs_first(tree, COMBINED_RECEIVABLES, period)
    if combined and _printed_as_trade(combined[0], period, "accounts receivable"):
        split = _split_by_a_note(tree, combined[0], period, CUSTOMERS)
        if split:
            return split
        return [from_line("accounts_receivable", combined[0], period, reason="printed as accounts receivable")]
    if combined:
        return _narrower("accounts_receivable", tree, combined, TRADE_RECEIVABLES, period, _gross_less_allowance)
    company = [line for line in value_lines(_role(tree, BS), period)
               if is_company(line.concept) and has_words(line.concept, ("AccountsReceivable", "TradeReceivable"))
               and not has_words(line.concept, ("Noncurrent", "Notes", "Finance", "Other"))]
    return distinct(from_line("accounts_receivable", line, period) for line in company[:1])


def accounts_payable(tree: FilingTree, period: str) -> List[Candidate]:
    hits = _bs_first(tree, TRADE_PAYABLES, period)
    split = _split_by_a_note(tree, hits[0], period, SUPPLIERS) if hits else []
    if split:
        return split
    if hits:
        return distinct(from_line("accounts_payable", line, period) for line in hits)
    combined = _bs_first(tree, COMBINED_PAYABLES, period)
    if combined and _printed_as_trade(combined[0], period, "accounts payable"):
        split = _split_by_a_note(tree, combined[0], period, SUPPLIERS)
        if split:
            return split
        return [from_line("accounts_payable", combined[0], period, reason="printed as accounts payable")]
    if combined:
        return _narrower("accounts_payable", tree, combined, TRADE_PAYABLES, period,
                         lambda tree, period: _split_by_a_note(tree, combined[0], period, SUPPLIERS))
    return []


def inventories(tree: FilingTree, period: str) -> List[Candidate]:
    hits = _bs_first(tree, INVENTORY_TOTAL, period)
    if hits:
        return distinct(from_line("inventories", line, period) for line in hits)
    lines = [line for line in value_lines(_role(tree, BS), period)
             if has_words(line.concept, INVENTORY_WORDS) and not has_words(line.concept, NOT_INVENTORY_WORDS)]
    if lines:
        return distinct([_summed("inventories", _role(tree, BS), lines, period)])
    return distinct(from_line("inventories", line, period, reason="materials and supplies: the filer's inventory")
                    for line in _bs_first(tree, SUPPLIES, period))


def _minority_shown_elsewhere(tree: FilingTree, period: str) -> bool:
    """Minority owners the filing shows outside the balance-sheet lines: a minority fact, or an equity member."""
    for name in MINORITY + REDEEMABLE_MINORITY:
        if any(f.value for f in _tagged(tree, name, period)):
            return True
    for concept in PARENT_EQUITY + EQUITY_WITH_MINORITY:
        for fact in tree.facts_by_concept.get(f"us-gaap:{concept}", []):
            if (fact.period_end == period and fact.period_start is None and fact.value
                    and any("Noncontrolling" in member for member in fact.dimensions.values())):
                return True
    return False


def noncontrolling_interests(tree: FilingTree, period: str) -> List[Candidate]:
    """Minority interests in equity plus redeemable (mezzanine) ones, each line once; 0 for a filer with none."""
    lines = _bs_first(tree, MINORITY, period) + [line for line in _family_lines(tree, BS, REDEEMABLE_MINORITY, period)]
    if lines:
        return distinct([_summed("noncontrolling_interests", _role(tree, BS), lines, period)])
    parent = _bs_first(tree, PARENT_EQUITY, period) or _bs_first(tree, EQUITY_WITH_MINORITY, period)
    total = _bs_first(tree, EQUITY_WITH_MINORITY, period)
    if not parent:
        return []
    if _minority_shown_elsewhere(tree, period):
        raise Unresolved("minority interests shown outside the balance-sheet lines")
    parent_fact = line_fact(parent[0], period)
    if total and abs(line_fact(total[0], period).value - parent_fact.value) > 0.5:
        raise Unresolved("total equity differs from the parent's but no minority line is printed")
    return [from_facts("noncontrolling_interests", [parent_fact], 0.0, Source.DERIVED,
                       "no minority interests: no line, total equity is the parent's")]


def _names_debt(concept: str, words: Tuple[str, ...] = DEBT_WORDS) -> bool:
    name = DEBT_QUALIFIERS.sub("", local(concept))
    return has_words(name, words) and not has_words(name, NOT_DEBT_WORDS)


def _may_name_debt(concept: str) -> bool:
    name = MIXED_DEBT.sub("", DEBT_QUALIFIERS.sub("", local(concept)))
    return has_words(name, MAY_BE_DEBT_WORDS) and not has_words(name, NEVER_BORROWED_WORDS)


def _liability_lines(tree: FilingTree, period: str) -> Tuple[List[Line], List[Line], bool]:
    """(lines, segment-only lines) of debt on the balance sheet's liability side, and whether it has a current
    section. Raises `Unresolved` when another line there may be borrowing: the debt read would leave it out."""
    role = _role(tree, BS)
    if role is None:
        return [], [], False
    equity_side = set()
    for concept in PARENT_EQUITY + EQUITY_WITH_MINORITY:
        equity_side |= {line.concept for _, line in _calc_section(role, f"us-gaap:{concept}")}
    assets_side = {line.concept for _, line in _calc_section(role, "us-gaap:Assets")}

    def is_debt(line: Line) -> bool:
        if line.concept in equity_side or line.concept in assets_side:
            return False
        return in_family(line, DEBT) or _names_debt(line.concept, DEBT_WORDS + LINE_DEBT_WORDS)

    printed = [line for line in value_lines(role, period) if is_debt(line)]
    segment_only = [line for line in role.lines if is_debt(line) and line_fact(line, period) is None
                    and any(period in by_period for by_period in line.members.values())]
    read = {line.concept for line in printed + segment_only}
    inside = {line.concept for concept in read for _, line in _calc_section(role, concept)}
    concepts = [line.concept for line in role.lines]
    start = concepts.index("us-gaap:Assets") + 1 if "us-gaap:Assets" in concepts else 0
    for line in role.lines[start:]:
        if (line.concept in read | inside | equity_side | assets_side or not _may_name_debt(line.concept)
                or read & {part.concept for _, part in _calc_section(role, line.concept)}):  # a total over the debt read
            continue
        fact = line_fact(line, period)
        amounts = [fact] if fact is not None else [f[period] for f in line.members.values() if period in f]
        if any(amount.value for amount in amounts):
            raise Unresolved(f"{local(line.concept)} on the balance sheet may be borrowing, and is not read as debt")
    has_current = role.line("us-gaap:LiabilitiesCurrent") is not None
    return printed, segment_only, has_current


def _current_liability_concepts(role: Role) -> Set[str]:
    """The lines under current liabilities: its calculation section, else the presentation (the lines nested under
    the total, else printed between the assets total and it)."""
    section = {line.concept for _, line in _calc_section(role, "us-gaap:LiabilitiesCurrent")}
    if section:
        return section
    total = role.line("us-gaap:LiabilitiesCurrent")
    nested, stack = set(), list(total.children)
    while stack:
        child = stack.pop()
        nested.add(child.concept)
        stack += child.children
    if nested:
        return nested
    concepts = [line.concept for line in role.lines]
    end = concepts.index(total.concept)
    start = max((i for i, c in enumerate(concepts[:end]) if c == "us-gaap:Assets"), default=-1)
    return set(concepts[start + 1:end])


def _is_current(role: Role, line: Line, has_current: bool) -> bool:
    if has_current:
        return line.concept in _current_liability_concepts(role)
    return has_words(line.concept, CURRENT_WORDS) and not has_words(line.concept, ("Noncurrent",))


def _without_totals(role: Role, lines: List[Line], has_current: bool, period: str) -> List[Line]:
    """The debt lines without a printed total over both current and non-current ones, so that no part is counted twice.
    Raises `Unresolved` when such a total does not add up, is not linked to its parts, or stands alone where the
    balance sheet does not say what part of it is current."""
    out = list(lines)
    for line in lines:
        inside = {part.concept for _, part in _calc_section(role, line.concept)}
        parts = [other for other in lines if other.concept in inside]
        if len({_is_current(role, part, has_current) for part in parts}) == 2:
            if not _adds_up(role, line, period):
                raise Unresolved(f"{local(line.concept)} is a total of debt lines that do not add up to it")
            out.remove(line)
    for line in outermost(role, out):
        if not has_current and has_words(line.concept, ("ShortTerm",)) and has_words(line.concept, ("LongTerm",)):
            raise Unresolved(f"{local(line.concept)} holds short-term and long-term debt in one amount")
        others = [line_fact(other, period) for other in outermost(role, out) if other is not line]
        fact = line_fact(line, period)
        if len(others) < 2 or fact is None or any(other is None for other in others):
            continue
        if (abs(fact.value - sum(other.value for other in others)) <= tolerance([f.decimals for f in [fact] + others])
                and not _in_a_sum_that_holds(role, line, period)):
            raise Unresolved(f"{local(line.concept)} looks like the total of the other debt lines, and the filing "
                             "does not link it to them")
    return out


def _debt_tagged_anywhere(tree: FilingTree, period: str) -> List[str]:
    """The debt concepts the filing tags with a non-zero amount at the date, in any role or dimension (notes
    included): debt that may sit inside another balance-sheet line. Credit-line capacity is not a debt amount, nor is
    anything not in dollars (a number of loans, a rate, a conversion price)."""
    found = []
    for concept, facts in tree.facts_by_concept.items():
        name = local(concept)
        debt = (name in DEBT + DEBT_BALANCES
                or (is_company(concept) and _names_debt(concept)))
        if not debt or has_words(concept, UNDRAWN_WORDS):
            continue
        if any(f.period_start is None and f.period_end == period and f.value and has_unit(f, "USD") for f in facts):
            found.append(name)
    return sorted(found)


def _facts_of(line: Line, period: str, segment_facts: Dict[str, List[TreeFact]]) -> List[TreeFact]:
    """The line's own fact, or (printed only by segment) the segment facts that add up to it."""
    return segment_facts.get(line.concept) or [line_fact(line, period)]


def _segment_sums(tree: FilingTree, role: Role, segment_only: List[Line], period: str) -> Dict[str, List[TreeFact]]:
    """concept -> the segment facts of each debt line the balance sheet prints only by segment. The segments are the
    ones printed in the balance-sheet table itself, on one axis (a note that tags a segment again is never added), and
    are used only when the line's calculation total adds up with their sum; else the debt cannot be read whole."""
    if not segment_only:
        return {}
    table = {chunk.chunk_id for chunk in tree.statement_tables.get(BS, [])}
    out: Dict[str, List[TreeFact]] = {}
    for line in segment_only:
        facts = [by_period[period] for by_period in line.members.values()
                 if period in by_period and by_period[period].chunk_id in table]
        if not facts or len({axis for f in facts for axis in f.dimensions}) != 1:
            raise Unresolved(f"debt printed only by segment: {local(line.concept)} (no one set of segments printed "
                             f"on the balance sheet)")
        out[line.concept] = facts
    for line in segment_only:
        parent = next((p for p in role.lines if any(child == line.concept for _, child in calc_children(role, p.concept))),
                      None)
        total = line_fact(parent, period) if parent is not None else None
        terms = []
        for weight, child in (calc_children(role, parent.concept) if total is not None else ()):
            child_line = role.line(child)
            facts = out.get(child) or ([line_fact(child_line, period)] if child_line is not None else [None])
            if any(f is None for f in facts):
                terms = None
                break
            terms.append((weight, facts))
        if not terms:
            raise Unresolved(f"debt printed only by segment: {local(line.concept)} (no total to check the segments)")
        value = sum(weight * sum(f.value for f in facts) for weight, facts in terms)
        decimals = [total.decimals] + [f.decimals for _, facts in terms for f in facts]
        if abs(value - total.value) > tolerance(decimals):
            raise Unresolved(f"debt printed only by segment: {local(line.concept)} (the segments do not add up to "
                             f"{local(parent.concept)})")
    return out


def _named_lease_lines(tree: FilingTree, debt_lines: List[Line], period: str) -> Dict[str, str]:
    """Lease part -> the balance-sheet line the filing says holds it, for the current and the non-current finance
    leases. Empty unless both parts are tagged and each is given one line: a debt line read here, or another single
    line of the balance sheet (a total such as current liabilities does not say where the part is)."""
    role = _role(tree, BS)
    debt = {local(line.concept) for line in debt_lines}
    out = {}
    for part in LEASE_PARTS:
        lines = tree.named_lines.get((part, period), ())
        if len(lines) != 1 or _single(tree, part, period) is None:
            return {}
        if lines[0] not in debt:
            line = role.line(lines[0])
            if line is None or line_fact(line, period) is None or line.calculation:
                return {}
        out[part] = lines[0]
    return out


def _lease_free(tree: FilingTree, lines: List[Line], all_lease_lines: int, current: bool, period: str,
                name: str, segment_facts: Optional[Dict[str, List[TreeFact]]] = None,
                named: Optional[Dict[str, str]] = None) -> Optional[Candidate]:
    """The lines added up, less the finance-lease liability a line includes when the filing tags it apart; a line
    printed only by segment counts as the sum of its segments. `named`: the line the filing gives for each lease part
    (`_named_lease_lines`); empty, the leases are taken out of the lines whose tag says that they include them."""
    role = _role(tree, BS)
    lines = outermost(role, lines)
    if not lines:
        return None
    segment_facts = segment_facts or {}
    facts = [f for line in lines for f in _facts_of(line, period, segment_facts)]
    signs = [1.0] * len(facts)
    value = sum(f.value for f in facts)
    notes = [f"{local(line.concept)} printed only by segment: the segments added up" for line in lines
             if line.concept in segment_facts]
    cautions = []
    for line in lines if named else ():
        for lease in (_single(tree, part, period) for part, at in named.items() if at == local(line.concept)):
            value -= lease.value
            facts.append(lease)
            signs.append(-1.0)
            notes.append(f"{local(line.concept)} less the finance leases the filing says are in it "
                         f"({local(lease.concept)})")
    for line in lines if not named else ():
        if not has_words(line.concept, LEASE_WORDS):
            continue
        whole = all_lease_lines == 1 or has_words(line.concept, ("IncludingCurrentMaturities",))
        options = (["FinanceLeaseLiability"] if whole else []) + (
            ["FinanceLeaseLiabilityCurrent"] if current else ["FinanceLeaseLiabilityNoncurrent"])
        if all_lease_lines == 1 and not has_words(line.concept, ("IncludingCurrentMaturities",)):
            options.append("FinanceLeaseLiabilityCurrent" if current else "FinanceLeaseLiabilityNoncurrent")
        lease = next((f for f in (_single(tree, concept, period) for concept in options) if f is not None), None)
        if lease is None:
            cautions.append(f"{local(line.concept)} includes finance leases; no lease amount tagged, used as printed")
            continue
        value -= lease.value
        facts.append(lease)
        signs.append(-1.0)
        notes.append(f"{local(line.concept)} less finance leases ({local(lease.concept)})")
    source = Source.TAG if len(facts) == 1 else Source.SUM
    if len(facts) == 1 and is_company(lines[0].concept):
        source = Source.COMPANY_TAG
    reason = "; ".join(notes) or (", ".join(local(line.concept) for line in lines) if len(lines) > 1 else "")
    return from_facts(name, facts, value, source, reason,
                      conflict=any(period in line.conflicts for line in lines), signs=signs, caution="; ".join(cautions))


def _with_caution(candidate: Optional[Candidate], caution: str) -> Optional[Candidate]:
    """The candidate with the caution added, when it removed finance leases."""
    if candidate is None or not any(has_words(f.concept, ("FinanceLeaseLiability",)) for f in candidate.facts):
        return candidate
    return replace(candidate, caution="; ".join(text for text in (candidate.caution, caution) if text))


def _check_leases(tree: FilingTree, found: List[Candidate], period: str) -> str:
    """The lease amounts taken out must add up among themselves (current + non-current = the whole, when all three are
    tagged). A disagreement with the leases the filing's own totals imply (debt with leases less `LongTermDebt`) is a
    caution, not a gap, up to LEASE_MISMATCH_LIMIT of the debt read: filers tag `LongTermDebt` for different amounts (the
    note's total debt with the leases inside, the principal of the maturity table). Returns the caution ("" when none)."""
    removed = [f for c in found for f in c.facts if has_words(f.concept, ("FinanceLeaseLiability",))]
    if not removed:
        return ""
    parts = [_single(tree, concept, period) for concept in LEASE_PARTS]
    whole = _single(tree, "FinanceLeaseLiability", period)
    if whole is not None and all(p is not None for p in parts):
        if abs(whole.value - sum(p.value for p in parts)) > tolerance([whole.decimals] + [p.decimals for p in parts]):
            raise Unresolved("the tagged finance-lease amounts do not add up (current + non-current is not the whole)")
    with_leases = _single(tree, "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities", period)
    debt_alone = _single(tree, "LongTermDebt", period)
    if with_leases is None or debt_alone is None:
        return ""
    implied = with_leases.value - debt_alone.value
    taken = sum(f.value for f in removed)
    gap = abs(implied - taken)
    if gap <= tolerance([with_leases.decimals, debt_alone.decimals] + [f.decimals for f in removed]):
        return ""
    read = sum(c.value for c in found) + taken
    if read <= 0 or gap > LEASE_MISMATCH_LIMIT * read:
        raise Unresolved("the tagged finance-lease amount does not match the leases the debt totals imply")
    return ("the debt totals imply other finance leases than the lease tags; the lease tags (which add up) are "
            "removed")


def _debt(tree: FilingTree, period: str) -> Tuple[Optional[Candidate], Optional[Candidate]]:
    """(short-term, long-term) borrowings on the balance sheet; (None, None) when they cannot be read whole."""
    printed, segment_only, has_current = _liability_lines(tree, period)
    role = _role(tree, BS)
    segment_facts = _segment_sums(tree, role, segment_only, period)
    printed = printed + [line for line in {l.concept: l for l in reversed(segment_only)}.values()
                         if line.concept in segment_facts]  # each concept once (its first line)
    if not printed:
        anchor = next((line_fact(line, period) for line in _bs_first(tree, LIABILITY_TOTALS, period)), None)
        if anchor is None:
            return None, None  # the balance sheet does not print the year: nothing to read
        tagged = _debt_tagged_anywhere(tree, period)
        if tagged:
            raise Unresolved("no debt line on the balance sheet, but the filing tags debt: " + ", ".join(tagged))
        reason = "no debt line on the balance sheet and no debt tagged anywhere in the filing"
        return (from_facts("short_term_debt", [anchor], 0.0, Source.DERIVED, reason),
                from_facts("long_term_debt", [anchor], 0.0, Source.DERIVED, reason))
    printed = _without_totals(role, printed, has_current, period)
    current = [line for line in printed if _is_current(role, line, has_current)]
    noncurrent = [line for line in printed if line not in current]
    lease_lines = sum(has_words(line.concept, LEASE_WORDS) for line in outermost(role, printed))
    named = _named_lease_lines(tree, outermost(role, current) + outermost(role, noncurrent), period)
    short = _lease_free(tree, current, lease_lines, True, period, "short_term_debt", segment_facts, named)
    long = _lease_free(tree, noncurrent, lease_lines, False, period, "long_term_debt", segment_facts, named)
    caution = _check_leases(tree, [c for c in (short, long) if c is not None], period)
    if caution:
        short, long = (_with_caution(c, caution) for c in (short, long))
    if long is None:
        if any(_tagged(tree, "LongTermDebtNoncurrent", period)):
            raise Unresolved("non-current debt is tagged but no balance-sheet line prints it")
        anchor = _facts_of(current[0], period, segment_facts)[0]
        long = from_facts("long_term_debt", [anchor], 0.0, Source.DERIVED, "no non-current debt line or tag")
    if short is None:
        short = _current_from_tags(tree, long, period)
        if short is None:
            raise Unresolved("no current debt line and no current part tagged")
    return short, long


def whole_debt(tree: FilingTree, period: str) -> Candidate:
    """All borrowings of a balance sheet with no current section: the sum of its debt lines, whatever part of each is
    due within a year. Raises `Unresolved` unless every line is read whole, each is a term of a printed total its
    printed terms add up to (no subtotal is counted beside its parts), no other liability line may be borrowing
    (`_liability_lines`), and the filing tags no debt part that the sheet does not print and no other debt total."""
    printed, segment_only, has_current = _liability_lines(tree, period)
    role = _role(tree, BS)
    if has_current or not printed or segment_only:
        raise Unresolved("not a balance sheet without a current section that prints its debt lines")
    lines = outermost(role, printed)
    unproven = [local(line.concept) for line in lines if not _in_a_sum_that_holds(role, line, period)]
    if unproven or any(period in line.conflicts or line_fact(line, period).value < 0 for line in lines):
        raise Unresolved("the balance sheet's debt lines are not proven whole: " + ", ".join(unproven or ["a line's amount"]))
    current = [line for line in lines if _is_current(role, line, has_current)]
    noncurrent = [line for line in lines if line not in current]
    lease_lines = sum(has_words(line.concept, LEASE_WORDS) for line in lines)
    named = _named_lease_lines(tree, lines, period)
    short = _lease_free(tree, current, lease_lines, True, period, "total_debt", named=named)
    long = _lease_free(tree, noncurrent, lease_lines, False, period, "total_debt", named=named)
    parts = [part for part in (short, long) if part is not None]
    cautions = [*(part.caution for part in parts), _check_leases(tree, parts, period)]
    on_sheet = [_is_current(role, line, has_current) for line in printed]  # a subtotal's own parts count as printed
    if all(on_sheet) and any(_tagged(tree, "LongTermDebtNoncurrent", period)):
        raise Unresolved("non-current debt is tagged but no balance-sheet line prints it")
    unprinted = _current_from_tags(tree, long, period) if not any(on_sheet) else None
    if unprinted is not None and unprinted.value:
        raise Unresolved("current debt is tagged, and the balance sheet does not say whether its debt lines hold it")
    _check_tagged_totals(tree, sum(line_fact(line, period).value for line in lines), period)
    signed = [pair for part in parts for pair in part.parts]
    return from_facts("total_debt", [fact for _, fact in signed], sum(part.value for part in parts), Source.SUM,
                      "the sum of the balance sheet's debt lines", signs=[sign for sign, _ in signed],
                      caution="; ".join(text for text in cautions if text))


def _check_tagged_totals(tree: FilingTree, printed: float, period: str) -> None:
    """The debt totals tagged in the notes must not contradict the balance sheet's debt lines: `LongTermDebt` may leave
    out short-term borrowings, so only more than the lines is a contradiction; the combined amount must match."""
    room = DEBT_MISMATCH_LIMIT * abs(printed)
    for concept, both_ways in (("LongTermDebt", False), ("DebtLongtermAndShorttermCombinedAmount", True)):
        for fact in _tagged(tree, concept, period):
            gap = fact.value - printed
            if gap > room or (both_ways and -gap > room):
                raise Unresolved(f"the tagged {concept} does not match the sum of the balance sheet's debt lines")


def _adds_up(role: Role, parent: Line, period: str) -> bool:
    """The terms printed for the period add up to the printed total."""
    total = line_fact(parent, period)
    found = [(weight, role.line(child)) for weight, child in calc_children(role, parent.concept)]
    terms = [(weight, line_fact(child, period)) for weight, child in found if child is not None]
    terms = [(weight, fact) for weight, fact in terms if fact is not None]
    if total is None or not terms:
        return False
    gap = abs(sum(weight * fact.value for weight, fact in terms) - total.value)
    return gap <= tolerance([total.decimals] + [fact.decimals for _, fact in terms])


def _in_a_sum_that_holds(role: Role, line: Line, period: str) -> bool:
    """The line is a term of a printed total that the terms printed for the period add up to."""
    return any(line.concept in {child for _, child in calc_children(role, parent.concept)}
               and _adds_up(role, parent, period) for parent in role.lines)


def _current_from_tags(tree: FilingTree, long: Candidate, period: str) -> Optional[Candidate]:
    """No current debt line: none is current when the tagged long-term debt total equals the non-current line;
    else the current parts the filing tags (current maturities, short-term borrowings, paper)."""
    totals = _tagged(tree, "LongTermDebt", period)
    if any(abs(f.value - long.value) <= tolerance([f.decimals, long.decimals]) + 0.5 for f in totals):
        return from_facts("short_term_debt", list(long.facts), 0.0, Source.DERIVED,
                          "no current debt line; the long-term debt total equals the non-current line")
    debt_current = _single(tree, "DebtCurrent", period)
    if debt_current is not None:
        return from_facts("short_term_debt", [debt_current], debt_current.value, Source.TAG,
                          "no current debt line on the balance sheet: the tagged current debt")
    parts = [f for f in (_single(tree, concept, period) for concept in CURRENT_DEBT_PARTS)
             if f is not None and f.concept not in long.concepts]  # never count a line already in long-term debt
    if not parts:
        return None
    return from_facts("short_term_debt", parts, sum(f.value for f in parts), Source.SUM,
                      "no current debt line on the balance sheet: the tagged current parts")


def short_term_debt(tree: FilingTree, period: str) -> List[Candidate]:
    short, long = _debt(tree, period)
    return [short] if short is not None and long is not None else []


def long_term_debt(tree: FilingTree, period: str) -> List[Candidate]:
    short, long = _debt(tree, period)
    return [long] if short is not None and long is not None else []


def marketable_securities(tree: FilingTree, period: str) -> List[Candidate]:
    """Current plus non-current marketable securities and short-term investments; a long-term investment line the
    statements do not break down, a line that may be securities under another tag, or securities a note places in
    lines no statement shows, make it unknown."""
    role = _role(tree, BS)
    lines = value_lines(role, period)
    unexplained = [line for line in lines if in_family(line, UNEXPLAINED_INVESTMENTS)]
    if unexplained:
        raise Unresolved(f"{local(unexplained[0].concept)}: a long-term investment line the statements do not break "
                         "down")
    unlisted = _unlisted_securities(role, period)
    if unlisted:
        raise Unresolved(f"{local(unlisted[0].concept)} on the balance sheet may be marketable securities, and is not "
                         "read as such")
    picked = _marketable_lines(role, period)
    in_notes = _noncurrent_securities_in_notes(tree, picked, period)
    if in_notes:
        raise Unresolved(f"a note places securities ({local(in_notes[0].concept)}) in lines no statement shows")
    located = _securities_in_other_lines(tree, period)
    if located:
        raise Unresolved(f"securities ({local(located[0][1].concept)}) sit inside other balance-sheet lines")
    return distinct([_summed("marketable_securities", role, picked, period)]) if picked else []


def _marketable_lines(role: Role, period: str) -> List[Line]:
    """The balance-sheet lines tagged and printed as marketable securities or short-term investments, and the current
    assets whose tag names marketable securities outright."""
    current = {line.concept for _, line in _calc_section(role, "us-gaap:AssetsCurrent")}

    def is_marketable(line: Line) -> bool:
        if in_family(line, MARKETABLE):
            return True
        if is_company(line.concept) and has_words(line.concept, ("MarketableSecurities",)):
            return not has_words(line.concept, ("NonMarketable", "Nonmarketable"))
        named = local(line.concept) == "EquitySecuritiesFvNi" or has_words(line.concept, CLEAR_SECURITIES_WORDS)
        return bool(line.concept in current and named and not has_words(line.concept, NOT_SECURITIES_WORDS)
                    and line_fact(line, period).value)

    picked = [line for line in value_lines(role, period) if is_marketable(line)]
    return [line for line in picked if not _printed_as_private(line, period)]


def _printed_as_private(line: Line, period: str) -> bool:
    return "non-marketable" in (line_fact(line, period).row_label or "").lower()


def _unlisted_securities(role: Role, period: str) -> List[Line]:
    """The printed asset lines that may be securities, and that neither MARKETABLE nor UNEXPLAINED_INVESTMENTS covers."""
    covered = {line.concept for line in _marketable_lines(role, period)
               + [line for line in value_lines(role, period) if in_family(line, UNEXPLAINED_INVESTMENTS)]}
    covered |= {part.concept for concept in covered for _, part in _calc_section(role, concept)}
    concepts = [line.concept for line in role.lines]
    end = concepts.index("us-gaap:Assets") if "us-gaap:Assets" in concepts else 0
    assets = {line.concept for _, line in _calc_section(role, "us-gaap:Assets")} or set(concepts[:end])
    found = [line for line in value_lines(role, period) if line.concept in assets - covered
             and has_words(line.concept, MAY_BE_SECURITIES_WORDS) and not has_words(line.concept, NOT_SECURITIES_WORDS)
             and line_fact(line, period).value and not _printed_as_private(line, period)]
    known = covered | {line.concept for line in found}  # a total over lines already named adds nothing
    return [line for line in found if not known & {part.concept for _, part in _calc_section(role, line.concept)}]


def _noncurrent_securities_in_notes(tree: FilingTree, on_sheet: List[Line], period: str) -> List[TreeFact]:
    """Non-current securities only a note gives an amount for."""
    printed = {line.concept for line in on_sheet}
    facts = [line_fact(line, period) for note_role in note_roles(tree) for line in value_lines(note_role, period)
             if has_words(line.concept, ("Noncurrent",)) and has_words(line.concept, NONCURRENT_SECURITY_WORDS)
             and line.concept not in printed]
    return [fact for fact in facts if fact.value and has_unit(fact, "USD")]


def _securities_in_other_lines(tree: FilingTree, period: str) -> List[Tuple[str, TreeFact]]:
    """(balance-sheet location member, fact) of each marketable security a note locates inside an "other" or
    non-current line rather than a marketable-securities line; private and equity-method stakes are out anyway."""
    found = []
    for concept, facts in tree.facts_by_concept.items():
        if not has_words(concept, ("Securities", "Marketable")) or has_words(concept, NOT_HOLDING_WORDS):
            continue
        for fact in facts:
            if fact.period_end != period or fact.period_start is not None or not fact.value or not has_unit(fact, "USD"):
                continue
            for axis, member in fact.dimensions.items():
                if "BalanceSheetLocation" in axis and has_words(member, ("Other", "Noncurrent", "LongTerm")):
                    found.append((local(member), fact))
    return found


@dataclass(frozen=True)
class SecuritiesApart:
    """The securities of a balance sheet whose whole amount cannot be read: `clear`, the lines printed as marketable
    added up (None when there is none, or one cannot be read), and `unclear`, (words, amount, whether it is a minimum)
    of each amount that may hold more of them."""

    clear: Optional[Candidate]
    unclear: Tuple[Tuple[str, float, bool], ...]


def securities_apart(tree: FilingTree, period: str) -> SecuritiesApart:
    """What `marketable_securities` found, line by line, when it calls the field unknown."""
    role = _role(tree, BS)
    if role is None:
        return SecuritiesApart(None, ())
    lines = _marketable_lines(role, period)
    clear = _summed("marketable_securities", role, lines, period, "the lines printed as marketable") if lines else None
    unexplained = [line for line in value_lines(role, period) if in_family(line, UNEXPLAINED_INVESTMENTS)]
    unclear = [(_printed_name(line_fact(line, period)), line_fact(line, period).value, False)
               for line in unexplained + _unlisted_securities(role, period)]
    places: Dict[str, float] = {}  # a note splits one amount by level or type: its largest part is a safe minimum
    for member, fact in _securities_in_other_lines(tree, period):
        if not (unexplained and has_words(member, ("Investments",))):  # that line is already named with its whole amount
            name = f"securities a note places in {_spaced(member.removesuffix('Member'))}"
            places[name] = max(places.get(name, 0.0), fact.value)
    in_notes = _noncurrent_securities_in_notes(tree, lines, period)
    if in_notes and not unclear and not places:
        places["non-current securities given only in a note"] = max(fact.value for fact in in_notes)
    unclear += [(name, value, True) for name, value in places.items()]
    if clear is not None and (clear.value < 0 or any(period in line.conflicts for line in lines)):
        clear = None
    return SecuritiesApart(clear, tuple(part for part in unclear if part[1] > 0))


def _spaced(name: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name).lower()


def _printed_name(fact: TreeFact) -> str:
    """The row's printed name without its note reference, else the tag's name in words."""
    printed = re.sub(r"\s*\((?:see )?notes?\b[^)]*\)", "", fact.row_label or "", flags=re.IGNORECASE).strip()
    return printed or _spaced(local(fact.concept))


# ------------------------------------------------------------------------------------------------------------------
# Shares outstanding at the balance sheet date
# ------------------------------------------------------------------------------------------------------------------
SHARES_OUTSTANDING = ("CommonStockSharesOutstanding",)
EQUITY_SHARE_COUNTS = ("CommonStockSharesOutstanding", "SharesOutstanding")
COMMON_STOCK_MEMBERS = ("CommonStockMember", "CommonStockIncludingAdditionalPaidInCapitalMember")
SHARES_ISSUED = ("CommonStockSharesIssued",)
TREASURY_SHARES = ("TreasuryStockCommonShares", "TreasuryStockShares")
EQUITY_COMPONENTS_AXIS = "StatementEquityComponentsAxis"


def share_facts(tree: FilingTree, family, period: str, axis: Optional[str] = None) -> List[TreeFact]:
    """Share-count facts of the family at the date (standard tags only: never the cover page's count): undimensioned,
    or with `axis` as their one dimension."""
    out = []
    for concept in family:
        for fact in tree.facts_by_concept.get(f"us-gaap:{concept}", []):
            if fact.period_end != period or fact.period_start is not None or fact.value is None:
                continue
            if not has_unit(fact, "shares"):
                continue
            axes = [a.split(":")[-1] for a in fact.dimensions]
            if (axis is None and not axes) or (axis is not None and axes == [axis]):
                out.append(fact)
    return out


def one_fact(facts: List[TreeFact]) -> Optional[TreeFact]:
    """The most precise fact when every other one is it written to a lower precision; None when they disagree."""
    if not facts:
        return None
    ordered = sorted(facts, key=lambda f: float("inf") if f.decimals is None else f.decimals, reverse=True)
    best = ordered[0]
    if all(abs(best.value - f.value) <= tolerance([f.decimals]) + 0.5 for f in ordered[1:]):
        return best
    return None


def period_end_shares_outstanding(tree: FilingTree, period: str) -> List[Candidate]:
    """Common shares outstanding at the balance sheet date: the undimensioned count (the parenthetical's), else the
    equity statement's common stock count, unless that count is the issued one while treasury shares exist."""
    name = "period_end_shares_outstanding"
    found = share_facts(tree, SHARES_OUTSTANDING, period)
    if found:
        return distinct(from_facts(name, [f], f.value, Source.TAG) for f in found)
    issued = one_fact(share_facts(tree, SHARES_ISSUED, period))
    treasury = one_fact(share_facts(tree, TREASURY_SHARES, period))
    out = []
    for fact in share_facts(tree, EQUITY_SHARE_COUNTS, period, EQUITY_COMPONENTS_AXIS):
        member = next(iter(fact.dimensions.values())).split(":")[-1]
        if member not in COMMON_STOCK_MEMBERS:
            continue
        if (issued is not None and treasury is not None and treasury.value
                and abs(fact.value - issued.value) <= tolerance([fact.decimals, issued.decimals]) + 0.5):
            continue  # the issued count, printed in the common stock column
        out.append(from_facts(name, [fact], fact.value, Source.TAG, "the equity statement's common stock count"))
    return distinct(out)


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
    FieldRole("cash_and_equivalents", BS, cash_and_equivalents),
    FieldRole("marketable_securities", BS, marketable_securities, optional=True),
    FieldRole("accounts_receivable", BS, accounts_receivable, optional=True),
    FieldRole("inventories", BS, inventories, optional=True),
    FieldRole("accounts_payable", BS, accounts_payable, optional=True),
    FieldRole("current_assets", BS, _subtotal("current_assets", ASSETS_CURRENT), optional=True),
    FieldRole("current_liabilities", BS, _subtotal("current_liabilities", LIABILITIES_CURRENT), optional=True),
    FieldRole("total_assets", BS, _subtotal("total_assets", ASSETS)),
    FieldRole("stockholders_equity", BS, stockholders_equity),
    FieldRole("noncontrolling_interests", BS, noncontrolling_interests),
    FieldRole("short_term_debt", BS, short_term_debt),
    FieldRole("long_term_debt", BS, long_term_debt),
    FieldRole("period_end_shares_outstanding", BS, period_end_shares_outstanding, unit="shares"),
)}
