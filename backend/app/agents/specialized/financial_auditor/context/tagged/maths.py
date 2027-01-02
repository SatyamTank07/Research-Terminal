"""Maths checks for tagged extraction (layer 3): the filing's own calculation links and the accounting identities.

A check holds when its total equals the weighted sum of its terms within the rounding the facts state: half a unit of
each term's precision (`decimals` -6 = millions -> 0.5 million each). No tuned percentage. A check with a missing term
is NOT_CHECKABLE, never BROKEN: a missing number proves nothing. An identity that may leave lines out (pretax - tax =
net income, with equity income or discontinued operations below the tax line) is HELD when it ties and NOT_CHECKABLE
when it does not; the filing's calculation links decide those cases instead.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

from app.services.statement_tree import STATEMENT_KINDS, FilingTree, Role

# Period-end shares outstanding against weighted diluted shares: buybacks and issuance move the two apart, never by 30%.
SHARES_BAND = (0.7, 1.3)

# Statement lines the identities need beside the extracted fields, by their us-gaap concepts (first found wins).
HELPER_CONCEPTS: Dict[str, Tuple[str, ...]] = {
    "liabilities_and_equity": ("us-gaap:LiabilitiesAndStockholdersEquity",),
    "liabilities": ("us-gaap:Liabilities",),
    "temporary_equity": (
        "us-gaap:TemporaryEquityCarryingAmountIncludingPortionAttributableToNoncontrollingInterests",
        "us-gaap:TemporaryEquityCarryingAmountAttributableToParent",
        "us-gaap:RedeemableNoncontrollingInterestEquityCarryingAmount",
    ),
    "equity_including_minority": ("us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",),
    "minority_income": ("us-gaap:NetIncomeLossAttributableToNoncontrollingInterest",),
    "eps_diluted": ("us-gaap:EarningsPerShareDiluted", "us-gaap:EarningsPerShareBasicAndDiluted"),
    "operating_total": ("us-gaap:NetCashProvidedByUsedInOperatingActivities",),
    "investing": ("us-gaap:NetCashProvidedByUsedInInvestingActivities",),
    "financing": ("us-gaap:NetCashProvidedByUsedInFinancingActivities",),
    "fx": (
        "us-gaap:EffectOfExchangeRateOnCashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "us-gaap:EffectOfExchangeRateOnCashAndCashEquivalents",
    ),
    "cash_change": (
        "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseIncludingExchangeRateEffect",
        "us-gaap:CashAndCashEquivalentsPeriodIncreaseDecrease",
    ),
    "cash_change_excluding_fx": (
        "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalentsPeriodIncreaseDecreaseExcludingExchangeRateEffect",
        "us-gaap:CashAndCashEquivalentsPeriodIncreaseDecreaseExcludingExchangeRateEffect",
    ),
}

# Lines a statement prints only when non-zero: absent from a statement the filing has, they are 0 (exact).
FX_PREFIX = "EffectOfExchangeRate"  # every exchange-rate effect on cash, us-gaap variant or company tag
ZERO_WHEN_ABSENT = {"fx": "cash_flow", "temporary_equity": "balance_sheet", "minority_income": "income_statement"}

Number = Tuple[Optional[float], Optional[int]]  # (value, decimals)


class CheckResult(Enum):
    HELD = "held"
    BROKEN = "broken"
    NOT_CHECKABLE = "not checkable"


@dataclass(frozen=True)
class Check:
    """One check for one period: total vs the weighted terms, and how it came out."""

    name: str
    period: str
    total: Tuple[str, Optional[float], Optional[int]]  # (name, value, decimals)
    terms: Tuple[Tuple[float, str, Optional[float], Optional[int]], ...]  # (weight, name, value, decimals)
    result: CheckResult
    difference: Optional[float] = None  # total - weighted terms (the ratio for a band check)
    tolerance: Optional[float] = None

    @property
    def names(self) -> Tuple[str, ...]:
        return (self.total[0],) + tuple(term[1] for term in self.terms)


@dataclass(frozen=True)
class Identity:
    """total = sum(weight x term). `open_ended`: other lines may belong in the sum, so a miss proves nothing."""

    name: str
    total: str
    terms: Tuple[Tuple[float, str], ...]
    open_ended: bool = False


IDENTITIES: Tuple[Identity, ...] = (
    Identity("balance", "total_assets", ((1.0, "liabilities_and_equity"),)),
    Identity("balance_parts", "total_assets",
             ((1.0, "liabilities"), (1.0, "temporary_equity"), (1.0, "equity_including_minority"))),
    Identity("gross_profit", "gross_profit", ((1.0, "revenue"), (-1.0, "cost_of_revenue"))),
    Identity("attributable", "net_income", ((1.0, "net_income_total"), (-1.0, "minority_income"))),
    Identity("pretax_tax", "net_income_total", ((1.0, "pretax_income"), (-1.0, "income_tax_expense")), open_ended=True),
    Identity("cash_roll", "cash_change", ((1.0, "operating_total"), (1.0, "investing"), (1.0, "financing"), (1.0, "fx"))),
    Identity("cash_roll_excluding_fx", "cash_change_excluding_fx",
             ((1.0, "operating_total"), (1.0, "investing"), (1.0, "financing"))),
)


def tolerance(decimals: Sequence[Optional[int]]) -> float:
    """Half a unit of each term's stated precision; an exact term (INF / None) adds nothing."""
    return sum(0.5 * 10 ** (-d) for d in decimals if d is not None)


def evaluate(name: str, period: str, total: Tuple[str, Optional[float], Optional[int]],
             terms: Sequence[Tuple[float, str, Optional[float], Optional[int]]], open_ended: bool = False) -> Check:
    terms = tuple(terms)
    if total[1] is None or any(value is None for _, _, value, _ in terms):
        return Check(name, period, total, terms, CheckResult.NOT_CHECKABLE)
    allowed = tolerance([total[2]] + [d for _, _, _, d in terms])
    difference = total[1] - sum(weight * value for weight, _, value, _ in terms)
    if abs(difference) <= allowed:
        result = CheckResult.HELD
    else:
        result = CheckResult.NOT_CHECKABLE if open_ended else CheckResult.BROKEN
    return Check(name, period, total, terms, result, difference, allowed)


def _line_value(tree: FilingTree, role: Role, concept: str, period: str) -> Number:
    """The concept's value in this role, else in any statement role (a child printed on another statement)."""
    for candidate in [role] + [tree.statement_role(kind) for kind in STATEMENT_KINDS]:
        line = candidate.line(concept) if candidate else None
        if line is not None and period in line.values:
            fact = line.values[period]
            return fact.value, fact.decimals
    return None, None


def calculation_checks(tree: FilingTree, role: Role, period: str) -> List[Check]:
    """One check per calculation parent of the role with a value for the period."""
    checks, seen = [], set()
    for line in role.lines:
        if not line.calculation or line.concept in seen or period not in line.values:
            continue
        seen.add(line.concept)
        total = line.values[period]
        terms = [(weight, child) + _line_value(tree, role, child, period) for weight, child in line.calculation]
        checks.append(evaluate(line.concept, period, (line.concept, total.value, total.decimals), terms))
    return checks


def helper_values(tree: FilingTree, period: str) -> Dict[str, Number]:
    """The identities' helper lines found on the statements for the period; absent helpers are left out, except a
    line printed only when non-zero, which reads 0 when its statement exists and does not carry it."""
    found: Dict[str, Number] = {}
    roles = [tree.statement_role(kind) for kind in STATEMENT_KINDS]
    for name, concepts in HELPER_CONCEPTS.items():
        for concept in concepts:
            line = next((r.line(concept) for r in roles if r is not None and r.line(concept) is not None), None)
            if line is not None and period in line.values:
                found[name] = (line.values[period].value, line.values[period].decimals)
                break
    cash_flow = tree.statement_role("cash_flow")
    fx_lines = [line for line in (cash_flow.lines if cash_flow else []) if line.local.startswith(FX_PREFIX)]
    if "fx" not in found:  # another standard variant (e.g. including discontinued operations) or a company tag
        fx = next((line.values[period] for line in fx_lines if period in line.values), None)
        if fx is not None:
            found["fx"] = (fx.value, fx.decimals)
    for name, kind in ZERO_WHEN_ABSENT.items():
        role = tree.statement_role(kind)
        printed = any(role.line(c) for c in HELPER_CONCEPTS[name]) if role is not None else False
        if name == "fx":
            printed = printed or bool(fx_lines)
        if name not in found and role is not None and not printed:
            if name == "minority_income" and _total_differs(tree, period):
                continue  # the minority share is netted elsewhere: unknown, not zero
            found[name] = (0.0, None)
    return found


def _tagged_value(tree: FilingTree, concept: str, period: str) -> Optional[float]:
    """The concept's value for the period on a statement, else in any other role."""
    roles = [tree.statement_role(kind) for kind in STATEMENT_KINDS] + list(tree.roles.values())
    for role in roles:
        line = role.line(concept) if role is not None else None
        if line is not None and period in line.values:
            return line.values[period].value
    return None


def _total_differs(tree: FilingTree, period: str) -> bool:
    """The filing tags a consolidated net income (with minority interests) other than the attributable one."""
    total = _tagged_value(tree, "us-gaap:ProfitLoss", period)
    attributable = _tagged_value(tree, "us-gaap:NetIncomeLoss", period)
    return total is not None and attributable is not None and abs(total - attributable) > 0.5


def _shares_band(numbers: Dict[str, Number], period: str) -> Check:
    total = ("period_end_shares_outstanding",) + numbers.get("period_end_shares_outstanding", (None, None))
    diluted = numbers.get("weighted_diluted_shares", (None, None))
    terms = ((1.0, "weighted_diluted_shares") + diluted,)
    if total[1] is None or diluted[0] in (None, 0):
        return Check("shares_band", period, total, terms, CheckResult.NOT_CHECKABLE)
    ratio = total[1] / diluted[0]
    low, high = SHARES_BAND
    result = CheckResult.HELD if low <= ratio <= high else CheckResult.BROKEN
    return Check("shares_band", period, total, terms, result, ratio)


def _eps_check(numbers: Dict[str, Number], period: str) -> Check:
    """Net income / weighted diluted shares against the diluted EPS the filing prints. HELD within the rounding of
    the three numbers; BROKEN only off by more than the share band (a share count tagged at the wrong scale); a smaller
    miss proves nothing (preferred dividends, earnings allocated to participating securities). Net income is no term:
    the check speaks for the share count only."""
    eps = ("eps_diluted",) + numbers.get("eps_diluted", (None, None))
    shares = numbers.get("weighted_diluted_shares", (None, None))
    income, income_decimals = numbers.get("net_income", (None, None))
    terms = ((1.0, "weighted_diluted_shares") + shares,)
    if eps[1] in (None, 0) or shares[0] in (None, 0) or income is None:
        return Check("eps_diluted", period, eps, terms, CheckResult.NOT_CHECKABLE)
    implied = income / shares[0]
    allowed = (tolerance([eps[2]]) + tolerance([income_decimals]) / abs(shares[0])
               + abs(income) * tolerance([shares[1]]) / shares[0] ** 2)
    difference = eps[1] - implied
    if abs(difference) <= allowed:
        result = CheckResult.HELD
    else:
        low, high = SHARES_BAND
        result = CheckResult.NOT_CHECKABLE if low <= implied / eps[1] <= high else CheckResult.BROKEN
    return Check("eps_diluted", period, eps, terms, result, difference, allowed)


def identity_checks(numbers: Dict[str, Number], period: str) -> List[Check]:
    """Every identity over `numbers` (field and helper name -> (value, decimals)), the diluted-EPS check and the
    share-count band. A diluted count the EPS check convicts is left out of the band: it cannot accuse the other."""
    checks = []
    for identity in IDENTITIES:
        total = (identity.total,) + numbers.get(identity.total, (None, None))
        terms = [(weight, term) + numbers.get(term, (None, None)) for weight, term in identity.terms]
        checks.append(evaluate(identity.name, period, total, terms, identity.open_ended))
    eps = _eps_check(numbers, period)
    checks.append(eps)
    if eps.result is CheckResult.BROKEN:
        numbers = {name: number for name, number in numbers.items() if name != "weighted_diluted_shares"}
    checks.append(_shares_band(numbers, period))
    return checks
