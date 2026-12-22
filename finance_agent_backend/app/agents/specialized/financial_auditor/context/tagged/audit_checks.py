"""The accounting identities the audit reports for a tagged filing: which held on the values the audit uses, and which
failed and removed values. Information for the report, the findings and the judge; the resolver has already acted on them.

- Passed: the identity holds on the final values (after the confidence step), and every audit value in it is still in
  use and read from this filing.
- Failed: the identity broke on the filing's own tagged values, and they were removed. A backup guess the maths rejected
  is no failure of the filing, so it is not listed.
- Not counted: an identity that could not be tested, and the minority-share one when there is no minority share (it
  would compare net income with itself).
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from app.agents.specialized.financial_auditor.context.extract import ExtractionResult, percent_difference
from app.agents.specialized.financial_auditor.context.tagged.adapter import MILLION, year_of_period
from app.agents.specialized.financial_auditor.context.tagged.maths import (
    IDENTITIES, Check, CheckResult, helper_values, identity_checks,
)
from app.agents.specialized.financial_auditor.context.tagged.resolve import FieldResult, Status
from app.services.statement_tree import FilingTree

Results = Mapping[Tuple[str, str], FieldResult]
Filing = Tuple[FilingTree, Results, int]  # (tree, final results, filing year)


@dataclass(frozen=True)
class Wording:
    """How the report names an identity: the part of the statements it tests, and the sum."""

    covers: str
    statement: str


WORDING: Dict[str, Wording] = {
    "balance": Wording("balance sheet", "total assets = total liabilities and equity"),
    "balance_parts": Wording("balance sheet", "total assets = liabilities + mezzanine + equity (incl. NCI)"),
    "gross_profit": Wording("gross profit", "gross profit = revenue - cost of revenue"),
    "attributable": Wording("net income", "net income = consolidated net income - minority share"),
    "pretax_tax": Wording("net income", "consolidated net income = pre-tax income - income tax"),
    "cash_roll": Wording("cash flow", "change in cash = operating + investing + financing + exchange-rate effect"),
    "cash_roll_excluding_fx": Wording("cash flow", "change in cash before exchange rates = operating + investing + financing"),
}


def _is_trivial(check: Check) -> bool:
    return check.name == "attributable" and any(name == "minority_income" and not value
                                                for _, name, value, _ in check.terms)


def _final_checks(tree: FilingTree, results: Results, period: str) -> Dict[str, Check]:
    """The identities over the values left after every layer."""
    numbers = dict(helper_values(tree, period))
    for (name, at), result in results.items():
        if at == period and result.status is Status.PICKED and result.value is not None:
            numbers[name] = (result.value, result.chosen.decimals if result.chosen else None)
    return {check.name: check for check in identity_checks(numbers, period)}


def _record(check: Check, year: int, passed: bool, removed: List[str]) -> Dict[str, Any]:
    wording = WORDING[check.name]
    lhs = check.total[1] / MILLION
    rhs = (check.total[1] - check.difference) / MILLION
    return {
        "name": f"FY{year} {wording.covers}: {wording.statement}",
        "covers": wording.covers,
        "status": "passed" if passed else "failed",
        "critical": False,  # the values in a failed one are already removed: what is left is usable or listed missing
        "lhs": round(lhs, 2),
        "rhs": round(rhs, 2),
        "difference_pct": round(percent_difference(lhs, rhs), 3),
        "removed_fields": removed,
        "detail": "Checked on the filing's tagged values, within their stated rounding.",
    }


def _check_record(result: ExtractionResult, identity: str, year: int, period: str, results: Results,
                  final: Mapping[str, Check], filing_year: int) -> Optional[Dict[str, Any]]:
    touched: Dict[str, FieldResult] = {}
    first: Optional[Check] = None  # the identity as the resolver ran it, before any value was removed
    for (name, at), field_result in results.items():
        ran = next((c for c in field_result.checks if c.name == identity and c.period == period), None)
        if at == period and ran is not None:
            touched[name], first = field_result, ran
    if first is None:
        return None

    def recorded(name: str, status: Status) -> bool:
        entry = result.field_provenance.get(f"FY{year}.{name}", {})
        return entry.get("filing_year") == filing_year and entry.get("status") == status.value

    if first.result is CheckResult.BROKEN:
        removed = [name for name in touched if recorded(name, Status.GAP_MATHS_BROKE)]
        if not removed or any(r.from_backup for r in touched.values()):
            return None
        return _record(first, year, False, removed)
    check = final[identity]
    if check.result is not CheckResult.HELD or _is_trivial(check):
        return None
    in_use = all(recorded(name, Status.PICKED) for name in touched)
    return _record(check, year, True, []) if in_use else None


def audit_checks(result: ExtractionResult, filings: Iterable[Filing], target_years: Iterable[int]) -> List[Dict[str, Any]]:
    """One record per identity and audit year, in the shape `statement_integrity` reports ($ millions). The years are
    the audit window, or the target years when no window could be built."""
    years = set(result.years or target_years)
    found: List[Tuple[int, int, Dict[str, Any]]] = []
    for tree, results, filing_year in filings:
        for period, year in year_of_period(tree, filing_year).items():
            if year not in years:
                continue
            final = _final_checks(tree, results, period)
            for order, identity in enumerate(IDENTITIES):
                record = _check_record(result, identity.name, year, period, results, final, filing_year)
                if record is not None:
                    found.append((order, year, record))
    return [record for _, _, record in sorted(found, key=lambda item: item[:2])]
