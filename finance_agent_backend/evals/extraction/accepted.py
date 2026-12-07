"""Accepted differences: cases where our line is the analyst's and the SEC answer key files another.

Each entry was reviewed (2026-12-07) and carries its reason. A case listed here that would FAIL is graded ACCEPTED:
shown with its gap and reason on every scorecard, left out of the score. A case that PASSes stays PASS. Only eval
and dev companies are listed; holdout companies never are (their cases are not looked at).
Key: (ticker, fiscal year or None for every year, field name).
"""

from typing import Dict, Optional, Tuple

ACCEPTED: Dict[Tuple[str, Optional[int], str], str] = {
    ("WMT", None, "revenue"): (
        "Total revenues hold membership and other income, revenues from services under Regulation S-X 5-03 "
        "caption 1; the key files net sales alone."
    ),
    ("PFE", 2023, "revenue"): (
        "Total revenues hold alliance revenues and royalty income, revenues under S-X 5-03 caption 1; the key files "
        "product revenues alone."
    ),
    ("XOM", None, "revenue"): (
        "Sales and other operating revenue is the S-X 5-03 caption 1 line; the key's total adds income from equity "
        "affiliates and other income (captions 7 and 12)."
    ),
    ("AMD", None, "pretax_income"): (
        "Pre-tax income before equity income in investee, which S-X 5-03 caption 12 places outside pre-tax income; "
        "the key includes it."
    ),
    ("AMD", 2025, "operating_cash_flow"): (
        "Operating cash flow from continuing operations, the part that recurs; the key adds discontinued operations."
    ),
    ("HON", 2025, "operating_cash_flow"): (
        "Operating cash flow from continuing operations, the part that recurs; the key adds discontinued operations."
    ),
    ("CVX", None, "total_debt"): (
        "The balance sheet's short-term debt plus long-term debt; the key's DebtCurrent is the amount before refinanced "
        "short-term debt was reclassified to long-term, which the long-term tag already holds."
    ),
}


def accepted_reason(ticker: str, fiscal_year: int, field: str) -> Optional[str]:
    """The reviewed reason our value may differ from the key for this case, or None."""
    return ACCEPTED.get((ticker, fiscal_year, field)) or ACCEPTED.get((ticker, None, field))
