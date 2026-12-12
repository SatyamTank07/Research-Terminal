"""Accepted differences: cases where our line is the analyst's and the SEC answer key files another.

Each entry was reviewed (2026-12-07) and carries its reason and the alternative it expects: the SEC tag(s) our value
should match instead of the key's, or, where no tag holds it, the signed gap to the key. A case that would FAIL is
graded ACCEPTED only when our value is on that alternative: shown with its gap and reason on every scorecard, left
out of the score. Any other value (a wrong row read, a drift in the gap) is graded as the FAIL it is. A case that
PASSes stays PASS. Only eval and dev companies are listed; holdout companies never are (their cases are not looked at).
Key: (ticker, fiscal year or None for every year, field name).
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from evals.extraction.compare import Band, grade

GAP_TOLERANCE_PP = 0.5  # percentage points around a reviewed gap


@dataclass(frozen=True)
class Accepted:
    """One reviewed difference and the alternative our value must be on for it to count.

    `tags`: SEC tags (first one the filing has) whose value ours should equal, within the PASS band.
    `gap_pct`: else the reviewed gap, (ours - key) / |key| in percent, within `tolerance_pp`.
    """

    reason: str
    tags: Tuple[str, ...] = ()
    gap_pct: Optional[float] = None
    tolerance_pp: float = GAP_TOLERANCE_PP

    def __post_init__(self) -> None:
        if bool(self.tags) == (self.gap_pct is not None):
            raise ValueError("An accepted difference names its alternative tags or its reviewed gap, one of the two.")

    def holds(self, ours: Optional[float], diff_pct: Optional[float], alternative: Optional[float]) -> bool:
        """Whether our value is on the alternative: `alternative` is the SEC value of `tags`, none when the filing has none."""
        if self.tags:
            return ours is not None and alternative is not None and grade(ours, alternative).band is Band.PASS
        return diff_pct is not None and abs(diff_pct - self.gap_pct) <= self.tolerance_pp


CVX_DEBT = (
    "The balance sheet's short-term debt plus long-term debt; the key's DebtCurrent is the amount before refinanced "
    "short-term debt was reclassified to long-term, which the long-term tag already holds."
)

ACCEPTED: Dict[Tuple[str, Optional[int], str], Accepted] = {
    ("WMT", None, "revenue"): Accepted(
        "Total revenues hold membership and other income, revenues from services under Regulation S-X 5-03 "
        "caption 1; the key files net sales alone.",
        tags=("Revenues",),
    ),
    ("PFE", 2023, "revenue"): Accepted(
        "Total revenues hold alliance revenues and royalty income, revenues under S-X 5-03 caption 1; the key files "
        "product revenues alone.",
        tags=("Revenues",),
    ),
    # No tag holds the sales line (the SEC files `Revenues`, the total with equity-affiliate and other income), so the
    # gap is the reviewed one: those two lines are about 3% of the total. Not yet checked against a scorecard run.
    ("XOM", None, "revenue"): Accepted(
        "Sales and other operating revenue is the S-X 5-03 caption 1 line; the key's total adds income from equity "
        "affiliates and other income (captions 7 and 12).",
        gap_pct=-3.0,
        tolerance_pp=1.5,
    ),
    ("AMD", None, "pretax_income"): Accepted(
        "Pre-tax income before equity income in investee, which S-X 5-03 caption 12 places outside pre-tax income; "
        "the key includes it.",
        tags=("IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",),
    ),
    ("AMD", 2025, "operating_cash_flow"): Accepted(
        "Operating cash flow from continuing operations, the part that recurs; the key adds discontinued operations.",
        tags=("NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",),
    ),
    ("HON", 2025, "operating_cash_flow"): Accepted(
        "Operating cash flow from continuing operations, the part that recurs; the key adds discontinued operations.",
        tags=("NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",),
    ),
    # The key's debt is a sum of several tags and no tag holds ours, so each year carries the gap seen at the 2026-12-07
    # baseline; a year added later is graded normally until it is reviewed.
    ("CVX", 2023, "total_debt"): Accepted(
        CVX_DEBT,
        gap_pct=-16.0,
    ),
    ("CVX", 2024, "total_debt"): Accepted(
        CVX_DEBT,
        gap_pct=-23.9,
    ),
    ("CVX", 2025, "total_debt"): Accepted(
        CVX_DEBT,
        gap_pct=-18.5,
    ),
}


def accepted_difference(ticker: str, fiscal_year: int, field: str) -> Optional[Accepted]:
    """The reviewed difference listed for this case (its year, else every year), or None."""
    return ACCEPTED.get((ticker, fiscal_year, field)) or ACCEPTED.get((ticker, None, field))
