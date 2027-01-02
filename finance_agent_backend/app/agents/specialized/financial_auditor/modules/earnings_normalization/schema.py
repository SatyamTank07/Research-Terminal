"""One-off adjustments and the normalized earnings they produce."""

from dataclasses import dataclass
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


Place = Literal["operating_income", "below_operating_income", "place_unknown", "net_income"]
# The line an item affects, in the words the report, the log and the summary's facts print.
PLACE_WORDS: Dict[str, str] = {
    "operating_income": "operating income",
    "below_operating_income": "pre-tax income, below operating income",
    "place_unknown": "pre-tax income, place in the income statement not confirmed",
    "net_income": "net income",
}
# Before tax, but not taken out of operating income: the operating margin stays as reported.
PRETAX_ONLY_PLACES = ("below_operating_income", "place_unknown")


class NormalizationAdjustment(BaseModel):
    """
    A non-recurring or non-core item to strip from reported earnings.

    - `amount`: positive magnitude in $ millions, exactly as disclosed.
    - `direction`: "inflated_reported_earnings" for gains, credit sales, tax benefits and
      valuation-allowance releases (normalized earnings are LOWER); "depressed_reported_earnings"
      for charges such as impairments, restructuring and litigation (normalized earnings are HIGHER).
    - `affects`: inside operating income; below it but before tax; before tax with an unknown place; or "net_income" for
      amounts that are already after tax (tax items, discontinued operations).
    - `listed`: code read the amount from the filing's tags and only asked whether it is a one-off.
    - `basis`: how code decided the direction and the place; printed instead of the judge's rationale.
    """

    fiscal_year: int
    label: str
    amount: float = Field(..., gt=0, description="Positive magnitude in $ millions")
    direction: Literal["inflated_reported_earnings", "depressed_reported_earnings"]
    affects: Place = "operating_income"
    rationale: Optional[str] = None
    basis: Optional[str] = None
    source_chunk_id: Optional[str] = None
    listed: bool = Field(default=False, exclude=True)

    @property
    def signed_effect(self) -> float:
        """Effect on reported earnings (+ inflated, - depressed); normalized = reported - signed_effect."""
        return self.amount if self.direction == "inflated_reported_earnings" else -self.amount

    @property
    def place_words(self) -> str:
        return PLACE_WORDS[self.affects]


@dataclass(frozen=True)
class NormalizedYear:
    fiscal_year: int
    non_operating_income: Optional[float]
    non_operating_to_operating_income_pct: Optional[float]
    adjustments: List[NormalizationAdjustment]
    operating_income_adjustments_total: float
    net_income_adjustments_total: float
    adjustments_pct_of_operating_income: Optional[float]
    normalized_operating_income: Optional[float]
    normalized_operating_margin_pct: Optional[float]
    normalized_net_income: Optional[float]
    normalized_net_margin_pct: Optional[float]
