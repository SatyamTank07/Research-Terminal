"""The latest balance sheet (liquidity bridge, debt, share count) and the solvency ratios built on it."""

from typing import List, Optional

from pydantic import BaseModel, Field


class BalanceSheetResult(BaseModel):
    fiscal_year: int
    # None anywhere below: the line could not be read. Unknown is never counted or shown as 0.
    cash_and_equivalents: Optional[float] = None
    marketable_securities: Optional[float] = None
    total_liquid_cash: Optional[float] = None
    # Debt is None when a debt line could not be read (`unreadable_debt` names it): unknown, never summed as 0. The total
    # is still known when only the short / long split is not.
    short_term_debt: Optional[float] = None
    long_term_debt: Optional[float] = None
    total_debt: Optional[float] = None
    prior_total_debt: Optional[float] = Field(None, description="Prior-year gross debt (for average-debt Kd)")
    net_debt: Optional[float] = None
    net_cash_position: Optional[bool] = None
    unreadable_debt: List[str] = Field(default_factory=list, description="Debt lines that could not be read")
    stockholders_equity: Optional[float] = None
    noncontrolling_interests: Optional[float] = None
    valuation_shares_outstanding: Optional[float] = Field(
        None, description="Share count used for per-share valuation (millions)"
    )
    share_count_source: str
    weighted_diluted_shares: Optional[float] = None
    period_end_shares_outstanding: Optional[float] = None
    current_assets: Optional[float] = None
    current_liabilities: Optional[float] = None
    total_assets: Optional[float] = None

    @property
    def unread_net_debt_lines(self) -> List[str]:
        """The lines that leave net debt unknown, in words; empty when none is on record."""
        cash = ["cash-and-equivalents"] if self.cash_and_equivalents is None else []
        debt = self.unreadable_debt if self.total_debt is None else []  # a known total needs no split
        return cash + [name.replace("_", "-") for name in debt]


class SolvencyRatiosResult(BaseModel):
    ebitda: Optional[float] = None
    net_debt_to_ebitda: Optional[float] = None
    net_debt_to_ebitda_interpretation: str
    current_ratio: Optional[float] = None
    total_debt_to_equity: Optional[float] = None
