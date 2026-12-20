"""The latest balance sheet (liquidity bridge, debt, share count) and the solvency ratios built on it."""

from typing import List, Optional

from pydantic import BaseModel, Field


class BalanceSheetResult(BaseModel):
    fiscal_year: int
    cash_and_equivalents: float
    marketable_securities: float
    total_liquid_cash: float
    # Debt is None when a debt line could not be read (`unreadable_debt` names it): unknown, never summed as 0.
    short_term_debt: Optional[float] = None
    long_term_debt: Optional[float] = None
    total_debt: Optional[float] = None
    prior_total_debt: Optional[float] = Field(None, description="Prior-year gross debt (for average-debt Kd)")
    net_debt: Optional[float] = None
    net_cash_position: Optional[bool] = None
    unreadable_debt: List[str] = Field(default_factory=list, description="Debt lines that could not be read")
    stockholders_equity: float
    noncontrolling_interests: Optional[float] = None
    valuation_shares_outstanding: float = Field(
        ..., description="Share count used for per-share valuation (millions)"
    )
    share_count_source: str
    weighted_diluted_shares: Optional[float] = None
    period_end_shares_outstanding: Optional[float] = None
    current_assets: Optional[float] = None
    current_liabilities: Optional[float] = None
    total_assets: Optional[float] = None


class SolvencyRatiosResult(BaseModel):
    ebitda: Optional[float] = None
    net_debt_to_ebitda: Optional[float] = None
    net_debt_to_ebitda_interpretation: str
    current_ratio: Optional[float] = None
    total_debt_to_equity: Optional[float] = None
