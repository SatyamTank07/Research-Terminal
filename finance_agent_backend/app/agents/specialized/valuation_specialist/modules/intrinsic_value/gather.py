"""Reads what the DCF values: the forecast cash flows, the final forecast year, the forecast's return
diagnostics, and the audited bridge items."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Optional, Tuple

from app.agents.specialized.valuation_specialist.context import MarketInputs
from app.agents.specialized.valuation_specialist.modules.intrinsic_value.schema import IntrinsicValueInputs

if TYPE_CHECKING:
    from app.agents.specialized.financial_auditor.modules.balance_sheet_strength.schema import BalanceSheetResult
    from app.agents.specialized.financial_auditor.state_financial_auditor import FinancialAuditOutput
    from app.agents.specialized.forecasting_analyst.state_forecasting_analyst import ForecastOutput


def _parse_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _bridge_warnings(bs: "BalanceSheetResult") -> Tuple[str, ...]:
    """What the net debt and minority claims below the enterprise value leave out, and which way that moves the value."""
    warnings = []
    if bs.uncounted_securities and bs.net_debt is not None:
        warnings.append("Net debt leaves out investments the filing does not show to be marketable: "
                        f"{bs.securities_not_counted}. The fair value is too low by any part of them that is.")
    if bs.unread_noncontrolling_interests:
        warnings.append("Noncontrolling interests could not be read or confirmed and are not subtracted, so the equity "
                        "value and the fair value per share may be too high.")
    return tuple(warnings)


def gather_intrinsic_value_inputs(
    audit: "FinancialAuditOutput",
    forecast: "ForecastOutput",
    market: MarketInputs,
    valuation_date: date,
    balance_sheet_date: Optional[str],
) -> IntrinsicValueInputs:
    if not forecast.projected_fcfs:
        raise ValueError("The forecast has no projected cash flows to value.")
    bs = audit.balance_sheet
    return IntrinsicValueInputs(
        projected_fcfs=list(forecast.projected_fcfs),
        final_year=forecast.forecast_schedule[-1] if forecast.forecast_schedule else None,
        forecast_diagnostics=forecast.diagnostics,
        net_debt=bs.net_debt,
        noncontrolling_interests=None if bs.unread_noncontrolling_interests else bs.noncontrolling_interests or 0.0,
        diluted_shares=bs.valuation_shares_outstanding,
        base_ebitda=audit.solvency_and_liquidity_ratios.ebitda,
        balance_sheet_date=_parse_date(balance_sheet_date),
        valuation_date=valuation_date,
        risk_free_rate=market.risk_free_rate,
        warnings=_bridge_warnings(bs),
    )
