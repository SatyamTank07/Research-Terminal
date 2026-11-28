"""Reads what the DCF values: the forecast cash flows, the final forecast year, the forecast's return
diagnostics, and the audited bridge items."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Optional

from app.agents.specialized.valuation_specialist.context import MarketInputs
from app.agents.specialized.valuation_specialist.modules.intrinsic_value.schema import IntrinsicValueInputs

if TYPE_CHECKING:
    from app.agents.specialized.financial_auditor.state_financial_auditor import FinancialAuditOutput
    from app.agents.specialized.forecasting_analyst.state_forecasting_analyst import ForecastOutput


def _parse_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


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
        noncontrolling_interests=bs.noncontrolling_interests or 0.0,
        diluted_shares=bs.valuation_shares_outstanding,
        base_ebitda=audit.solvency_and_liquidity_ratios.ebitda,
        balance_sheet_date=_parse_date(balance_sheet_date),
        valuation_date=valuation_date,
        risk_free_rate=market.risk_free_rate,
    )
