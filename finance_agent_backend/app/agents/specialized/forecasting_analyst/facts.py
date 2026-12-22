"""The facts the forecast rationale (and later writers) may cite, built from the applied forecast.

Forecast years are fiscal years after the base year (`forecast_revenue_growth_FY2026`), so a forecast value can never
be mistaken for an audited one. Baseline figures carry their own ids (`baseline_*`): the audit owns the audited rows.
Driver inputs are decimals; percent facts hold percentage points. A screened driver offers only the value used,
never the proposal, so the rationale cannot describe a number the screen changed.
"""

from typing import Optional, Sequence

from app.agents.shared.facts import FactList, period_id
from app.agents.specialized.forecasting_analyst.modules.audited_baseline import ForecastBaseline
from app.agents.specialized.forecasting_analyst.modules.revenue_and_margin_drivers import (
    DriverAdjustment,
    ForecastDrivers,
)
from app.agents.specialized.forecasting_analyst.state_forecasting_analyst import ForecastOutput


def _pct(value: Optional[float]) -> Optional[float]:
    return None if value is None else value * 100


def forecast_facts(
    *,
    baseline: ForecastBaseline,
    drivers: ForecastDrivers,
    revenue_cagr_pct: Optional[float],
    horizon_years: int,
    terminal_growth: Optional[float],
    adjustments: Sequence[DriverAdjustment] = (),
) -> FactList:
    """Every figure of the applied forecast a rationale may cite."""
    facts = FactList()
    base = baseline.base_year
    for i, growth in enumerate(drivers.revenue_growth, start=1):
        facts.add_period("forecast_revenue_growth", "Forecast revenue growth", base + i, _pct(growth), "pct")
    for i, margin in enumerate(drivers.operating_margin, start=1):
        facts.add_period("forecast_operating_margin", "Forecast operating margin", base + i, _pct(margin), "pct")
    last = base + horizon_years
    facts.add("forecast_revenue_cagr", f"Forecast revenue CAGR, FY{base + 1} to FY{last}", revenue_cagr_pct, "pct")
    facts.add("terminal_growth", "Terminal growth rate (after the explicit forecast)", _pct(terminal_growth), "pct")

    facts.add("baseline_revenue", f"Base-year revenue, FY{base}", baseline.base_revenue, "usd_m", base)
    facts.add("baseline_revenue_growth", f"Latest audited revenue growth, FY{base}",
              _pct(baseline.latest_revenue_growth), "pct", base)
    facts.add("baseline_revenue_cagr", f"Audited revenue CAGR over {baseline.history_years} years to FY{base}",
              _pct(baseline.historical_cagr), "pct", base)
    facts.add("baseline_operating_margin", f"Base operating margin ({baseline.margin_source}), FY{base}",
              _pct(baseline.base_operating_margin), "pct", base)
    facts.add("baseline_average_margin", f"Audited average operating margin to FY{base}",
              _pct(baseline.historical_average_margin), "pct", base)

    for n, adjustment in enumerate(adjustments, start=1):
        where = f" year {adjustment.year} (FY{base + adjustment.year})" if adjustment.year else ""
        label = f"Screen {adjustment.action} {adjustment.driver}{where}"
        facts.add(f"screen_{n}_applied", f"{label}: value used", _pct(adjustment.applied), "pct")
    return facts


def forecast_output_facts(forecast: ForecastOutput, terminal_growth: Optional[float] = None) -> FactList:
    """The rationale's facts rebuilt from the final output (so its slot form fills the same), plus the schedule's
    totals and the scenarios. `terminal_growth` (decimal) defaults to the diagnostics' rounded value."""
    if terminal_growth is None and forecast.diagnostics.terminal_growth_pct is not None:
        terminal_growth = forecast.diagnostics.terminal_growth_pct / 100
    facts = forecast_facts(
        baseline=forecast.assumptions, drivers=forecast.applied_drivers, revenue_cagr_pct=forecast.revenue_cagr_pct,
        horizon_years=forecast.forecast_horizon_years, terminal_growth=terminal_growth,
        adjustments=forecast.driver_adjustments,
    )
    years = f"over {forecast.forecast_horizon_years} forecast years"
    facts.add("forecast_cumulative_fcf", f"Cumulative base-case unlevered FCF {years}", forecast.cumulative_fcf, "usd_m")
    facts.add("forecast_average_fcf", "Average base-case unlevered FCF per forecast year", forecast.average_annual_fcf,
              "usd_m")
    facts.add("forecast_tax_rate", "Tax rate applied to forecast EBIT", forecast.tax_rate_pct, "pct")
    for s in forecast.scenarios:
        name = s.name.capitalize()
        facts.add(f"forecast_{s.name}_revenue_cagr", f"{name}-case forecast revenue CAGR", s.revenue_cagr_pct, "pct")
        facts.add(f"forecast_{s.name}_cumulative_fcf", f"{name}-case cumulative unlevered FCF {years}",
                  s.cumulative_fcf, "usd_m")
    return facts


def forecast_year_id(line: str, base_year: int, year_index: int) -> str:
    """The id of forecast year `year_index` (1-based) of `line`."""
    return period_id(f"forecast_{line}", base_year + year_index)


__all__ = ["forecast_facts", "forecast_output_facts", "forecast_year_id"]
