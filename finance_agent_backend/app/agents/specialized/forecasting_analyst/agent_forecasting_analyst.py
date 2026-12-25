"""Financial Forecasting Analyst Agent.

Deterministic-first operating forecast:

1. Code builds the audited baseline from FinancialAuditOutput (normalized margin, median tax rate,
   multi-year CapEx intensity, D&A, working-capital and SBC intensity) and screens the located Item 7
   (MD&A) for forward-looking and quantified guidance.
2. When MD&A carries real guidance, one tool-free LLM call (judge) proposes revenue growth and margin
   drivers; code screens them against code-owned bounds (verify). A rejected proposal gets one repair
   call carrying the screen's errors. Otherwise growth fades linearly from the historical trend to
   terminal growth with no LLM call.
3. Code builds the schedule, bull/base/bear scenarios and reinvestment diagnostics from the screened
   drivers, so no LLM-typed number reaches the output.
4. One more call (write) turns the screened drivers into the growth and margin rationale; a figure check
   removes sentences citing numbers the screen did not apply.
"""

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from app.agents.pipeline.contract import AgentSkipped, RunContext, StatusLine, Upstream
from app.agents.shared.llm_call import complete_once, parse_json_content
from app.agents.shared.prompts import render_prompt
from app.agents.specialized.business_strategist.state_business_strategist import BusinessMoatOutput
from app.agents.specialized.financial_auditor.state_financial_auditor import FinancialAuditOutput
from app.agents.specialized.forecasting_analyst.assemble import (
    assemble_forecast,
    fallback_rationales,
    mdna_fade_reason,
    resolve_forecast_citations,
)
from app.agents.specialized.forecasting_analyst.context import (
    mdna_coverage_warnings,
    read_mdna_section,
    render_mdna_excerpts,
)
from app.agents.specialized.forecasting_analyst.modules.audited_baseline import (
    ForecastBaseline,
    build_forecast_baseline,
    render_history_table,
    years_with_capex,
    years_without_operating_income,
)
from app.agents.specialized.forecasting_analyst.modules.forecast_consistency import compute_diagnostics
from app.agents.specialized.forecasting_analyst.modules.free_cash_flow_schedule import run_schedule
from app.agents.specialized.forecasting_analyst.modules.management_guidance import (
    MdnaAssessment,
    assess_mdna_guidance,
    margin_evidence_chunk_ids,
    outlook_chunk_ids,
)
from app.agents.specialized.forecasting_analyst.modules.reinvestment_path import apply_reinvestment_path
from app.agents.specialized.forecasting_analyst.modules.revenue_and_margin_drivers import (
    DriverScreenResult,
    ForecastDriverProposal,
    ForecastDrivers,
    extend_fade,
    historical_fade_drivers,
    read_driver_proposal,
    screen_forecast_drivers,
    unsupported_margin_corridor,
    year1_growth_band,
)
from app.agents.specialized.forecasting_analyst.modules.scenarios import build_scenarios
from app.agents.specialized.forecasting_analyst.state_forecasting_analyst import ForecastBuild, ForecastOutput
from app.agents.specialized.forecasting_analyst.write import render_write_prompt, write_driver_rationales
from app.agents.specialized.risk_analyst import RiskAuditOutput
from app.services.ai_gateway import DEFAULT_CHAT_MODEL

logger = logging.getLogger("finance_agent.agents.forecasting_analyst")

MAX_PROMPT_RISKS = 3
RISK_TRANSMISSIONS = {"Revenue", "Gross Margin", "Operating Expenses"}
JUDGEMENT_MAX_TOKENS = 1_500
WRITE_MAX_TOKENS = 800
REPAIR_PASSES = 1
NO_DRIVERS_REASON = "No screened LLM drivers were accepted, so growth fades linearly from the historical trend."
NO_ACCEPTED_DRIVERS_WARNING = (
    "The LLM did not submit accepted drivers; growth fades from the historical trend to terminal growth."
)
LLM_STEP_FAILED_WARNING = "The LLM driver call failed before returning a proposal."

ScreenedDrivers = Tuple[DriverScreenResult, ForecastBuild]


def build_forecast(
    baseline: ForecastBaseline,
    drivers: ForecastDrivers,
    terminal_growth: float,
    risk_profile: Optional[str] = None,
) -> ForecastBuild:
    """The forecast checklist: every number after the drivers, built in code from the screened (or faded) path."""
    growth, margins, extended = extend_fade(drivers.revenue_growth, drivers.operating_margin, terminal_growth)
    applied, reinvestment_warnings = apply_reinvestment_path(
        baseline, drivers.model_copy(update={"revenue_growth": growth, "operating_margin": margins}), terminal_growth
    )
    schedule = run_schedule(baseline, applied)
    diagnostics = compute_diagnostics(baseline, applied, schedule, terminal_growth, extended)
    diagnostics.warnings.extend(reinvestment_warnings)
    return ForecastBuild(
        drivers=applied,
        schedule=schedule,
        scenarios=build_scenarios(baseline, applied, schedule, risk_profile, terminal_growth),
        diagnostics=diagnostics,
    )


def screen_and_build(
    proposal: ForecastDriverProposal,
    baseline: ForecastBaseline,
    allowed_chunk_ids: Set[str],
    margin_chunk_ids: Set[str],
    terminal_growth: float,
    risk_profile: Optional[str],
) -> Tuple[Optional[ScreenedDrivers], List[str]]:
    """Verify: the screened drivers and the forecast built from them, or the errors for the repair call."""
    screen = screen_forecast_drivers(
        proposal, baseline, allowed_chunk_ids, terminal_growth, margin_evidence_chunk_ids=margin_chunk_ids,
    )
    if not screen.accepted:
        return None, list(screen.errors)
    try:
        return (screen, build_forecast(baseline, screen.drivers, terminal_growth, risk_profile)), []
    except ValueError as e:
        return None, [str(e)]


def _risk_lines(risk_audit: Optional[RiskAuditOutput]) -> List[str]:
    if risk_audit is None:
        return []
    relevant = [
        r for r in risk_audit.identified_risks
        if r.severity == "Severe" or RISK_TRANSMISSIONS & set(r.financial_transmission)
    ]
    return [
        f"{r.risk_id} [{r.severity}] {r.risk_title} (hits: {', '.join(r.financial_transmission)})"
        for r in relevant[:MAX_PROMPT_RISKS]
    ]


class ForecastingAnalystAgent:
    """Deterministic-first operating forecaster with LLM-proposed, code-screened drivers."""

    def __init__(self, model_name: str = DEFAULT_CHAT_MODEL):
        self.model_name = model_name

    def get_system_prompt(self) -> str:
        return render_prompt("forecasting_analyst", "prompt_forecasting_analyst.j2")

    def forecast(
        self,
        ticker: str,
        fiscal_year: int,
        financial_audit: FinancialAuditOutput,
        terminal_growth: float,
        business_moat: Optional[BusinessMoatOutput] = None,
        risk_audit: Optional[RiskAuditOutput] = None,
        callbacks: Optional[List[Any]] = None,
    ) -> ForecastOutput:
        ticker = ticker.upper()
        baseline = build_forecast_baseline(financial_audit)
        section = read_mdna_section(ticker, fiscal_year)
        chunks = list(section.chunks)
        mdna = assess_mdna_guidance(chunks)
        risk_profile = risk_audit.overall_risk_profile if risk_audit is not None else None
        common = dict(ticker=ticker, fiscal_year=fiscal_year, baseline=baseline, mdna=mdna, terminal_growth=terminal_growth)

        def fade(reason: str, warnings: Sequence[str]) -> ForecastOutput:
            drivers = historical_fade_drivers(baseline, terminal_growth)
            return assemble_forecast(
                **common, build=build_forecast(baseline, drivers, terminal_growth, risk_profile),
                guidance_source="historical_fade",
                rationales=fallback_rationales(baseline, drivers, terminal_growth, reason),
                extra_warnings=warnings,
            )

        if not mdna.is_informative:
            logger.info(
                f"Forecast {ticker} FY{fiscal_year}: {mdna.forward_looking_count} forward-looking MD&A "
                f"sentence(s); using historical fade without the LLM."
            )
            return fade(mdna_fade_reason(mdna), mdna_coverage_warnings(section.located_by, None, ticker, fiscal_year))

        excerpts, coverage = render_mdna_excerpts(chunks, outlook_chunk_ids(chunks))
        coverage_warnings = mdna_coverage_warnings(section.located_by, coverage, ticker, fiscal_year)
        allowed, margin_ids = {c.chunk_id for c in chunks}, margin_evidence_chunk_ids(chunks)

        def render(previous_reply: Optional[str], errors: Sequence[str]) -> str:
            return self._render_query(
                ticker, fiscal_year, baseline, mdna, excerpts, business_moat, risk_audit, terminal_growth,
                previous_reply=previous_reply, errors=errors,
            )

        def verify(proposal: ForecastDriverProposal) -> Tuple[Optional[ScreenedDrivers], List[str]]:
            return screen_and_build(proposal, baseline, allowed, margin_ids, terminal_growth, risk_profile)

        try:
            screened = self._judge(render, verify, callbacks)
        except Exception as e:
            # A failed LLM call must not fail the pipeline: fade from history.
            logger.warning(
                f"Forecast {ticker} FY{fiscal_year}: LLM driver call failed ({e!r}); fading in code.", exc_info=True,
            )
            return fade(NO_DRIVERS_REASON, [*coverage_warnings, LLM_STEP_FAILED_WARNING, NO_ACCEPTED_DRIVERS_WARNING])
        if screened is None:
            logger.warning(f"{ticker} FY{fiscal_year}: {NO_ACCEPTED_DRIVERS_WARNING}")
            return fade(NO_DRIVERS_REASON, [*coverage_warnings, NO_ACCEPTED_DRIVERS_WARNING])

        screen, build = screened
        write_prompt = render_write_prompt(
            ticker=ticker, fiscal_year=fiscal_year, baseline=baseline, build=build, screen=screen, mdna=mdna,
            chunks=chunks, terminal_growth=terminal_growth,
        )
        written = write_driver_rationales(write_prompt, lambda prompt: self._run_write_llm(prompt, callbacks))
        return assemble_forecast(
            **common, build=build, guidance_source="mdna_informed", rationales=written.texts,
            rationale_slots=written.slots, prose_counts=written.counts, adjustments=screen.adjustments,
            citations=resolve_forecast_citations(written.citations, chunks, screen.evidence_chunk_ids),
            extra_warnings=coverage_warnings,
        )

    def _judge(
        self,
        render: Callable[[Optional[str], Sequence[str]], str],
        verify: Callable[[ForecastDriverProposal], Tuple[Optional[ScreenedDrivers], List[str]]],
        callbacks: Optional[List[Any]],
    ) -> Optional[ScreenedDrivers]:
        """One proposal, plus REPAIR_PASSES corrections carrying the screen's errors; None when none is accepted."""
        previous: Optional[str] = None
        errors: List[str] = []
        for _ in range(1 + REPAIR_PASSES):
            reply = self._run_judgement_llm(render(previous, errors), callbacks)
            proposal, errors = read_driver_proposal(parse_json_content(reply))
            if proposal is not None:
                screened, errors = verify(proposal)
                if screened is not None:
                    return screened
            previous = reply
        return None

    def _run_judgement_llm(self, prompt: str, callbacks: Optional[List[Any]]) -> str:
        """Single tool-free completion returning the driver proposal as JSON text."""
        return complete_once(
            self.model_name, prompt, system_prompt=self.get_system_prompt(),
            max_tokens=JUDGEMENT_MAX_TOKENS, max_retries=3, json_mode=True, callbacks=callbacks,
        )

    def _run_write_llm(self, prompt: str, callbacks: Optional[List[Any]]) -> str:
        """Single tool-free completion returning the growth and margin rationale as JSON text."""
        return complete_once(
            self.model_name, prompt, max_tokens=WRITE_MAX_TOKENS, max_retries=3, json_mode=True, callbacks=callbacks,
        )

    def _render_query(
        self,
        ticker: str,
        fiscal_year: int,
        baseline: ForecastBaseline,
        mdna: MdnaAssessment,
        excerpts: Sequence[Dict[str, str]],
        business_moat: Optional[BusinessMoatOutput],
        risk_audit: Optional[RiskAuditOutput],
        terminal_growth: float,
        previous_reply: Optional[str] = None,
        errors: Sequence[str] = (),
    ) -> str:
        return render_prompt(
            "forecasting_analyst", "prompt_forecasting_analyst_query.j2",
            ticker=ticker,
            fiscal_year=fiscal_year,
            baseline=baseline,
            history_table=render_history_table(baseline.historical_rows),
            margin_corridor=unsupported_margin_corridor(baseline),
            growth_band=year1_growth_band(baseline, terminal_growth),
            terminal_growth=terminal_growth,
            moat=business_moat,
            risk_profile=risk_audit.overall_risk_profile if risk_audit is not None else None,
            risk_lines=_risk_lines(risk_audit),
            mdna=mdna,
            excerpts=list(excerpts),
            previous_reply=previous_reply,
            errors=list(errors),
        )


def forecast_cash_flows(run: RunContext, upstream: Upstream) -> ForecastOutput:
    """Pipeline entry: UFCF forecast from the audit, guided by moat and risk when they ran. Skipped when the filing
    prints no operating income: the forecast projects operating margins, and a pre-tax margin would carry
    non-operating items (equity-affiliate income, interest) into the cash flows."""
    audit = upstream.get("financial_audit")
    missing = years_without_operating_income(audit)
    if missing:
        statuses = {audit.data_quality.field_provenance.get(f"FY{year}.operating_income", {}).get("status")
                    for year in missing}
        if statuses == {"not reported"}:
            reason = "the filing does not print operating income"
        elif any(str(status).startswith("gap") for status in statuses):
            reason = "operating income could not be read or confirmed from the filing"
        else:
            reason = "operating income is not available"
        raise AgentSkipped(
            f"Forecast skipped: {reason} (FY{', FY'.join(map(str, missing))}), so there is no operating margin to "
            "project; the valuation is skipped with it."
        )
    if not years_with_capex(audit.multi_year_history):
        statuses = {audit.data_quality.field_provenance.get(f"FY{y.fiscal_year}.capital_expenditures", {}).get("status")
                    for y in audit.multi_year_history}
        reason = ("the filing does not print capital expenditures" if statuses == {"not reported"}
                  else "capital expenditures could not be read or confirmed for any audited year")
        raise AgentSkipped(f"Forecast skipped: {reason}, so there is no reinvestment to project; the valuation is skipped "
                           "with it.")
    return ForecastingAnalystAgent().forecast(
        ticker=run.ticker,
        fiscal_year=run.fiscal_year,
        financial_audit=audit,
        business_moat=upstream.get("business_moat"),
        risk_audit=upstream.get("risk_audit"),
        terminal_growth=run.terminal_growth_rate,
        callbacks=run.callbacks,
    )


def summarize_forecast(fc: Optional[ForecastOutput]) -> StatusLine:
    if fc is None:
        return "Forecast unavailable", None
    source = "MD&A-informed" if fc.guidance_source == "mdna_informed" else "historical fade"
    return (
        f"Built {fc.forecast_horizon_years}-year UFCF forecast ({source}, revenue CAGR "
        f"{fc.revenue_cagr_pct:.1f}%, {len(fc.scenarios)} scenarios)",
        None,
    )
