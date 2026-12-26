"""The agent's write step: one LLM call writes the route's prose fields; code screens them and backs each one up.

The run's facts are the union of the Auditor's, the Forecaster's, the Valuation Specialist's and the Strategist's
(segments and revenue lines); the model writes figures only as their slots and sees the other agents' prose in slot
form too. Prose is screened in code: a sentence with an unknown slot or a typed figure is removed (unless the figure
sits in a quoted phrase matching a verified moat or risk quote the context shows), invented dates and unsupported
year-over-year risk claims are stripped, so are verdicts on a moat that was not confirmed, and every field has a deterministic fallback, so a failed LLM call still
yields a complete report.
"""

import logging
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from app.agents.shared.facts import FactList, format_value, render_fact_block, screen_and_fill, screen_fields
from app.agents.shared.moat_verdicts import without_moat_verdicts
from app.agents.shared.prompts import render_prompt
from app.agents.shared.prose_counts import ProseCounts, add_counts
from app.agents.specialized.business_strategist.facts import strategy_facts
from app.agents.specialized.business_strategist.state_business_strategist import BusinessMoatOutput
from app.agents.specialized.financial_auditor.facts import audit_facts
from app.agents.specialized.financial_auditor.state_financial_auditor import FinancialAuditOutput
from app.agents.specialized.financial_auditor.unread import misstates_the_audit, unknown_lines
from app.agents.specialized.forecasting_analyst.facts import forecast_output_facts
from app.agents.specialized.forecasting_analyst.state_forecasting_analyst import ForecastOutput
from app.agents.specialized.risk_analyst import RiskAuditOutput
from app.agents.specialized.valuation_specialist.facts import valuation_facts
from app.agents.specialized.valuation_specialist.state_valuation_specialist import DCFValuationOutput

logger = logging.getLogger("finance_agent.agents.lead_synthesizer")

SynthesisProvenance = Literal["llm_structured", "llm_json_fallback", "template_default"]

_DATE_CLAIM = re.compile(
    r"\b(?:analysis|report|publication)\s+date\b|\bas of (?:today|the date of this report)\b", re.IGNORECASE
)
_YOY_CLAIM = re.compile(
    r"year[- ]over[- ]year|\b(?:prior|previous|last)[- ](?:fiscal[- ])?year\b|"
    r"\bcompared\s+(?:with|to)\s+(?:the\s+)?(?:prior|previous|last)\b|\bnewly (?:added|disclosed)\b",
    re.IGNORECASE,
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\"(\[])")


class ResearchSynthesisPayload(BaseModel):
    """Prose fields written by the LLM; which ones are requested depends on the route."""

    executive_summary: Optional[str] = Field(None, description="Executive summary (bullets for the audit route)")
    bottom_line: Optional[str] = Field(None, description="1-2 sentence stance and what would change it")
    pillar_1_business_moat: Optional[str] = Field(None, description="Pillar 1: business architecture and moat")
    pillar_2_financial_durability: Optional[str] = Field(None, description="Pillar 2: earnings quality and balance sheet")
    pillar_3_valuation_asymmetry: Optional[str] = Field(None, description="Pillar 3: value vs price and margin of safety")
    business_commentary: Optional[str] = Field(None, description="Moat and segment interpretation")
    earnings_quality_commentary: Optional[str] = Field(None, description="Reported vs normalized earnings interpretation")
    cash_flow_balance_sheet_commentary: Optional[str] = Field(None, description="FCF drivers, dilution, liquidity")
    forecast_commentary: Optional[str] = Field(None, description="What drives the UFCF path")
    valuation_commentary: Optional[str] = Field(None, description="Valuation interpretation incl. every warning")
    risk_commentary: Optional[str] = Field(None, description="Risk summary")
    bear_case_commentary: Optional[str] = Field(None, description="Bear-case linkage of the primary threat")
    disclosure_change_commentary: Optional[str] = Field(None, description="Year-over-year Item 1A changes")


PROSE_FIELDS = tuple(ResearchSynthesisPayload.model_fields)
_RISK_PROSE = ("risk_commentary", "bear_case_commentary", "disclosure_change_commentary", "executive_summary", "bottom_line")
# The fields that speak of the statements; the others may name a line only as something at risk.
_FIGURE_PROSE = ("executive_summary", "bottom_line", "pillar_2_financial_durability", "pillar_3_valuation_asymmetry",
                 "earnings_quality_commentary", "cash_flow_balance_sheet_commentary", "forecast_commentary",
                 "valuation_commentary")


def drop_sentences(text: str, refused: Callable[[str], Any]) -> str:
    """Removes the sentences `refused` picks, line by line (bullet prefixes are kept)."""
    lines = []
    for line in text.split("\n"):
        prefix = re.match(r"^(\s*(?:[-*+]|\d+\.)\s+|\s*)", line).group(1)
        kept = " ".join(s for s in _SENTENCE_BOUNDARY.split(line[len(prefix):]) if not refused(s)).strip()
        if kept:
            lines.append(prefix + kept)
    return "\n".join(lines).strip()


def _count_sentences(text: str) -> int:
    return sum(1 for line in text.split("\n") for s in _SENTENCE_BOUNDARY.split(line) if s.strip())


def strip_layout(text: str) -> str:
    """Prose must not carry its own headings, tables or code fences (the layout owns them)."""
    lines = [
        line for line in text.replace("```", "").split("\n")
        if not line.lstrip().startswith(("#", "|"))
    ]
    return "\n".join(lines).strip()


def run_facts(
    financial_audit: Optional[FinancialAuditOutput],
    forecast: Optional[ForecastOutput],
    dcf_valuation: Optional[DCFValuationOutput],
    business_moat: Optional[BusinessMoatOutput] = None,
) -> FactList:
    """The union of the agents' facts. Ids are designed not to clash; if two agents ever give one id two values,
    the first is kept and the clash is logged, so a report is never lost to it."""
    lists = []
    if financial_audit is not None:
        lists.append(audit_facts(financial_audit.model_dump()))
    if forecast is not None:
        growth = dcf_valuation.terminal_growth_rate if dcf_valuation is not None else None
        lists.append(forecast_output_facts(forecast, growth))
    if dcf_valuation is not None:
        lists.append(valuation_facts(dcf_valuation))
    if business_moat is not None:
        lists.append(strategy_facts(business_moat))
    facts = FactList()
    for fact in (f for facts_of_agent in lists for f in facts_of_agent):
        try:
            facts.add(fact.id, fact.label, fact.value, fact.unit, fact.period, fact.source, fact.subject, fact.since)
        except ValueError as e:
            logger.error(f"Synthesis facts: {e}; the first value is kept.")
    return facts


def verified_quotes(business_moat: Optional[BusinessMoatOutput], risk_audit: Optional[RiskAuditOutput]) -> Tuple[str, ...]:
    """The filing text the context shows as verified quotes: a figure in prose may only come from inside these."""
    quotes: List[str] = []
    if business_moat is not None:
        quotes += [e.quote for e in business_moat.evidence if e.quote]
    if risk_audit is not None:
        for risk in risk_audit.identified_risks:
            quotes += [e.quote for e in risk.evidence if e.quote]
        quotes += [text for text in risk_audit.data_quality.quantified_uncovered or [] if text]
    return tuple(dict.fromkeys(quotes))


def render_write_prompts(
    ticker: str,
    company_name: str,
    fiscal_year: int,
    available_fiscal_years: Optional[List[int]],
    query_type: str,
    user_query: Optional[str],
    year_substituted: bool,
    pipeline_notes: List[str],
    artifacts: Dict[str, Any],
    facts: FactList,
) -> Tuple[str, str]:
    """(system context, instruction): the verified upstream context with the run's facts and the route's prose
    mandate."""
    audited = artifacts.get("financial_audit") is not None
    context = render_prompt(
        "lead_synthesizer", "prompt_lead_synthesizer.j2",
        unknown=[line.name for line in unknown_lines(facts, fiscal_year)] if audited else [],
        facts_block=render_fact_block(facts),
        ticker=ticker,
        company_name=company_name,
        fiscal_year=fiscal_year,
        available_fiscal_years=available_fiscal_years,
        query_type=query_type,
        user_query=user_query,
        year_substituted=year_substituted,
        **artifacts,
    )
    instruction = render_prompt(
        "lead_synthesizer", "write.j2",
        ticker=ticker,
        company_name=company_name,
        fiscal_year=fiscal_year,
        query_type=query_type,
        user_query=user_query,
        pipeline_notes=pipeline_notes,
    )
    return context, instruction


@dataclass(frozen=True)
class ScreenedProse:
    """The screened prose fields (slots filled), the same in slot form, how many sentences are missing after the repair,
    and what the first screen removed (None when the model wrote no prose)."""

    prose: Dict[str, Optional[str]]
    slots: Dict[str, str]
    removed: int
    counts: Optional[ProseCounts] = None


def screen_prose(
    raw: Dict[str, Any],
    facts: FactList,
    quotes: Sequence[str],
    risk_audit: Optional[RiskAuditOutput],
    repair: Optional[Callable[[str], str]] = None,
    prompt: str = "",
    audited_year: Optional[int] = None,
    moat_is_open: bool = False,
) -> ScreenedProse:
    """Keeps only verified prose: no layout, no invented dates, no typed or unknown figures, no baseless YoY claims, and
    with an audit of `audited_year` no claim about a line it could not read (`misstates_the_audit`).
    When the moat was not confirmed or not assessed (`moat_is_open`), no verdict on it either: code states the status.
    Sentences removed for a typed figure or an unknown slot get one repair call (`repair`) across all fields. `prompt` as in
    `screen_and_fill`."""
    no_risk_baseline = risk_audit is not None and risk_audit.disclosure_changes is None
    unknown = unknown_lines(facts, audited_year) if audited_year is not None else []

    def drop_baseless(key: str, text: str) -> str:
        text = drop_sentences(strip_layout(text), _DATE_CLAIM.search)
        if no_risk_baseline and key in _RISK_PROSE:
            text = drop_sentences(text, _YOY_CLAIM.search)
        if audited_year is not None and key in _FIGURE_PROSE:
            text = drop_sentences(text, lambda sentence: misstates_the_audit(sentence, facts, unknown))
        return text

    def clean(key: str, text: str) -> str:
        text = drop_baseless(key, text)
        return without_moat_verdicts(text, quotes).text if moat_is_open else text

    written = {key: raw[key] for key in PROSE_FIELDS if isinstance(raw.get(key), str) and raw[key].strip()}
    texts = {key: clean(key, text) for key, text in written.items()}
    backed = {key: drop_baseless(key, text) for key, text in written.items()}
    baseless = sum(_count_sentences(strip_layout(text)) - _count_sentences(backed[key]) for key, text in written.items())
    moats = [without_moat_verdicts(text, quotes) for text in backed.values()] if moat_is_open else []
    baseless += sum(screen.removed for screen in moats)
    # A shortened sentence is still there, so neither lost nor one more; one its figure removes next is counted there.
    shortened = sum(not screen_and_fill(left, facts, quotes).dropped for screen in moats for left in screen.shortened)
    results = screen_fields(texts, facts, quotes, repair=repair, clean=clean, prompt=prompt)
    prose: Dict[str, Optional[str]] = {key: (results[key].text or None) if key in results else None
                                       for key in PROSE_FIELDS}
    slots = {key: result.template for key, result in results.items() if result.text}
    removed_total = sum(result.dropped for result in results.values())
    if removed_total:
        logger.warning(f"Synthesis: removed {removed_total} sentence(s) with a typed figure or unknown slot.")
    counts = add_counts([*(result.counts for result in results.values()),
                         ProseCounts(sentences=baseless, baseless_claims=baseless + shortened, lost=baseless)]) if written else None
    return ScreenedProse(prose, slots, removed_total, counts)


def write_fallback_prose(
    ticker: str,
    company_name: str,
    fiscal_year: int,
    business_moat: Optional[BusinessMoatOutput],
    financial_audit: Optional[FinancialAuditOutput],
    forecast: Optional[ForecastOutput],
    dcf_valuation: Optional[DCFValuationOutput],
    risk_audit: Optional[RiskAuditOutput],
) -> Dict[str, str]:
    """Deterministic commentary per field, used when the LLM leaves a field empty or fails."""
    out: Dict[str, str] = {}
    summary: List[str] = [f"{company_name} ({ticker}), FY{fiscal_year} Form 10-K."]

    if business_moat is not None:
        if business_moat.moat_assessment == "verified":  # any other status is stated by `state_moat_status`
            out["business_commentary"] = business_moat.moat_rationale
            out["pillar_1_business_moat"] = (
                f"Primary moat: {business_moat.economic_moat_type} ({business_moat.moat_durability} durability, "
                f"{business_moat.moat_trajectory} trajectory). {business_moat.moat_rationale}"
            )
            summary.append(f"The business strategist classifies the primary moat as {business_moat.economic_moat_type}.")
        else:
            summary.append(f"Economic moat: {business_moat.moat_wording.label.lower()}.")
    else:
        out["pillar_1_business_moat"] = "The business and moat analysis is unavailable for this report."

    if financial_audit is not None:
        latest = financial_audit.multi_year_history[-1]
        serious = [f for f in financial_audit.forensic_findings if f.severity in ("high", "medium")]
        out["earnings_quality_commentary"] = financial_audit.auditor_summary
        net_debt = financial_audit.balance_sheet.net_debt
        if net_debt is None:
            unread = "the cash line" if financial_audit.balance_sheet.cash_and_equivalents is None else "a debt line"
            debt_clause = f"net debt is unknown ({unread} could not be read or confirmed). "
        elif net_debt > 0:
            debt_clause = f"net debt is {format_value(net_debt, 'usd_m')}. "
        else:
            debt_clause = f"net cash is {format_value(-net_debt, 'usd_m')}. "
        fcf_clause = ("unknown free cash flow (a cash flow line could not be read or confirmed)" if latest.free_cash_flow is None
                      else f"free cash flow of {format_value(latest.free_cash_flow, 'usd_m')}")
        out["pillar_2_financial_durability"] = (
            f"FY{latest.fiscal_year} revenue was {format_value(latest.revenue, 'usd_m')} with an operating margin of "
            f"{format_value(latest.operating_margin_pct, 'pct')} and {fcf_clause}; "
            f"{debt_clause}{len(serious)} high/medium forensic finding(s) were flagged."
        ) if latest.operating_margin_pct is not None else financial_audit.auditor_summary
        out["cash_flow_balance_sheet_commentary"] = (
            "See Tables D and E for the FCF bridge, capital intensity, dilution, liquidity and returns."
        )
        summary.append(f"The audit flagged {len(serious)} high/medium forensic finding(s).")
    else:
        out["pillar_2_financial_durability"] = "The financial statement audit is unavailable for this report."

    if forecast is not None:
        out["forecast_commentary"] = (
            f"The base case projects a {forecast.revenue_cagr_pct:.1f}% revenue CAGR over "
            f"{forecast.forecast_horizon_years} years and cumulative UFCF of {format_value(forecast.cumulative_fcf, 'usd_m')} "
            f"({forecast.guidance_source.replace('_', ' ')})."
        )

    if dcf_valuation is not None:
        v = dcf_valuation
        out["valuation_commentary"] = v.valuation_summary
        if v.net_debt is None:
            valuation_line = (
                f"The base-case DCF enterprise value is {format_value(v.enterprise_value, 'usd_m')}; net debt is unknown (a debt or "
                "cash line could not be read or confirmed), so no per-share fair value or stance is stated."
            )
        elif v.implied_fair_value_per_share is None:
            valuation_line = (
                f"The base-case DCF equity value is {format_value(v.equity_value, 'usd_m')}; the share count is unknown (it could not "
                "be read or confirmed), so no per-share fair value or stance is stated."
            )
        elif v.current_share_price is not None:
            valuation_line = (
                f"The base-case DCF fair value is ${v.implied_fair_value_per_share:,.2f} per share against a "
                f"${v.current_share_price:,.2f} share price ({v.upside_downside_pct:+.1f}%, {v.valuation_stance})."
            )
        else:
            valuation_line = (
                f"The base-case DCF fair value is ${v.implied_fair_value_per_share:,.2f} per share; no market price "
                "was available, so no stance is stated."
            )
        out["pillar_3_valuation_asymmetry"] = valuation_line
        out["bottom_line"] = valuation_line
        summary.append(valuation_line)
    else:
        out["pillar_3_valuation_asymmetry"] = "The DCF valuation is unavailable for this report."

    if risk_audit is not None:
        threat = risk_audit.primary_existential_threat or "No primary existential threat was identified."
        out["risk_commentary"] = (
            f"- Primary existential threat: {threat}\n"
            f"- Overall risk profile: {risk_audit.overall_risk_profile}.\n"
            + (
                f"- Disclosure baseline: compared against the FY{risk_audit.disclosure_changes.prior_fiscal_year} Item 1A."
                if risk_audit.disclosure_changes else "- No prior-year Item 1A baseline was available."
            )
        )
        primary = next((r for r in risk_audit.identified_risks if r.risk_id == risk_audit.primary_threat_risk_id), None)
        out["bear_case_commentary"] = (
            f"A bear case should stress the model lines the primary threat ({primary.risk_id}) hits: "
            f"{', '.join(primary.financial_transmission)}."
            if primary is not None and primary.financial_transmission else threat
        )
        out["disclosure_change_commentary"] = ""
        summary.append(f"The overall risk profile is {risk_audit.overall_risk_profile}.")

    out["executive_summary"] = " ".join(summary)
    return out


def fill_empty_prose(prose: Dict[str, Optional[str]], fallback: Dict[str, str]) -> Dict[str, Optional[str]]:
    """Every field the LLM left empty (or that the screen emptied) takes its deterministic fallback."""
    return {key: prose.get(key) or fallback.get(key) for key in PROSE_FIELDS}


def state_moat_status(prose: Dict[str, Optional[str]], route: str, business_moat: Optional[BusinessMoatOutput]) -> Dict[str, Optional[str]]:
    """The prose with the Strategist's own sentence on the moat in front of Pillar 1 (and of the moat section of a moat-only
    report) when no moat was verified: what the check found is stated by code, not left to the writer."""
    sentence = business_moat.moat_wording.sentence if business_moat is not None else ""
    if not sentence:
        return prose
    fields = ("pillar_1_business_moat", *(("business_commentary",) if route == "business_moat_only" else ()))
    return {**prose, **{key: f"{sentence} {prose.get(key) or ''}".strip() for key in fields}}
