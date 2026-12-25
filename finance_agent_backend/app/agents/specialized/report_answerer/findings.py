"""The run's checked words as slots: ratings and labels that code set, and the verified filing quotes.

A question such as "does it have a moat?" can have the right answer "none was verified", with no figure and no quote
behind it. Offering the rating as a slot lets that answer rest on something code set, like a figure does. A quote's
slot fills to its citation marker only.
"""

from typing import Any, Dict, Optional, Tuple

from app.agents.shared.facts import FactList
from app.agents.specialized.business_strategist import BusinessMoatOutput
from app.agents.specialized.financial_auditor import FinancialAuditOutput
from app.agents.specialized.forecasting_analyst import ForecastOutput
from app.agents.specialized.risk_analyst import RiskAuditOutput
from app.agents.specialized.valuation_specialist import DCFValuationOutput

MOAT_ASSESSMENTS = {
    "verified": "backed by verified filing quotes",
    "no_moat": "no moat was found",
    "unsupported": "a moat was proposed but no filing quote supported it",
    "not_assessed": "the moat was not assessed",
}
FORECAST_BASES = {
    "mdna_informed": "drivers informed by management's discussion in the 10-K and screened in code",
    "historical_fade": "a fade of the company's own history, without management guidance",
}
WACC_SOURCES = {"user_override": "set by the user", "capm_blended": "built with CAPM"}


def report_findings(outputs: Dict[str, Any]) -> FactList:
    """Every rating and label of the run, by the agent that set it."""
    facts = FactList()
    if (moat := outputs.get("business_moat")) is not None:
        _add_moat(facts, moat)
    if (audit := outputs.get("financial_audit")) is not None:
        _add_audit(facts, audit)
    if (forecast := outputs.get("forecast")) is not None:
        _add_forecast(facts, forecast)
    if (valuation := outputs.get("dcf_valuation")) is not None:
        _add_valuation(facts, valuation)
    if (risk := outputs.get("risk_audit")) is not None:
        _add_risk(facts, risk)
    return facts


def _add_moat(facts: FactList, moat: BusinessMoatOutput) -> None:
    facts.add_words("moat_type", "Primary economic moat", _none_in_prose(moat.economic_moat_type))
    facts.add_words("moat_durability", "Moat durability", _none_in_prose(moat.moat_durability))
    facts.add_words("moat_trajectory", "Moat trajectory", moat.moat_trajectory)
    facts.add_words("moat_evidence", "Evidence behind the moat rating", MOAT_ASSESSMENTS.get(moat.moat_assessment))


def _none_in_prose(rating: str) -> str:
    return "no moat" if rating == "None" else rating


def _add_audit(facts: FactList, audit: FinancialAuditOutput) -> None:
    for n, finding in enumerate(audit.forensic_findings, start=1):
        year = f" in FY{finding.fiscal_year}" if finding.fiscal_year else ""
        facts.add_words(f"audit_finding_{n}", f"Audit finding {n} (on {finding.metric.replace('_', ' ')})",
                        f"{finding.code.replace('_', ' ').lower()}{year} ({finding.severity} severity)")
    if not audit.forensic_findings:
        facts.add_words("audit_findings", "Audit findings", "no red flags were raised")
    unreadable = audit.balance_sheet.unread_net_debt_lines
    if audit.balance_sheet.net_debt is None:
        lines = f" ({', '.join(unreadable)} could not be read or confirmed)" if unreadable else ""
        facts.add_words("net_debt_status", "Net debt", f"unknown{lines}")
    facts.add_words("securities_not_counted", "Investments left out of liquid cash and net debt (not shown to be marketable)",
                    audit.balance_sheet.securities_not_counted)
    if audit.balance_sheet.unread_noncontrolling_interests:
        facts.add_words("noncontrolling_interests_status", "Noncontrolling interests",
                        "not read or confirmed, so not subtracted from the equity value")


def _add_forecast(facts: FactList, forecast: ForecastOutput) -> None:
    facts.add_words("forecast_basis", "What the forecast is based on", FORECAST_BASES.get(forecast.guidance_source))


def _add_valuation(facts: FactList, valuation: DCFValuationOutput) -> None:
    facts.add_words("valuation_stance", "Valuation stance", valuation.valuation_stance)
    if valuation.per_share_gap:
        facts.add_words("fair_value_status", "Fair value per share and stance", f"not stated ({valuation.per_share_gap})")
    facts.add_words("discount_rate_basis", "How the discount rate was set",
                    WACC_SOURCES.get(valuation.wacc_audit.wacc_source))


def _add_risk(facts: FactList, risk: RiskAuditOutput) -> None:
    facts.add_words("risk_profile", "Overall risk profile", risk.overall_risk_profile)
    if risk.data_quality.coverage_mode == "not_provided":
        facts.add_words("risk_disclosure", "Risk factors", "the filing provides no risk factors")
    for item in risk.identified_risks:
        name = f"{item.risk_id}, {item.risk_title}"
        facts.add_words(f"risk_{item.risk_id}_severity", f"Severity of {name}", item.severity)
        facts.add_words(f"risk_{item.risk_id}_likelihood", f"Likelihood of {name}", item.likelihood)
        facts.add_words(f"risk_{item.risk_id}_impact", f"Impact of {name}", item.impact)
        if item.disclosure_change != "Not Assessed":
            facts.add_words(f"risk_{item.risk_id}_change", f"Disclosure of {name} against the prior-year filing",
                            item.disclosure_change)


def report_quotes(outputs: Dict[str, Any]) -> FactList:
    """Every verified filing quote of the run, as a slot that fills to its citation marker."""
    facts = FactList()
    if (moat := outputs.get("business_moat")) is not None:
        for n, evidence in enumerate(moat.evidence, start=1):
            subject = f" ({evidence.subject})" if evidence.subject and "_" not in evidence.subject else ""
            _add_quote(facts, f"quote_moat_{n}", evidence.claim.replace("_", " ") + subject, evidence.chunk_id,
                       evidence.quote)
    if (risk := outputs.get("risk_audit")) is not None:
        for item in risk.identified_risks:
            for n, evidence in enumerate((e for e in item.evidence if e.verified), start=1):
                _add_quote(facts, f"quote_risk_{item.risk_id}_{n}", f"{item.risk_id}, {item.risk_title}",
                           evidence.chunk_id, evidence.quote)
            mitigation = item.mitigation_evidence
            if mitigation is not None and mitigation.verified:
                _add_quote(facts, f"quote_mitigation_{item.risk_id}", f"mitigation of {item.risk_id}",
                           mitigation.chunk_id, mitigation.quote)
        if risk.disclosure_changes is not None:
            for n, passage in enumerate(risk.disclosure_changes.new_passages, start=1):
                _add_quote(facts, f"quote_new_risk_text_{n}", "text new in this year's risk factors", passage.chunk_id,
                           passage.text)
    return facts


def _add_quote(facts: FactList, fact_id: str, about: str, chunk_id: Optional[str], quote: str) -> None:
    source: Optional[Tuple[str, str, str]] = ("quote", chunk_id, quote) if chunk_id else None
    facts.add_words(fact_id, f"Filing quote on {about}", quote, source, marker_only=True)


__all__ = ["report_findings", "report_quotes"]
