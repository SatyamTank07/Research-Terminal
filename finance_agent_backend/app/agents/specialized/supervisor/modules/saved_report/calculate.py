"""Ranks the saved runs that can answer a question, and checks which fiscal years a run's figures reach."""

from typing import Any, List, Mapping, Optional, Sequence, TypeVar

from app.agents.specialized.supervisor.modules.query_intent import ReportType
from app.agents.specialized.supervisor.modules.saved_report.schema import RunInfo

# The output a run must hold to answer a question on the topic; a question on the whole company needs a full report.
TOPIC_OUTPUT: Mapping[str, str] = {
    "financial_audit_only": "financial_audit",
    "business_moat_only": "business_moat",
    "risk_factors_only": "risk_audit",
    "dcf_valuation_only": "dcf_valuation",
}
Run = TypeVar("Run", bound=RunInfo)


def rank_saved_runs(
    runs: Sequence[Run], conversation_id: Optional[str], report_type: ReportType, year: Optional[int], latest_year: int,
) -> List[Run]:
    """The runs that cover the topic, best first; `runs` come newest first.

    This chat goes before the user's other chats. A run made with the user's own WACC, growth, beta or price never
    leaves its chat: elsewhere it would pass as the house view. With a year, runs on that filing go first and the
    others stay as candidates for `holds_year`. Without one, another chat's run must be on the latest ingested 10-K,
    so a newer filing is never passed over unnoticed.
    """
    here = [r for r in runs if r.conversation_id == conversation_id and _covers(r, report_type)]
    elsewhere = [r for r in runs if r.conversation_id != conversation_id and _covers(r, report_type)
                 and not _has_user_inputs(r)]
    if year is None:
        return here + [r for r in elsewhere if r.fiscal_year == latest_year]
    ranked = here + elsewhere
    return [r for r in ranked if r.fiscal_year == year] + [r for r in ranked if r.fiscal_year != year]


def _covers(run: RunInfo, report_type: ReportType) -> bool:
    output = TOPIC_OUTPUT.get(report_type)
    return run.route == report_type if output is None else output in run.output_keys


def _has_user_inputs(run: RunInfo) -> bool:
    return any(key != "ticker" and value is not None for key, value in run.valuation_overrides.items())


def holds_year(outputs: Mapping[str, Any], report_type: ReportType, year: int) -> bool:
    """True when a run on another filing still holds figures for `year` on the topic (history, tables or forecast)."""
    if report_type == "business_moat_only":
        moat = outputs.get("business_moat")
        return moat is not None and any(f.fiscal_year == year for f in [*moat.segment_financials, *moat.revenue_lines])
    if report_type == "risk_factors_only":
        changes = getattr(outputs.get("risk_audit"), "disclosure_changes", None)
        return changes is not None and changes.prior_fiscal_year == year
    audit, forecast = outputs.get("financial_audit"), outputs.get("forecast")
    if audit is not None and any(row.fiscal_year == year for row in audit.multi_year_history):
        return True
    return (report_type != "financial_audit_only" and forecast is not None
            and 0 < year - forecast.fiscal_year <= forecast.forecast_horizon_years)
