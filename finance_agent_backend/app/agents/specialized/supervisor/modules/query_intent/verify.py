"""Screens the judge's labels: a failed or unusable call is `unclear`, and only an instruction changes inputs."""

from typing import Mapping, Optional, get_args

from app.agents.specialized.supervisor.modules.query_intent.schema import (
    QueryIntent,
    ReportType,
    RequestKind,
    SupervisorExtraction,
)

CONVERSATIONAL = "conversational"
BROAD_REPORT = "full_10k_report"
VALUATION_REPORT = "dcf_valuation_only"
# The report type that holds each topic; "other" is held by none. The judge names a topic, never a report, because it
# is sure what a question is about and unsure whether a report covers it.
TOPIC_REPORT: Mapping[str, ReportType] = {
    "financials": "financial_audit_only",
    "business": "business_moat_only",
    "risks": "risk_factors_only",
    "valuation": VALUATION_REPORT,
    "whole_company": BROAD_REPORT,
}
HELP_REPLY = (
    "I research US-listed companies from their 10-K filings. Ask me for a full report, a DCF valuation, a financial "
    "audit, a business and moat analysis or a risk review, or ask a question about a company."
)
UNCLEAR_REPLY = "I could not read that request just now. Nothing was run or changed; please send it again."
NOT_COVERED_REPLY = (
    "None of my reports cover that, so I ran nothing. I can answer from a company's financial statements, business and "
    "moat, risk factors, forecast and valuation."
)
COMPARISON_REPLY = (
    "I answer about one company at a time, so I cannot compare companies in one question yet. "
    "Please ask about each company separately."
)


MAX_COMPANY_REPLY_WORDS = 3
_REPORT_WORDS = frozenset({"report", "full", "analyze", "analyse", "analysis", "everything"})


def resume_pending_request(intent: QueryIntent, message: str, pending: Optional[str]) -> QueryIntent:
    """The report asked for before we asked "which company?", when this message only supplies the company.

    "Apple" on its own reads as a request for everything about Apple, although the user already said "run a DCF"."""
    words = message.lower().split()
    if (pending not in TOPIC_REPORT.values() or intent.report_type != BROAD_REPORT or len(words) > MAX_COMPANY_REPLY_WORDS
            or _REPORT_WORDS & {word.strip(".,!?") for word in words}):
        return intent
    return QueryIntent(kind="new_analysis", report_type=pending, provenance="deterministic_rule", sets_inputs=True)


def verify_query_intent(extraction: Optional[SupervisorExtraction], names_company: bool = False) -> QueryIntent:
    """Keeps a known kind and turns its topic into a report type.

    A "general" question that names a company is a company question: its answer needs a filing, not general knowledge.
    A question asked with the user's own valuation input needs a new valuation, because no saved one used that input.
    """
    if extraction is None or extraction.kind not in get_args(RequestKind):
        return QueryIntent(kind="unclear", report_type=None, provenance="deterministic_rule")
    kind = extraction.kind
    names_input = extraction.sets_valuation_input or bool(extraction.input_changes)
    report_type = TOPIC_REPORT.get(extraction.topic)
    if kind == "general_question" and names_company:
        kind = "company_question"
    if kind == "company_question" and extraction.sets_valuation_input:
        kind = "new_analysis"
    if kind == "new_analysis":
        report_type = report_type or (VALUATION_REPORT if names_input else BROAD_REPORT)
    elif kind != "company_question":
        report_type = None
    return QueryIntent(
        kind=kind, report_type=report_type, provenance="llm_inferred",
        sets_inputs=kind == "new_analysis" or extraction.sets_valuation_input,
    )
