"""Phrasings the router must sort: a question is not an order, and asking about an input does not set it."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from app.agents.specialized.supervisor import SupervisorExtraction
from app.agents.specialized.supervisor.modules.company_resolution import message_names_company, resolve_company
from app.agents.specialized.supervisor.modules.query_intent import resume_pending_request, verify_query_intent
from app.agents.specialized.supervisor.modules.session_continuity import PENDING_REPORT

AAPL_CHAT: Dict[str, Any] = {
    "active_ticker": "AAPL", "active_company": "Apple Inc.", "active_fiscal_year": 2025,
    "available_fiscal_years": [2025, 2024], "last_query_type": "full_10k_report",
}
WACC_FIRST = ("Run a DCF with an 8% discount rate", "Which company or stock ticker would you like me to evaluate?")


@dataclass(frozen=True)
class RoutingCase:
    """`reports`: the report types that would hold the answer; empty = none may be named."""

    text: str
    kind: str
    reports: Tuple[str, ...] = ()
    ticker: Optional[str] = None
    sets_inputs: bool = False
    session: Optional[Dict[str, Any]] = None
    earlier: Tuple[str, ...] = ()  # alternating user / assistant messages before this one


AUDIT, DCF, MOAT, RISK, FULL = (
    "financial_audit_only", "dcf_valuation_only", "business_moat_only", "risk_factors_only", "full_10k_report")

ROUTING_CASES: Tuple[RoutingCase, ...] = (
    RoutingCase("Why is the WACC 9%?", "company_question", (DCF,), "AAPL", session=AAPL_CHAT),
    RoutingCase("Use a 9% WACC", "new_analysis", (DCF,), "AAPL", True, session=AAPL_CHAT),
    RoutingCase("What is it worth at a beta of 1.4?", "new_analysis", (DCF,), "AAPL", True, session=AAPL_CHAT),
    RoutingCase("And its debt?", "company_question", (AUDIT,), "AAPL", session=AAPL_CHAT),
    RoutingCase("Does it have a moat?", "company_question", (MOAT,), "AAPL", session=AAPL_CHAT),
    RoutingCase("What was Tesla's operating margin in 2024?", "company_question", (AUDIT,), "TSLA", session=AAPL_CHAT),
    RoutingCase("How much revenue does Amazon get from AWS?", "company_question", (MOAT,), "AMZN"),
    RoutingCase("What lawsuits does Tesla face?", "company_question", (RISK,), "TSLA"),
    RoutingCase("Is Nvidia overvalued?", "company_question", (DCF,), "NVDA"),
    RoutingCase("Is Microsoft a good company?", "company_question", (FULL,), "MSFT"),
    RoutingCase("How much does Walmart's CEO earn?", "company_question", (), "WMT"),
    RoutingCase("What did the stock do last week?", "company_question", (), "AAPL", session=AAPL_CHAT),
    RoutingCase("How did Nvidia's stock react to its latest earnings?", "company_question", (), "NVDA"),
    RoutingCase("Analyze Coca-Cola", "new_analysis", (FULL,), "KO", True),
    RoutingCase("Run a DCF on Tesla", "new_analysis", (DCF,), "TSLA", True, session=AAPL_CHAT),
    RoutingCase("Audit Pfizer's financial statements", "new_analysis", (AUDIT,), "PFE", True),
    RoutingCase("Now show me the risk factors", "new_analysis", (RISK,), "AAPL", True, session=AAPL_CHAT),
    RoutingCase("Apple", "new_analysis", (DCF,), "AAPL", True, session={PENDING_REPORT: DCF}, earlier=WACC_FIRST),
    RoutingCase("What is a discounted cash flow valuation?", "general_question", session=AAPL_CHAT),
    RoutingCase("How is WACC calculated?", "general_question"),
    RoutingCase("Explain that more simply", "general_question", earlier=("What is free cash flow?", "Cash left after capex.")),
    RoutingCase("hi", "greeting_or_help"),
    RoutingCase("What can you do?", "greeting_or_help", session=AAPL_CHAT),
)


def history(case: RoutingCase) -> List[Dict[str, str]]:
    turns = [{"role": "user" if n % 2 == 0 else "assistant", "content": text} for n, text in enumerate(case.earlier)]
    return [*turns, {"role": "user", "content": case.text}]


def routing_errors(case: RoutingCase, extraction: SupervisorExtraction) -> List[str]:
    """What differs after the code's own checks, which is what the user would get."""
    session = case.session or {}
    intent = verify_query_intent(extraction, message_names_company(case.text, extraction.extracted_ticker, session))
    intent = resume_pending_request(intent, case.text, session.get(PENDING_REPORT))
    errors = []
    if intent.kind != case.kind:
        errors.append(f"kind {intent.kind}, expected {case.kind}")
    if (intent.report_type or "") not in (case.reports or ("",)):
        errors.append(f"report {intent.report_type}, expected {' or '.join(case.reports) or 'none'}")
    if case.ticker is not None:
        company = resolve_company(None, extraction.extracted_ticker, session.get("active_ticker"))
        if company is None or company.ticker != case.ticker:
            errors.append(f"ticker {company.ticker if company else None}, expected {case.ticker}")
    if intent.sets_inputs != case.sets_inputs:
        errors.append(f"sets inputs {intent.sets_inputs}, expected {case.sets_inputs}")
    if extraction.compares_companies:
        errors.append("read as a comparison")
    return errors
