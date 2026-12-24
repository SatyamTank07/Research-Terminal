"""Golden scenarios: one chat turn each, with the canned structured LLM answers that turn needs.

The Supervisor's routing and the Synthesizer's prose are the only LLM answers with content; every other
LLM call gets "{}", so agents take their deterministic paths (the code being moved).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

# In fact-slot form, as the model writes it. One sentence types a figure, so the screen must drop it; the
# discount-rate slot fills on the routes with a valuation and drops its sentence on the others.
SYNTHESIS_PROSE: Dict[str, str] = {
    "executive_summary": "The filing supports a balanced view of the business. Revenue reached $999,999 million last year.",
    "bottom_line": "The stance depends on whether margins hold.",
    "pillar_1_business_moat": "The business relies on its installed base and its brand.",
    "pillar_2_financial_durability": "Cash generation covers reinvestment needs.",
    "pillar_3_valuation_asymmetry": "The valuation case rests on the base-case cash flows.",
    "business_commentary": "Segment disclosure frames the revenue mix.",
    "earnings_quality_commentary": "Reported and normalized earnings are compared year by year.",
    "cash_flow_balance_sheet_commentary": "Free cash flow funds buybacks and dividends.",
    "forecast_commentary": "Growth fades toward the terminal rate.",
    "valuation_commentary": "The discount rate drives most of the value range. It is {wacc} in the base case.",
    "risk_commentary": "Risk disclosures focus on competition and regulation.",
    "bear_case_commentary": "A demand slowdown is the main bear case.",
    "disclosure_change_commentary": "Year-over-year risk changes are limited.",
}


@dataclass(frozen=True)
class Scenario:
    name: str
    query: str
    extraction: Dict[str, Any]
    session_state: Optional[Dict[str, Any]] = None
    saved_run: Optional[str] = None  # the scenario whose finished run this chat already holds
    inputs: Dict[str, str] = field(default_factory=dict)  # the valuation inputs the message sets, each number as typed

    def structured_responses(self) -> Dict[str, Dict[str, Any]]:
        changes = [{"input": name, "action": "set", "number": number} for name, number in self.inputs.items()]
        year = self.extraction.get("extracted_year")  # typed in the query
        asked = {"used_for": "which_report" if year else "other", "counted_from": "typed" if year else "none",
                 "typed": str(year) if year else None}
        return {"SupervisorExtraction": self.extraction, "InputChanges": {"changes": changes}, "YearReference": asked,
                "ResearchSynthesisPayload": SYNTHESIS_PROSE}


def _question(topic: str, ticker: str) -> Dict[str, Any]:
    return {"kind": "company_question", "topic": topic, "extracted_ticker": ticker, "extracted_year": None,
            "routing_reasoning": "golden scenario"}


def _research(topic: str, ticker: Optional[str], year: Optional[int], sets_input: bool = False) -> Dict[str, Any]:
    return {
        "kind": "new_analysis",
        "topic": topic,
        "extracted_ticker": ticker,
        "extracted_year": year,
        "sets_valuation_input": sets_input,
        "routing_reasoning": "golden scenario",
    }


# The follow-up names neither a year nor the company, so the run stays on the session's FY2024 filing
# instead of jumping to the latest (FY2025).
_AAPL_SESSION = {
    "active_ticker": "AAPL",
    "active_company": "Apple Inc.",
    "active_fiscal_year": 2024,
    "available_fiscal_years": [2025, 2024],
    "last_query_type": "full_10k_report",
    "valuation_overrides": {"ticker": "AAPL", "terminal_growth": 0.03},
}

SCENARIOS: Dict[str, Scenario] = {
    scenario.name: scenario
    for scenario in [
        Scenario("full_aapl_2025", "Write a full 10-K research report on Apple for FY2025",
                 _research("whole_company", "AAPL", 2025)),
        Scenario("full_amzn_2025", "Write a full 10-K research report on Amazon for FY2025",
                 _research("whole_company", "AMZN", 2025)),
        Scenario("full_nvda_2026", "Write a full 10-K research report on NVIDIA for FY2026",
                 _research("whole_company", "NVDA", 2026)),
        Scenario("full_tsla_2025", "Write a full 10-K research report on Tesla for FY2025",
                 _research("whole_company", "TSLA", 2025)),
        Scenario("dcf_aapl_2025_overrides", "Run a DCF on Apple for FY2025 with a WACC of 9% and terminal growth of 3%",
                 _research("valuation", "AAPL", 2025, sets_input=True), inputs={"wacc": "9%", "terminal_growth": "3%"}),
        Scenario("audit_aapl_2025", "Audit Apple's FY2025 financial statements",
                 _research("financials", "AAPL", 2025)),
        Scenario("moat_nvda_2026", "What is NVIDIA's business model and economic moat in FY2026?",
                 _research("business", "NVDA", 2026)),
        Scenario("risk_tsla_2025", "What are Tesla's main risk factors in FY2025?",
                 _research("risks", "TSLA", 2025)),
        Scenario("followup_dcf_aapl_session", "Now run the DCF again with a beta of 1.4",
                 _research("valuation", None, None, sets_input=True), session_state=_AAPL_SESSION,
                 inputs={"beta": "1.4"}),
        Scenario("question_from_saved_audit", "How did Apple's revenue and operating margin move?",
                 _question("financials", "AAPL"), saved_run="audit_aapl_2025"),
        Scenario("question_not_in_saved_risk_report", "How did Tesla's lawsuits end?",
                 _question("risks", "TSLA"), saved_run="risk_tsla_2025"),
        Scenario("question_without_saved_run", "Does NVIDIA have a moat?", _question("business", "NVDA")),
        Scenario("chat_what_is_dcf", "What is a discounted cash flow valuation?", {
            "kind": "general_question",
            "extracted_ticker": None,
            "extracted_year": None,
            "routing_reasoning": "golden scenario",
        }),
    ]
}
