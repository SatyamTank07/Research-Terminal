"""The judge's answer about the user's request, and the verified intent the checklist acts on."""

from dataclasses import dataclass
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

ReportType = Literal[
    "full_10k_report",
    "dcf_valuation_only",
    "financial_audit_only",
    "business_moat_only",
    "risk_factors_only",
]
QueryType = Literal[
    "full_10k_report",
    "dcf_valuation_only",
    "financial_audit_only",
    "business_moat_only",
    "risk_factors_only",
    "conversational",
]
Topic = Literal["financials", "business", "risks", "valuation", "whole_company", "other"]
RequestKind = Literal["new_analysis", "company_question", "general_question", "greeting_or_help"]


class InputChange(BaseModel):
    """One valuation input the user changes. The number is copied, not converted: code reads its value and unit."""

    input: Literal["wacc", "terminal_growth", "beta", "share_price", "all"] = Field(
        ..., description="wacc is also called discount rate, hurdle rate, cost of capital or required return. "
        "terminal_growth is growth forever. `all` only with `clear`.")
    action: Literal["set", "raise", "lower", "clear"] = Field(
        ..., description="set: to a given value. raise / lower: by an amount. clear: back to our own value (for wacc that is the CAPM one).")
    number: Optional[str] = Field(
        None, description="The number exactly as the user typed it, with its unit: the new value for set, the amount for "
        "raise / lower. Null when the user gives none, and for clear.")


class SupervisorExtraction(BaseModel):
    """What the routing call returns: labels only, never a reply to the user."""

    kind: RequestKind = Field(
        ...,
        description="new_analysis: run a report or valuation. company_question: a question about one company. "
        "general_question: finance knowledge about no company. greeting_or_help: greeting, thanks, or what can you do.",
    )
    topic: Topic = Field(
        "other",
        description="What the message is about. financials: figures from the statements. business: products, segments, "
        "customers, competition, moat. risks: risks and lawsuits. valuation: fair value, discount rate, forecast. "
        "whole_company: the company in general. other: anything else, such as executive pay, news or share price moves.",
    )
    extracted_ticker: Optional[str] = Field(
        None, description="Exchange ticker of the company the message is about (e.g. AAPL, TSLA, NVDA)"
    )
    extracted_year: Optional[int] = Field(
        None, description="Extracted 4-digit fiscal year if explicitly requested by user (e.g. 2023)"
    )
    sets_valuation_input: bool = Field(
        False,
        description="True only when the user tells us to use their own discount rate, terminal growth, beta or share "
        "price, or to go back to the defaults. False when they ask about such a value.",
    )
    input_changes: List[InputChange] = Field(
        default_factory=list,
        description="Every valuation input this message changes; empty when `sets_valuation_input` is false",
    )
    compares_companies: bool = Field(
        False, description="True only when the message asks about two or more named companies side by side"
    )
    routing_reasoning: str = Field(default="", description="Brief explanation of the routing classification")


@dataclass(frozen=True)
class QueryIntent:
    """What to do with the message. `unclear` means the routing call failed. `report_type` is None on a company
    question that no report type covers, and on every kind that is not about a company."""

    kind: Literal["new_analysis", "company_question", "general_question", "greeting_or_help", "unclear"]
    report_type: Optional[ReportType]
    provenance: Literal["deterministic_rule", "llm_inferred"]
    sets_inputs: bool = False  # the message changes the remembered valuation inputs
