"""State and Output Schemas for Lead Supervisor Agent."""

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field

from app.agents.pipeline.contract import RunContext
from app.agents.specialized.report_answerer import ReportRecord
from app.agents.specialized.supervisor.modules.query_intent import QueryType

__all__ = ["QueryType", "RoutingPlan", "TurnResolution"]


class RoutingPlan(BaseModel):
    """The resolved route, filing and valuation parameters for one chat turn."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    ticker: str = Field(..., description="Stock ticker symbol (e.g. AAPL)")
    company_name: Optional[str] = Field(None, description="Company corporate name")
    fiscal_year: int = Field(..., description="Resolved target 10-K fiscal year")
    year_requested: Optional[int] = Field(
        None, description="Original fiscal year requested by user if explicitly specified"
    )
    year_substituted: bool = Field(
        default=False,
        description="Explicit provenance flag: True if requested year was unavailable and catalog substituted latest year",
    )
    available_fiscal_years: List[int] = Field(
        default_factory=list,
        description="All distinct fiscal years available in the catalog for this ticker, sorted DESC",
    )
    document_id: Optional[str] = Field(None, description="UUID of document in documents table")
    query_type: QueryType = Field(..., description="Execution path for the pipeline")
    routing_provenance: Literal["deterministic_rule", "llm_inferred"] = Field(
        default="deterministic_rule",
        description="Provenance tag: whether intent was resolved by deterministic rules or LLM inference",
    )
    conversational_response: Optional[str] = Field(
        default=None,
        description="The reply when query_type == 'conversational': fixed text, or a labelled general answer",
    )
    valuation_overrides: Dict[str, Any] = Field(
        default_factory=dict,
        description="Range-checked user valuation parameters (wacc, terminal_growth, beta, share_price as decimals / $), "
        "merged with ones remembered from earlier turns for the same ticker",
    )
    parameter_notes: List[str] = Field(
        default_factory=list, description="Why a user-specified parameter was ignored, or where a value was carried from"
    )
    saved_report: Optional[ReportRecord] = Field(
        default=None, exclude=True, description="The saved report a question about the company is answered from"
    )
    updated_session_state: Optional[Dict[str, Any]] = Field(
        default=None, description="Updated active session state to persist to PostgreSQL conversation record"
    )


@dataclass(frozen=True)
class TurnResolution:
    """What the Supervisor hands the pipeline for one chat turn: a report to run (`run_context`), a saved report to
    answer from (`saved_report`), or a reply that is already written."""

    route: str
    plan: RoutingPlan
    run_context: Optional[RunContext]
    conversational_response: Optional[str]
    session_update: Optional[Dict[str, Any]]
    parameter_notes: Tuple[str, ...]
    saved_report: Optional[ReportRecord] = None
