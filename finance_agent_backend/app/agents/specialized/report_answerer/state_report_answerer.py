"""What the Report Answerer reads (one finished research run) and what it returns (one checked chat answer)."""

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Literal, Optional, Tuple

from app.agents.shared.citations import SourceRef

AnswerStatus = Literal["answered", "not_in_report", "failed"]


@dataclass(frozen=True)
class ReportRecord:
    """One finished research run: its agents' outputs and the prose its report published, in fact-slot form."""

    ticker: str
    company_name: str
    fiscal_year: int
    report_date: date
    outputs: Dict[str, Any]
    prose_slots: Dict[str, str] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()
    year_end: Optional[date] = None  # the last day of `fiscal_year`; None when the filing's date is not known


@dataclass(frozen=True)
class ReportAnswer:
    """`answered`: every figure, rating and quote comes from the run. `not_in_report`: nothing checked could back an
    answer. `failed`: the model call did not return a usable reply."""

    status: AnswerStatus
    content: str
    sources: List[SourceRef] = field(default_factory=list)
