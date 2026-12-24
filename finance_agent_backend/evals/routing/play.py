"""Plays one case through the real `SupervisorAgent.route` on the fixed desk of `world.py`.

Replaced: the database reads, today's date and the model calls. The routing reply and the readers of valuation
inputs and years are handed in, and a general answer is never written, because only the choice to write one is graded.
"""

from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import patch

from app.agents.specialized.report_answerer import ReportRecord
from app.agents.specialized.supervisor import SESSION_KEY, RoutingPlan, SupervisorAgent, SupervisorExtraction
from app.agents.specialized.supervisor.context import FilingCatalogError, FilingRecord
from app.agents.specialized.supervisor.modules.company_resolution import CLARIFY_ENTITY_MESSAGE
from app.agents.specialized.supervisor.modules.filing_resolution import YearReference
from app.agents.specialized.supervisor.modules.query_intent import (
    COMPARISON_REPLY,
    CONVERSATIONAL,
    HELP_REPLY,
    NOT_COVERED_REPLY,
)
from app.agents.specialized.supervisor.modules.session_continuity import pending_input_of
from app.agents.specialized.supervisor.modules.valuation_parameters import InputChanges, input_question
from app.agents.specialized.supervisor.write import GENERAL_LABEL
from evals.chat.reports import golden_reports
from evals.routing.cases import (
    ASKS_COMPANY,
    ASKS_INPUT,
    COMPARISON,
    FROM_SAVED,
    GENERAL,
    HELP,
    NOT_COVERED,
    NOT_HELD,
    Case,
    history,
)
from evals.routing.world import CATALOG, CHATS, SAVED_REPORTS, TODAY

SUPERVISOR = "app.agents.specialized.supervisor"
FAILED = "failed"  # the routing call gave nothing usable
THIS_CHAT, OTHER_CHAT = "this chat", "another chat"


@dataclass(frozen=True)
class Outcome:
    """What the user got. `company` is the one whose filings were looked up; None when none was."""

    route: str
    company: Optional[str]
    year: Optional[int]
    told_year_missing: bool
    inputs: Mapping[str, float]
    notes: Tuple[str, ...]


@dataclass(frozen=True)
class SavedRun:
    record: ReportRecord
    conversation_id: str
    valuation_overrides: Mapping[str, Any]
    route: str = "full_10k_report"

    @property
    def id(self) -> str:
        return self.record.ticker

    @property
    def fiscal_year(self) -> int:
        return self.record.fiscal_year

    @property
    def output_keys(self) -> Tuple[str, ...]:
        return tuple(self.record.outputs)


class _FixedDate(date):
    @classmethod
    def today(cls) -> date:
        return TODAY


@dataclass
class _Desk:
    """Stands in for the Supervisor's database reads and notes which company was looked up."""

    session: Dict[str, Any]
    looked_up: List[str] = field(default_factory=list)
    not_held: bool = False

    def load_filing_catalog(self, ticker: str) -> List[int]:
        ticker = ticker.strip().upper()
        self.looked_up.append(ticker)
        if ticker not in CATALOG:
            self.not_held = True
            raise FilingCatalogError(f"No ingested 10-K filings found for ticker '{ticker}'.")
        return list(CATALOG[ticker][1])

    def load_filing(self, ticker: str, fiscal_year: int) -> FilingRecord:
        ticker = ticker.strip().upper()
        return FilingRecord(ticker, CATALOG[ticker][0], fiscal_year, f"{ticker}-{fiscal_year}")

    def find_saved_runs(self, user_id: Optional[int], ticker: str) -> Sequence[SavedRun]:
        """The active company's report was made in this chat, with the inputs the chat remembers."""
        ticker = ticker.strip().upper()
        if ticker not in SAVED_REPORTS:
            return []
        here = self.session.get("active_ticker") == ticker
        return [SavedRun(_reports()[ticker], THIS_CHAT if here else OTHER_CHAT,
                         dict(self.session.get(SESSION_KEY) or {}) if here else {})]

    @staticmethod
    def load_report_record(runs: Sequence[SavedRun], accepts: Callable[[Any, Dict[str, Any]], bool]) -> Optional[ReportRecord]:
        return next((run.record for run in runs if accepts(run, run.record.outputs)), None)

    @staticmethod
    def describe_catalog() -> str:
        return ""


@lru_cache(maxsize=1)
def _reports() -> Dict[str, ReportRecord]:
    return {record.ticker: record for record in golden_reports()}


def reads_nothing(prompt: str) -> InputChanges:
    return InputChanges()


def says_no_year(prompt: str) -> YearReference:
    return YearReference(used_for="other", counted_from="none")


def play(
    case: Case, reply: Optional[SupervisorExtraction], read: Callable[[str], InputChanges] = reads_nothing,
    read_year: Callable[[str], YearReference] = says_no_year,
) -> Outcome:
    """The outcome of the case when the routing call returns `reply` (None = the call failed). `read` and `read_year`
    answer the prompts that read the valuation inputs and the year, sent only when the Supervisor wants them; they raise
    when that call fails. Not thread-safe."""
    session = dict(CHATS[case.chat].session)
    desk = _Desk(session)
    with ExitStack() as patches:
        for name in ("load_filing_catalog", "load_filing", "find_saved_runs", "load_report_record", "describe_catalog"):
            patches.enter_context(patch(f"{SUPERVISOR}.agent_supervisor.{name}", getattr(desk, name)))
        patches.enter_context(patch(f"{SUPERVISOR}.modules.filing_resolution.calculate.date", _FixedDate))
        patches.enter_context(patch.object(SupervisorAgent, "_extract_with_llm", return_value=reply))
        patches.enter_context(patch.object(
            SupervisorAgent, "_run_inputs_llm", side_effect=lambda prompt, callbacks=None: read(prompt)))
        patches.enter_context(patch.object(
            SupervisorAgent, "_run_year_llm", side_effect=lambda prompt, callbacks=None: read_year(prompt)))
        patches.enter_context(patch.object(SupervisorAgent, "_run_general_llm", return_value="Not written."))
        plan = SupervisorAgent().route(
            case.text, session_state=session, messages=history(case), user_id=1, conversation_id=THIS_CHAT)
    remembered = plan.updated_session_state.get(SESSION_KEY) or {}
    on_a_filing = plan.saved_report is not None or plan.query_type != CONVERSATIONAL
    return Outcome(
        route=NOT_HELD if desk.not_held else _route(plan),
        company=desk.looked_up[-1] if desk.looked_up else None,
        year=plan.fiscal_year if on_a_filing else None,
        told_year_missing=plan.year_substituted,
        inputs={key: value for key, value in remembered.items() if key != "ticker" and value is not None},
        notes=tuple(plan.parameter_notes),
    )


def inputs_prompt(case: Case, reply: Optional[SupervisorExtraction]) -> Optional[str]:
    """The prompt that reads the message's valuation inputs; None when the Supervisor does not make that call."""
    sent: List[str] = []
    play(case, reply, lambda prompt: sent.append(prompt) or InputChanges())
    return sent[0] if sent else None


def year_prompt(
    case: Case, reply: Optional[SupervisorExtraction], read: Callable[[str], InputChanges] = reads_nothing,
) -> Optional[str]:
    """The prompt that reads the year; None when the Supervisor does not make that call."""
    sent: List[str] = []
    play(case, reply, read, lambda prompt: sent.append(prompt) or says_no_year(prompt))
    if len(sent) > 1:
        raise NotImplementedError(f"{case.id}: the year is read from two messages, and only one reply is kept")
    return sent[0] if sent else None


def _route(plan: RoutingPlan) -> str:
    if plan.saved_report is not None:
        return FROM_SAVED
    if plan.query_type != CONVERSATIONAL:
        return plan.query_type
    reply = plan.conversational_response or ""
    fixed = {CLARIFY_ENTITY_MESSAGE: ASKS_COMPANY, NOT_COVERED_REPLY: NOT_COVERED, COMPARISON_REPLY: COMPARISON}
    if reply in fixed:
        return fixed[reply]
    waiting = pending_input_of(plan.updated_session_state)
    if waiting is not None and reply == input_question(waiting.inputs):
        return ASKS_INPUT
    if reply.startswith(HELP_REPLY):
        return HELP
    return GENERAL if reply.endswith(GENERAL_LABEL) else FAILED
