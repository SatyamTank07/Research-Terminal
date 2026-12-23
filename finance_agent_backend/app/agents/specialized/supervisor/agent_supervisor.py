"""Supervisor: turns a chat message into a route and the facts every agent of the run shares.

`SupervisorAgent.route` is the checklist: one judge call (`_extract_with_llm`) that only labels the message, then the
modules in `MODULES` order, with the catalog read from `context.py` and the plan built by `assemble.py`. A general
finance question is answered by its own call (`write.py`), always with a label; every other direct reply is fixed text.
"""

import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agents.pipeline.contract import Conversation, StatusLine
from app.agents.shared.llm_call import complete_once
from app.agents.shared.prompts import render_prompt
from app.agents.specialized.report_answerer import ReportRecord
from app.agents.specialized.supervisor.assemble import (
    assemble_answer_plan,
    assemble_conversational_plan,
    assemble_research_plan,
    assemble_turn,
)
from app.agents.specialized.supervisor.context import (
    FilingCatalogError,
    active_session,
    describe_catalog,
    find_saved_runs,
    load_filing,
    load_filing_catalog,
    load_report_record,
)
from app.agents.specialized.supervisor.modules.company_resolution import (
    CLARIFY_ENTITY_MESSAGE,
    message_names_company,
    resolve_company,
)
from app.agents.specialized.supervisor.modules.filing_resolution import (
    choose_filing_year,
    explain_missing_filing,
    extract_fiscal_year,
    resolve_requested_year,
)
from app.agents.specialized.supervisor.modules.query_intent import (
    COMPARISON_REPLY,
    HELP_REPLY,
    NOT_COVERED_REPLY,
    UNCLEAR_REPLY,
    QueryIntent,
    SupervisorExtraction,
    resume_pending_request,
    verify_query_intent,
)
from app.agents.specialized.supervisor.modules.saved_report import holds_year, rank_saved_runs
from app.agents.specialized.supervisor.modules.session_continuity import PENDING_REPORT, SessionFiling, remember_turn
from app.agents.specialized.supervisor.modules.valuation_parameters import (
    SESSION_KEY,
    ValuationOverrides,
    parse_valuation_overrides,
    resolve_valuation_parameters,
)
from app.agents.specialized.supervisor.state_supervisor import RoutingPlan, TurnResolution
from app.agents.specialized.supervisor.write import write_general_answer
from app.services.ai_gateway import DEFAULT_CHAT_MODEL, chat_model

logger = logging.getLogger("finance_agent.agents.supervisor")

GENERAL_MAX_TOKENS = 500


class SupervisorAgent:
    """Lead Supervisor: intent, company, filing and valuation-parameter resolution for one chat turn."""

    def __init__(self, model_name: str = DEFAULT_CHAT_MODEL):
        self.model_name = model_name
        self._cached_llm = None

    def _get_llm(self):
        """Lazy loader with cache-first check to prevent redundant disk I/O."""
        if self._cached_llm is None:
            self._cached_llm = chat_model(self.model_name, temperature=0, max_retries=3)
        return self._cached_llm

    def _extract_with_llm(
        self,
        user_query: str,
        messages: Optional[List[Dict[str, str]]] = None,
        active_session: Optional[Dict[str, Any]] = None,
        callbacks: Optional[List[Any]] = None,
    ) -> SupervisorExtraction:
        """Utilizes the prompt_supervisor.j2 template for LLM routing and entity extraction with conversational history."""
        system_prompt = render_prompt("supervisor", "prompt_supervisor.j2", active_session=active_session)
        llm = self._get_llm()
        structured_llm = llm.with_structured_output(SupervisorExtraction)

        messages_payload = [SystemMessage(content=system_prompt)]

        # Inject past conversation history for full multi-turn context
        if messages and len(messages) > 1:
            for m in messages[:-1]:
                role = m.get("role", "")
                content = m.get("content", "")
                if role == "user":
                    messages_payload.append(HumanMessage(content=content))
                elif role == "assistant":
                    # Truncate prior long reports to save tokens while preserving conversational context
                    if len(content) > 1500:
                        content = content[:1500] + "\n...[Prior research report excerpted]..."
                    messages_payload.append(AIMessage(content=content))

        # Append the latest user inquiry
        messages_payload.append(HumanMessage(content=f"Analyze and route this research inquiry: '{user_query}'"))
        llm_config = {"callbacks": callbacks} if callbacks else {}

        decision: SupervisorExtraction = structured_llm.invoke(messages_payload, config=llm_config)
        return decision

    def _run_general_llm(self, prompt: str, callbacks: Optional[List[Any]]) -> str:
        return complete_once(self.model_name, prompt, max_tokens=GENERAL_MAX_TOKENS, callbacks=callbacks)

    def route(
        self,
        user_query: str,
        ticker: Optional[str] = None,
        fiscal_year: Optional[int] = None,
        session_state: Optional[Dict[str, Any]] = None,
        messages: Optional[List[Dict[str, str]]] = None,
        callbacks: Optional[List[Any]] = None,
        user_id: Optional[int] = None,
        conversation_id: Optional[str] = None,
    ) -> RoutingPlan:
        """The Supervisor's checklist: intent -> company -> filing -> saved report (a question only) -> valuation
        parameters -> session -> plan."""
        session = active_session(session_state)
        overrides = parse_valuation_overrides(user_query)

        extraction: Optional[SupervisorExtraction] = None
        try:
            extraction = self._extract_with_llm(
                user_query,
                messages=messages,
                active_session=session,
                callbacks=callbacks,
            )
        except Exception as e:
            logger.warning(f"LLM supervisor extraction failed ({e})")
        extracted_ticker = extraction.extracted_ticker if extraction else None
        intent = verify_query_intent(extraction, message_names_company(user_query, extracted_ticker, session))
        intent = resume_pending_request(intent, user_query, session.get(PENDING_REPORT))
        if not intent.sets_inputs:
            overrides = ValuationOverrides()  # "why is the WACC 9%?" asks about a value; it does not set one

        if intent.kind == "unclear":
            return _reply_in_chat(session, overrides, UNCLEAR_REPLY, intent.provenance)
        if intent.kind == "greeting_or_help":
            return _reply_in_chat(session, overrides, f"{HELP_REPLY} {describe_catalog()}", intent.provenance)
        if extraction.compares_companies:
            return _reply_in_chat(session, overrides, COMPARISON_REPLY, intent.provenance)
        if intent.kind == "general_question":
            answer = write_general_answer(
                user_query, messages, complete=lambda prompt: self._run_general_llm(prompt, callbacks),
            )
            return _reply_in_chat(session, overrides, answer, intent.provenance)

        session_ticker = (session.get("active_ticker") or "").upper() or None
        company = resolve_company(ticker, extracted_ticker, session_ticker)
        if company is None:
            return _reply_in_chat(session, overrides, CLARIFY_ENTITY_MESSAGE, "deterministic_rule",
                                  pending_report=intent.report_type if intent.kind == "new_analysis" else None)

        requested = resolve_requested_year(
            fiscal_year, extraction.extracted_year, user_query, company.ticker, session,
        )
        try:
            available_years = load_filing_catalog(company.ticker)
        except FilingCatalogError as err:
            return _reply_in_chat(session, overrides, explain_missing_filing(str(err)), "deterministic_rule")
        if intent.report_type is None:
            return _reply_in_chat(session, overrides, NOT_COVERED_REPLY, intent.provenance)
        if intent.kind == "company_question":
            year = requested.year or extract_fiscal_year(user_query)
            ranked = rank_saved_runs(
                find_saved_runs(user_id, company.ticker), conversation_id, intent.report_type, year, available_years[0],
            )
            record = load_report_record(ranked, accepts=lambda run, outputs: (
                year is None or run.fiscal_year == year or holds_year(outputs, intent.report_type, year)))
            if record is not None:
                return _answer_from(record, session, intent, available_years)

        choice = choose_filing_year(company.ticker, requested.year, user_query, available_years)
        filing = load_filing(company.ticker, choice.fiscal_year)

        parameters = resolve_valuation_parameters(overrides, session.get(SESSION_KEY), filing.ticker)
        remembered = remember_turn(
            session,
            parameters.overrides,
            SessionFiling(ticker=filing.ticker, company_name=filing.company_name, fiscal_year=filing.fiscal_year,
                          available_fiscal_years=available_years),
            intent.report_type,
        )

        logger.info(
            f"Supervisor routed query '{user_query[:50]}' -> "
            f"Ticker: {filing.ticker}, FY{filing.fiscal_year} (year_substituted={choice.year_substituted}, "
            f"available_years={available_years}), "
            f"Route: {intent.report_type} ({intent.kind}, {intent.provenance}), overrides={parameters.overrides or None}"
        )
        return assemble_research_plan(
            intent=intent, filing=filing, choice=choice, available_years=available_years,
            parse_notes=overrides.notes, filing_note=requested.note, parameters=parameters, session=remembered,
        )


def _reply_in_chat(
    session: Dict[str, Any], overrides: ValuationOverrides, reply: str, provenance: str,
    pending_report: Optional[str] = None,
) -> RoutingPlan:
    """A direct reply keeps the research context; inputs the user set now are remembered for the next run.

    Values stay bound to the active company, or unbound (attach to the next company named) when none is active.
    """
    parameters = resolve_valuation_parameters(overrides, session.get(SESSION_KEY), session.get("active_ticker"))
    return assemble_conversational_plan(
        remember_turn(session, parameters.overrides, pending_report=pending_report), reply, provenance, overrides.notes,
    )


def _answer_from(
    record: ReportRecord, session: Dict[str, Any], intent: QueryIntent, available_years: List[int],
) -> RoutingPlan:
    """The company answered about becomes the active one, so the next "and its debt?" is about it."""
    parameters = resolve_valuation_parameters(ValuationOverrides(), session.get(SESSION_KEY), record.ticker)
    remembered = remember_turn(
        session,
        parameters.overrides,
        SessionFiling(ticker=record.ticker, company_name=record.company_name, fiscal_year=record.fiscal_year,
                      available_fiscal_years=available_years),
        intent.report_type,
    )
    logger.info(f"Supervisor answers from the saved {record.ticker} FY{record.fiscal_year} report of {record.report_date}")
    return assemble_answer_plan(record, intent.provenance, available_years, remembered)


def resolve_turn(conversation: Conversation) -> TurnResolution:
    """Routes one chat turn and, for a research route, fixes the facts every agent will share."""
    plan = SupervisorAgent().route(
        user_query=conversation.user_query,
        ticker=conversation.ticker,
        fiscal_year=conversation.fiscal_year,
        session_state=conversation.session_state,
        messages=conversation.messages,
        callbacks=conversation.callbacks,
        user_id=conversation.user_id,
        conversation_id=conversation.conversation_id,
    )
    return assemble_turn(conversation, plan)


def supervisor_milestone(turn: Optional[TurnResolution]) -> StatusLine:
    """SSE status line for a report to run or a saved report to answer from; other turns show none."""
    if turn is not None and turn.saved_report is not None:
        record = turn.saved_report
        return (
            f"Found the {record.ticker} FY{record.fiscal_year} report of {record.report_date:%Y-%m-%d}",
            {"ticker": record.ticker, "fiscal_year": record.fiscal_year},
        )
    if turn is None or turn.run_context is None:
        return None, None
    plan = turn.plan
    sub_note = " (substituted year)" if plan.year_substituted else ""
    return (
        f"Resolved filing: {plan.ticker} FY{plan.fiscal_year}{sub_note} | Route: {plan.query_type}",
        {
            "ticker": plan.ticker,
            "fiscal_year": plan.fiscal_year,
            "query_type": plan.query_type,
            "year_substituted": plan.year_substituted,
            "valuation_overrides": plan.valuation_overrides,
        },
    )
