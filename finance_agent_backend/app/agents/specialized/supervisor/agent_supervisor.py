"""Supervisor: turns a chat message into a route and the facts every agent of the run shares.

`SupervisorAgent.route` is the checklist: one judge call (`_extract_with_llm`) that only labels the message, then the
modules in `MODULES` order, with the catalog read from `context.py` and the plan built by `assemble.py`. Three kinds of
message get one more call: one that sets a valuation input (`_read_changes`), one that may ask for a year
(`_read_year`), and a general finance question (`write.py`), whose answer always carries a label. Every other direct reply is fixed text.
"""

import logging
from dataclasses import replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from app.agents.pipeline.contract import (
    Conversation,
    FiledCompany,
    FilingsUnavailable,
    StatusLine,
    Tell,
    tell_nobody,
)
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
    RequestedYear,
    YearReference,
    choose_filing_year,
    explain_missing_filing,
    may_ask_for_a_year,
    resolve_requested_year,
    typed_filing_year,
    year_meant,
    years_typed,
)
from app.agents.specialized.supervisor.modules.query_intent import (
    COMPARISON_REPLY,
    HELP_REPLY,
    NOT_COVERED_REPLY,
    UNCLEAR_REPLY,
    QueryIntent,
    SupervisorExtraction,
    prefer_named_report,
    resume_pending_request,
    verify_query_intent,
)
from app.agents.specialized.supervisor.modules.saved_report import holds_year, rank_saved_runs
from app.agents.specialized.supervisor.modules.session_continuity import (
    PENDING_REPORT,
    PendingInput,
    SessionFiling,
    pending_input_of,
    remember_turn,
)
from app.agents.specialized.supervisor.modules.valuation_parameters import (
    OVERRIDE_FIELDS,
    SESSION_KEY,
    InputChange,
    InputChanges,
    InputReading,
    bare_answer,
    input_question,
    is_short_reply,
    may_change_an_input,
    read_input_changes,
    resolve_valuation_parameters,
)
from app.agents.specialized.supervisor.state_supervisor import RoutingPlan, TurnResolution
from app.agents.specialized.supervisor.write import write_general_answer
from app.services.ai_gateway import DEFAULT_CHAT_MODEL, chat_model

logger = logging.getLogger("finance_agent.agents.supervisor")

GENERAL_MAX_TOKENS = 500
MAX_EARLIER_CHARS = 400
ANY_COMPANY = "Name any company listed in the US and I get its latest 10-Ks from the SEC."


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

    def _run_inputs_llm(self, prompt: str, callbacks: Optional[List[Any]] = None) -> InputChanges:
        """A call of its own: the same fields on the routing call made it route worse."""
        config = {"callbacks": callbacks} if callbacks else {}
        return self._get_llm().with_structured_output(InputChanges).invoke([HumanMessage(content=prompt)], config=config)

    def _run_year_llm(self, prompt: str, callbacks: Optional[List[Any]] = None) -> YearReference:
        config = {"callbacks": callbacks} if callbacks else {}
        return self._get_llm().with_structured_output(YearReference).invoke([HumanMessage(content=prompt)], config=config)

    def _read_changes(
        self, message: str, messages: Optional[List[Dict[str, str]]], session: Dict[str, Any], asked: Sequence[str],
        callbacks: Optional[List[Any]],
    ) -> Optional[List[InputChange]]:
        """The valuation inputs the message changes; None when the call fails, and then the user is asked."""
        prompt = render_prompt(
            "supervisor", "read_inputs.j2", message=message, asked=asked,
            already_set=[name for name in OVERRIDE_FIELDS if (session.get(SESSION_KEY) or {}).get(name) is not None],
            earlier_message=_earlier_message(messages),
        )
        try:
            return self._run_inputs_llm(prompt, callbacks).changes
        except Exception as e:
            logger.warning(f"Reading the valuation inputs failed: {e!r}")
            return None

    def _read_year(
        self, message: str, earlier_message: Optional[str], judged: Optional[int], available_years: List[int],
        in_use: Optional[int], callbacks: Optional[List[Any]],
    ) -> Tuple[Optional[int], bool]:
        """The year a message asks for, and whether we may have misread it. The model says which one, because only
        reading tells "the 2021 10-K" from "founded in 2021"; code confirms the year in the message and counts."""
        if not may_ask_for_a_year(message, judged, in_use):
            return None, False
        prompt = render_prompt(
            "supervisor", "read_year.j2", message=message, year_in_use=in_use, earlier_message=earlier_message)
        read = f"{message}\n{earlier_message or ''}"
        try:
            return year_meant(self._run_year_llm(prompt, callbacks), read, available_years, in_use), False
        except Exception as e:
            logger.warning(f"Reading the year failed: {e!r}")
            return typed_filing_year(message, judged), True

    def _requested_year(
        self, judged: Optional[int], message: str, messages: Optional[List[Dict[str, str]]], ticker: str,
        session: Dict[str, Any], available_years: List[int], same_request: bool, callbacks: Optional[List[Any]],
    ) -> RequestedYear:
        """The year this message asks for, else the one the message before it did; the routing call alone never adds one:
        it does not know today's date. `same_request`: this message only completes the one before it."""
        in_use, earlier = session.get("active_fiscal_year"), _earlier_message(messages)
        year, misread = self._read_year(message, earlier, judged, available_years, in_use, callbacks)
        if year is None and earlier and same_request:
            year, misread = self._read_year(earlier, None, None, available_years, in_use, callbacks)
        elif year is None and judged in years_typed(earlier or ""):
            year = judged
        return resolve_requested_year(year, message, ticker, session, available_years[0], misread)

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
        get_filings: Optional[Callable[[str], FiledCompany]] = None,
    ) -> RoutingPlan:
        """The Supervisor's checklist: intent -> company -> filing -> saved report (a question only) -> valuation
        parameters (an unreadable one is asked for) -> session -> plan. `get_filings` makes sure the company's 10-Ks are
        stored before the filing is chosen; without it only stored ones count."""
        session = active_session(session_state)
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
        intent = prefer_named_report(intent, user_query)
        intent = resume_pending_request(intent, user_query, session.get(PENDING_REPORT))
        if intent.kind == "unclear":  # nothing changes, so what we asked before still stands
            return _reply_in_chat(session, InputReading(), UNCLEAR_REPLY, intent.provenance,
                                  pending_report=session.get(PENDING_REPORT), pending_input=pending_input_of(session))
        asked = pending_input_of(session)
        if asked and extracted_ticker != asked.ticker and message_names_company(user_query, extracted_ticker, session):
            asked = None  # about another company, so not an answer to our question
        answering = asked is not None and is_short_reply(user_query)
        changes = bare_answer(asked.inputs, user_query) if asked else []
        # "Why is the WACC 9%?" asks about a value; it does not set one.
        if not changes and (extraction.sets_valuation_input or answering
                            or (intent.kind == "new_analysis" and may_change_an_input(user_query))):
            changes = self._read_changes(user_query, messages, session, asked.inputs if asked else (), callbacks)
        if answering and changes:
            intent = QueryIntent("new_analysis", asked.report, "deterministic_rule", sets_inputs=True)
            ticker = ticker or asked.ticker
            fiscal_year = fiscal_year or typed_filing_year(user_query, extraction.extracted_year) or asked.year
        inputs = InputReading()
        if intent.sets_inputs:
            sets_input = extraction.sets_valuation_input or changes is None
            inputs = read_input_changes(changes or (), user_query, sets_input, session.get(SESSION_KEY))

        if intent.kind == "greeting_or_help":
            companies = ANY_COMPANY if get_filings else describe_catalog()
            return _reply_in_chat(session, inputs, f"{HELP_REPLY} {companies}", intent.provenance)
        if extraction.compares_companies:
            return _reply_in_chat(session, inputs, COMPARISON_REPLY, intent.provenance)
        if intent.kind == "general_question":
            answer = write_general_answer(
                user_query, messages, complete=lambda prompt: self._run_general_llm(prompt, callbacks),
            )
            return _reply_in_chat(session, inputs, answer, intent.provenance)

        session_ticker = (session.get("active_ticker") or "").upper() or None
        company = resolve_company(ticker, extracted_ticker, session_ticker)
        if company is None:
            if resolve_valuation_parameters(inputs, session.get(SESSION_KEY), None).unread:
                return _ask_for_input(
                    session, inputs, intent, None, typed_filing_year(user_query, extraction.extracted_year))
            return _reply_in_chat(session, inputs, CLARIFY_ENTITY_MESSAGE, "deterministic_rule",
                                  pending_report=intent.report_type if intent.kind == "new_analysis" else None)

        filings_note = None
        if get_filings and intent.report_type is not None:
            try:
                filed = get_filings(company.ticker)
            except FilingsUnavailable as err:
                return _reply_in_chat(session, inputs, str(err), "deterministic_rule")
            company, filings_note = replace(company, ticker=filed.ticker), filed.note
        try:
            available_years = load_filing_catalog(company.ticker)
        except FilingCatalogError as err:
            return _reply_in_chat(session, inputs, explain_missing_filing(str(err)), "deterministic_rule")
        if intent.report_type is None:
            return _reply_in_chat(session, inputs, NOT_COVERED_REPLY, intent.provenance)
        if fiscal_year:
            requested = RequestedYear(year=fiscal_year, note=None)
        else:
            requested = self._requested_year(
                extraction.extracted_year, user_query, messages, company.ticker, session, available_years,
                same_request=session.get(PENDING_REPORT) == intent.report_type, callbacks=callbacks)
        if intent.kind == "company_question":
            year = requested.year
            ranked = rank_saved_runs(
                find_saved_runs(user_id, company.ticker), conversation_id, intent.report_type, year, available_years[0],
            )
            record = load_report_record(ranked, accepts=lambda run, outputs: (
                year is None or run.fiscal_year == year or holds_year(outputs, intent.report_type, year)))
            if record is not None:
                return _answer_from(record, session, intent, available_years)

        parameters = resolve_valuation_parameters(inputs, session.get(SESSION_KEY), company.ticker)
        if parameters.unread:
            return _ask_for_input(session, inputs, intent, company.ticker, requested.year)

        choice = choose_filing_year(company.ticker, requested.year, available_years)
        filing = load_filing(company.ticker, choice.fiscal_year)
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
            filing_note=" ".join(note for note in (filings_note, requested.note) if note) or None, parameters=parameters, session=remembered,
        )


def _earlier_message(messages: Optional[List[Dict[str, str]]]) -> Optional[str]:
    """What the user wrote one message ago."""
    earlier = [m.get("content") or "" for m in (messages or [])[:-1] if m.get("role") == "user"]
    return earlier[-1][:MAX_EARLIER_CHARS] if earlier else None


def _reply_in_chat(
    session: Dict[str, Any], inputs: InputReading, reply: str, provenance: str,
    pending_report: Optional[str] = None, pending_input: Optional[PendingInput] = None, ticker: Optional[str] = None,
) -> RoutingPlan:
    """A direct reply keeps the research context; inputs the user set now are remembered for the next run.

    Values stay bound to `ticker`, else to the active company, or unbound (attach to the next company named) when none
    is active.
    """
    parameters = resolve_valuation_parameters(inputs, session.get(SESSION_KEY), ticker or session.get("active_ticker"))
    remembered = remember_turn(
        session, parameters.overrides, pending_report=pending_report, pending_input=pending_input)
    return assemble_conversational_plan(remembered, reply, provenance, parameters.notes)


def _ask_for_input(
    session: Dict[str, Any], inputs: InputReading, intent: QueryIntent, ticker: Optional[str], year: Optional[int],
) -> RoutingPlan:
    """Runs nothing: a valuation on our own number would not answer the question the user asked."""
    unread = resolve_valuation_parameters(inputs, session.get(SESSION_KEY), ticker).unread
    return _reply_in_chat(session, inputs, input_question(unread), "deterministic_rule", ticker=ticker,
                          pending_input=PendingInput(unread, intent.report_type, ticker, year))


def _answer_from(
    record: ReportRecord, session: Dict[str, Any], intent: QueryIntent, available_years: List[int],
) -> RoutingPlan:
    """The company answered about becomes the active one, so the next "and its debt?" is about it."""
    parameters = resolve_valuation_parameters(InputReading(), session.get(SESSION_KEY), record.ticker)
    remembered = remember_turn(
        session,
        parameters.overrides,
        SessionFiling(ticker=record.ticker, company_name=record.company_name, fiscal_year=record.fiscal_year,
                      available_fiscal_years=available_years),
        intent.report_type,
    )
    logger.info(f"Supervisor answers from the saved {record.ticker} FY{record.fiscal_year} report of {record.report_date}")
    return assemble_answer_plan(record, intent.provenance, available_years, remembered)


def resolve_turn(conversation: Conversation, tell: Tell = tell_nobody) -> TurnResolution:
    """Routes one chat turn and, for a research route, fixes the facts every agent will share."""
    source = conversation.filing_source
    plan = SupervisorAgent().route(
        user_query=conversation.user_query,
        ticker=conversation.ticker,
        fiscal_year=conversation.fiscal_year,
        session_state=conversation.session_state,
        messages=conversation.messages,
        callbacks=conversation.callbacks,
        user_id=conversation.user_id,
        conversation_id=conversation.conversation_id,
        get_filings=(lambda ticker: source(ticker, tell)) if source else None,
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
