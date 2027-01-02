"""Unit & Integration Tests for Supervisor & Intent Router Agent.

Validates:
1. Prompt template rendering.
2. Catalog resolution with explicit substitution flagging (year_substituted).
3. Entity extraction without making actual external API calls.
4. Intent classification (100% Mocked - No external API calls).
5. Automatic graceful year substitution without halting (Zero-Halting, Issue 2.5).
6. Direct replies: labelled general answers, fixed help text, and questions that leave the inputs alone.
7. LLM extraction using mocks (ZERO external API calls).
"""

import unittest
from typing import get_args
from unittest.mock import MagicMock, patch

from app.agents.shared.prompts import render_prompt
from app.agents.specialized.supervisor import SESSION_KEY
from app.agents.specialized.supervisor import RoutingPlan, SupervisorAgent, SupervisorExtraction
from app.agents.specialized.supervisor.modules.company_resolution import CLARIFY_ENTITY_MESSAGE
from app.agents.specialized.supervisor.modules.query_intent import (
    COMPARISON_REPLY,
    HELP_REPLY,
    NOT_COVERED_REPLY,
    UNCLEAR_REPLY,
    RequestKind,
    Topic,
)
from app.agents.specialized.supervisor.modules.valuation_parameters import InputChange, InputChanges
from app.agents.specialized.supervisor.write import GENERAL_FAILED_REPLY, GENERAL_LABEL


def sets(**inputs):
    """The input-reading call finds these inputs set, each number as typed."""
    changes = [InputChange(input=name, action="set", number=number) for name, number in inputs.items()]
    return patch.object(SupervisorAgent, "_run_inputs_llm", return_value=InputChanges(changes=changes))


class TestAgentSupervisor(unittest.TestCase):
    """Test suite for Supervisor & Intent Router Agent (100% Mocked - No External API Calls)."""

    def setUp(self):
        self.supervisor = SupervisorAgent()

    @patch.object(SupervisorAgent, "_extract_with_llm")
    def test_06_year_not_present_auto_substitutes_latest_without_halting(self, mock_extract):
        """Verify that when requested year is missing, supervisor automatically substitutes latest year without halting."""
        mock_extract.return_value = SupervisorExtraction(
            kind="new_analysis", topic="valuation",
            extracted_ticker="TSLA",
            extracted_year=2022,
        )
        # User asks for TSLA 2022, catalog only has 2025
        plan = self.supervisor.route(
            user_query="What is the DCF fair value of TSLA for 2022?",
            ticker="TSLA",
            fiscal_year=2022,
        )
        self.assertIsInstance(plan, RoutingPlan)
        self.assertTrue(plan.year_substituted, "Must flag year_substituted=True")
        self.assertEqual(plan.fiscal_year, 2025)
        self.assertIn(2025, plan.available_fiscal_years)
        self.assertEqual(plan.year_requested, 2022)
        self.assertNotIn("pending_action", plan.updated_session_state)

    @patch.object(SupervisorAgent, "_get_llm")
    def test_09_mocked_llm_fallback_for_conversational_queries(self, mock_get_llm):
        """Verify conversational entity and intent extraction using a mocked LLM (ZERO API calls)."""
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = SupervisorExtraction(
            kind="new_analysis", topic="business",
            extracted_ticker="AAPL",
            extracted_year=2025,
            routing_reasoning="User asking about competitive moat of iPhone maker",
        )
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm

        plan = self.supervisor.route(
            user_query="Can you analyze the 2025 economic moat of the iPhone maker?"
        )

        self.assertEqual(plan.ticker, "AAPL")
        self.assertEqual(plan.fiscal_year, 2025)
        self.assertEqual(plan.query_type, "business_moat_only")
        self.assertTrue(mock_structured.invoke.called)

    @patch.object(SupervisorAgent, "_get_llm")
    def test_11_multi_turn_history_payload_construction(self, mock_get_llm):
        """Verify _extract_with_llm constructs messages_payload with HumanMessage and AIMessage history."""
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = SupervisorExtraction(
            kind="new_analysis", topic="valuation",
            extracted_ticker="AAPL",
            extracted_year=2025,
            routing_reasoning="Multi-turn entity resolution",
        )
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm

        messages = [
            {"role": "user", "content": "Run a DCF with an 8% discount rate."},
            {"role": "assistant", "content": "Which company would you like me to value with an 8% discount rate?"},
            {"role": "user", "content": "Apple"},
        ]

        self.supervisor._extract_with_llm(
            user_query="Apple",
            messages=messages,
        )

        self.assertTrue(mock_structured.invoke.called)
        invoked_payload = mock_structured.invoke.call_args[0][0]

        # Payload must contain: SystemMessage, HumanMessage(Turn 1), AIMessage(Turn 1 response), HumanMessage(Turn 2)
        self.assertEqual(len(invoked_payload), 4)
        self.assertEqual(invoked_payload[1].content, "Run a DCF with an 8% discount rate.")
        self.assertEqual(invoked_payload[2].content, "Which company would you like me to value with an 8% discount rate?")
        self.assertIn("Analyze and route this research inquiry: 'Apple'", invoked_payload[3].content)

    @patch.object(SupervisorAgent, "_get_llm")
    def test_12_long_assistant_report_truncation(self, mock_get_llm):
        """Verify prior long assistant reports (>1500 chars) are truncated with notice."""
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = SupervisorExtraction(
            kind="company_question", topic="financials",
        )
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm

        long_report = "# Comprehensive 10-K Report\n" + ("Paragraph analysis text. " * 200)
        self.assertGreater(len(long_report), 1500)

        messages = [
            {"role": "user", "content": "Analyze Apple 10-K"},
            {"role": "assistant", "content": long_report},
            {"role": "user", "content": "What was its operating margin?"},
        ]

        self.supervisor._extract_with_llm(
            user_query="What was its operating margin?",
            messages=messages,
        )

        invoked_payload = mock_structured.invoke.call_args[0][0]
        assistant_turn_content = invoked_payload[2].content
        self.assertIn("...[Prior research report excerpted]...", assistant_turn_content)
        self.assertLess(len(assistant_turn_content), len(long_report))

    @patch.object(SupervisorAgent, "_extract_with_llm")
    def test_13_two_turn_clarification_entity_resolution(self, mock_extract):
        """Verify 2-turn clarification flow resolves entity across conversation turns."""
        # Turn 1: User asks for DCF with 8% discount rate, missing company
        mock_extract.return_value = SupervisorExtraction(
            kind="new_analysis", topic="valuation", sets_valuation_input=True,
            routing_reasoning="Missing entity for valuation query",
        )

        with sets(wacc="8%"):
            turn1_plan = self.supervisor.route(user_query="Run DCF on the 2025 10-K with an 8% discount rate")
        self.assertEqual(turn1_plan.query_type, "conversational")

        # Turn 2: User responds "Apple", passing Turn 1 session state and history
        mock_extract.return_value = SupervisorExtraction(
            kind="new_analysis", topic="valuation",
            extracted_ticker="AAPL",
            extracted_year=2025,
            routing_reasoning="User provided target entity for pending DCF valuation",
        )

        turn2_messages = [
            {"role": "user", "content": "Run DCF on the 2025 10-K with an 8% discount rate"},
            {"role": "assistant", "content": turn1_plan.conversational_response},
            {"role": "user", "content": "Apple"},
        ]

        turn2_plan = self.supervisor.route(
            user_query="Apple",
            messages=turn2_messages,
            session_state=turn1_plan.updated_session_state,
        )

        self.assertEqual(turn2_plan.query_type, "dcf_valuation_only")
        self.assertEqual(turn2_plan.ticker, "AAPL")
        self.assertEqual(turn2_plan.fiscal_year, 2025)

    def test_14_routing_prompt_names_every_label_and_carries_no_catalog(self):
        prompt = render_prompt("supervisor", "prompt_supervisor.j2")
        for label in (*get_args(RequestKind), *get_args(Topic)):
            self.assertIn(f"`{label}`", prompt)
        self.assertNotIn("Ingested", prompt)

    @patch.object(SupervisorAgent, "_extract_with_llm")
    def test_15_explicit_year_in_catalog_respected_without_substitution(self, mock_extract):
        """Verify that when user explicitly requests a year present in the catalog, it is respected without substitution."""
        mock_extract.return_value = SupervisorExtraction(
            kind="new_analysis", topic="whole_company",
            extracted_ticker="AAPL",
            extracted_year=2024,
            routing_reasoning="User requested Apple 2024 report",
        )
        plan = self.supervisor.route(
            user_query="Analyze Apple for 2024",
            ticker="AAPL",
            fiscal_year=2024,
        )
        self.assertEqual(plan.ticker, "AAPL")
        self.assertEqual(plan.fiscal_year, 2024)
        self.assertEqual(plan.year_requested, 2024)
        self.assertFalse(plan.year_substituted, "Year 2024 is in catalog, should not be substituted")
        self.assertIn(2024, plan.available_fiscal_years)
        self.assertIn(2025, plan.available_fiscal_years)
        self.assertEqual(plan.updated_session_state.get("active_fiscal_year"), 2024)
        self.assertEqual(plan.updated_session_state.get("available_fiscal_years"), plan.available_fiscal_years)


class TestSupervisorSessionContinuity(unittest.TestCase):
    """Deterministic multi-turn behaviour: session ticker/year fallback and valuation-override carry-over."""

    SESSION = {
        "active_ticker": "AAPL",
        "active_company": "Apple Inc.",
        "active_fiscal_year": 2024,
        "available_fiscal_years": [2025, 2024],
        "last_query_type": "full_10k_report",
    }

    def setUp(self):
        self.supervisor = SupervisorAgent()

    def _route(self, query, extraction, session=None, messages=None):
        with patch.object(SupervisorAgent, "_extract_with_llm", return_value=extraction):
            return self.supervisor.route(user_query=query, session_state=session, messages=messages)

    def test_research_route_falls_back_to_session_ticker(self):
        plan = self._route("Now show me the risk factors", SupervisorExtraction(kind="new_analysis", topic="risks"), self.SESSION)
        self.assertEqual(plan.ticker, "AAPL")
        self.assertEqual(plan.query_type, "risk_factors_only")

    def test_follow_up_keeps_session_year_until_the_company_is_named_again(self):
        follow_up = self._route(
            "Now run the DCF", SupervisorExtraction(kind="new_analysis", topic="valuation", extracted_ticker="AAPL"), self.SESSION,
        )
        self.assertEqual(follow_up.fiscal_year, 2024)
        self.assertFalse(follow_up.year_substituted)
        self.assertIn("FY2024", " ".join(follow_up.parameter_notes))

        renamed = self._route(
            "Run a DCF on Apple", SupervisorExtraction(kind="new_analysis", topic="valuation", extracted_ticker="AAPL"), self.SESSION,
        )
        self.assertEqual(renamed.fiscal_year, max(renamed.available_fiscal_years))

    def test_clarification_turn_parameters_carry_to_the_named_company(self):
        with sets(wacc="8%", terminal_growth="3%"):
            turn1 = self._route(
                "Run DCF with an 8% discount rate and terminal growth 3%",
                SupervisorExtraction(kind="new_analysis", topic="valuation", sets_valuation_input=True),
            )
        self.assertEqual(turn1.updated_session_state[SESSION_KEY], {"ticker": None, "wacc": 0.08, "terminal_growth": 0.03})

        turn2 = self._route(
            "Apple",
            SupervisorExtraction(kind="new_analysis", topic="valuation", extracted_ticker="AAPL"),
            turn1.updated_session_state,
        )
        self.assertEqual(turn2.valuation_overrides, {"ticker": "AAPL", "wacc": 0.08, "terminal_growth": 0.03})
        self.assertIn("specified earlier", " ".join(turn2.parameter_notes))
        self.assertEqual(turn2.updated_session_state[SESSION_KEY]["ticker"], "AAPL")

    def test_overrides_are_dropped_when_switching_company(self):
        session = {**self.SESSION, SESSION_KEY: {"ticker": "AAPL", "wacc": 0.08}}
        plan = self._route("Value Tesla", SupervisorExtraction(kind="new_analysis", topic="valuation", extracted_ticker="TSLA"), session)
        self.assertEqual(plan.ticker, "TSLA")
        self.assertEqual(plan.valuation_overrides, {})
        self.assertNotIn(SESSION_KEY, plan.updated_session_state)

    def test_missing_entity_asks_without_hardcoded_examples(self):
        plan = self._route("Run a DCF", SupervisorExtraction(kind="new_analysis", topic="valuation"))
        self.assertEqual(plan.query_type, "conversational")
        self.assertEqual(plan.conversational_response, CLARIFY_ENTITY_MESSAGE)

        self.assertEqual(plan.updated_session_state["pending_report_type"], "dcf_valuation_only")
        resumed = self._route("Apple", SupervisorExtraction(kind="new_analysis", topic="whole_company",
                                                            extracted_ticker="AAPL"), plan.updated_session_state)
        self.assertEqual(resumed.query_type, "dcf_valuation_only")
        self.assertNotIn("pending_report_type", resumed.updated_session_state)

    def test_unknown_ticker_reply_lists_ingested_catalog(self):
        plan = self._route("Analyze ZZZZ", SupervisorExtraction(kind="new_analysis", topic="whole_company", extracted_ticker="ZZZZ"))
        self.assertEqual(plan.query_type, "conversational")
        self.assertIn("Ingested 10-K tickers include:", plan.conversational_response)

    def test_ignored_parameters_are_reported(self):
        with sets(wacc="60%"):  # read also when the router does not say that an input is set
            plan = self._route(
                "Value Apple with WACC 60%",
                SupervisorExtraction(kind="new_analysis", topic="valuation", extracted_ticker="AAPL"),
            )
        self.assertEqual(plan.valuation_overrides, {})
        self.assertIn("Ignored discount rate", plan.parameter_notes[0])


class TestDirectReplies(unittest.TestCase):
    """Turns that run no report: what is said, what is called, and what the session keeps."""

    SESSION = {**TestSupervisorSessionContinuity.SESSION, SESSION_KEY: {"ticker": "AAPL", "wacc": 0.08}}

    def _route(self, query, session=None, answer="A DCF discounts cash flows.", messages=None, **labels):
        extraction = SupervisorExtraction(**labels) if labels else None
        judge = {"return_value": extraction} if extraction else {"side_effect": RuntimeError("gateway down")}
        reply = {"side_effect": answer} if isinstance(answer, Exception) else {"return_value": answer}
        with patch.object(SupervisorAgent, "_extract_with_llm", **judge), \
                patch.object(SupervisorAgent, "_run_general_llm", **reply) as self.general:
            return SupervisorAgent().route(user_query=query, session_state=session, messages=messages)

    def test_a_general_answer_always_carries_the_label(self):
        plan = self._route("What is a DCF?", kind="general_question")
        self.assertEqual(plan.query_type, "conversational")
        self.assertEqual(plan.conversational_response, f"A DCF discounts cash flows.\n\n{GENERAL_LABEL}")

    def test_a_failed_general_call_says_so_without_the_label(self):
        for answer in (RuntimeError("timeout"), "  "):
            self.assertEqual(self._route("What is a DCF?", answer=answer, kind="general_question").conversational_response,
                             GENERAL_FAILED_REPLY)

    def test_the_general_call_never_sees_an_earlier_report(self):
        self._route("Explain that more simply", kind="general_question", messages=[
            {"role": "user", "content": "What is WACC?"}, {"role": "assistant", "content": "Revenue was $416.2B"},
            {"role": "user", "content": "Explain that more simply"}])
        prompt = self.general.call_args[0][0]
        self.assertIn("- What is WACC?", prompt)
        self.assertNotIn("416.2", prompt)
        self.assertTrue(prompt.endswith("QUESTION\nExplain that more simply"))

    def test_a_general_question_that_names_a_company_needs_its_filing(self):
        other = self._route("What is TSLA known for?", self.SESSION, kind="general_question", extracted_ticker="TSLA",
                            topic="business")
        self.assertEqual((other.ticker, other.query_type), ("TSLA", "business_moat_only"))
        self.general.assert_not_called()

    def test_the_active_company_alone_does_not_turn_a_general_question_into_a_company_one(self):
        plan = self._route("What is a DCF?", self.SESSION, kind="general_question", extracted_ticker="AAPL")
        self.assertIn(GENERAL_LABEL, plan.conversational_response)
        self.assertEqual(plan.updated_session_state, self.SESSION)

    def test_help_is_fixed_text_with_the_catalog_and_no_answer_call(self):
        plan = self._route("What can you do?", kind="greeting_or_help")
        self.assertTrue(plan.conversational_response.startswith(HELP_REPLY))
        self.assertIn("Ingested 10-K tickers include:", plan.conversational_response)
        self.general.assert_not_called()

    def test_a_failed_routing_call_changes_nothing(self):
        plan = self._route("Why is the WACC 9%?", self.SESSION)
        self.assertEqual((plan.conversational_response, plan.routing_provenance), (UNCLEAR_REPLY, "deterministic_rule"))
        self.assertEqual(plan.updated_session_state, self.SESSION)

    def test_a_question_about_an_input_does_not_set_it(self):
        for query in ("Why is the WACC 9%?", "Why did you use the default beta?"):
            with sets(wacc="9%") as read:
                plan = self._route(query, self.SESSION, kind="company_question", topic="valuation")
            read.assert_not_called()
            self.assertEqual(plan.valuation_overrides, {"ticker": "AAPL", "wacc": 0.08}, query)

    def test_a_question_with_the_users_own_input_runs_a_new_valuation(self):
        with sets(wacc="9%"):
            plan = self._route("What is it worth at a 9% WACC?", self.SESSION, kind="company_question", sets_valuation_input=True)
        self.assertEqual(plan.query_type, "dcf_valuation_only")
        self.assertEqual(plan.valuation_overrides["wacc"], 0.09)

    def test_a_question_no_report_covers_runs_nothing(self):
        plan = self._route("What does the CEO earn?", self.SESSION, kind="company_question", extracted_ticker="AAPL")
        self.assertEqual((plan.query_type, plan.conversational_response), ("conversational", NOT_COVERED_REPLY))

    def test_a_missing_filing_is_named_before_a_missing_topic(self):
        plan = self._route("What does the CEO earn?", kind="company_question", extracted_ticker="ZZZZ")
        self.assertIn("No ingested 10-K filings found for ticker 'ZZZZ'", plan.conversational_response)

    def test_two_companies_in_one_question_are_declined(self):
        plan = self._route("Is Apple's margin above Tesla's?", kind="company_question", extracted_ticker="AAPL",
                           topic="financials", compares_companies=True)
        self.assertEqual(plan.conversational_response, COMPARISON_REPLY)


from datetime import date as _date
from unittest.mock import patch as _patch

from app.agents.pipeline.contract import Conversation, FiledCompany, FilingsUnavailable
from app.agents.specialized.supervisor.agent_supervisor import ANY_COMPANY
from app.agents.specialized.supervisor import resolve_turn, supervisor_milestone


def _plan(**changes) -> RoutingPlan:
    fields = dict(
        ticker="AAPL", company_name="Apple Inc.", fiscal_year=2025, year_requested=2025, year_substituted=False,
        available_fiscal_years=[2025, 2024], document_id="doc-aapl-2025", query_type="dcf_valuation_only",
        routing_provenance="llm_inferred", conversational_response=None,
        valuation_overrides={"wacc": 0.09, "terminal_growth": 0.03}, parameter_notes=["WACC override 9% applied"],
        updated_session_state={"active_ticker": "AAPL"},
    )
    fields.update(changes)
    return RoutingPlan(**fields)


def _conversation(query: str = "DCF on AAPL") -> Conversation:
    return Conversation(user_query=query, messages=None, session_state=None, ticker=None, fiscal_year=None,
                        run_date=_date(2026, 10, 28))


class TestResolveTurn(unittest.TestCase):
    def test_research_turn_builds_the_run_context(self):
        with _patch.object(SupervisorAgent, "route", return_value=_plan()) as route:
            turn = resolve_turn(_conversation())
        self.assertIsNone(route.call_args.kwargs["ticker"])
        self.assertIsNone(route.call_args.kwargs["fiscal_year"])
        ctx = turn.run_context
        self.assertEqual((ctx.ticker, ctx.fiscal_year, ctx.route), ("AAPL", 2025, "dcf_valuation_only"))
        self.assertEqual(ctx.available_fiscal_years, (2025, 2024))
        self.assertAlmostEqual(ctx.terminal_growth_rate, 0.03)
        self.assertEqual(ctx.valuation_date, _date(2026, 10, 28))
        self.assertEqual(ctx.valuation_overrides, {"wacc": 0.09, "terminal_growth": 0.03})
        self.assertEqual(turn.parameter_notes, ("WACC override 9% applied",))
        self.assertEqual(turn.session_update, {"active_ticker": "AAPL"})

    def test_terminal_growth_defaults_when_not_overridden(self):
        with _patch.object(SupervisorAgent, "route", return_value=_plan(valuation_overrides={})):
            turn = resolve_turn(_conversation())
        self.assertEqual(turn.run_context.terminal_growth_rate, 0.025)

    def test_company_name_falls_back_to_ticker(self):
        with _patch.object(SupervisorAgent, "route", return_value=_plan(company_name=None)):
            turn = resolve_turn(_conversation())
        self.assertEqual(turn.run_context.company_name, "AAPL")

    def test_conversational_turn_has_no_run_context(self):
        plan = _plan(query_type="conversational", conversational_response="A DCF discounts cash flows.",
                     ticker="", fiscal_year=0, parameter_notes=[])
        with _patch.object(SupervisorAgent, "route", return_value=plan):
            turn = resolve_turn(_conversation("what is a DCF?"))
        self.assertIsNone(turn.run_context)
        self.assertEqual(turn.conversational_response, "A DCF discounts cash flows.")

    def test_follow_up_turn_keeps_the_session_year(self):
        session = {"active_ticker": "AAPL", "active_company": "Apple Inc.", "active_fiscal_year": 2024,
                   "available_fiscal_years": [2025, 2024], "last_query_type": "full_10k_report"}
        conversation = Conversation(user_query="Now run the DCF", messages=None, session_state=session, ticker=None,
                                    fiscal_year=None, run_date=_date(2026, 10, 28))
        extraction = SupervisorExtraction(kind="new_analysis", topic="valuation")
        with _patch.object(SupervisorAgent, "_extract_with_llm", return_value=extraction):
            turn = resolve_turn(conversation)
        self.assertEqual((turn.run_context.ticker, turn.run_context.fiscal_year), ("AAPL", 2024))
        self.assertIn("FY2024", " ".join(turn.parameter_notes))

    def test_a_year_only_the_router_names_is_not_used(self):
        extraction = SupervisorExtraction(kind="new_analysis", topic="valuation", extracted_ticker="AAPL", extracted_year=2024)
        with _patch.object(SupervisorAgent, "_extract_with_llm", return_value=extraction):
            turn = resolve_turn(_conversation("Run a DCF on Apple"))
        self.assertIsNone(turn.plan.year_requested)
        self.assertEqual(turn.run_context.fiscal_year, turn.plan.available_fiscal_years[0])


class TestGettingFilings(unittest.TestCase):
    """With a `filing_source` the company's 10-Ks are fetched before the filing is chosen."""

    def turn(self, source, **extraction):
        fields = {"kind": "new_analysis", "topic": "valuation", "extracted_ticker": "AAPL", **extraction}
        conversation = Conversation(user_query="DCF on Apple", messages=None, session_state=None, ticker=None,
                                    fiscal_year=None, run_date=_date(2026, 10, 28), filing_source=source)
        with _patch.object(SupervisorAgent, "_extract_with_llm", return_value=SupervisorExtraction(**fields)):
            return resolve_turn(conversation, tell=self.told.append)

    def setUp(self):
        self.told = []

    def test_the_run_uses_the_ticker_the_filings_are_stored_under(self):
        def source(ticker, tell):
            tell(f"Getting {ticker}")
            return FiledCompany("AAPL", "The 10-K for the year to 2023-09-30 could not be added.")

        turn = self.turn(source, extracted_ticker="AAPL-B")
        self.assertEqual(turn.run_context.ticker, "AAPL")
        self.assertEqual(self.told, ["Getting AAPL-B"])
        self.assertIn("The 10-K for the year to 2023-09-30 could not be added.", turn.parameter_notes)

    def test_why_there_are_no_filings_is_the_whole_reply(self):
        turn = self.turn(MagicMock(side_effect=FilingsUnavailable("The SEC lists no such company.")))
        self.assertIsNone(turn.run_context)
        self.assertEqual(turn.conversational_response, "The SEC lists no such company.")

    def test_nothing_is_fetched_when_no_report_will_run(self):
        source = MagicMock()
        for extraction in ({"kind": "greeting_or_help"}, {"kind": "company_question", "topic": "other"},
                           {"compares_companies": True}):
            with self.subTest(extraction):
                self.assertIsNone(self.turn(source, **extraction).run_context)
        source.assert_not_called()

    def test_help_offers_every_company(self):
        reply = self.turn(MagicMock(), kind="greeting_or_help").conversational_response
        self.assertEqual(reply, f"{HELP_REPLY} {ANY_COMPANY}")


class TestSupervisorMilestone(unittest.TestCase):
    def test_research_turn_milestone(self):
        with _patch.object(SupervisorAgent, "route", return_value=_plan()):
            message, details = supervisor_milestone(resolve_turn(_conversation()))
        self.assertEqual(message, "Resolved filing: AAPL FY2025 | Route: dcf_valuation_only")
        self.assertEqual(details["valuation_overrides"], {"wacc": 0.09, "terminal_growth": 0.03})

    def test_conversational_turn_has_no_milestone(self):
        plan = _plan(query_type="conversational", conversational_response="hi", parameter_notes=[])
        with _patch.object(SupervisorAgent, "route", return_value=plan):
            self.assertEqual(supervisor_milestone(resolve_turn(_conversation())), (None, None))


if __name__ == "__main__":
    unittest.main()
