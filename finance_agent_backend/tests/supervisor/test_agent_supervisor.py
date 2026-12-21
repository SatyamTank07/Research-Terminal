"""Unit & Integration Tests for Supervisor & Intent Router Agent.

Validates:
1. Prompt template rendering.
2. Catalog resolution with explicit substitution flagging (year_substituted).
3. Entity extraction without making actual external API calls.
4. Intent classification (100% Mocked - No external API calls).
5. Automatic graceful year substitution without halting (Zero-Halting, Issue 2.5).
6. Single-turn conversational response generation (Single LLM Hop, Issue 2).
7. LLM extraction using mocks (ZERO external API calls).
"""

import unittest
from unittest.mock import MagicMock, patch

from app.agents.shared.prompts import render_prompt
from app.agents.specialized.supervisor import SESSION_KEY
from app.agents.specialized.supervisor import RoutingPlan, SupervisorAgent, SupervisorExtraction
from app.agents.specialized.supervisor.modules.company_resolution import CLARIFY_ENTITY_MESSAGE


class TestAgentSupervisor(unittest.TestCase):
    """Test suite for Supervisor & Intent Router Agent (100% Mocked - No External API Calls)."""

    def setUp(self):
        self.supervisor = SupervisorAgent()

    def test_01_system_prompt_renders(self):
        """Verify the supervisor prompt template renders."""
        prompt = render_prompt("supervisor", "prompt_supervisor.j2", catalog_summary="AAPL (2025), TSLA (2025)")
        self.assertIn("Senior Equity Research Director", prompt)
        self.assertIn("full_10k_report", prompt)
        self.assertIn("dcf_valuation_only", prompt)

    @patch.object(SupervisorAgent, "_extract_with_llm")
    def test_06_year_not_present_auto_substitutes_latest_without_halting(self, mock_extract):
        """Verify that when requested year is missing, supervisor automatically substitutes latest year without halting."""
        mock_extract.return_value = SupervisorExtraction(
            query_type="dcf_valuation_only",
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

    @patch.object(SupervisorAgent, "_extract_with_llm")
    def test_07_conversational_single_hop_response_generation(self, mock_extract):
        """Verify conversational query generates response in a single LLM turn."""
        mock_extract.return_value = SupervisorExtraction(
            query_type="conversational",
            conversational_response="Weighted Average Cost of Capital (WACC) represents a firm's blended hurdle rate.",
            routing_reasoning="User asking general financial education question",
        )

        plan = self.supervisor.route(
            user_query="What is WACC and how is it used?",
        )

        self.assertIsInstance(plan, RoutingPlan)
        self.assertEqual(plan.query_type, "conversational")
        self.assertIsNotNone(plan.conversational_response)
        self.assertIn("Weighted Average Cost of Capital", plan.conversational_response)

    @patch.object(SupervisorAgent, "_get_llm")
    def test_09_mocked_llm_fallback_for_conversational_queries(self, mock_get_llm):
        """Verify conversational entity and intent extraction using a mocked LLM (ZERO API calls)."""
        mock_structured = MagicMock()
        mock_structured.invoke.return_value = SupervisorExtraction(
            query_type="business_moat_only",
            extracted_ticker="AAPL",
            extracted_year=2025,
            routing_reasoning="User asking about competitive moat of iPhone maker",
        )
        mock_llm = MagicMock()
        mock_llm.with_structured_output.return_value = mock_structured
        mock_get_llm.return_value = mock_llm

        plan = self.supervisor.route(
            user_query="Can you analyze the economic moat of the iPhone maker?"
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
            query_type="dcf_valuation_only",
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
            query_type="conversational",
            conversational_response="The operating margin was 30%.",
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
            query_type="conversational",
            conversational_response="Which company would you like me to value with an 8% discount rate?",
            routing_reasoning="Missing entity for valuation query",
        )

        turn1_plan = self.supervisor.route(
            user_query="Run DCF with an 8% discount rate",
        )
        self.assertEqual(turn1_plan.query_type, "conversational")

        # Turn 2: User responds "Apple", passing Turn 1 session state and history
        mock_extract.return_value = SupervisorExtraction(
            query_type="dcf_valuation_only",
            extracted_ticker="AAPL",
            extracted_year=2025,
            routing_reasoning="User provided target entity for pending DCF valuation",
        )

        turn2_messages = [
            {"role": "user", "content": "Run DCF with an 8% discount rate"},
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

    def test_14_o1_prompt_constant_size(self):
        """Verify supervisor prompt has constant O(1) size and includes anti-interrogation guardrails."""
        prompt = render_prompt("supervisor", "prompt_supervisor.j2")
        self.assertIn("MANDATORY CLARIFICATION RULES", prompt)
        self.assertIn("MANDATORY ANTI-INTERROGATION RULES", prompt)
        self.assertIn("Missing Target Entity", prompt)
        self.assertIn("Missing Fiscal Year", prompt)
        self.assertNotIn("Available Ingested 10-K Filings:", prompt)

    @patch.object(SupervisorAgent, "_extract_with_llm")
    def test_15_explicit_year_in_catalog_respected_without_substitution(self, mock_extract):
        """Verify that when user explicitly requests a year present in the catalog, it is respected without substitution."""
        mock_extract.return_value = SupervisorExtraction(
            query_type="full_10k_report",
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
        plan = self._route("Now show me the risk factors", SupervisorExtraction(query_type="risk_factors_only"), self.SESSION)
        self.assertEqual(plan.ticker, "AAPL")
        self.assertEqual(plan.query_type, "risk_factors_only")

    def test_follow_up_keeps_session_year_until_the_company_is_named_again(self):
        follow_up = self._route(
            "Now run the DCF", SupervisorExtraction(query_type="dcf_valuation_only", extracted_ticker="AAPL"), self.SESSION,
        )
        self.assertEqual(follow_up.fiscal_year, 2024)
        self.assertFalse(follow_up.year_substituted)
        self.assertIn("FY2024", " ".join(follow_up.parameter_notes))

        renamed = self._route(
            "Run a DCF on Apple", SupervisorExtraction(query_type="dcf_valuation_only", extracted_ticker="AAPL"), self.SESSION,
        )
        self.assertEqual(renamed.fiscal_year, max(renamed.available_fiscal_years))

    def test_clarification_turn_parameters_carry_to_the_named_company(self):
        turn1 = self._route(
            "Run DCF with an 8% discount rate and terminal growth 3%",
            SupervisorExtraction(query_type="conversational", conversational_response="Which company?"),
        )
        self.assertEqual(turn1.updated_session_state[SESSION_KEY], {"ticker": None, "wacc": 0.08, "terminal_growth": 0.03})

        turn2 = self._route(
            "Apple",
            SupervisorExtraction(query_type="dcf_valuation_only", extracted_ticker="AAPL"),
            turn1.updated_session_state,
        )
        self.assertEqual(turn2.valuation_overrides, {"ticker": "AAPL", "wacc": 0.08, "terminal_growth": 0.03})
        self.assertIn("specified earlier", " ".join(turn2.parameter_notes))
        self.assertEqual(turn2.updated_session_state[SESSION_KEY]["ticker"], "AAPL")

    def test_overrides_are_dropped_when_switching_company(self):
        session = {**self.SESSION, SESSION_KEY: {"ticker": "AAPL", "wacc": 0.08}}
        plan = self._route("Value Tesla", SupervisorExtraction(query_type="dcf_valuation_only", extracted_ticker="TSLA"), session)
        self.assertEqual(plan.ticker, "TSLA")
        self.assertEqual(plan.valuation_overrides, {})
        self.assertNotIn(SESSION_KEY, plan.updated_session_state)

    def test_missing_entity_asks_without_hardcoded_examples(self):
        plan = self._route("Run a DCF", SupervisorExtraction(query_type="dcf_valuation_only"))
        self.assertEqual(plan.query_type, "conversational")
        self.assertEqual(plan.conversational_response, CLARIFY_ENTITY_MESSAGE)

    def test_unknown_ticker_reply_lists_ingested_catalog(self):
        plan = self._route("Analyze ZZZZ", SupervisorExtraction(query_type="full_10k_report", extracted_ticker="ZZZZ"))
        self.assertEqual(plan.query_type, "conversational")
        self.assertIn("Ingested 10-K tickers include:", plan.conversational_response)

    def test_ignored_parameters_are_reported(self):
        plan = self._route(
            "Value Apple with WACC 60%", SupervisorExtraction(query_type="dcf_valuation_only", extracted_ticker="AAPL"),
        )
        self.assertEqual(plan.valuation_overrides, {})
        self.assertIn("Ignored discount rate", plan.parameter_notes[0])


from datetime import date as _date
from unittest.mock import patch as _patch

from app.agents.pipeline.contract import Conversation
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
        extraction = SupervisorExtraction(query_type="dcf_valuation_only")
        with _patch.object(SupervisorAgent, "_extract_with_llm", return_value=extraction):
            turn = resolve_turn(conversation)
        self.assertEqual((turn.run_context.ticker, turn.run_context.fiscal_year), ("AAPL", 2024))
        self.assertIn("FY2024", " ".join(turn.parameter_notes))

    def test_extracted_year_is_used_when_the_query_names_none(self):
        extraction = SupervisorExtraction(query_type="dcf_valuation_only", extracted_ticker="AAPL", extracted_year=2024)
        with _patch.object(SupervisorAgent, "_extract_with_llm", return_value=extraction):
            turn = resolve_turn(_conversation("Run a DCF on Apple"))
        self.assertEqual(turn.run_context.fiscal_year, 2024)
        self.assertEqual(turn.plan.year_requested, 2024)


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
