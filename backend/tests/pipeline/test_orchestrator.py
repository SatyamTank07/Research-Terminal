import asyncio
import threading
import unittest
from datetime import date
from unittest.mock import patch

from app.agents import MultiAgentOrchestrator
from app.agents.pipeline.orchestrator import TurnReply
from app.agents.specialized.financial_auditor import FinancialAuditorAgent
from app.agents.specialized.report_answerer import ReportAnswer, ReportAnswererAgent, ReportRecord
from app.agents.specialized.supervisor import RoutingPlan, TurnResolution
from tests.pipeline.fixtures import make_run_context


def _audit_turn(**ctx_changes) -> TurnResolution:
    ctx = make_run_context(route="financial_audit_only", **ctx_changes)
    plan = RoutingPlan(ticker="AAPL", fiscal_year=2025, query_type="financial_audit_only",
                       available_fiscal_years=[2025, 2024])
    return TurnResolution(route="financial_audit_only", plan=plan, run_context=ctx, conversational_response=None,
                          session_update={"active_ticker": "AAPL"}, parameter_notes=())


async def _events(**kwargs):
    return [event async for event in MultiAgentOrchestrator().astream_run(user_query="audit AAPL", **kwargs)]


class TestInitialState(unittest.TestCase):
    def test_missing_ticker_and_year_reach_the_supervisor_as_none(self):
        conversation = MultiAgentOrchestrator._initial_state("dcf", None, None, None, None, None)["conversation"]
        self.assertIsNone(conversation.ticker)
        self.assertIsNone(conversation.fiscal_year)

    def test_named_ticker_and_year_pass_through(self):
        conversation = MultiAgentOrchestrator._initial_state("dcf", "aapl", 2024, None, None, None)["conversation"]
        self.assertEqual((conversation.ticker, conversation.fiscal_year), ("AAPL", 2024))

    def test_the_user_and_the_chat_reach_the_supervisor(self):
        state = MultiAgentOrchestrator._initial_state("dcf", None, None, None, None, None, 7, "chat")
        self.assertEqual((state["conversation"].user_id, state["conversation"].conversation_id), (7, "chat"))


class TestOrchestratorStreaming(unittest.TestCase):
    def test_every_research_agent_failing_ends_with_an_error_event(self):
        with patch("app.agents.pipeline.node.resolve_turn", return_value=_audit_turn()), \
                patch.object(FinancialAuditorAgent, "audit", side_effect=RuntimeError("boom")):
            events = asyncio.run(_events())
        self.assertEqual(events[0], {"type": "status", "node": "supervisor",
                                     "message": "Analyzing research inquiry & context..."})
        self.assertIn({"type": "status", "node": "financial_auditor", "message": "Financial statement audit unavailable"}, events)
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(
            events[-1]["message"],
            "Research pipeline failed: No research output could be produced for AAPL FY2025. "
            "Financial Auditor failed (RuntimeError: boom); its section is omitted from this report.",
        )

    def test_what_the_supervisor_tells_is_streamed_while_it_works(self):
        seen_meanwhile = []

        def resolve(conversation, tell):
            tell("Getting the 10-K (1 of 1)...")
            arrived.wait(5)  # the line must be out before the Supervisor is done
            seen_meanwhile.append(arrived.is_set())
            return TurnResolution(route="conversational", plan=None, run_context=None, conversational_response="Done.",
                                  session_update={}, parameter_notes=())

        async def collect():
            events = []
            async for event in MultiAgentOrchestrator().astream_run(user_query="audit AAPL"):
                events.append(event)
                if event.get("message", "").startswith("Getting"):
                    arrived.set()
            return events

        arrived = threading.Event()
        with patch("app.agents.pipeline.node.resolve_turn", side_effect=resolve):
            events = asyncio.run(collect())
        self.assertEqual(events[1], {"type": "status", "node": "supervisor", "message": "Getting the 10-K (1 of 1)..."})
        self.assertEqual(seen_meanwhile, [True])

    def test_conversational_turn_returns_the_reply(self):
        turn = TurnResolution(route="conversational", plan=None, run_context=None,
                              conversational_response="A DCF discounts cash flows.",
                              session_update={"active_ticker": "AAPL"}, parameter_notes=())
        with patch("app.agents.pipeline.node.resolve_turn", return_value=turn):
            events = asyncio.run(_events())
        self.assertEqual(events[-1], {"type": "result", "response": "A DCF discounts cash flows.", "sources": [],
                                      "updated_session_state": {"active_ticker": "AAPL"}})

    def test_a_question_is_answered_from_the_saved_report_and_runs_no_research_agent(self):
        record = ReportRecord("AAPL", "Apple Inc.", 2025, date(2026, 12, 22), {})
        turn = TurnResolution(route="conversational", plan=None, run_context=None, conversational_response=None,
                              session_update={"active_ticker": "AAPL"}, parameter_notes=(), saved_report=record)
        messages = [{"role": "user", "content": "audit AAPL"}]
        with patch("app.agents.pipeline.node.resolve_turn", return_value=turn), \
                patch.object(ReportAnswererAgent, "answer", return_value=ReportAnswer("answered", "It was 32%.")) as answer:
            events = asyncio.run(_events(messages=messages, user_id=7, conversation_id="chat"))
        self.assertEqual(answer.call_args.args, ("audit AAPL", record))
        self.assertEqual(answer.call_args.kwargs["messages"], messages)
        self.assertEqual([event["message"] for event in events[:-1]], [
            "Analyzing research inquiry & context...", "Found the AAPL FY2025 report of 2026-12-22",
            "Answered from the saved report"])
        self.assertEqual(events[-1], {"type": "result", "response": "It was 32%.", "sources": [],
                                      "updated_session_state": {"active_ticker": "AAPL"}})

    def test_unknown_route_replies_with_guidance_instead_of_an_error(self):
        # RoutingPlan validation rejects unknown routes, so build one without validation to reach this branch.
        plan = RoutingPlan.model_construct(ticker="AAPL", fiscal_year=2025, query_type="no_such_route",
                                           year_substituted=False, valuation_overrides={})
        turn = TurnResolution(route="no_such_route", plan=plan, run_context=make_run_context(route="no_such_route"),
                              conversational_response=None, session_update={"active_ticker": "AAPL"},
                              parameter_notes=())
        with patch("app.agents.pipeline.node.resolve_turn", return_value=turn):
            events = asyncio.run(_events())
        self.assertEqual(events[-1], {
            "type": "result",
            "response": "I couldn't tell which analysis you want for AAPL. Try asking for a full report, "
                        "a DCF valuation, a financial audit, a moat analysis or a risk review.",
            "sources": [],
            "updated_session_state": {"active_ticker": "AAPL"},
        })

    def test_sync_run_raises_when_no_report_exists(self):
        with patch("app.agents.pipeline.node.resolve_turn", return_value=_audit_turn()), \
                patch.object(FinancialAuditorAgent, "audit", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                MultiAgentOrchestrator().run([{"role": "user", "content": "audit AAPL"}])

    def test_sync_run_returns_the_turn_reply(self):
        async def finished_run(**kwargs):
            return {"final": "Hello.", "run": _audit_turn()}

        with patch.object(MultiAgentOrchestrator, "arun", side_effect=finished_run):
            reply = MultiAgentOrchestrator().run([{"role": "user", "content": "hi"}])
        self.assertEqual(reply, TurnReply(content="Hello.", sources=[], updated_session_state={"active_ticker": "AAPL"}))
