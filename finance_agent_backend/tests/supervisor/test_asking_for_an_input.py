"""A changed input we cannot read is asked for, nothing runs, and the answer runs the valuation it was meant for."""

import json
import unittest
from unittest.mock import patch

from app.agents.specialized.supervisor import SESSION_KEY, SupervisorAgent, SupervisorExtraction
from app.agents.specialized.supervisor.modules.company_resolution import CLARIFY_ENTITY_MESSAGE
from app.agents.specialized.supervisor.modules.query_intent import InputChange

APPLE = {"active_ticker": "AAPL", "active_company": "Apple Inc.", "active_fiscal_year": 2024,
         "available_fiscal_years": [2025, 2024], "last_query_type": "full_10k_report"}
DCF, ASKED = "dcf_valuation_only", "What WACC should I use?"


class TestAskingForAnInput(unittest.TestCase):
    def _route(self, query, session=None, changes=(), **labels):
        extraction = SupervisorExtraction(**{
            "kind": "new_analysis", "topic": "valuation", "sets_valuation_input": bool(changes),
            "input_changes": [InputChange(input=i, action=a, number=n) for i, a, n in changes], **labels})
        with patch.object(SupervisorAgent, "_extract_with_llm", return_value=extraction):
            plan = SupervisorAgent().route(query, session_state=json.loads(json.dumps(session or {})))
        return plan, plan.updated_session_state

    def _asked(self, query="Use a higher WACC", session=APPLE, **labels):
        plan, after = self._route(query, session, [("wacc", "raise", None)], **labels)
        self.assertEqual(plan.query_type, "conversational")
        self.assertTrue(plan.conversational_response.startswith(ASKED))
        return after

    def test_it_runs_nothing_and_the_number_then_runs_the_valuation_on_the_same_filing(self):
        after = self._asked()
        self.assertEqual({k: v for k, v in after.items() if k != "pending_input"}, APPLE)
        for labels in ({}, {"kind": "company_question", "topic": "other"}, {"topic": "whole_company"}):
            plan, answered = self._route("10%", after, **labels)
            self.assertEqual((plan.query_type, plan.ticker, plan.fiscal_year), (DCF, "AAPL", 2024))
            self.assertEqual(plan.valuation_overrides, {"ticker": "AAPL", "wacc": 0.10})
            self.assertNotIn("pending_input", answered)

    def test_the_answer_is_for_the_company_and_year_asked_about_not_the_active_one(self):
        after = self._asked("Use a higher WACC on Tesla's 2023 10-K", extracted_ticker="TSLA", extracted_year=2023)
        for ticker in ("AAPL", None, "TSLA"):  # the judge may name the active company for a bare "10%"
            plan, _ = self._route("10%", after, extracted_ticker=ticker)
            self.assertEqual((plan.ticker, plan.fiscal_year, plan.valuation_overrides["wacc"]), ("TSLA", 2023, 0.10))

    def test_what_could_be_read_is_remembered_meanwhile(self):
        plan, after = self._route("beta 1.2 and a higher WACC", APPLE, [("beta", "set", "1.2"), ("wacc", "raise", None)])
        self.assertTrue(plan.conversational_response.startswith(ASKED))
        plan, _ = self._route("10%", after)
        self.assertEqual(plan.valuation_overrides, {"ticker": "AAPL", "wacc": 0.10, "beta": 1.2})

    def test_a_step_without_an_earlier_value_is_asked_for_and_with_one_it_runs(self):
        step = [("wacc", "raise", "1 point")]
        self.assertTrue(self._route("Raise the WACC by 1 point", APPLE, step)[0].conversational_response.startswith(ASKED))
        plan, _ = self._route("Raise the WACC by 1 point", {**APPLE, SESSION_KEY: {"ticker": "AAPL", "wacc": 0.09}}, step)
        self.assertEqual((plan.query_type, plan.valuation_overrides["wacc"]), (DCF, 0.10))

    def test_without_a_company_the_number_comes_first_then_the_company(self):
        after = self._asked(session={})
        plan, after = self._route("10%", after)
        self.assertEqual(plan.conversational_response, CLARIFY_ENTITY_MESSAGE)
        plan, _ = self._route("Apple", after, topic="whole_company", extracted_ticker="AAPL")
        self.assertEqual((plan.query_type, plan.valuation_overrides), (DCF, {"ticker": "AAPL", "wacc": 0.10}))

    def test_another_request_drops_the_question(self):
        after = self._asked()
        plan, answered = self._route("Audit Tesla", after, topic="financials", extracted_ticker="TSLA")
        self.assertEqual((plan.query_type, plan.ticker, plan.valuation_overrides), ("financial_audit_only", "TSLA", {}))
        self.assertNotIn("pending_input", answered)
        plan, _ = self._route("Now show me the risk factors", after, topic="risks")
        self.assertEqual((plan.query_type, plan.ticker), ("risk_factors_only", "AAPL"))

    def test_a_failed_routing_call_keeps_the_question_open(self):
        after = self._asked()
        with patch.object(SupervisorAgent, "_extract_with_llm", side_effect=RuntimeError("down")):
            plan = SupervisorAgent().route("10%", session_state=after)
        self.assertEqual(plan.updated_session_state, after)


if __name__ == "__main__":
    unittest.main()
