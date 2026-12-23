"""Questions about a company against real saved runs: whose run is used, when a report runs instead, and the session."""

import unittest
from unittest.mock import patch

from app.agents.pipeline.run_state import FinishedRun
from app.agents.specialized.supervisor import SESSION_KEY, SupervisorAgent, SupervisorExtraction
from app.agents.specialized.supervisor.context import load_filing_catalog
from app.agents.specialized.supervisor.modules.query_intent import NOT_COVERED_REPLY
from app.models import User
from app.services import research_run_store as store
from tests.lead_synthesizer.report_fixtures import audit_with_provenance
from tests.pipeline.fixtures import make_run_context
from tests.test_research_run_store import SavedRunCase


class TestQuestionsUseSavedRuns(SavedRunCase):
    def _saved(self, conversation_id=None, message_id=None, user_id=None, **context):
        run = FinishedRun(context=make_run_context(route="financial_audit_only", **context),
                          outputs={"financial_audit": audit_with_provenance()})
        run_id = store.save_run(run, user_id or self.user.id, conversation_id or self.conversation_id,
                                message_id or self.message_id)
        self.assertIsNotNone(run_id)

    def _ask(self, query="What was Apple's operating margin?", report_type="financial_audit_only", session=None,
             conversation_id=None, user_id=None, **labels):
        labels = {"kind": "company_question", "extracted_ticker": "AAPL", **labels}
        extraction = SupervisorExtraction(report_type=report_type, **labels)
        with patch.object(SupervisorAgent, "_extract_with_llm", return_value=extraction):
            return SupervisorAgent().route(query, session_state=session, user_id=user_id or self.user.id,
                                           conversation_id=conversation_id or self.conversation_id)

    def test_a_covering_run_answers_and_no_report_runs(self):
        self._saved()
        plan = self._ask()
        self.assertEqual((plan.query_type, plan.saved_report.ticker, plan.saved_report.fiscal_year),
                         ("conversational", "AAPL", 2025))
        self.assertIn("financial_audit", plan.saved_report.outputs)
        self.assertNotIn("saved_report", plan.model_dump())

    def test_another_chat_of_the_same_user_is_used(self):
        self._saved(fiscal_year=load_filing_catalog("AAPL")[0])
        other_chat, _ = self._chat()
        self.assertIsNotNone(self._ask(conversation_id=other_chat).saved_report)

    def test_another_chats_run_is_not_used_once_a_newer_filing_is_ingested(self):
        self._saved(fiscal_year=load_filing_catalog("AAPL")[1])
        other_chat, _ = self._chat()
        self.assertIsNone(self._ask(conversation_id=other_chat).saved_report)
        self.assertIsNotNone(self._ask().saved_report)

    def test_a_run_with_user_inputs_is_used_only_in_its_own_chat(self):
        self._saved(valuation_overrides={"ticker": "AAPL", "wacc": 0.09}, fiscal_year=load_filing_catalog("AAPL")[0])
        other_chat, _ = self._chat()
        self.assertIsNotNone(self._ask().saved_report)
        elsewhere = self._ask(conversation_id=other_chat)
        self.assertEqual((elsewhere.saved_report, elsewhere.query_type), (None, "financial_audit_only"))

    def test_another_users_run_is_never_used(self):
        self._saved()
        stranger = User(username=f"{self.user.username}-x")
        self.db.add(stranger)
        self.db.commit()
        self.addCleanup(lambda: (self.db.delete(stranger), self.db.commit()))
        self.assertIsNone(self._ask(user_id=stranger.id).saved_report)

    def test_no_covering_run_starts_the_matching_report(self):
        self._saved()
        plan = self._ask("What are Apple's main risks?", report_type="risk_factors_only")
        self.assertEqual((plan.saved_report, plan.query_type, plan.ticker), (None, "risk_factors_only", "AAPL"))

    def test_a_new_analysis_always_runs(self):
        self._saved()
        self.assertIsNone(self._ask("Audit Apple", kind="new_analysis").saved_report)

    def test_an_uncovered_topic_runs_nothing(self):
        self._saved()
        self.assertEqual(self._ask("What does the CEO earn?", report_type=None).conversational_response, NOT_COVERED_REPLY)

    def test_a_named_year_inside_the_audited_history_is_answered(self):
        self._saved()
        self.assertEqual(self._ask("What was revenue in 2024?", extracted_year=2024).saved_report.fiscal_year, 2025)
        self.assertIsNone(self._ask("What was revenue in 2012?", extracted_year=2012).saved_report)

    def test_a_run_that_no_longer_loads_or_a_broken_lookup_starts_a_report(self):
        self._saved()
        with patch.object(store, "load_run", return_value=None):
            self.assertEqual(self._ask().query_type, "financial_audit_only")
        with patch.object(store, "find_runs", side_effect=RuntimeError("db down")), \
                self.assertLogs("finance_agent.agents.supervisor", "ERROR"):
            self.assertEqual(self._ask().query_type, "financial_audit_only")

    def test_the_company_answered_about_becomes_the_active_one(self):
        self._saved()
        session = {"active_ticker": "TSLA", "active_company": "Tesla, Inc.", "active_fiscal_year": 2025,
                   "available_fiscal_years": [2025], "last_query_type": "full_10k_report",
                   SESSION_KEY: {"ticker": "TSLA", "wacc": 0.1}}
        remembered = self._ask(session=session).updated_session_state
        self.assertEqual((remembered["active_ticker"], remembered["active_fiscal_year"]), ("AAPL", 2025))
        self.assertNotIn(SESSION_KEY, remembered)


if __name__ == "__main__":
    unittest.main()
