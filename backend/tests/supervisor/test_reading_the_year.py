"""The year a message asks for is read by a call of its own; the routing call never adds a year the user did not type."""

import unittest
from unittest.mock import patch

from app.agents.specialized.supervisor import SupervisorAgent, SupervisorExtraction
from app.agents.specialized.supervisor.modules.filing_resolution import YearReference

APPLE = {"active_ticker": "AAPL", "active_company": "Apple Inc.", "active_fiscal_year": 2025,
         "available_fiscal_years": [2026, 2025, 2024], "last_query_type": "full_10k_report"}


class TestYearInWords(unittest.TestCase):
    def setUp(self):
        patcher = patch("app.agents.specialized.supervisor.agent_supervisor.load_filing_catalog", return_value=[2026, 2025, 2024])
        patcher.start()
        self.addCleanup(patcher.stop)

    def _route(self, query, session=None, reads=None, earlier=(), fiscal_year=None, **labels):
        """`reads`: (counted_from, years_back, typed) the year call returns; None makes it fail."""
        extraction = SupervisorExtraction(**{
            "kind": "new_analysis", "topic": "financials", "extracted_ticker": "AAPL", **labels})
        reply = {"return_value": YearReference(used_for="which_report", **dict(zip(("counted_from", "years_back", "typed"), reads)))} if reads \
            else {"side_effect": RuntimeError("down")}
        messages = [{"role": "user", "content": text} for text in (*earlier, query)]
        with patch.object(SupervisorAgent, "_extract_with_llm", return_value=extraction), \
                patch.object(SupervisorAgent, "_run_year_llm", **reply) as self.read:
            return SupervisorAgent().route(query, session_state=dict(session or {}), messages=messages, fiscal_year=fiscal_year)

    def test_the_words_beat_the_chats_year_and_the_routers_guess(self):
        self.assertEqual(self._route("Switch to the newest 10-K and audit it", APPLE, ("newest", 0)).fiscal_year, 2026)
        self.assertEqual(self._route("Audit the year before", APPLE, ("in_use", 1), extracted_year=2022).fiscal_year, 2024)

    def test_a_year_that_is_not_held_is_told(self):
        plan = self._route("Audit the one from two years before", APPLE, ("in_use", 2))
        self.assertEqual((plan.year_requested, plan.fiscal_year, plan.year_substituted), (2023, 2026, True))

    def test_words_that_ask_for_no_year_keep_the_chats(self):
        plan = self._route("Audit it, the recent margins look odd", APPLE, ("none", 0))
        self.assertEqual((plan.fiscal_year, plan.year_substituted), (2025, False))

    def test_a_failed_call_keeps_the_chats_year_and_says_so(self):
        plan = self._route("Audit the newest one", APPLE)
        self.assertEqual(plan.fiscal_year, 2025)
        self.assertIn("Used the FY2025 filing: I could not tell which year you meant.", plan.parameter_notes)

    def test_a_typed_year_that_asks_for_no_filing_is_not_used(self):
        plan = self._route("Audit Apple, which split its stock in 2020", None, ("none", 0))
        self.assertEqual((plan.fiscal_year, plan.year_substituted), (2026, False))
        plan = self._route("Audit the one before the 2025 10-K", None, ("typed", 1, "2025"))
        self.assertEqual(plan.fiscal_year, 2024)

    def test_the_same_year_for_another_company_needs_no_warning(self):
        plan = self._route("Now Tesla, same year", APPLE, ("typed", 0, "2025"), earlier=("Analyze Apple for fiscal 2025",),
                           extracted_ticker="TSLA")
        self.assertEqual((plan.ticker, plan.fiscal_year, plan.parameter_notes), ("TSLA", 2025, []))

    def test_without_a_usable_reading_code_takes_the_typed_year_and_says_so(self):
        for reads in (None, ("typed", 0, "2022")):  # the call failed, or it made a year up
            plan = self._route("Audit the 2024 10-K", None, reads)
            self.assertEqual(plan.fiscal_year, 2024)
            self.assertIn("Used the FY2024 filing: I could not tell which year you meant.", plan.parameter_notes)

    def test_no_call_when_the_year_is_given_or_not_needed(self):
        self._route("Audit the latest", APPLE, fiscal_year=2024)
        self._route("Audit it", APPLE)
        self._route("How did the stock do last week?", APPLE, kind="company_question", topic="other")
        self.read.assert_not_called()

    def test_the_call_sees_the_message_the_year_in_use_and_the_message_before(self):
        self._route("Audit the year before", APPLE, ("in_use", 1), earlier=("Analyze Apple for fiscal 2025",))
        prompt = self.read.call_args.args[0]
        self.assertTrue(prompt.endswith("MESSAGE\nAudit the year before"))
        self.assertIn("(FY2025)", prompt)
        self.assertIn("refers to: Analyze Apple for fiscal 2025", prompt)
        self._route("Audit the year before", None, ("newest", 1))
        self.assertNotIn("in_use", self.read.call_args.args[0])

    def test_the_year_of_a_request_completed_by_a_company_is_kept(self):
        waiting = {"pending_report_type": "financial_audit_only"}
        earlier = ("Audit the 2024 10-K",)
        self.assertEqual(self._route("Apple", waiting, ("typed", 0, "2024"), earlier=earlier).fiscal_year, 2024)
        self.assertTrue(self.read.call_args.args[0].endswith("MESSAGE\nAudit the 2024 10-K"))
        other = self._route("Apple", waiting, ("typed", 0, "2024"), earlier=earlier, topic="risks")
        self.assertEqual(other.fiscal_year, 2026)
        self.read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
