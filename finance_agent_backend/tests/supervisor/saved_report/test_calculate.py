"""saved_report: this chat first, user inputs never leave their chat, the topic and the year must be covered."""

import unittest
from types import SimpleNamespace as NS

from app.agents.specialized.supervisor.modules.saved_report import holds_year, rank_saved_runs

FULL = ("business_moat", "financial_audit", "risk_audit", "forecast", "dcf_valuation")
DCF = ("financial_audit", "forecast", "dcf_valuation")


def _run(run_id, chat="here", year=2025, route="full_10k_report", keys=FULL, overrides=None):
    return NS(id=run_id, conversation_id=chat, fiscal_year=year, route=route, output_keys=keys,
              valuation_overrides=overrides or {})


def _ids(runs, report_type="financial_audit_only", year=None, latest=2025):
    return [r.id for r in rank_saved_runs(runs, "here", report_type, year, latest)]


class TestRankSavedRuns(unittest.TestCase):
    def test_this_chat_goes_before_a_newer_run_in_another_chat(self):
        self.assertEqual(_ids([_run("newer", chat="there"), _run("a"), _run("b")]), ["a", "b", "newer"])

    def test_a_run_with_the_users_inputs_stays_in_its_chat(self):
        inputs = {"ticker": "AAPL", "wacc": 0.09}
        self.assertEqual(_ids([_run("mine", overrides=inputs), _run("theirs", chat="there", overrides=inputs)]), ["mine"])
        self.assertEqual(_ids([_run("plain", chat="there", overrides={"ticker": "AAPL"})]), ["plain"])

    def test_the_run_must_hold_the_topic(self):
        dcf, moat = _run("dcf", route="dcf_valuation_only", keys=DCF), _run("moat", route="business_moat_only", keys=("business_moat",))
        self.assertEqual(_ids([dcf, moat]), ["dcf"])
        self.assertEqual(_ids([dcf, moat], "business_moat_only"), ["moat"])
        self.assertEqual(_ids([dcf, moat], "risk_factors_only"), [])

    def test_a_valuation_that_was_skipped_does_not_cover_a_value_question(self):
        self.assertEqual(_ids([_run("a", keys=("financial_audit",))], "dcf_valuation_only"), [])

    def test_a_question_on_the_whole_company_needs_a_full_report(self):
        self.assertEqual(_ids([_run("dcf", route="dcf_valuation_only", keys=DCF), _run("full")], "full_10k_report"), ["full"])

    def test_a_named_year_prefers_the_run_on_that_filing(self):
        runs = [_run("latest"), _run("other", chat="there", year=2024)]
        self.assertEqual(_ids(runs, year=2024), ["other", "latest"])

    def test_another_chats_run_on_an_older_filing_is_not_used_unasked(self):
        self.assertEqual(_ids([_run("old", chat="there", year=2024), _run("old_here", year=2024)]), ["old_here"])


class TestHoldsYear(unittest.TestCase):
    OUTPUTS = {
        "financial_audit": NS(multi_year_history=[NS(fiscal_year=y) for y in (2025, 2024, 2023)]),
        "forecast": NS(fiscal_year=2025, forecast_horizon_years=5),
        "business_moat": NS(segment_financials=[NS(fiscal_year=2024)], revenue_lines=[]),
        "risk_audit": NS(disclosure_changes=NS(prior_fiscal_year=2024)),
    }

    def test_each_topic_reaches_its_own_years(self):
        cases = [
            ("financial_audit_only", 2023, True), ("financial_audit_only", 2028, False),
            ("dcf_valuation_only", 2028, True), ("dcf_valuation_only", 2031, False), ("dcf_valuation_only", 2023, True),
            ("full_10k_report", 2030, True), ("business_moat_only", 2024, True), ("business_moat_only", 2023, False),
            ("risk_factors_only", 2024, True), ("risk_factors_only", 2023, False),
        ]
        for report_type, year, expected in cases:
            with self.subTest(report_type=report_type, year=year):
                self.assertIs(holds_year(self.OUTPUTS, report_type, year), expected)

    def test_a_missing_output_holds_nothing(self):
        for report_type in ("financial_audit_only", "dcf_valuation_only", "business_moat_only", "risk_factors_only"):
            self.assertFalse(holds_year({}, report_type, 2025))


if __name__ == "__main__":
    unittest.main()
