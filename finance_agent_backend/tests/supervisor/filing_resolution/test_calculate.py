"""filing_resolution: explicit year, else the session year on a follow-up, else the latest; substitution flagged."""

import unittest
from datetime import date
from unittest.mock import patch

from app.agents.specialized.supervisor.modules.filing_resolution import calculate
from app.agents.specialized.supervisor.modules.filing_resolution import (
    FilingChoice,
    RequestedYear,
    choose_filing_year,
    explain_missing_filing,
    resolve_requested_year,
    typed_filing_year,
)

SESSION = {"active_ticker": "AAPL", "active_company": "Apple Inc.", "active_fiscal_year": 2024}
AVAILABLE = [2025, 2024]


class TestTypedFilingYear(unittest.TestCase):
    def setUp(self):
        fixed = type("Today", (date,), {"today": classmethod(lambda cls: date(2026, 12, 24))})
        patcher = patch.object(calculate, "date", fixed)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_named_fiscal_years(self):
        self.assertEqual(typed_filing_year("Analyze FY2023 results"), 2023)
        self.assertEqual(typed_filing_year("fiscal year 2024 audit"), 2024)
        self.assertEqual(typed_filing_year("FY'24 margins"), 2024)
        self.assertEqual(typed_filing_year("Analyze the company for 2024"), 2024)

    def test_a_later_year_is_a_forecast_horizon_not_a_filing(self):
        for text in ("cash flows out to 2031", "project it to FY2031", "terminal growth 2.5%"):
            self.assertIsNone(typed_filing_year(text, 2031), text)
        self.assertEqual(typed_filing_year("value the 2024 filing through 2032", 2032), 2024)
        self.assertEqual(typed_filing_year("audit fiscal 2027"), 2027)  # can be a filing by January
        self.assertIsNone(typed_filing_year("what happens in 2027"))

    def test_an_amount_is_not_a_year(self):
        for text in ("share price at $2000", "a price of 2000 dollars", "$2,000.50", "about 2,010 stores", "up 2000%"):
            self.assertIsNone(typed_filing_year(text), text)
        self.assertEqual(typed_filing_year("How was 2024, compared with $2000 a share?"), 2024)

    def test_the_judge_picks_between_typed_years_and_cannot_add_one(self):
        text = "How did margins change from 2023 to 2024?"
        self.assertEqual([typed_filing_year(text, judged) for judged in (2024, 2023, 2022, None)], [2024, 2023, 2023, 2023])


class TestResolveRequestedYear(unittest.TestCase):
    def test_explicit_year_beats_the_extraction(self):
        self.assertEqual(resolve_requested_year(2023, 2025, "dcf", "AAPL", SESSION), RequestedYear(2023, None))

    def test_follow_up_about_the_active_company_keeps_the_session_year(self):
        requested = resolve_requested_year(None, None, "Now run the DCF", "aapl", SESSION)
        self.assertEqual(requested.year, 2024)
        self.assertIn("FY2024", requested.note)

    def test_naming_the_company_again_drops_the_session_year(self):
        self.assertEqual(resolve_requested_year(None, None, "Run a DCF on Apple", "AAPL", SESSION).year, None)

    def test_a_different_company_drops_the_session_year(self):
        self.assertEqual(resolve_requested_year(None, None, "Now run the DCF", "TSLA", SESSION).year, None)

    def test_a_typed_year_beats_the_session_and_the_judge(self):
        for judged in (None, 2024):
            self.assertEqual(resolve_requested_year(None, judged, "Now the FY2025 DCF", "AAPL", SESSION), RequestedYear(2025, None))

    def test_a_forecast_horizon_is_no_request_for_a_filing(self):
        self.assertEqual(resolve_requested_year(None, 2099, "Forecast it to 2099", "TSLA", SESSION), RequestedYear(None, None))
        self.assertEqual(resolve_requested_year(None, 2099, "Forecast it to 2099", "AAPL", SESSION).year, 2024)

    def test_no_caller_year_lets_the_extraction_win(self):
        self.assertEqual(resolve_requested_year(None, 2023, "dcf", "AAPL", SESSION), RequestedYear(2023, None))


class TestChooseFilingYear(unittest.TestCase):
    def test_ingested_year_is_used_as_requested(self):
        self.assertEqual(choose_filing_year("AAPL", 2024, AVAILABLE), FilingChoice(2024, 2024, False))

    def test_missing_year_falls_back_to_the_latest_and_is_flagged(self):
        self.assertEqual(choose_filing_year("AAPL", 2020, AVAILABLE), FilingChoice(2020, 2025, True))

    def test_no_request_means_the_latest_filing(self):
        self.assertEqual(choose_filing_year("AAPL", None, AVAILABLE), FilingChoice(None, 2025, False))


class TestExplainMissingFiling(unittest.TestCase):
    def test_reply_carries_the_reason(self):
        reply = explain_missing_filing("No ingested 10-K filings found for ticker 'ZZZZ'.")
        self.assertTrue(reply.startswith("I am your Senior Equity Research Director. No ingested"))
        self.assertTrue(reply.endswith("upload the requested 10-K filing."))


if __name__ == "__main__":
    unittest.main()
