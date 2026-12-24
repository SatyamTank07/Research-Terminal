"""filing_resolution: explicit year, else the session year on a follow-up, else the latest; substitution flagged."""

import unittest
from datetime import date
from unittest.mock import patch

from app.agents.specialized.supervisor.modules.filing_resolution import calculate
from app.agents.specialized.supervisor.modules.filing_resolution import (
    FilingChoice,
    RequestedYear,
    YearReference,
    choose_filing_year,
    explain_missing_filing,
    may_say_a_year,
    resolve_requested_year,
    typed_filing_year,
    year_meant,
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


class TestYearMeant(unittest.TestCase):
    def _meant(self, counted_from, back=0, newest=2025, in_use=2024):
        fixed = type("Today", (date,), {"today": classmethod(lambda cls: date(2026, 12, 24))})
        with patch.object(calculate, "date", fixed):
            return year_meant(YearReference(counted_from=counted_from, years_back=back), newest, in_use)

    def test_the_year_is_counted_from_the_point_the_words_name(self):
        self.assertEqual((self._meant("newest"), self._meant("newest", 2)), (2025, 2023))
        self.assertEqual((self._meant("in_use", 1), self._meant("in_use", -1)), (2023, 2025))
        self.assertEqual(self._meant("in_use", 1, in_use=None), 2024)  # no year in use: from the newest

    def test_last_year_is_the_newest_10_k_whatever_month_the_year_closes(self):
        for newest in (2025, 2026):  # closes in December, closes in June
            self.assertEqual(self._meant("today", 1, newest=newest), newest)
            self.assertEqual(self._meant("today", 3, newest=newest), 2023)

    def test_no_year_and_a_failed_reading_ask_for_none(self):
        self.assertIsNone(self._meant("none"))
        self.assertIsNone(year_meant(None, 2025, 2024))

    def test_only_words_that_can_point_to_a_year_are_worth_a_call(self):
        for text in ("Audit last year", "the newest 10-K", "one year earlier", "Same, but the one before"):
            self.assertTrue(may_say_a_year(text), text)
        for text in ("Run a DCF on Apple", "And its debt?", "How has it done over 5 years?"):
            self.assertFalse(may_say_a_year(text), text)


class TestResolveRequestedYear(unittest.TestCase):
    def _resolve(self, year, query, ticker="AAPL", session=SESSION, **kwargs):
        return resolve_requested_year(year, query, ticker, session, 2025, **kwargs)

    def test_a_year_the_user_asked_for_beats_the_session(self):
        self.assertEqual(self._resolve(2023, "the 2023 DCF"), RequestedYear(2023, None))

    def test_follow_up_about_the_active_company_keeps_the_session_year(self):
        requested = self._resolve(None, "Now run the DCF", "aapl")
        self.assertEqual(requested.year, 2024)
        self.assertIn("FY2024", requested.note)

    def test_naming_the_company_again_or_another_one_drops_the_session_year(self):
        self.assertEqual(self._resolve(None, "Run a DCF on Apple"), RequestedYear(None, None))
        self.assertEqual(self._resolve(None, "Now run the DCF", "TSLA"), RequestedYear(None, None))

    def test_a_year_that_could_not_be_read_is_told(self):
        note = "Used the FY{} filing: I could not tell which year you meant."
        self.assertEqual(self._resolve(None, "audit the older one", misread=True), RequestedYear(2024, note.format(2024)))
        self.assertEqual(self._resolve(None, "audit last year", "TSLA", misread=True), RequestedYear(None, note.format(2025)))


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
