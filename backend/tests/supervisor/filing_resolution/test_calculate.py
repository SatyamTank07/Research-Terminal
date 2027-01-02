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
    may_ask_for_a_year,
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
        self.assertEqual(typed_filing_year("the '24 numbers"), 2024)
        self.assertEqual(typed_filing_year("for twenty twenty-four"), 2024)
        self.assertEqual(typed_filing_year("two thousand nine"), 2009)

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
    def _meant(self, counted_from, back=0, message="", typed=None, held=(2025, 2024, 2022), in_use=2024,
               used_for="which_report"):
        fixed = type("Today", (date,), {"today": classmethod(lambda cls: date(2026, 12, 24))})
        with patch.object(calculate, "date", fixed):
            reference = YearReference(used_for=used_for, counted_from=counted_from, typed=typed, years_back=back)
            return year_meant(reference, message, held, in_use)

    def test_the_year_is_counted_from_the_point_the_words_name(self):
        self.assertEqual((self._meant("newest"), self._meant("newest", 2)), (2025, 2023))
        self.assertEqual((self._meant("in_use", 1), self._meant("in_use", -1)), (2023, 2025))
        self.assertEqual(self._meant("in_use", 1, in_use=None), 2024)  # no year in use: from the newest
        self.assertEqual(self._meant("oldest"), 2022)
        self.assertIsNone(self._meant("none"))

    def test_a_year_used_for_anything_else_asks_for_no_filing(self):
        for used_for in ("yardstick", "event", "horizon", "other"):
            self.assertIsNone(self._meant("newest", 1, used_for=used_for))
            self.assertIsNone(self._meant("typed", 0, "founded in 2021", "2021", used_for=used_for))

    def test_a_typed_year_beside_the_newest_is_the_surer_one(self):
        self.assertEqual(self._meant("newest", 1, "the one before the 2024 filing", "2024"), 2023)
        self.assertEqual(self._meant("newest", 1, "the one before the latest", "2024"), 2024)  # not in the message
        self.assertEqual(self._meant("newest", 1, "the one before the latest", "latest"), 2024)

    def test_last_year_is_the_newest_10_k_whatever_month_the_year_closes(self):
        for newest in (2025, 2026):  # closes in December, closes in June
            self.assertEqual(self._meant("today", 1, held=(newest,)), newest)
            self.assertEqual(self._meant("today", 3, held=(newest,)), 2023)

    def test_a_typed_year_is_read_by_code_however_it_is_written(self):
        for message, typed in (
            ("the 2023 10-K", "2023"), ("the FY23 10-K", "FY23"), ("the '23 10-K", "'23"), ("the ’23 10-K", "2023"),
            ("the 23 10-K", "23"), ("fiscal twenty twenty-three", "twenty twenty-three"),
            ("two thousand and twenty three", "2023"),
        ):
            self.assertEqual(self._meant("typed", 0, message, typed), 2023, message)
        self.assertEqual(self._meant("typed", 1, "the one before the 2025 filing", "2025"), 2024)

    def test_a_typed_year_the_user_did_not_type_is_refused(self):
        for typed in ("2022", "", None, "last"):
            with self.assertRaises(calculate.YearNotInMessage):
                self._meant("typed", 0, "Audit the 2023 10-K", typed)

    def test_a_forecast_horizon_called_a_filing_asks_for_none(self):
        self.assertIsNone(self._meant("typed", 0, "cash flows out to 2031", "2031"))
        self.assertEqual(self._meant("typed", 0, "audit fiscal 2027", "2027"), 2027)

    def test_only_messages_that_may_ask_for_a_year_are_worth_a_call(self):
        for text in ("Audit last year", "the newest 10-K", "one year earlier", "the first one", "the '23 10-K", "FY2024 DCF"):
            self.assertTrue(may_ask_for_a_year(text), text)
        for text in ("Run a DCF on Apple", "And its debt?", "How has it done over 5 years?", "WACC of twenty one percent"):
            self.assertFalse(may_ask_for_a_year(text), text)
        self.assertTrue(may_ask_for_a_year("Audit it", 2023, 2024))
        self.assertFalse(may_ask_for_a_year("Audit it", 2024, 2024))  # the judge repeats the chat's year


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
        self.assertEqual(self._resolve(2023, "before the 2023 one", misread=True), RequestedYear(2023, note.format(2023)))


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
