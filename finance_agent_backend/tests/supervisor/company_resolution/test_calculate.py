"""company_resolution: the caller's ticker wins, then the judge's extraction, then the session; none -> ask."""

import unittest

from app.agents.specialized.supervisor.modules.company_resolution import (
    ResolvedCompany,
    message_names_company,
    names_entity,
    resolve_company,
)


class TestResolveCompany(unittest.TestCase):
    def test_explicit_ticker_beats_the_extraction_and_the_session(self):
        self.assertEqual(resolve_company("TSLA", "AAPL", "NVDA"), ResolvedCompany("TSLA", "explicit"))

    def test_extracted_ticker_beats_the_session(self):
        self.assertEqual(resolve_company("", "AAPL", "NVDA"), ResolvedCompany("AAPL", "extracted"))

    def test_follow_up_without_a_company_continues_with_the_session_ticker(self):
        self.assertEqual(resolve_company(None, None, "NVDA"), ResolvedCompany("NVDA", "session"))

    def test_no_ticker_anywhere_means_ask_which_company(self):
        self.assertIsNone(resolve_company("", None, None))

    def test_a_blank_extraction_is_passed_on_for_the_catalog_to_reject(self):
        self.assertEqual(resolve_company(None, " ", "NVDA"), ResolvedCompany(" ", "extracted"))


class TestNamesEntity(unittest.TestCase):
    def test_ticker_or_first_distinctive_name_word(self):
        self.assertTrue(names_entity("run a dcf on aapl", "AAPL", "Apple Inc."))
        self.assertTrue(names_entity("Value Apple now", "AAPL", "Apple Inc."))
        self.assertFalse(names_entity("now run the DCF", "AAPL", "Apple Inc."))
        self.assertTrue(names_entity("value amazon", "AMZN", "AMAZON.COM, INC."))


class TestMessageNamesCompany(unittest.TestCase):
    SESSION = {"active_ticker": "AAPL", "active_company": "Apple Inc."}

    def test_a_company_other_than_the_active_one_was_named(self):
        self.assertTrue(message_names_company("what is tesla known for", "TSLA", self.SESSION))
        self.assertTrue(message_names_company("what is tesla known for", "TSLA", {}))

    def test_the_active_company_counts_only_when_the_message_names_it(self):
        self.assertTrue(message_names_company("does apple use DCF?", "AAPL", self.SESSION))
        self.assertTrue(message_names_company("AAPL and WACC", "AAPL", self.SESSION))
        self.assertFalse(message_names_company("what is a DCF?", "AAPL", self.SESSION))
        self.assertFalse(message_names_company("does apple use DCF?", None, self.SESSION))

    def test_ordinary_words_that_spell_a_ticker_do_not_count(self):
        for ticker, name in (("A", "Agilent Technologies"), ("ON", "onsemi"), ("ALL", "Allstate Corp")):
            session = {"active_ticker": ticker, "active_company": name}
            self.assertFalse(message_names_company("A DCF on all of it: what is it?", ticker, session), ticker)


if __name__ == "__main__":
    unittest.main()
