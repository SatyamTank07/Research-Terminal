"""Layer 0 scores: the share of clean filings and one pass rate per check."""

import unittest

from evals.ingestion.check import CheckResult, clean_filings, failures, pass_rate_by_check, unverified

CLEAN = [CheckResult("sec_10k", True, ""), CheckResult("fiscal_year", True, "")]
NO_KEY = [CheckResult("sec_10k", True, ""), CheckResult("fiscal_year", None, "no answer key")]
ONLY_UNVERIFIED = [CheckResult("sec_10k", None, ""), CheckResult("fiscal_year", None, "")]
WRONG_YEAR = [CheckResult("sec_10k", True, ""), CheckResult("fiscal_year", False, "stored FY2025, period ending 2026-01-31 is FY2026")]


class ScoreTests(unittest.TestCase):
    def test_a_filing_is_clean_only_when_every_check_passes(self):
        rate = clean_filings([CLEAN, WRONG_YEAR])

        self.assertEqual((rate.passed, rate.checked), (1, 2))
        self.assertEqual(str(rate), "50.0% (1/2)")

    def test_pass_rate_per_check_in_first_seen_order(self):
        rates = pass_rate_by_check([CLEAN, WRONG_YEAR])

        self.assertEqual(list(rates), ["sec_10k", "fiscal_year"])
        self.assertEqual(str(rates["sec_10k"]), "100.0% (2/2)")
        self.assertEqual(str(rates["fiscal_year"]), "50.0% (1/2)")

    def test_no_filings_has_no_percentage(self):
        self.assertEqual(str(clean_filings([])), "- (0/0)")

    def test_unverified_is_neither_pass_nor_fail(self):
        result = NO_KEY[1]

        self.assertFalse(result.verified)
        self.assertEqual(result.shown, "UNVERIFIED")

    def test_a_filing_is_clean_on_its_verified_checks_and_left_out_with_none(self):
        rate = clean_filings([NO_KEY, WRONG_YEAR, ONLY_UNVERIFIED])

        self.assertEqual((rate.passed, rate.checked, rate.unverified), (1, 2, 1))
        self.assertEqual(str(rate), "50.0% (1/2), 1 unverified")

    def test_unverified_results_are_left_out_of_the_pass_rate(self):
        rates = pass_rate_by_check([NO_KEY, WRONG_YEAR])

        self.assertEqual(str(rates["fiscal_year"]), "0.0% (0/1), 1 unverified")

    def test_unverified_checks_are_listed_apart_from_failures(self):
        labelled = [("HON 2025", NO_KEY), ("CRM 2025", WRONG_YEAR)]

        self.assertEqual(unverified(labelled), ["HON 2025 fiscal_year: no answer key"])
        self.assertEqual(len(failures(labelled)), 1)

    def test_failures_name_the_filing_and_the_check(self):
        self.assertEqual(
            failures([("CRM 2025", WRONG_YEAR), ("AAPL 2025", CLEAN)]),
            ["CRM 2025 fiscal_year: stored FY2025, period ending 2026-01-31 is FY2026"],
        )


if __name__ == "__main__":
    unittest.main()
