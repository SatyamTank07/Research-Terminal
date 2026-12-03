"""Step 15: each stored 10-K is the SEC filing it claims to be, with the right period end and fiscal year."""

import unittest

from evals.ingestion.filing_dates import check_filing_dates, expected_fiscal_year
from evals.ingestion.sec_index import IndexedFiling
from evals.ingestion.stored import StoredFiling

INDEX = [
    IndexedFiling("10-K", "0000320193-25-000079", "aapl-20250927.htm", "2025-09-27", "2025-10-31"),
    IndexedFiling("10-K", "0001045810-26-000021", "nvda-20260125.htm", "2026-01-25", "2026-02-25"),
    IndexedFiling("10-K/A", "0001108524-26-000033", "crm-20260131a.htm", "2026-01-31", "2026-04-01"),
    IndexedFiling("10-K", "0001108524-26-000010", "crm-20260131.htm", "2026-01-31", "2026-03-05"),
]


def _bands(stored):
    _, checks = check_filing_dates(stored, INDEX)
    return {r.check: r.passed for r in checks}


class ExpectedFiscalYearTests(unittest.TestCase):
    def test_the_year_the_period_ends_in(self):
        self.assertEqual(expected_fiscal_year("2025-12-31"), 2025)
        self.assertEqual(expected_fiscal_year("2025-09-27"), 2025)  # Apple, late September
        self.assertEqual(expected_fiscal_year("2023-12-01"), 2023)  # Adobe, 52/53 weeks ending late Nov / early Dec

    def test_a_year_ending_in_late_january_is_that_years(self):
        self.assertEqual(expected_fiscal_year("2026-01-25"), 2026)  # NVIDIA calls it fiscal 2026
        self.assertEqual(expected_fiscal_year("2026-01-31"), 2026)  # Walmart

    def test_a_year_ending_in_the_first_days_of_january_is_the_previous_years(self):
        self.assertEqual(expected_fiscal_year("2022-01-01"), 2021)
        self.assertEqual(expected_fiscal_year("2022-01-07"), 2021)
        self.assertEqual(expected_fiscal_year("2022-01-08"), 2022)


class CheckFilingDatesTests(unittest.TestCase):
    def test_a_correctly_stored_filing_passes_every_check(self):
        sec, checks = check_filing_dates(StoredFiling("AAPL", 2025, "2025-09-27", "aapl-20250927.htm"), INDEX)

        self.assertEqual(sec.accession, "0000320193-25-000079")
        self.assertEqual([(r.check, r.passed) for r in checks], [("sec_10k", True), ("period_end", True), ("fiscal_year", True)])

    def test_the_file_name_match_ignores_case(self):
        self.assertTrue(all(_bands(StoredFiling("AAPL", 2025, "2025-09-27", "AAPL-20250927.HTM")).values()))

    def test_a_mis_tagged_fiscal_year_fails_only_the_year_check(self):
        # The filer tagged fiscal 2025 on the 10-K for the year ending 2026-01-31; ingestion stored FY2025.
        bands = _bands(StoredFiling("CRM", 2025, "2026-01-31", "crm-20260131.htm"))

        self.assertEqual(bands, {"sec_10k": True, "period_end": True, "fiscal_year": False})

    def test_a_wrong_period_end_fails(self):
        _, checks = check_filing_dates(StoredFiling("NVDA", 2026, "2026-01-26", "nvda-20260125.htm"), INDEX)

        period_end = next(r for r in checks if r.check == "period_end")
        self.assertFalse(period_end.passed)
        self.assertEqual(period_end.detail, "stored 2026-01-26 vs SEC 2026-01-25")

    def test_an_amendment_is_not_an_original_10k(self):
        bands = _bands(StoredFiling("CRM", 2026, "2026-01-31", "crm-20260131a.htm"))

        self.assertFalse(bands["sec_10k"])
        self.assertTrue(bands["period_end"])

    def test_the_original_wins_when_an_amendment_reuses_the_file_name(self):
        index = [IndexedFiling("10-K/A", "a-1", "x-20251231.htm", "2025-12-31", "2026-04-01"),
                 IndexedFiling("10-K", "o-1", "x-20251231.htm", "2025-12-31", "2026-02-01")]

        sec, checks = check_filing_dates(StoredFiling("X", 2025, "2025-12-31", "x-20251231.htm"), index)

        self.assertEqual(sec.accession, "o-1")
        self.assertTrue(all(r.passed for r in checks))

    def test_a_file_missing_from_the_index_fails_the_filing_checks_but_still_checks_the_year(self):
        bands = _bands(StoredFiling("AAPL", 2024, "2024-09-28", "aapl-20240928.htm"))

        self.assertEqual(bands, {"sec_10k": False, "period_end": False, "fiscal_year": True})

    def test_no_period_end_anywhere_fails_the_year_check(self):
        bands = _bands(StoredFiling("AAPL", 2024, None, "unknown.htm"))

        self.assertFalse(bands["fiscal_year"])


if __name__ == "__main__":
    unittest.main()
