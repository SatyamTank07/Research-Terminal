"""The reviewed list of accepted definition differences (evals/extraction/accepted.py)."""

import unittest
from unittest.mock import patch

from evals.extraction import accepted
from evals.extraction.accepted import ACCEPTED, Accepted, accepted_difference
from evals.extraction.baseline import load
from evals.extraction.compare import Band
from evals.ingest_eval_set import HOLDOUT

# What the SEC files under each accepted entry's alternative tag in the original 10-K (millions), read from the
# 2026-12-07 answer-key files; the baseline holds our value and the key, not these.
ALTERNATIVES = {
    ("WMT", 2024, "revenue"): 648_125.0,
    ("WMT", 2025, "revenue"): 680_985.0,
    ("WMT", 2026, "revenue"): 713_163.0,
    ("PFE", 2023, "revenue"): 58_496.0,
    ("AMD", 2023, "pretax_income"): 492.0,
    ("AMD", 2024, "pretax_income"): 1_989.0,
    ("AMD", 2025, "pretax_income"): 4_140.0,
    ("AMD", 2025, "operating_cash_flow"): 6_493.0,
    ("HON", 2025, "operating_cash_flow"): 6_075.0,
}


class AcceptedDifferenceTests(unittest.TestCase):
    def test_an_entry_for_every_year_or_for_one_year(self):
        every_year, one_year = Accepted("every year", tags=("Revenues",)), Accepted("one year", gap_pct=-3.0)
        entries = {("WMT", None, "revenue"): every_year, ("PFE", 2023, "revenue"): one_year}
        with patch.dict(accepted.ACCEPTED, entries, clear=True):
            self.assertIs(accepted_difference("WMT", 2026, "revenue"), every_year)
            self.assertIs(accepted_difference("PFE", 2023, "revenue"), one_year)
            self.assertIsNone(accepted_difference("PFE", 2024, "revenue"))
            self.assertIsNone(accepted_difference("WMT", 2026, "total_debt"))

    def test_an_entry_names_an_alternative_tag_or_a_gap_never_both_or_neither(self):
        with self.assertRaises(ValueError):
            Accepted("reason")
        with self.assertRaises(ValueError):
            Accepted("reason", tags=("Revenues",), gap_pct=-3.0)

    def test_a_tag_entry_holds_only_when_our_value_matches_the_alternative(self):
        entry = Accepted("reason", tags=("Revenues",))

        self.assertTrue(entry.holds(ours=648_125.0, diff_pct=0.85, alternative=648_125.0))
        self.assertTrue(entry.holds(ours=648_125.0 * 1.004, diff_pct=1.2, alternative=648_125.0))  # inside the PASS band
        self.assertFalse(entry.holds(ours=500_000.0, diff_pct=-22.0, alternative=648_125.0))  # reads cost of sales
        self.assertFalse(entry.holds(ours=648_125.0, diff_pct=0.85, alternative=None))  # the filing has no such tag
        self.assertFalse(entry.holds(ours=None, diff_pct=None, alternative=648_125.0))

    def test_a_gap_entry_holds_only_within_its_tolerance(self):
        entry = Accepted("reason", gap_pct=-16.0, tolerance_pp=0.5)

        self.assertTrue(entry.holds(ours=20_836.0, diff_pct=-16.0008, alternative=None))
        self.assertTrue(entry.holds(ours=1.0, diff_pct=-15.6, alternative=None))
        self.assertFalse(entry.holds(ours=1.0, diff_pct=-15.4, alternative=None))
        self.assertFalse(entry.holds(ours=1.0, diff_pct=-30.0, alternative=None))
        self.assertFalse(entry.holds(ours=1.0, diff_pct=None, alternative=None))  # wrong sign or scale: no % gap

    def test_every_entry_has_a_reason_and_no_holdout_company_is_listed(self):
        for (ticker, _, _), entry in ACCEPTED.items():
            with self.subTest(ticker=ticker):
                self.assertTrue(entry.reason.strip())
                self.assertNotIn(ticker, HOLDOUT)

    def test_the_saved_baselines_accepted_cases_still_qualify(self):
        saved = load()
        if saved is None:
            self.skipTest("no saved baseline")
        cases = [case for case in saved.cases if case.band is Band.ACCEPTED]
        self.assertEqual(len(cases), 12)
        for case in cases:
            with self.subTest(case=case.label()):
                entry = accepted_difference(case.ticker, case.fiscal_year, case.field)
                self.assertIsNotNone(entry)
                self.assertTrue(entry.holds(case.ours, case.diff_pct, ALTERNATIVES.get(case.key)))


if __name__ == "__main__":
    unittest.main()
