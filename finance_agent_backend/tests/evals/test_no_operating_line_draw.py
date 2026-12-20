"""The no-operating-line draw: which companyfacts count as printing no operating income, and a seeded, ordered draw."""

import unittest

from evals.holdout_draw import Listed
from evals.no_operating_line_draw import draw, prints_no_operating_line


def facts(operating_years, latest=2025):
    entry = lambda fy: {"form": "10-K", "fy": fy}
    return {"NetIncomeLoss": {"units": {"USD": [entry(latest - 1), entry(latest)]}},
            "OperatingIncomeLoss": {"units": {"USD": [entry(fy) for fy in operating_years]}}}


class PrintsNoOperatingLineTests(unittest.TestCase):
    def test_only_the_latest_10k_year_counts(self):
        self.assertTrue(prints_no_operating_line(facts([2023, 2024])))
        self.assertFalse(prints_no_operating_line(facts([2025])))

    def test_a_company_without_10k_facts_is_not_picked(self):
        self.assertFalse(prints_no_operating_line({}))


class DrawTests(unittest.TestCase):
    def test_the_same_seed_gives_the_same_picks_and_only_qualifying_ones(self):
        companies = [Listed(t, t, "Industrials", i) for i, t in enumerate("ABCDEFGH")]
        qualifies = lambda ticker: ticker in "BDFH"
        first = draw(companies, 7, 2, qualifies)
        self.assertEqual(first, draw(companies, 7, 2, qualifies))
        self.assertEqual(len(first), 2)
        self.assertTrue(all(c.ticker in "BDFH" for c in first))


if __name__ == "__main__":
    unittest.main()
