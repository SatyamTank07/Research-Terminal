"""The reviewed list of accepted definition differences (evals/extraction/accepted.py)."""

import unittest
from unittest.mock import patch

from evals.extraction import accepted
from evals.extraction.accepted import ACCEPTED, accepted_reason
from evals.ingest_eval_set import HOLDOUT


class AcceptedDifferenceTests(unittest.TestCase):
    def test_an_entry_for_every_year_or_for_one_year(self):
        entries = {("WMT", None, "revenue"): "every year", ("PFE", 2023, "revenue"): "one year"}
        with patch.dict(accepted.ACCEPTED, entries, clear=True):
            self.assertEqual(accepted_reason("WMT", 2026, "revenue"), "every year")
            self.assertEqual(accepted_reason("PFE", 2023, "revenue"), "one year")
            self.assertIsNone(accepted_reason("PFE", 2024, "revenue"))
            self.assertIsNone(accepted_reason("WMT", 2026, "total_debt"))

    def test_every_entry_has_a_reason_and_no_holdout_company_is_listed(self):
        for (ticker, _, _), reason in ACCEPTED.items():
            with self.subTest(ticker=ticker):
                self.assertTrue(reason.strip())
                self.assertNotIn(ticker, HOLDOUT)


if __name__ == "__main__":
    unittest.main()
