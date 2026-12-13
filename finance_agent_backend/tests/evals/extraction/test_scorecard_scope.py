"""The holdout scope of the extraction scorecard (evals/extraction/scorecard.py): what a holdout run hides, and which
--ticker runs are refused."""

import unittest

from evals.extraction.scorecard import holdout_ticker_error, holdout_warning, hides_details
from evals.ingest_eval_set import HOLDOUT

HOLDOUT_COMPANY = next(iter(HOLDOUT))
DEV_COMPANY = "GE"  # evals/ingest_eval_set.py DEV_SET
EVAL_COMPANY = "AAPL"  # evals/ingest_eval_set.py EVAL_SET


class HidesDetailsTests(unittest.TestCase):
    def test_a_holdout_run_hides_its_details(self):
        self.assertTrue(hides_details("holdout", None, False))

    def test_a_holdout_run_with_the_show_flag_prints_its_details(self):
        self.assertFalse(hides_details("holdout", None, True))

    def test_a_ticker_naming_a_holdout_company_hides_its_details_unless_shown(self):
        self.assertTrue(hides_details("eval", HOLDOUT_COMPANY, False))
        self.assertTrue(hides_details("eval", HOLDOUT_COMPANY.lower(), False))
        self.assertFalse(hides_details("eval", HOLDOUT_COMPANY, True))

    def test_a_holdout_run_hides_details_even_for_a_ticker_outside_the_holdout(self):
        self.assertTrue(hides_details("holdout", EVAL_COMPANY, False))

    def test_eval_and_dev_runs_never_hide_details(self):
        self.assertFalse(hides_details("eval", None, False))
        self.assertFalse(hides_details("eval", EVAL_COMPANY, False))
        self.assertFalse(hides_details("dev", None, False))
        self.assertFalse(hides_details("dev", DEV_COMPANY, False))


class HoldoutTickerErrorTests(unittest.TestCase):
    def test_a_holdout_company_is_refused_without_the_show_flag(self):
        error = holdout_ticker_error(HOLDOUT_COMPANY, False)

        self.assertIn(HOLDOUT_COMPANY, error)
        self.assertIn("--show-holdout-details", error)

    def test_the_ticker_is_matched_in_any_case(self):
        self.assertIsNotNone(holdout_ticker_error(HOLDOUT_COMPANY.lower(), False))

    def test_a_holdout_company_may_run_with_the_show_flag(self):
        self.assertIsNone(holdout_ticker_error(HOLDOUT_COMPANY, True))

    def test_other_companies_and_no_ticker_are_never_refused(self):
        self.assertIsNone(holdout_ticker_error(EVAL_COMPANY, False))
        self.assertIsNone(holdout_ticker_error(DEV_COMPANY, False))
        self.assertIsNone(holdout_ticker_error(None, False))


class HoldoutWarningTests(unittest.TestCase):
    def test_showing_holdout_details_warns_that_the_holdout_is_no_longer_clean(self):
        self.assertIn("no longer clean", holdout_warning("holdout", None, True))
        self.assertIn("no longer clean", holdout_warning("eval", HOLDOUT_COMPANY, True))

    def test_no_warning_without_the_show_flag(self):
        self.assertIsNone(holdout_warning("holdout", None, False))
        self.assertIsNone(holdout_warning("eval", HOLDOUT_COMPANY, False))

    def test_no_warning_for_runs_that_do_not_touch_the_holdout(self):
        self.assertIsNone(holdout_warning("eval", EVAL_COMPANY, True))
        self.assertIsNone(holdout_warning("dev", None, True))


if __name__ == "__main__":
    unittest.main()
