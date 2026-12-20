"""The eval, dev and holdout sets: separate, the right size, and the old holdout kept as a dev set."""

import unittest

from evals.holdout_draw import CAPTIVE_FINANCE
from evals.ingest_eval_set import DEV_SET, EVAL_SET, HOLDOUT, NO_OPERATING_LINE_CHECK
from evals.ingestion.sample import scope_tickers

OLD_HOLDOUT = {"COST", "NKE", "CSCO", "VZ", "UNP", "MCD"}


class CompanySetTests(unittest.TestCase):
    def test_the_three_sets_share_no_company(self):
        self.assertFalse(set(EVAL_SET) & set(DEV_SET))
        self.assertFalse(set(EVAL_SET) & set(HOLDOUT))
        self.assertFalse(set(DEV_SET) & set(HOLDOUT))

    def test_the_no_operating_line_check_shares_no_company_with_the_other_sets(self):
        self.assertFalse(set(NO_OPERATING_LINE_CHECK) & (set(EVAL_SET) | set(DEV_SET) | set(HOLDOUT)))

    def test_the_holdout_has_twelve_companies(self):
        self.assertEqual(len(HOLDOUT), 12)

    def test_the_old_holdout_is_now_part_of_the_dev_set(self):
        self.assertLessEqual(OLD_HOLDOUT, set(DEV_SET))

    def test_no_captive_finance_filer_is_in_the_holdout(self):
        self.assertFalse(set(CAPTIVE_FINANCE) & set(HOLDOUT))

    def test_a_holdout_run_covers_exactly_the_holdout(self):
        self.assertEqual(scope_tickers("holdout"), set(HOLDOUT))


if __name__ == "__main__":
    unittest.main()
