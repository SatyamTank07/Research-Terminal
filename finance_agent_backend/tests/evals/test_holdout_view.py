"""What a holdout run may print (evals/holdout_view.py): no per-filing log line, and a notice when holdout companies are missing."""

import logging
import unittest

from evals.holdout_view import missing_holdout_notice, quiet_logs
from evals.ingest_eval_set import HOLDOUT


class QuietLogsTests(unittest.TestCase):
    def test_a_hidden_run_silences_the_app_warnings_that_name_a_filing(self):
        logger = logging.getLogger("finance_agent.audit.extract")
        with quiet_logs(True):
            self.assertFalse(logger.isEnabledFor(logging.WARNING))
        self.assertTrue(logger.isEnabledFor(logging.WARNING))

    def test_a_visible_run_keeps_every_warning(self):
        with quiet_logs(False):
            self.assertTrue(logging.getLogger("finance_agent.audit.extract").isEnabledFor(logging.WARNING))


class MissingHoldoutNoticeTests(unittest.TestCase):
    def test_holdout_companies_without_a_gradable_10k_are_counted_never_named(self):
        graded = set(list(HOLDOUT)[2:])

        notice = missing_holdout_notice("holdout", graded)

        self.assertIn(f"2 of {len(HOLDOUT)} holdout companies", notice)
        for ticker in list(HOLDOUT)[:2]:
            self.assertNotIn(ticker, notice)

    def test_no_notice_when_every_holdout_company_is_graded_or_the_run_is_not_the_holdout(self):
        self.assertIsNone(missing_holdout_notice("holdout", set(HOLDOUT)))
        self.assertIsNone(missing_holdout_notice("eval", set()))
        self.assertIsNone(missing_holdout_notice("dev", set()))


if __name__ == "__main__":
    unittest.main()
