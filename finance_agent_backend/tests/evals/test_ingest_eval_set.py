"""Eval-set ingestion retries only failures a retry can fix."""

import unittest
from unittest.mock import MagicMock, patch

from app.services.ingestion.pipeline import FilingConflictError
from app.services.ingestion.sec_parser import FilingMetadataError
from evals import ingest_eval_set


@patch.object(ingest_eval_set, "RETRY_WAITS_SECONDS", (0, 0))
@patch.object(ingest_eval_set.time, "sleep")
class RetryTests(unittest.TestCase):
    def test_a_passing_glitch_is_retried(self, _sleep):
        action = MagicMock(side_effect=[TimeoutError("gateway"), "done"])

        self.assertEqual(ingest_eval_set._with_retries("ingest x", action), "done")
        self.assertEqual(action.call_count, 2)

    def test_a_filing_that_cannot_be_stored_is_not_retried(self, _sleep):
        for error in (FilingMetadataError("no ticker"), FilingConflictError("FY2031 already stored from another file")):
            with self.subTest(error=type(error).__name__):
                action = MagicMock(side_effect=error)
                with self.assertRaises(type(error)):
                    ingest_eval_set._with_retries("ingest x", action)
                self.assertEqual(action.call_count, 1)


if __name__ == "__main__":
    unittest.main()
