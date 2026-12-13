"""The ingestion scorecard on the holdout: aggregate scores only, unless its details are asked for (the holdout is then
no longer clean)."""

import io
import sys
import unittest
from contextlib import redirect_stdout
from datetime import date
from unittest.mock import MagicMock, patch

from evals.holdout_view import HOLDOUT_HIDDEN, holdout_ticker_error
from evals.ingest_eval_set import HOLDOUT
from evals.ingestion import scorecard
from evals.ingestion.baseline import Wrong
from evals.ingestion.check import CheckResult
from evals.ingestion.stored import StoredFiling

HOLDOUT_COMPANY = next(iter(HOLDOUT))


def _run() -> scorecard.FilingRun:
    filing = StoredFiling(HOLDOUT_COMPANY, 2026, "2026-06-30", f"{HOLDOUT_COMPANY.lower()}-20260630.htm")
    checks = [
        CheckResult("period_end", True, "2026-06-30 as filed"),
        CheckResult("item_8", False, "only 61% of the item's words stored under Item 8"),
    ]
    wrong = [Wrong(HOLDOUT_COMPANY, 2026, 3, "Total revenues", "SIGN", "chunk 40", (1234.0,))]
    return scorecard.FilingRun(filing, checks, wrong, "0000000000-26-000001", filing.source_filename)


def _report(hidden: bool) -> str:
    out = io.StringIO()
    with redirect_stdout(out):
        scorecard.print_report([_run()], hidden)
    return out.getvalue()


class HiddenReportTests(unittest.TestCase):
    def test_a_hidden_report_shows_only_the_aggregate_scores(self):
        report = _report(hidden=True)

        self.assertIn("Layer 0 ingestion score", report)
        self.assertIn("By check:", report)
        self.assertIn("item_8", report)  # a check's pass rate names the check, never the filing
        self.assertIn(HOLDOUT_HIDDEN, report)
        self.assertNotIn(f"{HOLDOUT_COMPANY} 2026", report)
        self.assertNotIn("61%", report)
        self.assertNotIn("Total revenues", report)

    def test_a_visible_report_prints_every_detail_as_before(self):
        report = _report(hidden=False)

        self.assertIn(f"{HOLDOUT_COMPANY} 2026", report)
        self.assertIn("only 61% of the item's words stored under Item 8", report)
        self.assertIn("Total revenues", report)
        self.assertNotIn(HOLDOUT_HIDDEN, report)


class HoldoutTickerTests(unittest.TestCase):
    def test_a_holdout_company_is_refused_without_the_show_flag(self):
        self.assertIsNotNone(holdout_ticker_error(HOLDOUT_COMPANY, False))
        self.assertIsNone(holdout_ticker_error(HOLDOUT_COMPANY, True))

    def test_the_scorecard_refuses_a_holdout_ticker_without_the_show_flag(self):
        with patch.object(sys, "argv", ["scorecard", "--ticker", HOLDOUT_COMPANY]):
            with redirect_stdout(io.StringIO()), patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit):
                    scorecard.main()


class HiddenRunTests(unittest.TestCase):
    def _main(self, argv):
        run = _run()
        diff = MagicMock()
        out = io.StringIO()
        with patch.object(sys, "argv", ["scorecard", *argv]), \
                patch.object(scorecard, "stored_10ks", return_value=[run.filing]), \
                patch.object(scorecard, "company_cik", return_value=1), \
                patch.object(scorecard, "annual_report_index", return_value=([], date(2026, 12, 13))), \
                patch.object(scorecard, "_check", return_value=run), \
                patch.object(scorecard.baseline, "load", return_value=MagicMock()), \
                patch.object(scorecard, "_print_diff", diff), \
                redirect_stdout(out):
            scorecard.main()
        return out.getvalue(), diff

    def test_a_holdout_run_is_never_compared_with_the_baseline(self):
        report, diff = self._main(["--holdout"])

        diff.assert_not_called()
        self.assertIn(HOLDOUT_HIDDEN, report)

    def test_showing_holdout_details_warns_that_the_holdout_is_no_longer_clean(self):
        report, _ = self._main(["--holdout", "--show-holdout-details"])

        self.assertIn("no longer clean", report)
        self.assertIn(f"{HOLDOUT_COMPANY} 2026", report)


if __name__ == "__main__":
    unittest.main()
