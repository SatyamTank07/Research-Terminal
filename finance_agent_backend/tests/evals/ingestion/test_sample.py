"""The fixed sample of 15 filings each ingestion fix re-ingests and scores before the full run."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evals import ingest_eval_set
from evals.ingest_eval_set import DEV_SET, EVAL_SET, HOLDOUT
from evals.ingestion import sample as module
from evals.ingestion.sample import SAMPLE, in_sample, in_scope, run_scope
from evals.ingestion.stored import StoredFiling


def stored(ticker: str, fiscal_year: int) -> StoredFiling:
    return StoredFiling(ticker, fiscal_year, f"{fiscal_year}-12-31", f"{ticker.lower()}-{fiscal_year}1231.htm")


class SampleTests(unittest.TestCase):
    def test_the_sample_is_one_filing_of_every_eval_company(self):
        self.assertEqual(len(SAMPLE), 15)
        self.assertEqual(sorted(ticker for ticker, _ in SAMPLE), sorted(EVAL_SET))

    def test_only_the_sample_filings_are_kept(self):
        filings = [stored("WMT", 2024), stored("WMT", 2025), stored("MSFT", 2024), stored("XYZ", 2025)]

        self.assertEqual([f.label for f in in_sample(filings)], ["WMT 2025", "MSFT 2024"])


class ReingestSampleTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        for name, value in (("FILINGS_DIR", self.dir), ("FILING_PAUSE_SECONDS", 0)):
            patcher = patch.object(ingest_eval_set, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def save(self, filing: StoredFiling) -> Path:
        path = self.dir / filing.ticker / filing.source_filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("<html></html>")
        return path

    def test_each_sample_filing_is_ingested_again_from_its_saved_html_in_sample_order(self):
        wmt, msft = stored("WMT", 2025), stored("MSFT", 2024)
        paths = [self.save(msft), self.save(wmt)]
        with patch.object(ingest_eval_set, "stored_10ks", return_value=[stored("WMT", 2024), wmt, msft]), \
             patch.object(ingest_eval_set, "ingest", return_value={"fiscal_year": 2025, "total_chunks": 9}) as ingest:
            ingested, failed = ingest_eval_set.reingest_sample(dry_run=False)

        self.assertEqual([call.args[0] for call in ingest.call_args_list], paths)
        self.assertEqual(len(ingested), 2)
        self.assertTrue(all("not stored" in line for line in failed))

    def test_a_sample_filing_without_saved_html_is_reported_not_downloaded(self):
        with patch.object(ingest_eval_set, "stored_10ks", return_value=[stored("WMT", 2025)]), \
             patch.object(ingest_eval_set, "ingest") as ingest, \
             patch.object(ingest_eval_set, "download") as download:
            ingested, failed = ingest_eval_set.reingest_sample(dry_run=False)

        ingest.assert_not_called()
        download.assert_not_called()
        self.assertEqual(ingested, [])
        self.assertEqual([line for line in failed if "WMT" in line], [f"WMT 2025 (wmt-20251231.htm): no saved HTML at {self.dir / 'WMT' / 'wmt-20251231.htm'}"])

    def test_a_sample_filing_not_stored_is_reported(self):
        with patch.object(ingest_eval_set, "stored_10ks", return_value=[]):
            _, failed = ingest_eval_set.reingest_sample(dry_run=True)

        self.assertEqual(len(failed), len(SAMPLE))
        self.assertIn("not stored", failed[0])

    def test_a_dry_run_changes_nothing(self):
        wmt = stored("WMT", 2025)
        self.save(wmt)
        with patch.object(ingest_eval_set, "stored_10ks", return_value=[wmt]), \
             patch.object(ingest_eval_set, "ingest") as ingest:
            ingested, _ = ingest_eval_set.reingest_sample(dry_run=True)

        ingest.assert_not_called()
        self.assertEqual(ingested, [])


class ReingestAllTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        for name, value in (("FILINGS_DIR", self.dir), ("FILING_PAUSE_SECONDS", 0)):
            patcher = patch.object(ingest_eval_set, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_every_stored_eval_filing_is_ingested_again_and_other_companies_are_left_alone(self):
        filings = [stored("WMT", 2024), stored("WMT", 2025), stored("XYZ", 2025)]
        for filing in filings:
            path = self.dir / filing.ticker / filing.source_filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("<html></html>")
        with patch.object(ingest_eval_set, "stored_10ks", return_value=filings),              patch.object(ingest_eval_set, "ingest", return_value={"fiscal_year": 2025, "total_chunks": 9}) as ingest:
            ingested, failed = ingest_eval_set.reingest_all(dry_run=False)

        self.assertEqual([call.args[0].name for call in ingest.call_args_list], ["wmt-20241231.htm", "wmt-20251231.htm"])
        self.assertEqual((len(ingested), failed), (2, []))


class ReingestSomeTests(unittest.TestCase):
    def test_only_the_named_companies_are_ingested_again(self):
        filings = [stored("WMT", 2025), stored("PFE", 2025), stored("PG", 2025)]
        with patch.object(ingest_eval_set, "stored_10ks", return_value=filings), \
             patch.object(ingest_eval_set, "_reingest", return_value=([], [])) as reingest:
            ingest_eval_set.reingest_all(dry_run=True, tickers=["pfe", "PG"])

        self.assertEqual(reingest.call_args.args[0], [("PFE", 2025), ("PG", 2025)])


class HoldoutScopeTests(unittest.TestCase):
    def test_the_eval_set_dev_set_and_holdout_never_overlap(self):
        self.assertEqual(set(HOLDOUT) & set(EVAL_SET), set())
        self.assertEqual(set(DEV_SET) & set(EVAL_SET), set())
        self.assertEqual(set(HOLDOUT) & set(DEV_SET), set())
        self.assertEqual((len(DEV_SET), len(HOLDOUT)), (12, 12))

    def test_scorecards_score_the_eval_set_by_default_and_the_dev_set_or_holdout_on_request(self):
        holdout_company = next(iter(HOLDOUT))
        filings = [stored("WMT", 2025), stored("GE", 2025), stored(holdout_company, 2025), stored("XYZ", 2025)]

        self.assertEqual([f.ticker for f in in_scope(filings)], ["WMT"])
        self.assertEqual([f.ticker for f in in_scope(filings, "dev")], ["GE"])
        self.assertEqual([f.ticker for f in in_scope(filings, "holdout")], [holdout_company])

    def test_the_scope_flags_name_one_set(self):
        self.assertEqual(run_scope(dev=False, holdout=False), "eval")
        self.assertEqual(run_scope(dev=True, holdout=False), "dev")
        self.assertEqual(run_scope(dev=False, holdout=True), "holdout")
        with self.assertRaises(SystemExit):
            run_scope(dev=True, holdout=True)

    def test_a_dev_or_holdout_run_cannot_be_saved_as_either_baseline(self):
        from evals.extraction import scorecard as extraction
        from evals.ingestion import scorecard as ingestion

        for module in (ingestion, extraction):
            for flag in ("--dev", "--holdout"):
                with self.subTest(module=module.__name__, flag=flag):
                    with patch.object(sys, "argv", ["scorecard", flag, "--save-baseline"]):
                        with self.assertRaises(SystemExit) as stop:
                            module.main()
                    self.assertIn("full run", str(stop.exception))


class ScorecardSampleTests(unittest.TestCase):
    def test_a_sample_run_cannot_be_saved_as_the_baseline(self):
        from evals.ingestion import scorecard

        with patch.object(sys, "argv", ["scorecard", "--sample", "--save-baseline"]), \
             patch.object(scorecard, "stored_10ks") as stored_10ks:
            with self.assertRaises(SystemExit) as stop:
                scorecard.main()

        self.assertIn("full run", str(stop.exception))
        stored_10ks.assert_not_called()


if __name__ == "__main__":
    unittest.main()
