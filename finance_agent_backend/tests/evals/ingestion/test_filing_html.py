"""The original HTML of a stored filing: the saved copy, else downloaded once from the SEC archive."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evals.ingestion import filing_html as module
from evals.ingestion.sec_index import IndexedFiling
from evals.ingestion.stored import StoredFiling

STORED = StoredFiling("AMZN", 2024, "2024-12-31", "amzn-20241231.htm")
SEC = IndexedFiling("10-K", "0001018724-25-000004", "amzn-20241231.htm", "2024-12-31", "2025-02-07")


class FilingHtmlTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        patcher = patch.object(module, "FILINGS_DIR", self.dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    @patch.object(module, "download")
    def test_a_saved_filing_is_read_without_downloading(self, download):
        saved = self.dir / "AMZN" / "amzn-20241231.htm"
        saved.parent.mkdir(parents=True)
        saved.write_text("<html></html>")

        self.assertEqual(module.filing_html(STORED, SEC, 1018724, user_agent=None), saved)
        download.assert_not_called()

    @patch.object(module, "download", return_value=Path("downloaded.htm"))
    def test_a_missing_filing_is_downloaded_by_its_accession(self, download):
        path = module.filing_html(STORED, SEC, 1018724, "Name name@example.com")

        self.assertEqual(path, Path("downloaded.htm"))
        filing = download.call_args.args[0]
        self.assertEqual((filing.ticker, filing.cik, filing.accession, filing.document),
                         ("AMZN", 1018724, "0001018724-25-000004", "amzn-20241231.htm"))

    @patch.object(module, "download")
    def test_a_filing_neither_saved_nor_in_the_sec_index_has_no_html(self, download):
        self.assertIsNone(module.filing_html(STORED, None, 1018724, "Name name@example.com"))
        download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
