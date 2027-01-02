"""The SEC filing index lists every 10-K and 10-K/A, older pages included, and is cached on disk."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from evals.extraction import sec_xbrl
from evals.ingestion import sec_index

TICKERS = {"0": {"cik_str": 1018724, "ticker": "AMZN", "title": "AMAZON COM INC"}}
RECENT = {
    "form": ["4", "10-K", "10-Q"],
    "accessionNumber": ["a-4", "a-10k-2025", "a-10q"],
    "primaryDocument": ["form4.xml", "amzn-20251231.htm", "amzn-20250930.htm"],
    "reportDate": ["2026-02-10", "2025-12-31", "2025-09-30"],
    "filingDate": ["2026-02-12", "2026-02-06", "2025-10-31"],
}
OLDER = {
    "form": ["10-K/A", "10-K", "8-K"],
    "accessionNumber": ["a-10ka-2021", "a-10k-2021", "a-8k"],
    "primaryDocument": ["amzn-20211231a.htm", "amzn-20211231.htm", "ex99.htm"],
    "reportDate": ["2021-12-31", "2021-12-31", "2022-01-05"],
    "filingDate": ["2022-04-01", "2022-02-04", "2022-01-05"],
}
SUBMISSIONS = {"filings": {"recent": RECENT, "files": [{"name": "CIK0001018724-submissions-001.json"}]}}


def _sec(url, headers, timeout):
    response = MagicMock()
    if url == sec_xbrl.TICKERS_URL:
        payload = TICKERS
    elif url.endswith("-submissions-001.json"):
        payload = OLDER
    else:
        payload = SUBMISSIONS
    response.content = json.dumps(payload).encode("utf-8")
    return response


class AnnualReportIndexTests(unittest.TestCase):
    def setUp(self):
        self.cache_dir = Path(tempfile.mkdtemp())
        patcher = patch.object(sec_xbrl, "CACHE_DIR", self.cache_dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    @patch("evals.extraction.sec_xbrl.requests.get", side_effect=_sec)
    def test_lists_only_annual_reports_from_every_page(self, get):
        filings, _ = sec_index.annual_report_index("AMZN", "Name name@example.com")

        self.assertEqual(
            [(f.form, f.document, f.period_end, f.filed) for f in filings],
            [
                ("10-K", "amzn-20251231.htm", "2025-12-31", "2026-02-06"),
                ("10-K/A", "amzn-20211231a.htm", "2021-12-31", "2022-04-01"),
                ("10-K", "amzn-20211231.htm", "2021-12-31", "2022-02-04"),
            ],
        )

    @patch("evals.extraction.sec_xbrl.requests.get", side_effect=_sec)
    def test_a_later_run_reads_the_cache_without_calling_the_sec(self, get):
        sec_index.annual_report_index("AMZN", "Name name@example.com")
        get.reset_mock()

        filings, _ = sec_index.annual_report_index("AMZN", user_agent=None)

        self.assertEqual(len(filings), 3)
        get.assert_not_called()
        self.assertEqual(
            sorted(p.name for p in self.cache_dir.iterdir()),
            ["CIK0001018724-submissions-001.json", "CIK0001018724-submissions.json", "company_tickers.json"],
        )


if __name__ == "__main__":
    unittest.main()
