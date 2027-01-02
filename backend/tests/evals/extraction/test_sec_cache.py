"""The SEC answer key is downloaded once and read from disk after (evals/extraction/sec_xbrl.py)."""

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

from evals.extraction import sec_xbrl

TICKERS = {"0": {"cik_str": 1318605, "ticker": "TSLA", "title": "Tesla, Inc."}}
FACTS = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": []}}}}}


def _response(payload):
    response = MagicMock()
    response.content = json.dumps(payload).encode("utf-8")
    return response


def _sec(url, headers, timeout):
    return _response(TICKERS if url == sec_xbrl.TICKERS_URL else FACTS)


class SecCacheTests(unittest.TestCase):
    def setUp(self):
        self.cache_dir = Path(tempfile.mkdtemp())
        patcher = patch.object(sec_xbrl, "CACHE_DIR", self.cache_dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    @patch("evals.extraction.sec_xbrl.requests.get", side_effect=_sec)
    def test_the_first_run_downloads_and_saves_both_files(self, get):
        us_gaap, downloaded_on = sec_xbrl.us_gaap_facts("TSLA", "Name name@example.com")

        self.assertEqual(us_gaap, FACTS["facts"]["us-gaap"])
        self.assertEqual(downloaded_on, date.today())
        self.assertEqual(get.call_count, 2)
        self.assertEqual(sorted(p.name for p in self.cache_dir.iterdir()), ["CIK0001318605.json", "company_tickers.json"])
        self.assertEqual(get.call_args.kwargs["headers"], {"User-Agent": "Name name@example.com"})

    @patch("evals.extraction.sec_xbrl.requests.get", side_effect=_sec)
    def test_a_later_run_reads_the_cache_without_calling_the_sec(self, get):
        sec_xbrl.us_gaap_facts("TSLA", "Name name@example.com")
        get.reset_mock()

        us_gaap, _ = sec_xbrl.us_gaap_facts("TSLA", user_agent=None)

        self.assertEqual(us_gaap, FACTS["facts"]["us-gaap"])
        get.assert_not_called()

    @patch("evals.extraction.sec_xbrl.requests.get", side_effect=_sec)
    def test_refresh_downloads_again(self, get):
        sec_xbrl.us_gaap_facts("TSLA", "Name name@example.com")
        get.reset_mock()

        sec_xbrl.us_gaap_facts("TSLA", "Name name@example.com", refresh=True)

        self.assertEqual(get.call_count, 2)

    @patch("evals.extraction.sec_xbrl.requests.get")
    def test_a_download_without_a_user_agent_stops_before_calling_the_sec(self, get):
        with self.assertRaises(SystemExit):
            sec_xbrl.us_gaap_facts("TSLA", user_agent=None)

        get.assert_not_called()

    @patch("evals.extraction.sec_xbrl.requests.get")
    def test_a_failed_download_leaves_no_file_in_the_cache(self, get):
        get.return_value.raise_for_status.side_effect = RuntimeError("503 from the SEC")

        with self.assertRaises(RuntimeError):
            sec_xbrl.us_gaap_facts("TSLA", "Name name@example.com")

        self.assertFalse(any(self.cache_dir.iterdir()))
