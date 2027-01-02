"""The SEC answer keys are looked up by the CIK a filing declares, not by its ticker (a ticker can move to a new parent)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evals import filing_cik as module
from evals.ingestion.stored import StoredFiling

DECLARED = ('<html><body><ix:header><ix:hidden>'
            '<ix:nonNumeric name="dei:EntityCentralIndexKey" contextRef="c-1">0000034088</ix:nonNumeric>'
            '</ix:hidden></ix:header><div>Annual report</div></body></html>')


class FilingCikTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        patcher = patch.object(module, "FILINGS_DIR", self.dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def save(self, ticker: str, name: str, html: str) -> Path:
        path = self.dir / ticker / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html)
        return path

    def test_the_cik_a_filing_declares(self):
        self.assertEqual(module.declared_cik(self.save("XOM", "xom-20251231.htm", DECLARED)), 34088)
        self.assertIsNone(module.declared_cik(self.save("ZZZ", "zzz.htm", "<html><body>No tags</body></html>")))

    def test_the_newest_stored_filing_declares_the_company_cik_even_when_the_ticker_moved(self):
        self.save("XOM", "xom-20251231.htm", DECLARED)
        stored = [StoredFiling("XOM", 2024, "2024-12-31", "xom-20241231.htm"), StoredFiling("XOM", 2025, "2025-12-31", "xom-20251231.htm")]
        with patch.object(module, "stored_10ks", return_value=stored), patch.object(module, "cik", return_value=2115436) as by_ticker:
            self.assertEqual(module.company_cik("XOM", None, False), 34088)
        by_ticker.assert_not_called()

    def test_without_a_declaring_filing_the_ticker_is_looked_up(self):
        with patch.object(module, "stored_10ks", return_value=[]), patch.object(module, "cik", return_value=320193) as by_ticker:
            self.assertEqual(module.company_cik("AAPL", "Name name@example.com", False), 320193)
        by_ticker.assert_called_once_with("AAPL", "Name name@example.com", False)


class AnswerKeyLookupTests(unittest.TestCase):
    def test_the_filing_index_and_company_facts_are_read_under_the_given_cik(self):
        from evals.extraction import sec_xbrl
        from evals.ingestion import sec_index
        from datetime import date

        fetched = []

        def fake_get(url, name, user_agent, refresh):
            fetched.append(url)
            return ({"filings": {"recent": {"form": [], "accessionNumber": [], "primaryDocument": [], "reportDate": [], "filingDate": []}}}
                    if "submissions" in url else {"facts": {"us-gaap": {}}}), date(2026, 12, 6)

        with patch.object(sec_index, "sec_get", side_effect=fake_get), patch.object(sec_xbrl, "sec_get", side_effect=fake_get), \
             patch.object(sec_index, "cik") as index_by_ticker, patch.object(sec_xbrl, "cik") as facts_by_ticker:
            sec_index.annual_report_index("XOM", None, company_cik=34088)
            sec_xbrl.us_gaap_facts("XOM", None, company_cik=34088)

        index_by_ticker.assert_not_called()
        facts_by_ticker.assert_not_called()
        self.assertTrue(all("0000034088" in url for url in fetched), fetched)


if __name__ == "__main__":
    unittest.main()
