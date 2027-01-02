"""The local app gets a company's 10-Ks from the SEC by itself. The SEC is played by `FakeSec`; nothing is downloaded."""

import json
import os
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import requests
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from app.agents.pipeline.contract import FiledCompany, FilingsUnavailable
from app.database import Base
from app.local import filings, sec
from app.local.database import start_database
from app.local.filings import LocalFilings
from app.models import Document, FilingLinkbaseArc
from app.services import chat_service
from app.services.ai_usage import AiAccount, KeyRefused, charged_to

EMAIL = "owner@example.com"
PERIODS = [(date.today() - timedelta(days=100 + 365 * back)).isoformat() for back in range(5)]  # newest first
COMPANIES = [(1, "TWOA", "Two Classes Inc."), (2, "ONE", "One Corp"), (1, "TWOB", "Two Classes Inc."),
             (3, "FRGN", "Foreign plc"), (4, "BUSY-B", "Busy Filer")]
CALCULATION = b"""<linkbase xmlns="http://www.xbrl.org/2003/linkbase" xmlns:xlink="http://www.w3.org/1999/xlink">
<calculationLink xlink:role="r"><loc xlink:label="a" xlink:href="x.xsd#us-gaap_Assets"/>
<loc xlink:label="b" xlink:href="x.xsd#us-gaap_Cash"/>
<calculationArc xlink:from="a" xlink:to="b" order="1" weight="1"/></calculationLink></linkbase>"""


def _page(rows):
    return {"form": [form for form, _ in rows], "reportDate": [period for _, period in rows],
            "accessionNumber": [f"{period}-{form}" for form, period in rows],
            "primaryDocument": [f"co-{period.replace('-', '')}.htm" for _, period in rows]}


class FakeSec:
    """Answers like the SEC's pages; `down` are parts of addresses that fail, with the status they fail with."""

    def __init__(self):
        self.asked, self.agents, self.down = [], set(), {}
        everything = [("10-K", period) for period in PERIODS]
        self.pages = {
            "CIK0000000001.json": {"filings": {"recent": _page([("10-K/A", PERIODS[0]), ("10-Q", PERIODS[0]), *everything])}},
            "CIK0000000002.json": {"filings": {"recent": _page(everything[:2])}},
            "CIK0000000003.json": {"filings": {"recent": _page([("20-F", PERIODS[0])])}},
            "CIK0000000004.json": {"filings": {"recent": _page(everything[:1]), "files": [{"name": "older.json"}]}},
            "older.json": _page(everything[1:]),
        }

    def get(self, url, headers, timeout):
        self.asked.append(url)
        self.agents.add(headers["User-Agent"])
        response = requests.Response()
        response.status_code = next((status for part, status in self.down.items() if part in url), 200)
        if response.status_code == 0:
            raise requests.ConnectionError("no internet")
        name = url.rsplit("/", 1)[-1]
        if url == sec.COMPANIES_URL:
            body = {str(i): {"cik_str": cik, "ticker": ticker, "title": name} for i, (cik, ticker, name) in enumerate(COMPANIES)}
        elif name == "index.json":
            body = {"directory": {"item": [{"name": "co_cal.xml"}, {"name": "co_pre.xml"}]}}
        else:
            body = self.pages.get(name)
        response._content = json.dumps(body).encode() if body else CALCULATION
        return response

    def downloads(self):
        return [url.rsplit("/", 1)[-1] for url in self.asked if url.endswith(".htm")]


class FakePipeline:
    """Stores the document that the file's name speaks of."""

    broken = ()

    def __init__(self, db):
        self.db = db

    def run(self, path, ticker):
        digits = Path(path).stem.split("-")[1]
        period = f"{digits[:4]}-{digits[4:6]}-{digits[6:]}"
        if period in self.broken:
            raise ValueError("it has no cover page")
        document = Document(ticker=ticker, company_name="A company", filing_type="10-K", fiscal_year=int(digits[:4]),
                            period_end_date=period, source_filename=Path(path).name)
        self.db.add(document)
        self.db.commit()
        return {"document_id": document.id}


class LocalFilingsTests(unittest.TestCase):
    """On a database of its own, like the local app's."""

    @classmethod
    def setUpClass(cls):
        pytest.importorskip("pixeltable_pgserver", reason="installed with requirements-local.txt only")
        home = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(home.cleanup)
        cls.engine = create_engine(start_database(Path(home.name) / "database"))
        cls.addClassCleanup(cls.engine.dispose)
        with cls.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(cls.engine)

    def setUp(self):
        self.session = sessionmaker(bind=self.engine)
        with self.session() as db:
            db.query(FilingLinkbaseArc).delete()
            db.query(Document).delete()
            db.commit()
        self.sec = FakeSec()
        self.pipeline = type("Pipeline", (FakePipeline,), {})
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for replaced in [patch.object(filings, "SessionLocal", self.session),
                         patch.object(filings, "SECIngestionPipeline", self.pipeline),
                         patch("requests.get", self.sec.get), patch.object(sec, "PAUSE_SECONDS", 0),
                         patch("app.services.ingestion.linkbases.PAUSE_SECONDS", 0),
                         patch.object(sec, "RETRY_WAITS_SECONDS", (0, 0))]:
            replaced.start()
            self.addCleanup(replaced.stop)
        self.told = []
        self.source = LocalFilings(self.folder, EMAIL)

    def ask(self, ticker):
        return self.source(ticker, self.told.append)

    def store(self, ticker, *periods):
        with self.session() as db:
            for period in periods:
                db.add(Document(ticker=ticker, company_name="A company", filing_type="10-K", fiscal_year=int(period[:4]),
                                period_end_date=period, source_filename=f"{ticker}{period}.htm"))
            db.commit()

    def stored(self, ticker):
        return filings._stored_periods(ticker)

    def test_the_latest_three_10ks_are_added_newest_first(self):
        self.assertEqual(self.ask("twoa"), FiledCompany("TWOA"))
        self.assertEqual(self.sec.downloads(), [f"co-{period.replace('-', '')}.htm" for period in PERIODS[:3]])
        self.assertEqual(self.stored("TWOA"), PERIODS[:3])
        self.assertEqual(self.told[0], f"Getting the 10-K of Two Classes Inc. for the year to {PERIODS[0]} from the SEC (1 of 3)...")
        self.assertEqual(len(self.told), 3)
        with self.session() as db:
            self.assertEqual({d.accession for d in db.query(Document)}, {f"{period}-10-K" for period in PERIODS[:3]})
            self.assertEqual(db.query(FilingLinkbaseArc).count(), 3)  # how each filing's lines add up

    def test_the_sec_is_told_whom_to_write_to_and_nobody_else_is(self):
        self.ask("ONE")
        self.assertEqual(self.sec.agents, {f"Research Terminal {EMAIL}"})
        self.assertTrue(all(url.startswith(("https://www.sec.gov/", "https://data.sec.gov/")) for url in self.sec.asked))

    def test_a_stored_company_is_not_asked_for_again(self):
        self.ask("ONE")
        self.sec.asked.clear()
        self.assertEqual(self.ask("ONE"), FiledCompany("ONE"))
        self.assertEqual(self.sec.asked, [])

    def test_another_share_class_uses_the_same_filings(self):
        self.assertEqual(self.ask("TWOB"), FiledCompany("TWOA"))
        self.sec.asked.clear()
        self.assertEqual(self.ask("TWOB"), FiledCompany("TWOA"))
        self.assertEqual(self.sec.asked, [])

    def test_an_uploaded_filing_of_another_share_class_counts(self):
        self.store("TWOB", PERIODS[0])
        self.assertEqual(self.ask("TWOA"), FiledCompany("TWOB"))
        self.assertEqual(self.sec.downloads(), [])

    def test_a_dot_in_a_ticker_and_10ks_on_older_pages_are_found(self):
        self.assertEqual(self.ask("busy.b"), FiledCompany("BUSY-B"))
        self.assertEqual(self.stored("BUSY-B"), PERIODS[:3])

    def test_a_newer_10k_is_added_once_it_is_due(self):
        self.store("TWOA", PERIODS[2], PERIODS[3])
        self.assertEqual(self.ask("TWOA"), FiledCompany("TWOA"))
        self.assertEqual(self.stored("TWOA"), PERIODS[:4])

    def test_what_was_stopped_in_the_middle_is_finished_the_next_time(self):
        add = self.source._add

        def stop_after_the_first(filing, ticker):
            if filing.period_end != PERIODS[0]:
                raise KeyboardInterrupt
            add(filing, ticker)

        with patch.object(self.source, "_add", stop_after_the_first), self.assertRaises(KeyboardInterrupt):
            self.ask("TWOA")
        self.assertEqual(self.stored("TWOA"), PERIODS[:1])
        self.ask("TWOA")
        self.assertEqual(self.stored("TWOA"), PERIODS[:3])
        self.assertEqual(self.told[-1], f"Getting the 10-K of Two Classes Inc. for the year to {PERIODS[2]} from the SEC (2 of 2)...")

    def test_two_questions_at_once_download_once(self):
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(set(pool.map(self.ask, ["TWOA", "TWOB", "TWOA", "TWOB"])), {FiledCompany("TWOA")})
        self.assertEqual(len(self.sec.downloads()), 3)

    def test_an_older_filing_that_cannot_be_read_is_named(self):
        self.pipeline.broken = (PERIODS[1],)
        with self.assertLogs("finance_agent.local.filings", "ERROR"):
            company = self.ask("TWOA")
        self.assertEqual(company.note, f"The 10-K for the year to {PERIODS[1]} could not be added.")
        self.assertEqual(self.stored("TWOA"), [PERIODS[0], PERIODS[2]])

    def test_without_the_newest_10k_nothing_older_is_passed_off_as_the_latest(self):
        self.pipeline.broken = (PERIODS[0],)
        with self.assertLogs("finance_agent.local.filings", "ERROR"), self.assertRaises(FilingsUnavailable) as caught:
            self.ask("TWOA")
        self.assertEqual(str(caught.exception), "The newest 10-K of Two Classes Inc. could not be added: it has no cover page")
        self.assertEqual(self.stored("TWOA"), [])

    def test_a_filing_without_its_sums_is_still_added(self):
        self.sec.down = {"index.json": 500}
        with self.assertLogs("finance_agent.local.filings", "WARNING"):
            self.assertEqual(self.ask("ONE"), FiledCompany("ONE"))
        self.assertEqual(self.stored("ONE"), PERIODS[:2])

    def test_why_a_company_cannot_be_researched_is_said_in_plain_words(self):
        for ticker, down, reason in [("NOPE", {}, "The SEC lists no company with the ticker NOPE."),
                                     ("FRGN", {}, "Foreign plc has filed no 10-K with the SEC"),
                                     ("ONE", {"sec.gov": 0}, sec.NOT_REACHED), ("ONE", {"submissions": 403}, sec.REFUSED)]:
            with self.subTest(ticker, down=down), self.assertRaises(FilingsUnavailable) as caught:
                self.sec.down = down
                self.ask(ticker)
            self.assertIn(reason, str(caught.exception))

    def test_without_internet_the_stored_filings_are_used_and_that_is_said(self):
        self.store("TWOA", PERIODS[3])
        self.sec.down = {"sec.gov": 0}
        self.assertEqual(self.ask("TWOA"), FiledCompany("TWOA", f"{sec.NOT_REACHED} This uses the filings that were already stored."))

    def test_an_old_list_of_companies_is_renewed_or_used_when_it_cannot_be(self):
        self.ask("ONE")
        listed = self.folder / sec.COMPANIES_FILE
        old = time.time() - 2 * sec.COMPANIES_MAX_AGE_SECONDS
        os.utime(listed, (old, old))
        self.sec.down = {"company_tickers": 500}
        self.assertEqual(self.ask("TWOB"), FiledCompany("TWOA"))
        self.sec.down = {}
        self.source._sec.company("ONE")
        self.assertGreater(listed.stat().st_mtime, old)

    def test_a_refused_vercel_key_ends_the_turn(self):
        self.pipeline.broken = PERIODS
        account = AiAccount(user_id=1, purpose="chat", api_key="k")
        account.refusal = "The key was refused."
        with charged_to(account), self.assertRaises(KeyRefused):
            self.ask("TWOA")


class OnAServerTests(unittest.TestCase):
    def test_only_the_local_app_downloads_filings(self):
        user = MagicMock(email=EMAIL)
        self.assertIsNone(chat_service._filing_source(user))
        with patch.object(chat_service.settings, "LOCAL_MODE", True):
            self.assertIsInstance(chat_service._filing_source(user), LocalFilings)


if __name__ == "__main__":
    unittest.main()
